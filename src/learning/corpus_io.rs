//! Corpus I/O readers (JSONL, `.jsonl.gz`, zstd Parquet, local & presigned S3 URLs)
//! and `gen corpus <inspect|filter|compile-hmem>` CLI entrypoint.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result};
use arrow_array::{
    Array, BinaryArray, BooleanArray, Float32Array, Float64Array, Int32Array, Int64Array,
    LargeStringArray, StringArray, StringViewArray, UInt32Array, UInt64Array,
};
use clap::{Parser, Subcommand};
use flate2::read::GzDecoder;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::corpus::{
    decontaminate_corpus, load_decontam_references, materialize_hmem_facts, unpack_corpus_record,
    validate_not_sealed_source, CorpusRecord, DecontamCertificate, EuAiActGpaiSummary,
    LicensePartition,
};
use super::hmem::{
    compile_hmem_from_facts, save_hmem, CollisionPolicy, HmemCompileConfig, HmemCompileReport,
    PleHashConfig, RowQuant, DEFAULT_HEAD_WIDTH,
};

const JSONL_READ_BUF_BYTES: usize = 256 * 1024;
const JSONL_BATCH_LINES: usize = 2048;

fn unpack_jsonl_line(
    line: &str,
    idx: usize,
    source_label: &str,
    expected_partition: LicensePartition,
) -> Result<Option<CorpusRecord>> {
    let val: Value = serde_json::from_str(line)
        .with_context(|| format!("parsing JSON on line {} of `{source_label}`", idx + 1))?;
    unpack_corpus_record(&val, source_label, idx, expected_partition)
}

fn process_jsonl_batch(
    batch: &[(usize, String)],
    source_label: &str,
    expected_partition: LicensePartition,
    records: &mut Vec<CorpusRecord>,
    limit: Option<usize>,
) -> Result<bool> {
    let threads = if batch.len() < 256 {
        1
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(16)
            .min((batch.len() / 128).max(1))
    };

    if threads <= 1 {
        for (idx, line) in batch {
            if let Some(rec) = unpack_jsonl_line(line, *idx, source_label, expected_partition)? {
                records.push(rec);
                if limit.is_some_and(|max| records.len() >= max) {
                    return Ok(true);
                }
            }
        }
        return Ok(false);
    }

    let chunk_size = batch.len().div_ceil(threads);
    let results: Vec<Result<Vec<CorpusRecord>>> = std::thread::scope(|s| {
        let handles: Vec<_> = batch
            .chunks(chunk_size)
            .map(|chunk| {
                s.spawn(move || {
                    let mut out = Vec::with_capacity(chunk.len());
                    for (idx, line) in chunk {
                        if let Some(rec) =
                            unpack_jsonl_line(line, *idx, source_label, expected_partition)?
                        {
                            out.push(rec);
                        }
                    }
                    Ok(out)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for res in results {
        let mut chunk = res?;
        if let Some(max) = limit {
            let rem = max.saturating_sub(records.len());
            if chunk.len() >= rem {
                chunk.truncate(rem);
                records.append(&mut chunk);
                return Ok(true);
            }
        }
        records.append(&mut chunk);
    }
    Ok(false)
}

fn read_jsonl_reader<R: Read>(
    reader: R,
    source_label: &str,
    expected_partition: LicensePartition,
    limit: Option<usize>,
) -> Result<Vec<CorpusRecord>> {
    let mut buf_reader = BufReader::with_capacity(JSONL_READ_BUF_BYTES, reader);
    let mut records = Vec::with_capacity(limit.unwrap_or(256).min(16_384));
    let mut batch: Vec<(usize, String)> = Vec::with_capacity(JSONL_BATCH_LINES);
    let mut raw_line = String::with_capacity(2048);
    let mut idx = 0usize;

    loop {
        raw_line.clear();
        let n = buf_reader
            .read_line(&mut raw_line)
            .with_context(|| format!("reading line {} of `{source_label}`", idx + 1))?;
        if n == 0 {
            break;
        }
        let trimmed = raw_line.trim();
        if !trimmed.is_empty() {
            batch.push((idx, trimmed.to_owned()));
            if batch.len() >= JSONL_BATCH_LINES {
                let reached = process_jsonl_batch(
                    &batch,
                    source_label,
                    expected_partition,
                    &mut records,
                    limit,
                )?;
                batch.clear();
                if reached {
                    return Ok(records);
                }
            }
        }
        idx += 1;
    }

    if !batch.is_empty() {
        process_jsonl_batch(
            &batch,
            source_label,
            expected_partition,
            &mut records,
            limit,
        )?;
    }
    Ok(records)
}

fn arrow_cell_to_json(col: &dyn Array, row: usize) -> Value {
    if col.is_null(row) {
        return Value::Null;
    }
    let any = col.as_any();
    if let Some(a) = any.downcast_ref::<StringArray>() {
        return Value::String(a.value(row).to_string());
    }
    if let Some(a) = any.downcast_ref::<LargeStringArray>() {
        return Value::String(a.value(row).to_string());
    }
    if let Some(a) = any.downcast_ref::<StringViewArray>() {
        return Value::String(a.value(row).to_string());
    }
    if let Some(a) = any.downcast_ref::<Int64Array>() {
        return Value::from(a.value(row));
    }
    if let Some(a) = any.downcast_ref::<Int32Array>() {
        return Value::from(a.value(row));
    }
    if let Some(a) = any.downcast_ref::<UInt64Array>() {
        return Value::from(a.value(row));
    }
    if let Some(a) = any.downcast_ref::<UInt32Array>() {
        return Value::from(a.value(row));
    }
    if let Some(a) = any.downcast_ref::<Float64Array>() {
        return Value::from(a.value(row));
    }
    if let Some(a) = any.downcast_ref::<Float32Array>() {
        return Value::from(a.value(row));
    }
    if let Some(a) = any.downcast_ref::<BooleanArray>() {
        return Value::Bool(a.value(row));
    }
    if let Some(a) = any.downcast_ref::<BinaryArray>() {
        return Value::String(String::from_utf8_lossy(a.value(row)).to_string());
    }
    Value::Null
}

fn read_parquet_bytes(
    bytes: bytes::Bytes,
    source_label: &str,
    expected_partition: LicensePartition,
    limit: Option<usize>,
) -> Result<Vec<CorpusRecord>> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .with_context(|| format!("opening parquet shard `{source_label}`"))?;
    let schema = builder.schema().clone();
    let reader = builder.build().context("building parquet batch reader")?;
    let mut records = Vec::new();
    let mut row_idx = 0usize;
    for batch_res in reader {
        let batch =
            batch_res.with_context(|| format!("reading parquet batch from `{source_label}`"))?;
        for r in 0..batch.num_rows() {
            let mut obj = Map::new();
            for (c_idx, field) in schema.fields().iter().enumerate() {
                let val = arrow_cell_to_json(batch.column(c_idx).as_ref(), r);
                if !val.is_null() {
                    obj.insert(field.name().clone(), val);
                }
            }
            if let Some(rec) = unpack_corpus_record(
                &Value::Object(obj),
                source_label,
                row_idx,
                expected_partition,
            )? {
                records.push(rec);
                if limit.is_some_and(|max| records.len() >= max) {
                    return Ok(records);
                }
            }
            row_idx += 1;
        }
    }
    Ok(records)
}

fn collect_local_files(root: &Path) -> Result<Vec<PathBuf>> {
    if root.is_file() {
        return Ok(vec![root.to_path_buf()]);
    }
    anyhow::ensure!(
        root.is_dir(),
        "corpus input path does not exist: {}",
        root.display()
    );
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                stack.push(p);
            } else if is_supported_shard(&p.to_string_lossy()) {
                files.push(p);
            }
        }
    }
    files.sort();
    Ok(files)
}

fn is_supported_shard(path: &str) -> bool {
    let low = path.to_ascii_lowercase();
    let base = low.split('?').next().unwrap_or(&low);
    base.ends_with(".jsonl")
        || base.ends_with(".ndjson")
        || base.ends_with(".jsonl.gz")
        || base.ends_with(".json.gz")
        || base.ends_with(".parquet")
}

/// Load and validate corpus rows from a local file/directory or HTTP/HTTPS presigned S3 URL.
pub async fn read_corpus_rows(
    input: &str,
    expected_partition: LicensePartition,
    limit: Option<usize>,
) -> Result<Vec<CorpusRecord>> {
    validate_not_sealed_source(input)?;
    if input.starts_with("http://") || input.starts_with("https://") {
        let resp = reqwest::get(input)
            .await
            .with_context(|| format!("fetching `{input}`"))?;
        anyhow::ensure!(
            resp.status().is_success(),
            "HTTP {} fetching `{input}`",
            resp.status()
        );
        let raw = resp.bytes().await?;
        let base = input
            .split('?')
            .next()
            .unwrap_or(input)
            .to_ascii_lowercase();
        return if base.ends_with(".parquet") {
            read_parquet_bytes(raw, input, expected_partition, limit)
        } else if base.ends_with(".gz") {
            read_jsonl_reader(
                GzDecoder::new(Cursor::new(raw)),
                input,
                expected_partition,
                limit,
            )
        } else {
            read_jsonl_reader(Cursor::new(raw), input, expected_partition, limit)
        };
    }
    read_local_corpus_rows(Path::new(input), expected_partition, limit)
}

/// Synchronous local loader for `.jsonl`, `.jsonl.gz`, and `.parquet` files or directories.
pub fn read_local_corpus_rows(
    path: &Path,
    expected_partition: LicensePartition,
    limit: Option<usize>,
) -> Result<Vec<CorpusRecord>> {
    validate_not_sealed_source(&path.to_string_lossy())?;
    let files = collect_local_files(path)?;
    anyhow::ensure!(
        !files.is_empty(),
        "no .jsonl/.jsonl.gz/.parquet files under {}",
        path.display()
    );
    let mut all = Vec::new();
    for file in files {
        let flabel = file.to_string_lossy().to_string();
        validate_not_sealed_source(&flabel)?;
        let rem = limit.map(|m| m.saturating_sub(all.len()));
        if rem == Some(0) {
            break;
        }
        let low = flabel.to_ascii_lowercase();
        let mut chunk = if low.ends_with(".parquet") {
            let raw = std::fs::read(&file)?;
            read_parquet_bytes(bytes::Bytes::from(raw), &flabel, expected_partition, rem)?
        } else if low.ends_with(".gz") {
            read_jsonl_reader(
                GzDecoder::new(File::open(&file)?),
                &flabel,
                expected_partition,
                rem,
            )?
        } else {
            read_jsonl_reader(File::open(&file)?, &flabel, expected_partition, rem)?
        };
        all.append(&mut chunk);
    }
    Ok(all)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CorpusCompileHmemReport {
    pub out_path: String,
    pub file_bytes: usize,
    pub hmem: HmemCompileReport,
    pub decontam: DecontamCertificate,
    pub gpai: EuAiActGpaiSummary,
}

#[derive(Parser, Debug)]
#[command(
    name = "corpus",
    about = "Pure-Rust Zen 7 corpus firewall, payload_json unpacker, filter & .hmem compiler"
)]
pub struct CorpusCli {
    #[command(subcommand)]
    pub command: CorpusSubcommand,
}

#[derive(Subcommand, Debug, Clone)]
pub enum CorpusSubcommand {
    /// Inspect local or S3 presigned JSONL/JSONL.gz/Parquet corpus shards under license firewall
    Inspect {
        input: String,
        #[arg(long, default_value = "permissive")]
        partition: String,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        json: bool,
    },
    /// Filter a corpus against sealed benchmarks and emit clean JSONL + certificates
    Filter {
        input: String,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        decontam_dir: Option<PathBuf>,
        #[arg(long)]
        exclusion_manifest: Option<PathBuf>,
        #[arg(long)]
        cert_out: Option<PathBuf>,
        #[arg(long)]
        gpai_out: Option<PathBuf>,
        #[arg(long, default_value = "permissive")]
        partition: String,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        json: bool,
    },
    /// Unpack, filter, materialize facts, and compile straight into a `.hmem` v1 binary bank
    CompileHmem {
        input: String,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "zen7-corpus-bank")]
        bank_id: String,
        #[arg(long, default_value = "org/hanzo")]
        namespace: String,
        #[arg(long, default_value = "int8")]
        quant: String,
        #[arg(long, default_value_t = DEFAULT_HEAD_WIDTH)]
        head_width: usize,
        #[arg(long)]
        decontam_dir: Option<PathBuf>,
        #[arg(long)]
        exclusion_manifest: Option<PathBuf>,
        #[arg(long)]
        cert_out: Option<PathBuf>,
        #[arg(long)]
        gpai_out: Option<PathBuf>,
        #[arg(long, default_value = "permissive")]
        partition: String,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        json: bool,
    },
}

pub async fn execute(_cwd: &Path, cmd: CorpusSubcommand) -> Result<String> {
    match cmd {
        CorpusSubcommand::Inspect {
            input,
            partition,
            limit,
            json,
        } => {
            let part = LicensePartition::from_str(&partition)?;
            let rows = read_corpus_rows(&input, part, limit).await?;
            let mut domains: BTreeMap<String, usize> = BTreeMap::new();
            let mut repos: BTreeMap<String, usize> = BTreeMap::new();
            for r in &rows {
                *domains.entry(r.domain_slug.clone()).or_default() += 1;
                *repos.entry(r.repo_id.clone()).or_default() += 1;
            }
            let summary = serde_json::json!({
                "input": input,
                "license_partition": part,
                "s3_prefix": part.s3_prefix(),
                "rows_loaded": rows.len(),
                "domains": domains,
                "repos": repos,
            });
            if json {
                Ok(serde_json::to_string_pretty(&summary)?)
            } else {
                Ok(format!(
                    "Corpus inspect: {} rows [partition={}, repos={}, domains={}]",
                    rows.len(),
                    part,
                    repos.len(),
                    domains.len()
                ))
            }
        }
        CorpusSubcommand::Filter {
            input,
            out,
            decontam_dir,
            exclusion_manifest,
            cert_out,
            gpai_out,
            partition,
            limit,
            json,
        } => {
            let part = LicensePartition::from_str(&partition)?;
            let rows = read_corpus_rows(&input, part, limit).await?;
            let refs =
                load_decontam_references(decontam_dir.as_deref(), exclusion_manifest.as_deref())?;
            let (kept, cert, gpai) = decontaminate_corpus(rows, &refs, part)?;
            if let Some(p) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(p)?;
            }
            let mut f = BufWriter::with_capacity(64 * 1024, File::create(&out)?);
            for rec in &kept {
                writeln!(f, "{}", serde_json::to_string(rec)?)?;
            }
            f.flush()?;
            if let Some(cp) = cert_out {
                std::fs::write(cp, serde_json::to_vec_pretty(&cert)?)?;
            }
            if let Some(gp) = gpai_out {
                std::fs::write(gp, serde_json::to_vec_pretty(&gpai)?)?;
            }
            if json {
                Ok(serde_json::to_string_pretty(&serde_json::json!({
                    "out": out.display().to_string(),
                    "certificate": cert,
                    "gpai_summary": gpai
                }))?)
            } else {
                Ok(format!(
                    "Filtered {} -> {} kept ({} contamination, {} dedup dropped) -> {}",
                    cert.rows_input,
                    cert.rows_kept,
                    cert.rows_dropped_decontam,
                    cert.rows_dropped_dedup,
                    out.display()
                ))
            }
        }
        CorpusSubcommand::CompileHmem {
            input,
            out,
            bank_id,
            namespace,
            quant,
            head_width,
            decontam_dir,
            exclusion_manifest,
            cert_out,
            gpai_out,
            partition,
            limit,
            json,
        } => {
            let part = LicensePartition::from_str(&partition)?;
            let row_quant = RowQuant::from_str(&quant)?;
            let rows = read_corpus_rows(&input, part, limit).await?;
            let refs =
                load_decontam_references(decontam_dir.as_deref(), exclusion_manifest.as_deref())?;
            let (kept, cert, gpai) = decontaminate_corpus(rows, &refs, part)?;
            let facts = materialize_hmem_facts(&kept);
            let cfg = HmemCompileConfig {
                bank_id,
                namespace,
                head_width,
                quant: row_quant,
                ple: PleHashConfig::zen7_default(),
                collision_policy: CollisionPolicy::Average,
                source_repo: input,
                ..Default::default()
            };
            let (bank, hmem_report) = compile_hmem_from_facts(&facts, &cfg)?;
            let file_bytes = save_hmem(&bank, &out)?;
            if let Some(cp) = cert_out {
                std::fs::write(cp, serde_json::to_vec_pretty(&cert)?)?;
            }
            if let Some(gp) = gpai_out {
                std::fs::write(gp, serde_json::to_vec_pretty(&gpai)?)?;
            }
            let report = CorpusCompileHmemReport {
                out_path: out.display().to_string(),
                file_bytes,
                hmem: hmem_report,
                decontam: cert,
                gpai,
            };
            if json {
                Ok(serde_json::to_string_pretty(&report)?)
            } else {
                Ok(format!(
                    "Compiled {} entries ({} rows, {} bytes, quant={}) -> {}",
                    report.hmem.entry_count,
                    report.hmem.unique_rows,
                    report.file_bytes,
                    report.hmem.quant,
                    report.out_path
                ))
            }
        }
    }
}

pub async fn run_argv(args: &[String], cwd: &Path) -> Result<()> {
    let argv = std::iter::once("corpus".to_string()).chain(args.iter().cloned());
    let parsed = match CorpusCli::try_parse_from(argv) {
        Ok(c) => c,
        Err(e)
            if matches!(
                e.kind(),
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
            ) =>
        {
            print!("{e}");
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    println!("{}", execute(cwd, parsed.command).await?);
    Ok(())
}
