//! Corpus I/O readers (JSONL, `.jsonl.gz`, zstd Parquet, local & presigned S3 URLs)
//! and `gen corpus <inspect|decontam|compile-hmem>` CLI entrypoint.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Cursor, Read, Write};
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

fn read_jsonl_reader<R: Read>(
    reader: R,
    source_label: &str,
    expected_partition: LicensePartition,
    limit: Option<usize>,
) -> Result<Vec<CorpusRecord>> {
    let mut records = Vec::new();
    for (idx, line_res) in BufReader::new(reader).lines().enumerate() {
        let line =
            line_res.with_context(|| format!("reading line {} of `{source_label}`", idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(trimmed)
            .with_context(|| format!("parsing JSON on line {} of `{source_label}`", idx + 1))?;
        if let Some(rec) = unpack_corpus_record(&val, source_label, idx, expected_partition)? {
            records.push(rec);
            if limit.is_some_and(|max| records.len() >= max) {
                break;
            }
        }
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
    about = "Pure-Rust Zen 7 corpus firewall, payload_json unpacker, decontam & .hmem compiler"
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
    /// Decontaminate a corpus against sealed benchmarks and emit clean JSONL + certificates
    Decontam {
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
    /// Unpack, decontaminate, materialize facts, and compile straight into a `.hmem` v1 binary bank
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
        CorpusSubcommand::Decontam {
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
            let mut f = File::create(&out)?;
            for rec in &kept {
                writeln!(f, "{}", serde_json::to_string(rec)?)?;
            }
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
                    "Decontaminated {} -> {} kept ({} decontam, {} dedup dropped) -> {}",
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
