use std::fs::File;
use std::io::Write;
use std::sync::Arc;

use arrow_array::{RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use flate2::write::GzEncoder;
use flate2::Compression;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression as ParquetCompression, ZstdLevel};
use parquet::file::properties::WriterProperties;

use super::*;
use crate::learning::hmem::{verify_hmem, DEFAULT_HEAD_WIDTH};

#[test]
fn payload_json_unpacking_jsonl_gz_and_zstd_parquet() {
    let dir = tempfile::tempdir().unwrap();
    let payload = serde_json::json!({
        "input": "Calculate the partition function of a two-level paramagnetic spin system in field B.",
        "expected_answer": "2 cosh(mu B / k_B T)",
        "output": "Summing exp(+mu B / k_B T) + exp(-mu B / k_B T) yields Z = 2 cosh(mu B / k_B T).",
        "options": {"A": "2 cosh(mu B / k_B T)", "B": "2 sinh(mu B / k_B T)"}
    })
    .to_string();
    let row = serde_json::json!({
        "id": "osr2-001",
        "repo_id": "nvidia/OpenScienceReasoning-2",
        "commit_sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "spdx_licenses": ["cc-by-4.0"],
        "domain_slug": "science.physics",
        "license_partition": "permissive",
        "payload_json": payload
    });

    let jsonl = dir.path().join("shard.jsonl");
    std::fs::write(
        &jsonl,
        format!("{}\n", serde_json::to_string(&row).unwrap()),
    )
    .unwrap();
    let got_jsonl = read_local_corpus_rows(&jsonl, LicensePartition::Permissive, None).unwrap();
    assert_eq!(got_jsonl.len(), 1);
    assert_eq!(got_jsonl[0].repo_id, "nvidia/OpenScienceReasoning-2");
    assert_eq!(got_jsonl[0].expected_answer, "2 cosh(mu B / k_B T)");
    assert_eq!(
        got_jsonl[0].options.get("A").map(String::as_str),
        Some("2 cosh(mu B / k_B T)")
    );

    let gz_path = dir.path().join("shard.jsonl.gz");
    {
        let f = File::create(&gz_path).unwrap();
        let mut enc = GzEncoder::new(f, Compression::default());
        writeln!(enc, "{}", serde_json::to_string(&row).unwrap()).unwrap();
        enc.finish().unwrap();
    }
    let got_gz = read_local_corpus_rows(&gz_path, LicensePartition::Permissive, None).unwrap();
    assert_eq!(got_gz[0].content_sha256, got_jsonl[0].content_sha256);

    let pq_path = dir.path().join("shard.parquet");
    {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("repo_id", DataType::Utf8, false),
            Field::new("commit_sha", DataType::Utf8, false),
            Field::new("spdx_licenses", DataType::Utf8, false),
            Field::new("domain_slug", DataType::Utf8, false),
            Field::new("license_partition", DataType::Utf8, false),
            Field::new("payload_json", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["osr2-001"])),
                Arc::new(StringArray::from(vec!["nvidia/OpenScienceReasoning-2"])),
                Arc::new(StringArray::from(vec![
                    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                ])),
                Arc::new(StringArray::from(vec!["cc-by-4.0"])),
                Arc::new(StringArray::from(vec!["science.physics"])),
                Arc::new(StringArray::from(vec!["permissive"])),
                Arc::new(StringArray::from(vec![payload.as_str()])),
            ],
        )
        .unwrap();
        let props = WriterProperties::builder()
            .set_compression(ParquetCompression::ZSTD(ZstdLevel::default()))
            .build();
        let mut writer =
            ArrowWriter::try_new(File::create(&pq_path).unwrap(), schema, Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }
    let got_pq = read_local_corpus_rows(&pq_path, LicensePartition::Permissive, None).unwrap();
    assert_eq!(got_pq.len(), 1);
    assert_eq!(got_pq[0].content_sha256, got_jsonl[0].content_sha256);
}

#[test]
fn license_partition_and_sealed_benchmark_firewalls_fail_closed() {
    for bad in [
        "cc-by-nc-4.0",
        "gpl-3.0",
        "agpl-3.0",
        "proprietary",
        "openai-tos",
    ] {
        assert!(
            validate_license_partition(
                LicensePartition::Permissive,
                &[bad.into()],
                None,
                "tier-a-permissive/data.jsonl"
            )
            .is_err(),
            "expected `{bad}` to be rejected"
        );
    }
    assert!(validate_license_partition(
        LicensePartition::Permissive,
        &["cc-by-sa-4.0".into()],
        None,
        "tier-a-permissive/wiki.jsonl"
    )
    .is_err());
    assert!(validate_license_partition(
        LicensePartition::ShareAlike,
        &["cc-by-sa-4.0".into()],
        Some("share_alike"),
        "tier-b-share-alike/wiki.jsonl"
    )
    .is_ok());

    for sealed in [
        "data/gpqa_diamond.jsonl",
        "s3://bucket/aime2025/shard.parquet",
        "bench/hle/eval.jsonl",
        "livecodebench_v6.jsonl",
        "swebench_verified.jsonl",
        "terminal_bench_2.jsonl",
        "ifbench/prompts.jsonl",
    ] {
        assert!(
            validate_not_sealed_source(sealed).is_err(),
            "expected `{sealed}` rejected"
        );
    }
    assert!(validate_not_sealed_source("tier-a-permissive/chlorophyll_bio.jsonl").is_ok());
}

#[tokio::test]
async fn end_to_end_decontam_and_hmem_compilation() {
    let dir = tempfile::tempdir().unwrap();
    let ref_dir = dir.path().join("decontam-bench");
    std::fs::create_dir_all(&ref_dir).unwrap();
    let sealed_q = "Two quantum states with energies E1 and E2 have a lifetime of ten nanoseconds and we want to distinguish these energy levels precisely";
    std::fs::write(
        ref_dir.join("ref_suite.jsonl"),
        format!(
            "{{\"question\":{}}}\n",
            serde_json::to_string(sealed_q).unwrap()
        ),
    )
    .unwrap();

    let input_path = dir.path().join("tier_a_science.jsonl");
    let clean_row = serde_json::json!({
        "id": "clean-1",
        "repo_id": "nvidia/OpenScienceReasoning-2",
        "commit_sha": "1111111111111111111111111111111111111111",
        "spdx_licenses": ["apache-2.0"],
        "domain_slug": "science.chemistry",
        "payload_json": serde_json::json!({
            "input": "Explain Woodward-Hoffmann orbital symmetry selection rules for thermal electrocyclic ring closure of hexatriene.",
            "expected_answer": "disrotatory",
            "output": "A 6-pi electron thermal electrocyclic closure proceeds in a disrotatory manner by frontier HOMO symmetry."
        }).to_string()
    });
    let dirty_row = serde_json::json!({
        "id": "dirty-1",
        "repo_id": "nvidia/OpenScienceReasoning-2",
        "commit_sha": "1111111111111111111111111111111111111111",
        "spdx_licenses": ["apache-2.0"],
        "domain_slug": "science.physics",
        "question": sealed_q,
        "solution": "Direct verbatim copy of sealed benchmark prompt."
    });
    std::fs::write(&input_path, format!("{clean_row}\n{dirty_row}\n")).unwrap();

    let hmem_out = dir.path().join("science.hmem");
    let cert_out = dir.path().join("decontam_cert.json");
    let gpai_out = dir.path().join("gpai_summary.json");
    let out_json = execute(
        dir.path(),
        CorpusSubcommand::CompileHmem {
            input: input_path.to_string_lossy().to_string(),
            out: hmem_out.clone(),
            bank_id: "science-bank-v1".into(),
            namespace: "org/hanzo".into(),
            quant: "int8".into(),
            head_width: DEFAULT_HEAD_WIDTH,
            decontam_dir: Some(ref_dir),
            exclusion_manifest: None,
            cert_out: Some(cert_out.clone()),
            gpai_out: Some(gpai_out.clone()),
            partition: "permissive".into(),
            limit: None,
            json: true,
        },
    )
    .await
    .unwrap();

    let report: CorpusCompileHmemReport = serde_json::from_str(&out_json).unwrap();
    assert_eq!(report.decontam.schema_version, DECONTAM_CERT_SCHEMA);
    assert!(report.decontam.passed);
    assert_eq!(report.decontam.rows_input, 2);
    assert_eq!(report.decontam.rows_kept, 1);
    assert_eq!(report.decontam.rows_dropped_decontam, 1);
    assert_eq!(report.gpai.schema_version, GPAI_SUMMARY_SCHEMA);
    assert_eq!(report.hmem.entry_count, 1);

    let verified = verify_hmem(&hmem_out, Some("org/hanzo")).unwrap();
    assert_eq!(verified.bank_id, "science-bank-v1");
    assert_eq!(verified.entry_count, 1);
    assert!(cert_out.is_file());
    assert!(gpai_out.is_file());
}
