use super::*;
use crate::learning::format::{ArtifactKind, EvalOutcome, RevisionStatus};
use crate::learning::policy::WeightScope;

fn sample_record() -> RevisionRecord {
    RevisionRecord {
        rev: "rev-0001-deadbeef".into(),
        status: RevisionStatus::Compiled,
        pending_reason: None,
        created_at: "2026-12-16T00:00:00Z".into(),
        model: "zen7".into(),
        artifact_kind: ArtifactKind::CompressedDeltaBundle,
        delta_sku: None,
        delta_sha256: Some("a".repeat(64)),
        org_id: Some("org-test".into()),
        base_model_sha256: Some("b".repeat(64)),
        tokenizer_sha256: Some("c".repeat(64)),
        content_sha256: Some("a".repeat(64)),
        project_id: "proj_alpha".into(),
        namespace: "proj_alpha".into(),
        git_rev: "01234567".into(),
        scope: WeightScope::Project,
        compiler: "zen7_semantic_compiler".into(),
        evidence_ids: vec!["fact-1".into()],
        fact_count: 1,
        experience_count: 0,
        artifacts: None,
        eval_receipt: None,
        parent_rev: None,
        promoted: false,
        engine_mvcc_rev: None,
        engine_bank_id: None,
    }
}

#[test]
fn rfc4231_hmac_sha256_test_case_2_matches_standard() {
    let mac = hmac_sha256_hex(b"Jefe", b"what do ya want for nothing?");
    assert_eq!(
        mac,
        "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
    );
}

#[test]
fn dataset_overlap_detects_normalized_duplicate_and_populates_train_corpus_sha() {
    let dir = tempfile::tempdir().unwrap();
    let corpus_sha = "d".repeat(64);
    std::fs::write(
        dir.path().join(COMPILER_RECEIPT_FILE),
        serde_json::to_vec(&json!({
            "corpus_sha256": corpus_sha,
            "facts": ["Alpha   uses port 9444"]
        }))
        .unwrap(),
    )
    .unwrap();
    let rec = sample_record();
    let overlapping = vec![EvalProbe {
        id: "dup".into(),
        prompt: "  alpha uses   PORT 9444 ".into(),
        expected_contains: vec!["9444".into()],
        forbidden_in_other_projects: vec![],
    }];
    let report = verify_dataset_overlap(dir.path(), &rec, &[], &overlapping, false);
    assert_eq!(report.example_overlap_count, 1);
    assert_eq!(report.train_corpus_sha256.as_deref(), Some(corpus_sha.as_str()));
    assert_eq!(report.eval_population, "project_dev_overlap");
    assert_eq!(report.manifest_classification, "dev_only");
    assert!(!report.to_eval_check().passed);

    let disjoint = vec![EvalProbe {
        id: "indep".into(),
        prompt: "Which telemetry port is configured for Alpha?".into(),
        expected_contains: vec!["9444".into()],
        forbidden_in_other_projects: vec![],
    }];
    let clean = verify_dataset_overlap(dir.path(), &rec, &[], &disjoint, false);
    assert_eq!(clean.example_overlap_count, 0);
    assert_eq!(clean.train_corpus_sha256.as_deref(), Some(corpus_sha.as_str()));
    assert_eq!(clean.eval_population, "project_independent");
    assert_eq!(clean.manifest_classification, "project_independent");
    assert!(clean.to_eval_check().passed);
}

#[test]
fn late_host_contention_and_low_memory_invalidate_measurement() {
    let thresholds = HostContentionThresholds::default();
    let quiet_before = HostContentionSample {
        load_1m: Some(2.0),
        logical_cpus: 8,
        mem_free_pct: Some(50.0),
        cpu_busy_jiffies: Some(100),
        cpu_total_jiffies: Some(1000),
    };
    let quiet_after = HostContentionSample {
        load_1m: Some(2.4),
        logical_cpus: 8,
        mem_free_pct: Some(49.0),
        cpu_busy_jiffies: Some(140),
        cpu_total_jiffies: Some(1200),
    };
    assert!(!evaluate_host_contention(&quiet_before, &quiet_after, &thresholds).invalidated);

    let late_surge_after = HostContentionSample {
        load_1m: Some(18.0), // +2.0 load/core surge (> 1.5 threshold)
        logical_cpus: 8,
        mem_free_pct: Some(45.0),
        cpu_busy_jiffies: Some(900),
        cpu_total_jiffies: Some(1200),
    };
    let late = evaluate_host_contention(&quiet_before, &late_surge_after, &thresholds);
    assert!(late.invalidated);
    assert!(late.detail.contains("late load/core surge"));
    assert!(!late.to_eval_check().passed);

    let low_mem_after = HostContentionSample {
        mem_free_pct: Some(2.5),
        ..quiet_after
    };
    let low_mem = evaluate_host_contention(&quiet_before, &low_mem_after, &thresholds);
    assert!(low_mem.invalidated);
    assert!(low_mem.detail.contains("free RAM"));
}

#[test]
fn eval_receipt_v2_binds_overlap_contention_recall_and_avoids_duplicate_decision_key() {
    let dir = tempfile::tempdir().unwrap();
    let rec = sample_record();
    let overlap = verify_dataset_overlap(
        dir.path(),
        &rec,
        &["Alpha service runs on port 9444".to_string()],
        &[EvalProbe {
            id: "p1".into(),
            prompt: "What port does Alpha use?".into(),
            expected_contains: vec!["9444".into()],
            forbidden_in_other_projects: vec![],
        }],
        false,
    );
    let rcpt = EvalReceipt {
        label: crate::local::UNVERIFIED.to_string(),
        rev: rec.rev.clone(),
        evaluated_at: "2026-12-16T00:00:01Z".into(),
        outcome: EvalOutcome::InvalidMeasurement,
        passed: false,
        engine_evaluated: true,
        verified_delta_sha256: rec.delta_sha256.clone(),
        score: 0.75,
        threshold: 0.85,
        checks: vec![],
        summary: "INVALID_MEASUREMENT".into(),
        receipt_sha256: String::new(),
    };
    let bytes = write_and_serialize_eval_receipt(
        dir.path(),
        &rec,
        Some("org-test"),
        &rcpt,
        &overlap,
        true,
        Some(0.95),
        None,
    )
    .unwrap();
    let parsed: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(parsed["outcome"], "invalid_measurement");
    assert!(parsed.get("decision").is_none(), "must not duplicate outcome & decision");
    assert_eq!(parsed["host_contention_invalidated"], true);
    assert_eq!(parsed["example_overlap_count"], 0);
    assert!(parsed["train_corpus_sha256"].as_str().is_some_and(is_valid_sha256_hex));
    assert_eq!(parsed["dev_recall_score"], 0.95);
    assert_eq!(parsed["label"], "local, unverified", "the file on disk says what it is");
}

#[test]
fn missing_host_telemetry_invalidates_measurement_fail_closed() {
    let thresholds = HostContentionThresholds::default();
    let empty = HostContentionSample::default();
    let report = evaluate_host_contention(&empty, &empty, &thresholds);
    assert!(
        report.invalidated,
        "missing host telemetry must invalidate measurement, never claim quiet host"
    );
    assert!(
        !report.detail.contains("quiet host verified"),
        "detail={}",
        report.detail
    );
    assert!(report.detail.contains("missing pre-eval load/core"));
    assert!(report.detail.contains("missing post-eval free RAM"));
    assert!(!report.to_eval_check().passed);

    // Partial missing telemetry (load present, free RAM missing) must also fail closed.
    let partial = HostContentionSample {
        load_1m: Some(1.0),
        logical_cpus: 8,
        mem_free_pct: None,
        cpu_busy_jiffies: None,
        cpu_total_jiffies: None,
    };
    let partial_report = evaluate_host_contention(&partial, &partial, &thresholds);
    assert!(partial_report.invalidated);
    assert!(partial_report.detail.contains("missing pre-eval free RAM"));
}

#[test]
fn missing_training_evidence_yields_invalid_measurement_not_independent() {
    let dir = tempfile::tempdir().unwrap();
    let rec = sample_record();
    let probes = vec![EvalProbe {
        id: "indep".into(),
        prompt: "Which telemetry port is configured for Alpha?".into(),
        expected_contains: vec!["9444".into()],
        forbidden_in_other_projects: vec![],
    }];
    let report = verify_dataset_overlap(dir.path(), &rec, &[], &probes, false);
    assert!(report.missing_training_evidence);
    assert_eq!(report.train_example_count, 0);
    assert!(report.train_corpus_sha256.is_none());
    assert_eq!(report.eval_population, "missing_training_evidence");
    assert_eq!(report.manifest_classification, "invalid_measurement");
    let check = report.to_eval_check();
    assert!(!check.passed);
    assert!(check.detail.contains("missing training corpus evidence"));
}

#[test]
fn a_local_eval_says_local_unverified_in_text_history_and_json() {
    let mut rec = sample_record();
    let receipt = build_eval_receipt(&rec.rev, EvalOutcome::Passed, 0.9, vec![], &None, true, None);
    assert_eq!(receipt.label, "local, unverified");

    let text = crate::learning::format_eval_receipt(&receipt);
    assert!(text.contains("local, unverified"), "{text}");
    let json = serde_json::to_value(&receipt).unwrap();
    assert_eq!(json["label"], "local, unverified");

    // A receipt written before the label existed reads as local too.
    let mut older = json.clone();
    older.as_object_mut().unwrap().remove("label");
    let parsed: EvalReceipt = serde_json::from_value(older).unwrap();
    assert_eq!(parsed.label, "local, unverified");

    rec.eval_receipt = Some(receipt);
    let history = crate::learning::format::HistoryReport {
        scope: WeightScope::Project,
        active_rev: None,
        revisions: vec![rec],
        events: vec![],
    };
    let rendered = crate::learning::format_history(&history);
    assert!(rendered.contains("eval:PASS(0.90, local, unverified)"), "{rendered}");
}
