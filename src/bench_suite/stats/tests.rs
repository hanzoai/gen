//! Parsing and evidence checks only. No model calls or generated benchmark scores.

use super::*;

fn journal(text: &str) -> Result<Journal> {
    let file = tempfile::NamedTempFile::new()?;
    std::fs::write(file.path(), text)?;
    load_outcome_map(file.path())
}

#[test]
fn requires_a_boolean_verdict_and_unambiguous_task() {
    for invalid in [
        "",
        "  \n",
        r#"{"id":"missing"}"#,
        r#"{"id":"unscored","score":0}"#,
        r#"{"id":"null","passed":null}"#,
        r#"{"id":"ambiguous","passed":false,"solved":false}"#,
        r#"{"id":" ","passed":false}"#,
        r#"{"id":{},"passed":false}"#,
        r#"{"id":0.5,"passed":false}"#,
        r#"{"id":1,"task_id":2,"passed":false}"#,
        r#"{"id":1,"passed":false}
           {"question_id":" 1 ","solved":false}"#,
    ] {
        assert!(journal(invalid).is_err());
    }
}

#[test]
fn omniscience_summaries_and_binary_outcomes_must_agree() -> Result<()> {
    use super::super::omniscience::OmniscienceVerdict::*;
    for verdict in [Correct, Incorrect, PartialAnswer, NotAttempted] {
        let record = serde_json::json!({
            "id": file!(),
            "arm": "raw_closed_book",
            "verdict": verdict.as_str(),
            "passed": verdict == Correct,
            "score": verdict.net_point(),
            "abstained": verdict == NotAttempted,
        });
        journal(&record.to_string())?;
        for key in ["verdict", "abstained", "score", "passed"] {
            let mut missing = record.clone();
            missing.as_object_mut().unwrap().remove(key);
            assert!(journal(&missing.to_string()).is_err());
        }
        let mut flipped = record.clone();
        flipped["passed"] = (verdict != Correct).into();
        assert!(journal(&flipped.to_string()).is_err());
        let mut misgraded = record;
        misgraded["score"] = (verdict.net_point() + 1.0).into();
        assert!(journal(&misgraded.to_string()).is_err());
    }
    Ok(())
}

#[test]
fn json_errors_never_echo_private_values() {
    let invalid = r#"{"id":"private-id","passed":"private-value"}"#;
    let Err(err) = journal(invalid) else {
        panic!("non-boolean verdict was accepted");
    };
    let report = format!("{err:#}");
    assert!(report.contains("line 1"));
    assert!(!report.contains("private-"));
}

#[test]
fn accepts_explicit_false_with_old_aliases_without_inferred_status_or_track() {
    for key in ["passed", "solved", "pass", "correct"] {
        let text = format!(r#"{{"task_id":0,"question_id":"subtask","{key}":false}}"#);
        let j = journal(&text).unwrap();
        assert!(j.track.is_none());
        assert_eq!(
            j.coverage.jsonl_sha256,
            super::super::sha256_hex(text.as_bytes())
        );
        assert_eq!(j.rows.len(), 1);
        let row = &j.rows["0"];
        assert!(!row.passed);
        assert!(!row.reported_error);
        assert!(row.score.is_none());
        assert!(row.wall_ms.is_none());
        assert!(row.total_tokens.is_none());
    }
}

#[test]
fn skips_dry_plans_but_requires_evidence_for_a_requested_run() {
    let absent = tempfile::tempdir().unwrap().path().join("absent");
    assert!(compare_if_requested(None, Some(&absent), true)
        .unwrap()
        .is_none());
    assert!(compare_if_requested(None, None, false).unwrap().is_none());
    assert!(compare_if_requested(None, Some(&absent), false).is_err());
    assert!(compare_if_requested(Some(&absent), Some(&absent), false).is_err());
    for marker in [
        r#""dry_run":true"#,
        r#""status":"dry_run""#,
        r#""outcome":"dry_run""#,
        r#""winning_branch":"dry_run""#,
        r#""score_kind":"dry_run""#,
        r#""extract_method":"dry_run""#,
        r#""finish_reason":"dry_run""#,
        r#""kai_gate_reason":"dry_run""#,
        r#""reward_source":"dry_run""#,
    ] {
        assert!(journal(&format!(r#"{{"id":0,"passed":false,{marker}}}"#)).is_err());
    }
}

#[test]
fn explicit_failure_counts_without_imputing_missing_metrics() {
    let mut j =
        journal(r#"{"id":0,"passed":false,"outcome":"gen_timeout","partial":true,"wall_ms":0}"#)
            .unwrap();
    let row = &j.rows["0"];
    assert_eq!(row.wall_ms, Some(0.0));
    assert_eq!(row.total_tokens, None);
    j.coverage.record_match(row);
    assert_eq!(j.coverage.unmatched_tasks, 0);
    assert_eq!(j.coverage.matched_reported_errors, 1);
    assert_eq!(j.coverage.matched_reported_partial, 1);

    for field in [
        r#""wall_s":1e308"#,
        r#""wall_ms":-1"#,
        r#""prompt_tokens":-1"#,
    ] {
        assert!(journal(&format!(r#"{{"id":0,"passed":false,{field}}}"#)).is_err());
    }
}

#[test]
fn matching_ids_do_not_override_different_files_or_reading_material() -> Result<()> {
    let a = tempfile::NamedTempFile::new()?;
    let b = tempfile::NamedTempFile::new()?;
    let dataset = super::super::sha256_hex(include_bytes!("journals.rs"));
    let docs = super::super::sha256_hex(include_bytes!("tests.rs"));
    let row = serde_json::json!({
        "id":file!(), "passed":false, "dataset_sha256":dataset, "document_set_sha256":docs
    });
    let compare = |other: &serde_json::Value| {
        std::fs::write(b.path(), other.to_string())?;
        compare_benchmark_jsonls(a.path(), b.path(), 10, 0)
    };
    std::fs::write(a.path(), row.to_string())?;
    assert_eq!(compare(&row)?.shared_tasks, 1);
    for key in ["dataset_sha256", "document_set_sha256"] {
        let mut other = row.clone();
        other[key] = super::super::sha256_hex(key.as_bytes()).into();
        assert!(compare(&other).is_err());
        other[key] = "short".into();
        assert!(compare(&other).is_err());
        other.as_object_mut().unwrap().remove(key);
        assert!(compare(&other).is_err());
    }
    let legacy = serde_json::json!({"id":"legacy","passed":false});
    assert!(journal(&format!("{row}\n{legacy}")).is_err());
    assert!(journal(&format!("{legacy}\n{row}")).is_err());
    Ok(())
}

#[test]
fn rejects_disjoint_evidence_and_mixed_modes() -> Result<()> {
    let a = tempfile::NamedTempFile::new()?;
    let b = tempfile::NamedTempFile::new()?;
    let weight = r#"{"id":0,"track":"weight_only","passed":false}"#;
    let adaptive = r#"{"id":0,"track":"adaptive_zen8","passed":false}"#;
    std::fs::write(a.path(), weight)?;
    assert_eq!(journal(adaptive)?.track, Some(DeclaredTrack::AdaptiveZen8));
    assert!(journal(&format!("{weight}\n{adaptive}")).is_err());
    for incompatible in [
        adaptive,
        r#"{"id":0,"passed":false}"#,
        r#"{"id":1,"track":"weight_only","passed":false}"#,
    ] {
        std::fs::write(b.path(), incompatible)?;
        assert!(compare_benchmark_jsonls(a.path(), b.path(), 10, 0).is_err());
    }
    Ok(())
}

#[test]
fn rejects_passes_that_the_native_graders_cannot_return() {
    for incompatible in [
        r#""outcome":"gen_timeout""#,
        r#""status":"gen_error""#,
        r#""outcome":"ungradable_functional""#,
        r#""outcome":"no_private_tests""#,
        r#""partial":true"#,
        r#""timed_out":true"#,
        r#""timed_out":true,"suite":"tb41","reward_source":"exit_code","verifier_exit_code":1"#,
        r#""error":"failed""#,
        r#""error":"failed","repair_rounds":1,"strict_follow_all":false"#,
        r#""error":"failed","question_id":1,"verdict":"NOT_ATTEMPTED""#,
    ] {
        let invalid = format!(r#"{{"id":0,"passed":true,{incompatible}}}"#);
        assert!(journal(&invalid).is_err());
    }
}

#[test]
fn agent_deadlines_and_repair_errors_are_distinct_from_grade_failures() -> Result<()> {
    // Exercise the compatibility predicate only. No scores are submitted or compared.
    for flags in [
        r#""timed_out":true,"suite":"science","reward_source":"exit_code","verifier_exit_code":0,"score":1"#,
        r#""timed_out":true,"suite":"custom","reward_source":"reward.txt","verifier_exit_code":1,"score":1"#,
        r#""error":"repair","strict_follow_all":true,"repair_rounds":1"#,
        r#""error":"recovery","question_id":0,"verdict":"ANSWERED","abstained":false,"tool_leak":false,"score_kind":"exact""#,
    ] {
        let row: BenchOutcomeRowRaw =
            serde_json::from_str(&format!(r#"{{"passed":false,{flags}}}"#))?;
        assert!(row.supports_pass());
    }
    Ok(())
}

#[test]
fn rejects_mismatched_or_one_sided_question_and_suite_identity() -> Result<()> {
    let a = tempfile::NamedTempFile::new()?;
    let b = tempfile::NamedTempFile::new()?;
    std::fs::write(
        a.path(),
        r#"{"id":1,"question_id":2,"suite":"custom","passed":false}"#,
    )?;
    for other in [
        r#"{"task_id":1,"question_id":3,"suite":"custom","passed":false}"#,
        r#"{"task_id":1,"suite":"custom","passed":false}"#,
        r#"{"task_id":1,"question_id":2,"passed":false}"#,
        r#"{"task_id":1,"question_id":2,"suite":"science","passed":false}"#,
    ] {
        std::fs::write(b.path(), other)?;
        assert!(compare_benchmark_jsonls(a.path(), b.path(), 10, 0).is_err());
    }
    let digest_a = super::super::sha256_hex(include_bytes!("tests.rs"));
    let digest_b = super::super::sha256_hex(include_bytes!("journals.rs"));
    let typed = |digest: &str| {
        serde_json::json!({
            "id":1,"question_id":2,"suite":"custom","passed":false,"task_sha256":digest
        })
        .to_string()
    };
    std::fs::write(b.path(), typed(&digest_a))?;
    std::fs::write(
        a.path(),
        r#"{"id":1,"question_id":2,"suite":"custom","passed":false}"#,
    )?;
    let err = compare_benchmark_jsonls(a.path(), b.path(), 10, 0).unwrap_err();
    assert!(err.to_string().contains("digest"));
    std::fs::write(a.path(), typed(&digest_b))?;
    let err = compare_benchmark_jsonls(a.path(), b.path(), 10, 0).unwrap_err();
    assert!(err.to_string().contains("digest"));
    assert!(journal(&typed(&digest_b[..63])).is_err());
    Ok(())
}
