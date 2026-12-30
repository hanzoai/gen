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
