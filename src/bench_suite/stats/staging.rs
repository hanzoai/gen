//! Paired Terminal-Bench comparisons need two distinct post-commit grading
//! events on the same staged inputs. Historical rows remain readable.
use super::{valid_sha256, BenchOutcomeRowRaw};
use anyhow::{ensure, Context, Result};

#[derive(Debug, Clone)]
pub(super) struct Grade {
    evaluation: String,
    event: String,
}

pub(super) fn terminal(suite: Option<&str>) -> bool {
    matches!(suite, Some("science" | "tb41" | "custom"))
}

impl Grade {
    pub(super) fn observed(row: &BenchOutcomeRowRaw) -> Option<Self> {
        if !terminal(row.suite.as_deref())
            || row.dry_run
            || row.has_error()
            || row.generation_failed()
            || row.partial
        {
            return None;
        }
        let evaluation = row.staged_evaluation_sha256.as_deref()?;
        let event = row.grading_event_sha256.as_deref()?;
        for digest in [
            evaluation,
            event,
            row.task_sha256.as_deref()?,
            row.declared_request_sha256.as_deref()?,
        ] {
            if !valid_sha256(digest) || digest.bytes().all(|c| c == b'0') {
                return None;
            }
        }
        let score = row.score?;
        let code = row.verifier_exit_code?;
        if !(0.0..=1.0).contains(&score) || row.passed != (score >= 1.0 - 1e-9) {
            return None;
        }
        match row.reward_source.as_deref()? {
            "reward.txt" | "reward.json" => (),
            "exit_code" if score == f64::from(u8::from(code == 0)) => (),
            _ => return None,
        }
        Some(Self {
            evaluation: evaluation.to_ascii_lowercase(),
            event: event.to_ascii_lowercase(),
        })
    }
}

pub(super) fn check_pair(suite: Option<&str>, a: Option<&Grade>, b: Option<&Grade>) -> Result<()> {
    if terminal(suite) {
        let left = a.context(
            "unqualified Terminal-Bench candidate: missing post-commit grading evidence",
        )?;
        let right =
            b.context("unqualified Terminal-Bench baseline: missing post-commit grading evidence")?;
        ensure!(
            left.evaluation == right.evaluation,
            "unqualified Terminal-Bench pair: staged inputs differ"
        );
        ensure!(
            left.event != right.event,
            "unqualified Terminal-Bench pair: same grading event"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench_suite::sha256_hex;

    #[test]
    fn same_grade_or_missing_host_measurement_is_not_a_pair() -> Result<()> {
        // Exercise digest matching on real source bytes, without any benchmark scores.
        let a = Grade {
            evaluation: sha256_hex(include_bytes!("staging.rs")),
            event: sha256_hex(include_bytes!("journals.rs")),
        };
        let mut b = a.clone();
        for suite in [Some("science"), Some("custom"), Some("tb41")] {
            assert!(check_pair(suite, None, None).is_err());
            assert!(check_pair(suite, Some(&a), None).is_err());
            assert!(check_pair(suite, Some(&a), Some(&a)).is_err());
        }
        b.event = sha256_hex(include_bytes!("tests.rs"));
        check_pair(Some("tb41"), Some(&a), Some(&b))?;
        b.evaluation = sha256_hex(include_bytes!("../stats.rs"));
        assert!(check_pair(Some("tb41"), Some(&a), Some(&b)).is_err());
        check_pair(None, None, None)?;
        Ok(())
    }

    #[test]
    fn rejects_unqualified_live_baseline_before_any_work() -> Result<()> {
        use super::super::journals::{Journals, Task};
        let digest = sha256_hex(include_bytes!("staging.rs"));
        let baseline = tempfile::NamedTempFile::new()?;
        let dest = tempfile::NamedTempFile::new()?;
        let row = serde_json::json!({
            "id":file!(), "task_sha256":digest, "suite":"tb41", "passed":false,
            "error":"interrupted", "reward_source":"error",
        });
        std::fs::write(baseline.path(), row.to_string())?;
        let reserved = Journals {
            output: Some(dest.path()),
            baseline: Some(baseline.path()),
            resume: None,
            summary: None,
            dry_run: false,
        }
        .reserve()?;
        let err = reserved
            .check_baseline(
                Some("tb41"),
                std::iter::once(Ok(Task::Hashed(file!(), &digest))),
            )
            .unwrap_err();
        assert!(err.to_string().contains("unqualified"));
        assert!(std::fs::read(dest.path())?.is_empty());
        Ok(())
    }
}
