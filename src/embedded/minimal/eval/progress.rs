//! Incremental per-task JSONL progress checkpoint (`<out>.progress.jsonl`)
//! for `hanzo eval run`.
//!
//! Creates parent directories and truncates fresh at run start, then appends
//! and flushes one serialized (and concealed, if sealed) [`EvalTaskResult`]
//! line immediately as each task completes so multi-hour runs remain live-
//! inspectable and never lose finished results.

use anyhow::{Context, Result};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use super::EvalTaskResult;

/// Return `<out>.progress.jsonl` for a receipt destination path.
pub(crate) fn progress_path(out: &Path) -> PathBuf {
    let mut os = out.as_os_str().to_os_string();
    os.push(".progress.jsonl");
    PathBuf::from(os)
}

/// Append-and-flush JSONL writer for per-task eval progress checkpoints.
pub(crate) struct ProgressLog {
    path: PathBuf,
    file: File,
}

impl ProgressLog {
    /// Create (or truncate fresh) `<out>.progress.jsonl`, creating parent dirs if needed.
    pub(crate) fn create(out: &Path) -> Result<Self> {
        let path = progress_path(out);
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("creating progress checkpoint dir {}", parent.display())
            })?;
        }
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)
            .with_context(|| format!("opening progress checkpoint {}", path.display()))?;
        Ok(Self { path, file })
    }

    /// Serialize `result` as one compact JSON line, append, and flush immediately.
    pub(crate) fn append(&mut self, result: &EvalTaskResult) -> Result<()> {
        let line =
            serde_json::to_string(result).context("serializing eval task progress checkpoint")?;
        writeln!(self.file, "{line}")
            .with_context(|| format!("writing progress checkpoint {}", self.path.display()))?;
        self.file
            .flush()
            .with_context(|| format!("flushing progress checkpoint {}", self.path.display()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedded::minimal::eval::provenance::{HostContention, Stamped, TaskOutcome};
    use crate::embedded::minimal::eval::{sealed, EvalTaskSpec};
    use std::collections::BTreeMap;

    fn sample_result(task_id: &str, passed: bool, error: Option<&str>) -> EvalTaskResult {
        EvalTaskResult {
            task_id: task_id.to_string(),
            title: "secret benchmark title".to_string(),
            category: "math".to_string(),
            passed,
            agent_ok: passed,
            verify_exit_code: if passed { 0 } else { 1 },
            verify_summary: "secret verifier output".to_string(),
            tool_calls: 2,
            turns: 3,
            steps: 2,
            input_tokens: 100,
            output_tokens: 40,
            cached_tokens: 10,
            duration_ms: 1_250,
            policy_violations_blocked: 0,
            verified_minimal: true,
            max_steps: None,
            error: error.map(str::to_string),
            stamped: Stamped {
                outcome: if passed {
                    TaskOutcome::Pass
                } else {
                    TaskOutcome::Fail
                },
                request_ids: vec!["req-1".to_string()],
                checkpoint_sha256: None,
                engine_build: None,
                host_contention: HostContention {
                    invalidated: false,
                    detail: "quiet".to_string(),
                },
                trainable: false,
                cost_usd: None,
            },
        }
    }

    fn sample_spec(id: &str, sealed_flag: bool) -> EvalTaskSpec {
        EvalTaskSpec {
            id: id.to_string(),
            title: "secret benchmark title".to_string(),
            category: "math".to_string(),
            prompt: "solve".to_string(),
            setup_files: BTreeMap::new(),
            setup_script: None,
            verify_command: "true".to_string(),
            expected_stdout: None,
            timeout_secs: 60,
            max_steps: None,
            verifier_files: Vec::new(),
            grader_files: BTreeMap::new(),
            sealed: sealed_flag,
        }
    }

    #[test]
    fn progress_log_creates_dirs_flushes_incrementally_conceals_sealed_and_truncates_fresh() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("nested").join("dir").join("receipt.json");
        let ppath = progress_path(&out);
        assert!(ppath
            .to_string_lossy()
            .ends_with("receipt.json.progress.jsonl"));

        // Write a stale file first to confirm create() truncates fresh at run start.
        std::fs::create_dir_all(ppath.parent().unwrap()).unwrap();
        std::fs::write(&ppath, "{\"stale\":true}\n").unwrap();

        let mut log = ProgressLog::create(&out).unwrap();
        assert_eq!(std::fs::read_to_string(&ppath).unwrap(), "");

        // First task: open (not sealed) — readable immediately before drop.
        let r1 = sealed::conceal(&sample_spec("t1", false), sample_result("t1", true, None));
        log.append(&r1).unwrap();
        let after_one = std::fs::read_to_string(&ppath).unwrap();
        let lines_one: Vec<&str> = after_one.lines().collect();
        assert_eq!(lines_one.len(), 1);
        let parsed1: EvalTaskResult = serde_json::from_str(lines_one[0]).unwrap();
        assert_eq!(parsed1.task_id, "t1");
        assert!(parsed1.passed);

        // Second task: sealed — concealed before append, never leaks text.
        let r2 = sealed::conceal(
            &sample_spec("t2", true),
            sample_result("t2", false, Some("secret error text")),
        );
        log.append(&r2).unwrap();
        let after_two = std::fs::read_to_string(&ppath).unwrap();
        let lines_two: Vec<&str> = after_two.lines().collect();
        assert_eq!(lines_two.len(), 2);
        assert!(!lines_two[1].contains("secret benchmark title"));
        assert!(!lines_two[1].contains("secret verifier output"));
        assert!(!lines_two[1].contains("secret error text"));
        let parsed2: EvalTaskResult = serde_json::from_str(lines_two[1]).unwrap();
        assert_eq!(parsed2.task_id, "t2");
        assert_eq!(parsed2.title, sealed::SEALED);
        assert_eq!(parsed2.error.as_deref(), Some(sealed::SEALED));
    }
}
