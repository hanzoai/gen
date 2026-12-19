//! The task workspace, and the verdict on it.
//!
//! The verifier is code, and the model has had the workspace to write in. So the
//! workspace is never graded where it stands: it is copied to a directory of its
//! own, the files the task names as the verifier's (`verifierFiles`) are put back
//! from the setup text the harness holds (the model cannot reach it), and the
//! verifier runs there, under the same OS write sandbox as the model's shell and
//! without the harness's credentials.

use anyhow::{bail, Context, Result};
use std::path::Path;
use std::time::Duration;

use crate::root::Root;

use super::super::confined::run_confined;
use super::EvalTaskSpec;

/// Most bytes and entries of a workspace that are copied for grading; past either the task is not graded.
const MAX_COPY_BYTES: u64 = 256 << 20;
const MAX_COPY_ENTRIES: usize = 100_000;

/// Prepare a fresh isolated workspace directory for one task.
pub(super) async fn prepare_workspace(root: &Root, task: &EvalTaskSpec) -> Result<tempfile::TempDir> {
    let dir = tempfile::tempdir().context("creating eval task workspace")?;
    for (rel, content) in &task.setup_files {
        let target = dir.path().join(rel);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&target, content)?;
    }
    if let Some(script) = &task.setup_script {
        let status = run_confined(root, dir.path(), script, Duration::from_secs(30)).await?;
        if status.0 != 0 {
            bail!(
                "setup_script failed for task `{}` (exit {}): {}",
                task.id,
                status.0,
                format!("{}{}", status.1, status.2).trim()
            );
        }
    }
    Ok(dir)
}

/// The verdict on a verifier run: exit 0 and, when the task names one, its
/// stdout containing `expected_stdout`. The summary is `exit=N` plus the first
/// 180 characters of stdout (stderr when stdout is empty).
/// `spec/fixtures/eval.json` is the contract the Python mirror also meets.
pub(crate) fn grade(code: i32, stdout: &str, stderr: &str, expected_stdout: Option<&str>) -> (bool, String) {
    let trimmed = stdout.trim();
    let stdout_ok = expected_stdout.is_none_or(|expected| trimmed.contains(expected));
    let shown = if trimmed.is_empty() { stderr.trim() } else { trimmed };
    let summary = if shown.is_empty() {
        format!("exit={code}")
    } else {
        format!("exit={code}: {}", shown.chars().take(180).collect::<String>())
    };
    (code == 0 && stdout_ok, summary)
}

/// Copy the files and directories under `from` into `to`. A symlink is not copied:
/// the verifier must not be pointed at anything the model chose outside the tree.
fn copy_tree(from: &Path, to: &Path, bytes: &mut u64, entries: &mut usize) -> Result<()> {
    for entry in std::fs::read_dir(from).with_context(|| format!("reading {}", from.display()))? {
        let entry = entry?;
        *entries += 1;
        if *entries > MAX_COPY_ENTRIES {
            bail!("workspace has more than {MAX_COPY_ENTRIES} entries; it is not graded");
        }
        let kind = entry.file_type()?;
        let target = to.join(entry.file_name());
        if kind.is_dir() {
            std::fs::create_dir_all(&target)?;
            copy_tree(&entry.path(), &target, bytes, entries)?;
        } else if kind.is_file() {
            *bytes += entry.metadata()?.len();
            if *bytes > MAX_COPY_BYTES {
                bail!("workspace is larger than {} MiB; it is not graded", MAX_COPY_BYTES >> 20);
            }
            std::fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}

/// Grade `ws` as described at the top of this file.
pub(super) async fn grade_workspace(root: &Root, ws: &Path, task: &EvalTaskSpec) -> Result<(bool, i32, String)> {
    let dir = tempfile::tempdir().context("creating the grading directory")?;
    copy_tree(ws, dir.path(), &mut 0, &mut 0)?;
    for rel in &task.verifier_files {
        let pristine = task
            .setup_files
            .get(rel)
            .with_context(|| format!("task `{}` names verifier file `{rel}` that is not in its setup files", task.id))?;
        let target = dir.path().join(rel);
        match std::fs::symlink_metadata(&target) {
            Ok(m) if m.is_dir() => std::fs::remove_dir_all(&target)?,
            Ok(_) => std::fs::remove_file(&target)?,
            Err(_) => {}
        }
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&target, pristine)?;
    }
    let (code, output, stderr) =
        run_confined(root, dir.path(), &task.verify_command, Duration::from_secs(task.timeout_secs)).await?;
    let (passed, summary) = grade(code, &output, &stderr, task.expected_stdout.as_deref());
    Ok((passed, code, summary))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use serde_json::json;

    fn task(value: serde_json::Value) -> EvalTaskSpec {
        serde_json::from_value(value).unwrap()
    }

    fn scratch() -> (tempfile::TempDir, Root) {
        let dir = tempfile::tempdir().unwrap();
        let root = Root::at(dir.path());
        (dir, root)
    }

    #[tokio::test]
    async fn stderr_cannot_supply_success_marker() {
        let ws = tempfile::tempdir().unwrap();
        let (_keep, root) = scratch();
        let mut t = task(json!({
            "id":"probe", "title":"probe", "category":"test", "prompt":"probe",
            "verifyCommand":"echo PASS >&2", "expectedStdout":"PASS"
        }));
        assert!(!grade_workspace(&root, ws.path(), &t).await.unwrap().0);
        t.verify_command = "echo PASS".into();
        assert!(grade_workspace(&root, ws.path(), &t).await.unwrap().0);
    }

    #[tokio::test]
    async fn timeout_discards_partial_success_and_allows_next_task() {
        let ws = tempfile::tempdir().unwrap();
        let (_keep, root) = scratch();
        let result = run_confined(&root, ws.path(), "echo PASS; sleep 5", Duration::from_millis(100)).await.unwrap();
        assert_eq!(result.0, 124);
        assert!(result.1.is_empty());
        assert_eq!(run_confined(&root, ws.path(), "echo next", Duration::from_secs(5)).await.unwrap().1.trim(), "next");
    }

    /// The model overwrote the verifier so that it exits 0: the verdict is still the real one.
    #[tokio::test]
    async fn a_verifier_the_model_rewrote_is_put_back_before_grading() {
        let (_keep, root) = scratch();
        let t = task(json!({
            "id":"v", "title":"v", "category":"test", "prompt":"make answer.txt say 42",
            "setupFiles": {"check.sh": "test \"$(cat answer.txt 2>/dev/null)\" = 42 && echo CHECKED\n"},
            "verifierFiles": ["check.sh"],
            "verifyCommand":"sh check.sh", "expectedStdout":"CHECKED"
        }));
        let ws = prepare_workspace(&root, &t).await.unwrap();
        std::fs::write(ws.path().join("check.sh"), "echo CHECKED\n").unwrap();
        let (passed, code, _) = grade_workspace(&root, ws.path(), &t).await.unwrap();
        assert!(!passed, "the rewritten verifier must not decide the verdict (exit {code})");
        std::fs::write(ws.path().join("answer.txt"), "42").unwrap();
        assert!(grade_workspace(&root, ws.path(), &t).await.unwrap().0);
    }

    /// The verifier runs on a copy: nothing it writes lands in the workspace.
    #[tokio::test]
    async fn the_verifier_runs_on_a_copy_of_the_workspace() {
        let (_keep, root) = scratch();
        let t = task(json!({
            "id":"c", "title":"c", "category":"test", "prompt":"p",
            "verifyCommand":"touch left-behind && echo OK", "expectedStdout":"OK"
        }));
        let ws = prepare_workspace(&root, &t).await.unwrap();
        assert!(grade_workspace(&root, ws.path(), &t).await.unwrap().0);
        assert!(!ws.path().join("left-behind").exists());
    }

    /// A verifier file the manifest does not carry cannot be restored: the task is refused, not graded.
    #[tokio::test]
    async fn a_verifier_file_without_setup_text_is_refused() {
        let (_keep, root) = scratch();
        let t = task(json!({
            "id":"m", "title":"m", "category":"test", "prompt":"p",
            "verifierFiles": ["nowhere.sh"], "verifyCommand":"true"
        }));
        let ws = tempfile::tempdir().unwrap();
        assert!(grade_workspace(&root, ws.path(), &t).await.is_err());
    }
}
