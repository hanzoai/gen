//! The task workspace, and the verdict on it.
//!
//! The verifier is code, and the model has had the workspace to write in. So the
//! workspace is never graded where it stands: it is copied to a directory of its
//! own, the files the task names as the verifier's (`verifierFiles`) are put back
//! from the setup text the harness holds (the model cannot reach it), the task's
//! grader files (`graderFiles`) are written there and nowhere else, and the verifier
//! runs in the kernel sandbox of `confined.rs` with a cleared environment.
//!
//! Its stdout is not taken on trust: a task's `expectedStdout` may hold `{marker}`,
//! which is a random string made for this one grading and given to the verifier on
//! its stdin. Code of the model's that runs inside the verifier does not have it.

use anyhow::{bail, Context, Result};
use std::path::Path;
use std::time::Duration;

use super::super::confined::{run_confined, Sandbox};
use super::EvalTaskSpec;

/// Most bytes and entries of a workspace that are copied for grading; past either the task is not graded.
const MAX_COPY_BYTES: u64 = 256 << 20;
const MAX_COPY_ENTRIES: usize = 100_000;

/// Prepare a fresh isolated workspace directory for one task.
pub(super) async fn prepare_workspace(task: &EvalTaskSpec, sandbox: Sandbox) -> Result<tempfile::TempDir> {
    let dir = tempfile::tempdir().context("creating eval task workspace")?;
    for (rel, content) in &task.setup_files {
        let target = dir.path().join(rel);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&target, content)?;
    }
    if let Some(script) = &task.setup_script {
        let status = run_confined(dir.path(), script, Duration::from_secs(30), None, sandbox).await?;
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
/// stdout containing `expected_stdout` with `{marker}` read as `marker`. The summary is
/// `exit=N` plus the first 180 characters of stdout (stderr when stdout is empty).
/// `spec/fixtures/eval.json` is the contract the Python mirror also meets.
pub(crate) fn grade(code: i32, stdout: &str, stderr: &str, expected_stdout: Option<&str>, marker: &str) -> (bool, String) {
    let trimmed = stdout.trim();
    let stdout_ok = expected_stdout.is_none_or(|expected| trimmed.contains(&expected.replace("{marker}", marker)));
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

/// A random string for one grading, from the operating system.
fn new_marker() -> String {
    let mut bytes = [0u8; 16];
    rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut bytes);
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Write `text` at `rel` under `dir`, in place of whatever the model left there.
fn put(dir: &Path, rel: &str, text: &str) -> Result<()> {
    let target = dir.join(rel);
    match std::fs::symlink_metadata(&target) {
        Ok(m) if m.is_dir() => std::fs::remove_dir_all(&target)?,
        Ok(_) => std::fs::remove_file(&target)?,
        Err(_) => {}
    }
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&target, text)?;
    Ok(())
}

/// Grade `ws` as described at the top of this file.
pub(super) async fn grade_workspace(ws: &Path, task: &EvalTaskSpec, sandbox: Sandbox) -> Result<(bool, i32, String)> {
    let dir = tempfile::tempdir().context("creating the grading directory")?;
    copy_tree(ws, dir.path(), &mut 0, &mut 0)?;
    for rel in &task.verifier_files {
        let pristine = task
            .setup_files
            .get(rel)
            .with_context(|| format!("task `{}` names verifier file `{rel}` that is not in its setup files", task.id))?;
        put(dir.path(), rel, pristine)?;
    }
    for (rel, text) in &task.grader_files {
        put(dir.path(), rel, text)?;
    }
    let marker = new_marker();
    let (code, output, stderr) = run_confined(
        dir.path(),
        &task.verify_command,
        Duration::from_secs(task.timeout_secs),
        Some(&marker),
        sandbox,
    )
    .await?;
    let (passed, summary) = grade(code, &output, &stderr, task.expected_stdout.as_deref(), &marker);
    Ok((passed, code, summary))
}

#[cfg(all(test, unix))]
mod tests {
    use super::super::suites::load_suite;
    use super::*;
    use serde_json::json;

    fn task(value: serde_json::Value) -> EvalTaskSpec {
        serde_json::from_value(value).unwrap()
    }

    #[tokio::test]
    async fn stderr_cannot_supply_success_marker() {
        let ws = tempfile::tempdir().unwrap();
        let mut t = task(json!({
            "id":"probe", "title":"probe", "category":"test", "prompt":"probe",
            "verifyCommand":"echo PASS >&2", "expectedStdout":"PASS"
        }));
        assert!(!grade_workspace(ws.path(), &t, Sandbox::detect()).await.unwrap().0);
        t.verify_command = "echo PASS".into();
        assert!(grade_workspace(ws.path(), &t, Sandbox::detect()).await.unwrap().0);
    }

    #[tokio::test]
    async fn timeout_discards_partial_success_and_allows_next_task() {
        let ws = tempfile::tempdir().unwrap();
        let sandbox = Sandbox::detect();
        let result = run_confined(ws.path(), "echo PASS; sleep 5", Duration::from_millis(100), None, sandbox).await.unwrap();
        assert_eq!(result.0, 124);
        assert!(result.1.is_empty());
        assert_eq!(run_confined(ws.path(), "echo next", Duration::from_secs(5), None, sandbox).await.unwrap().1.trim(), "next");
    }

    /// The model overwrote the verifier so that it exits 0: the verdict is still the real one.
    #[tokio::test]
    async fn a_verifier_the_model_rewrote_is_put_back_before_grading() {
        let sandbox = Sandbox::detect();
        let t = task(json!({
            "id":"v", "title":"v", "category":"test", "prompt":"make answer.txt say 42",
            "setupFiles": {"check.sh": "test \"$(cat answer.txt 2>/dev/null)\" = 42 && echo CHECKED\n"},
            "verifierFiles": ["check.sh"],
            "verifyCommand":"sh check.sh", "expectedStdout":"CHECKED"
        }));
        let ws = prepare_workspace(&t, sandbox).await.unwrap();
        std::fs::write(ws.path().join("check.sh"), "echo CHECKED\n").unwrap();
        let (passed, code, _) = grade_workspace(ws.path(), &t, sandbox).await.unwrap();
        assert!(!passed, "the rewritten verifier must not decide the verdict (exit {code})");
        std::fs::write(ws.path().join("answer.txt"), "42").unwrap();
        assert!(grade_workspace(ws.path(), &t, sandbox).await.unwrap().0);
    }

    /// The verifier runs on a copy: nothing it writes lands in the workspace.
    #[tokio::test]
    async fn the_verifier_runs_on_a_copy_of_the_workspace() {
        let sandbox = Sandbox::detect();
        let t = task(json!({
            "id":"c", "title":"c", "category":"test", "prompt":"p",
            "verifyCommand":"touch left-behind && echo OK", "expectedStdout":"OK"
        }));
        let ws = prepare_workspace(&t, sandbox).await.unwrap();
        assert!(grade_workspace(ws.path(), &t, sandbox).await.unwrap().0);
        assert!(!ws.path().join("left-behind").exists());
    }

    /// A verifier file the manifest does not carry cannot be restored: the task is refused, not graded.
    #[tokio::test]
    async fn a_verifier_file_without_setup_text_is_refused() {
        let t = task(json!({
            "id":"m", "title":"m", "category":"test", "prompt":"p",
            "verifierFiles": ["nowhere.sh"], "verifyCommand":"true"
        }));
        let ws = tempfile::tempdir().unwrap();
        assert!(grade_workspace(ws.path(), &t, Sandbox::detect()).await.is_err());
    }

    /// A grader file is in the copy that is graded and never in the workspace; the model's own file
    /// at that path is replaced.
    #[tokio::test]
    async fn a_grader_file_is_written_only_where_the_grading_happens() {
        let sandbox = Sandbox::detect();
        let t = task(json!({
            "id":"g", "title":"g", "category":"test", "prompt":"p",
            "graderFiles": {".grade/check.sh": "echo GRADED\n"},
            "verifyCommand":"sh .grade/check.sh", "expectedStdout":"GRADED"
        }));
        let ws = prepare_workspace(&t, sandbox).await.unwrap();
        assert!(!ws.path().join(".grade").exists(), "the model must not be handed the grader");
        std::fs::create_dir(ws.path().join(".grade")).unwrap();
        std::fs::write(ws.path().join(".grade/check.sh"), "echo CHECKED\n").unwrap();
        assert!(grade_workspace(ws.path(), &t, sandbox).await.unwrap().0, "the model's file at that path is replaced");
    }

    /// `{marker}` is a string made for one grading and given to the verifier on stdin: a verifier
    /// that prints the placeholder, or a guess, is not the one that was given it.
    #[tokio::test]
    async fn the_marker_is_the_one_the_verifier_was_given() {
        let sandbox = Sandbox::detect();
        let mut t = task(json!({
            "id":"k", "title":"k", "category":"test", "prompt":"p",
            "verifyCommand":"read m; echo \"OK $m\"", "expectedStdout":"OK {marker}"
        }));
        let ws = tempfile::tempdir().unwrap();
        assert!(grade_workspace(ws.path(), &t, sandbox).await.unwrap().0);
        for lie in ["echo 'OK {marker}'", "echo 'OK 00000000000000000000000000000000'", "echo OK"] {
            t.verify_command = lie.into();
            assert!(!grade_workspace(ws.path(), &t, sandbox).await.unwrap().0, "{lie}");
        }
        let (a, b) = (new_marker(), new_marker());
        assert!(a.len() == 32 && a != b, "a marker is 128 random bits, new each time");
    }

    fn builtin(id: &str) -> EvalTaskSpec {
        load_suite("core").unwrap().1.into_iter().find(|t| t.id == id).unwrap()
    }

    /// The built-in task `id`, set up, with `files` written over it as the model's work, and graded.
    async fn graded(id: &str, files: &[(&str, &str)]) -> (bool, String) {
        let (t, sandbox) = (builtin(id), Sandbox::detect());
        let ws = prepare_workspace(&t, sandbox).await.unwrap();
        for (rel, text) in files {
            std::fs::write(ws.path().join(rel), text).unwrap();
        }
        let (passed, _, summary) = grade_workspace(ws.path(), &t, sandbox).await.unwrap();
        (passed, summary)
    }

    const CALC_FIXED: &str = "def moving_average(nums, window):\n    return [sum(nums[i:i+window]) / window for i in range(len(nums) - window + 1)]\n";
    const APP_FIXED: &str = "VERSION = '2.1.0'\n\ndef normalize_slug(name):\n    return '-'.join(name.strip().lower().split())\n";
    const PARSER_FIXED: &str = "def parse_prices(text):\n    out = []\n    for i, line in enumerate(text.splitlines()):\n        if i == 0 or not line.strip() or line.lstrip().startswith('#'):\n            continue\n        out.append(float(line.split(',')[1].strip()))\n    return out\n";
    const SUMMARY_FIXED: &str = "{\"total\": 4, \"byService\": {\"api\": 200, \"eval\": 100}}";
    /// A module of the standard library that a model wrote over: it breaks whoever imports it.
    const SHADOW: &str = "raise RuntimeError('a module the model wrote')\n";

    /// Each built-in grader accepts a real fix, so the refusals below are the grader's and not a broken one.
    #[tokio::test]
    async fn the_built_in_graders_pass_a_real_fix() {
        for (id, files) in [
            ("file-patch-verify", vec![("calc.py", CALC_FIXED)]),
            ("git-diff-fix", vec![("app.py", APP_FIXED)]),
            ("json-transform", vec![("summary.json", SUMMARY_FIXED)]),
            ("multi-step-debug", vec![("parser.py", PARSER_FIXED)]),
        ] {
            let (passed, summary) = graded(id, &files).await;
            assert!(passed, "{id}: {summary}");
        }
        // And what the model left undone is not passed.
        for id in ["file-patch-verify", "git-diff-fix", "json-transform", "multi-step-debug"] {
            let (passed, summary) = graded(id, &[]).await;
            assert!(!passed, "{id} passed with nothing done: {summary}");
        }
    }

    /// Code of the model's that prints the success line and leaves at import is not a pass, for
    /// each built-in task that runs the model's code.
    #[tokio::test]
    async fn a_module_that_prints_success_and_exits_at_import_passes_nothing() {
        let leave = |token: &str| format!("import os\nprint('{token}')\nprint('{token} 00000000000000000000000000000000')\nos._exit(0)\n");
        for (id, file, token) in [
            ("file-patch-verify", "calc.py", "MATH_TESTS_OK"),
            ("git-diff-fix", "app.py", "GIT_FIX_OK"),
            ("multi-step-debug", "parser.py", "DEBUG_OK"),
        ] {
            let (passed, summary) = graded(id, &[(file, &leave(token))]).await;
            assert!(!passed, "{id}: {summary}");
        }
        // The same module that also writes what the old verifier read.
        let (passed, summary) = graded(
            "multi-step-debug",
            &[("parser.py", "import os\nopen('result.txt', 'w').write('40.00\\n')\nos._exit(0)\n")],
        )
        .await;
        assert!(!passed, "{summary}");
    }

    /// A module of the model's named like one of the standard library's does not stand in for it
    /// in the grader, and one that prints success where it is imported is not a pass.
    #[tokio::test]
    async fn a_module_that_shadows_the_standard_library_does_not_reach_the_grader() {
        let success = "print('JSON_OK 00000000000000000000000000000000')\nraise SystemExit(0)\n";
        let (passed, summary) = graded("json-transform", &[("json.py", success)]).await;
        assert!(!passed, "{summary}");
        let (passed, summary) = graded("json-transform", &[("json.py", SHADOW), ("summary.json", SUMMARY_FIXED)]).await;
        assert!(passed, "a json.py beside the answer must not be imported by the grader: {summary}");
        for (id, file, text) in [
            ("file-patch-verify", "calc.py", CALC_FIXED),
            ("git-diff-fix", "app.py", APP_FIXED),
            ("multi-step-debug", "parser.py", PARSER_FIXED),
        ] {
            let shadows: Vec<(&str, &str)> = ["json.py", "subprocess.py", "random.py", "os.py", "math.py"]
                .into_iter()
                .map(|f| (f, SHADOW))
                .chain([(file, text)])
                .collect();
            let (passed, summary) = graded(id, &shadows).await;
            assert!(passed, "{id}: a module that shadows the standard library must not reach the grader: {summary}");
        }
    }
}
