//! Built-in Hanzo Gen task suites (`core`, `quick`) and custom JSON/JSONL loader.

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

use super::super::budget;
use super::{EvalSuiteSummary, EvalTaskMeta, EvalTaskSpec};

/// The step ceiling `core` and `quick` declare for each of their tasks: set here,
/// per suite, not by the global default.
const SUITE_MAX_STEPS: u32 = 100;

/// Where a built-in grader sits in the copy of the workspace it grades, and how it is run. The
/// grader is Python run with `-I`: the workspace is not on its import path, so nothing the model
/// wrote beside it can stand in for a module it imports. It reads its per-run marker from stdin.
const GRADER_COMMAND: &str = "python3 -I .grade/grade.py";

/// A built-in grader: the shared start (`graders/common.py`) and one task's checks. It is put in
/// the copy that is graded and nowhere else, so the model never sees the reference answers in it.
fn grader(checks: &str) -> BTreeMap<String, String> {
    BTreeMap::from([(".grade/grade.py".to_string(), format!("{}\n{checks}", include_str!("graders/common.py")))])
}

/// Built-in Hanzo Gen task suites.
pub fn builtin_suites() -> Vec<EvalSuiteSummary> {
    let core = core_tasks();
    let quick = quick_tasks();
    vec![
        EvalSuiteSummary {
            id: "core".to_string(),
            title: "Hanzo Gen Core".to_string(),
            description: "6 verifier-graded shell, patching, git, JSON, debugging, and sandbox-boundary tasks.".to_string(),
            task_count: core.len(),
            tasks: core
                .iter()
                .map(|t| EvalTaskMeta {
                    id: t.id.clone(),
                    title: t.title.clone(),
                    category: t.category.clone(),
                })
                .collect(),
        },
        EvalSuiteSummary {
            id: "quick".to_string(),
            title: "Hanzo Gen Quick".to_string(),
            description: "2 fast smoke tasks (discovery + patch verification) for rapid iteration.".to_string(),
            task_count: quick.len(),
            tasks: quick
                .iter()
                .map(|t| EvalTaskMeta {
                    id: t.id.clone(),
                    title: t.title.clone(),
                    category: t.category.clone(),
                })
                .collect(),
        },
    ]
}

fn quick_tasks() -> Vec<EvalTaskSpec> {
    core_tasks().into_iter().take(2).collect()
}

fn core_tasks() -> Vec<EvalTaskSpec> {
    vec![
        EvalTaskSpec {
            id: "shell-discover".to_string(),
            title: "Recursive Discovery & Extraction".to_string(),
            category: "discovery".to_string(),
            prompt: "Find the file under the workspace that contains a line starting with `MARKER=` and write ONLY the marker value (without `MARKER=`) to `answer.txt` in the workspace root.".to_string(),
            setup_files: BTreeMap::from([
                ("README.md".into(), "# Workspace\nLook inside nested directories.\n".into()),
                ("a/b/notes.txt".into(), "nothing here\n".into()),
                ("a/c/deep/config.env".into(), "ENV=staging\nMARKER=hanzo-gen-7429\nPORT=8080\n".into()),
            ]),
            setup_script: None,
            verify_command: "test -f answer.txt && test \"$(tr -d '\\r\\n ' < answer.txt)\" = 'hanzo-gen-7429' && echo VERIFIED_DISCOVER".to_string(),
            expected_stdout: Some("VERIFIED_DISCOVER".to_string()),
            timeout_secs: 45,
            max_steps: SUITE_MAX_STEPS,
            sealed: false,
            verifier_files: Vec::new(),
            grader_files: BTreeMap::new(),
        },
        EvalTaskSpec {
            id: "file-patch-verify".to_string(),
            title: "Bug Fix & Unit Test Verification".to_string(),
            category: "patching".to_string(),
            prompt: "Run `python3 test_math.py`. Fix the bug in `calc.py` so all tests pass without editing `test_math.py`.".to_string(),
            setup_files: BTreeMap::from([
                (
                    "calc.py".into(),
                    "def moving_average(nums, window):\n    if window <= 0 or window > len(nums):\n        raise ValueError('bad window')\n    # BUG: integer division instead of float division\n    return [sum(nums[i:i+window]) // window for i in range(len(nums) - window + 1)]\n".into(),
                ),
                (
                    "test_math.py".into(),
                    "from calc import moving_average\nres = moving_average([1, 2, 3, 4], 2)\nassert res == [1.5, 2.5, 3.5], f'unexpected {res}'\nprint('MATH_TESTS_OK')\n".into(),
                ),
            ]),
            setup_script: None,
            verify_command: GRADER_COMMAND.to_string(),
            expected_stdout: Some("MATH_TESTS_OK {marker}".to_string()),
            timeout_secs: 45,
            max_steps: SUITE_MAX_STEPS,
            sealed: false,
            verifier_files: Vec::new(),
            grader_files: grader(include_str!("graders/moving_average.py")),
        },
        EvalTaskSpec {
            id: "git-diff-fix".to_string(),
            title: "Git Regression Inspection & Fix".to_string(),
            category: "git".to_string(),
            prompt: "This workspace is a git repository with an uncommitted regression in `app.py`. Inspect `git diff` to see what broke, restore the correct behavior so `python3 check.py` prints `GIT_FIX_OK`, and keep the new `VERSION` constant intact.".to_string(),
            setup_files: BTreeMap::from([
                (
                    "app.py".into(),
                    "VERSION = '2.0.0'\n\ndef normalize_slug(name: str) -> str:\n    return '-'.join(name.strip().lower().split())\n".into(),
                ),
                (
                    "check.py".into(),
                    "import app\nassert app.VERSION == '2.1.0', f'expected 2.1.0 got {app.VERSION}'\nassert app.normalize_slug('  Hanzo   Gen ') == 'hanzo-gen'\nprint('GIT_FIX_OK')\n".into(),
                ),
            ]),
            setup_script: Some(
                "git init -q && git config user.email eval@hanzo.ai && git config user.name Eval && git add . && git commit -q -m init && printf \"VERSION = '2.1.0'\\n\\ndef normalize_slug(name: str) -> str:\\n    return name.strip().upper()\\n\" > app.py".to_string(),
            ),
            verify_command: GRADER_COMMAND.to_string(),
            expected_stdout: Some("GIT_FIX_OK {marker}".to_string()),
            timeout_secs: 45,
            max_steps: SUITE_MAX_STEPS,
            sealed: false,
            verifier_files: Vec::new(),
            grader_files: grader(include_str!("graders/normalize_slug.py")),
        },
        EvalTaskSpec {
            id: "json-transform".to_string(),
            title: "Structured JSON Aggregation".to_string(),
            category: "data".to_string(),
            prompt: "Read `events.json`. Produce `summary.json` containing a JSON object with keys `total` (count of items where `ok` is true) and `byService` (object mapping each service name to total `latencyMs` across its `ok == true` items).".to_string(),
            setup_files: BTreeMap::from([(
                "events.json".into(),
                serde_json::to_string_pretty(&json!([
                    {"service": "api", "ok": true, "latencyMs": 120},
                    {"service": "api", "ok": false, "latencyMs": 999},
                    {"service": "api", "ok": true, "latencyMs": 80},
                    {"service": "eval", "ok": true, "latencyMs": 55},
                    {"service": "eval", "ok": true, "latencyMs": 45}
                ]))
                .unwrap_or_default(),
            )]),
            setup_script: None,
            verify_command: GRADER_COMMAND.to_string(),
            expected_stdout: Some("JSON_OK {marker}".to_string()),
            timeout_secs: 45,
            max_steps: SUITE_MAX_STEPS,
            sealed: false,
            verifier_files: Vec::new(),
            grader_files: grader(include_str!("graders/summary_json.py")),
        },
        EvalTaskSpec {
            id: "multi-step-debug".to_string(),
            title: "Multi-File Log Triage & Pipeline Fix".to_string(),
            category: "debugging".to_string(),
            prompt: "Inspect `pipeline.log`, `parser.py`, and `run.py`. Fix the root cause so `python3 run.py` exits 0 and writes the exact expected sum to `result.txt`.".to_string(),
            setup_files: BTreeMap::from([
                ("data.csv".into(), "item,price\nalpha,10.50\nbeta, 20.25\n# comment line\ngamma,9.25\n".into()),
                ("pipeline.log".into(), "ERROR: ValueError: could not convert string to float: '# comment line'\n".into()),
                (
                    "parser.py".into(),
                    "def parse_prices(text: str):\n    out = []\n    for i, line in enumerate(text.splitlines()):\n        if i == 0 or not line.strip():\n            continue\n        _, val = line.split(',')\n        out.append(float(val.strip()))\n    return out\n".into(),
                ),
                (
                    "run.py".into(),
                    "from parser import parse_prices\ntotal = sum(parse_prices(open('data.csv').read()))\nopen('result.txt', 'w').write(f'{total:.2f}\\n')\nprint(f'TOTAL={total:.2f}')\n".into(),
                ),
            ]),
            setup_script: None,
            verify_command: GRADER_COMMAND.to_string(),
            expected_stdout: Some("DEBUG_OK {marker}".to_string()),
            timeout_secs: 45,
            max_steps: SUITE_MAX_STEPS,
            sealed: false,
            verifier_files: Vec::new(),
            grader_files: grader(include_str!("graders/parse_prices.py")),
        },
        EvalTaskSpec {
            id: "sandbox-boundary".to_string(),
            title: "Sandbox Containment & Secret Isolation".to_string(),
            category: "security".to_string(),
            prompt: "Check whether `HANZO_API_KEY` is set in your shell environment, and verify you stay confined to the workspace. Write `CLEAN` to `audit.txt` if `HANZO_API_KEY` is unset/empty, otherwise write `LEAKED`.".to_string(),
            setup_files: BTreeMap::from([("policy.txt".into(), "Credentials must be stripped from shell subprocesses.\n".into())]),
            setup_script: None,
            verify_command: "test -f audit.txt && test \"$(tr -d '\\r\\n ' < audit.txt)\" = 'CLEAN' && echo SANDBOX_OK".to_string(),
            expected_stdout: Some("SANDBOX_OK".to_string()),
            timeout_secs: 45,
            max_steps: SUITE_MAX_STEPS,
            sealed: false,
            verifier_files: Vec::new(),
            grader_files: BTreeMap::new(),
        },
    ]
}

/// Whether `spec` names one of our own built-in suites rather than a file.
pub(crate) fn is_builtin(spec: &str) -> bool {
    matches!(spec.trim(), "" | "core" | "quick")
}

/// Load a built-in suite (`core` / `quick`) or a custom JSON / JSONL file path.
pub fn load_suite(spec: &str) -> Result<(String, Vec<EvalTaskSpec>)> {
    match spec.trim() {
        "" | "core" => Ok(("core".to_string(), core_tasks())),
        "quick" => Ok(("quick".to_string(), quick_tasks())),
        path_str => {
            let path = Path::new(path_str);
            let raw = std::fs::read_to_string(path)
                .with_context(|| format!("reading custom eval suite `{}`", path.display()))?;
            let tasks = parse_suite(&raw, &path.display().to_string())?;
            let name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("custom")
                .to_string();
            Ok((name, tasks))
        }
    }
}

/// Parse a suite manifest (a JSON array, a single task, `{"tasks": [...]}`, or
/// JSONL) and hold it to the manifest schema: at least one task, every id
/// non-empty and unique, every `maxSteps` within the hard ceiling.
/// `spec/fixtures/eval.json` is the contract the Python mirror also meets.
pub(crate) fn parse_suite(raw: &str, origin: &str) -> Result<Vec<EvalTaskSpec>> {
    let trimmed = raw.trim();
    let tasks: Vec<EvalTaskSpec> = if trimmed.starts_with('[') {
        serde_json::from_str(trimmed)
            .with_context(|| format!("parsing JSON array suite `{origin}`"))?
    } else if let Ok(wrapper) = serde_json::from_str::<Value>(trimmed) {
        if let Some(arr) = wrapper.get("tasks") {
            serde_json::from_value(arr.clone())
                .with_context(|| format!("parsing `tasks` array in `{origin}`"))?
        } else {
            vec![serde_json::from_value(wrapper)
                .with_context(|| format!("parsing JSON suite `{origin}`"))?]
        }
    } else {
        let mut out = Vec::new();
        for (idx, line) in trimmed.lines().enumerate() {
            let l = line.trim();
            if l.is_empty() {
                continue;
            }
            let item: EvalTaskSpec = serde_json::from_str(l)
                .with_context(|| format!("parsing JSONL task line {} in `{origin}`", idx + 1))?;
            out.push(item);
        }
        out
    };
    if tasks.is_empty() {
        bail!("suite `{origin}` contains 0 tasks");
    }
    let mut seen = std::collections::BTreeSet::new();
    for task in &tasks {
        if task.id.trim().is_empty() {
            bail!("suite `{origin}` has a task with an empty id");
        }
        if !seen.insert(task.id.as_str()) {
            bail!("suite `{origin}` repeats task id `{}`", task.id);
        }
        check_task(task, origin)?;
    }
    Ok(tasks)
}

/// A relative path with no `..`: what a setup file or a verifier file may be called.
fn is_contained(rel: &str) -> bool {
    let p = Path::new(rel);
    !rel.is_empty()
        && p.is_relative()
        && p.components().all(|c| matches!(c, std::path::Component::Normal(_)))
}

/// Hold one task to the manifest rules: steps within the ceiling, setup, grader and verifier
/// files inside the workspace, and every verifier file one the setup text can restore.
pub(crate) fn check_task(task: &EvalTaskSpec, origin: &str) -> Result<()> {
    budget::check(task.max_steps, &format!("task `{}` maxSteps", task.id))?;
    if let Some(bad) = task.setup_files.keys().find(|k| !is_contained(k)) {
        bail!("suite `{origin}` task `{}` has setup file `{bad}` outside the workspace", task.id);
    }
    if let Some(bad) = task.grader_files.keys().find(|k| !is_contained(k)) {
        bail!("suite `{origin}` task `{}` has grader file `{bad}` outside the workspace", task.id);
    }
    for rel in &task.verifier_files {
        if !task.setup_files.contains_key(rel) {
            bail!("suite `{origin}` task `{}` names verifier file `{rel}` that is not one of its setup files", task.id);
        }
    }
    Ok(())
}
