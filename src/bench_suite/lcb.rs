//! Pure-Rust resumable coding benchmark runner (`gen bench code`).
//!
//! Replaces external Python benchmark harness scripts completely:
//! - Loads standard coding benchmark JSONL (`id`, `difficulty`, `problem`, `public_tests`, `private_tests`)
//! - Supports incremental resumability via `--resume-jsonl`
//! - Enforces strict zero-leakage separation: `private_tests` are NEVER written to the
//!   solver workspace or passed into `crate::solve::execute_solve`
//! - Invokes `hanzo-gen`'s native Rust `solve` engine directly in-process
//! - Grades solutions blindly in an isolated directory against `private_tests`
//! - Computes Easy/Medium/Hard breakdown, Wilson 95% CIs, optional paired McNemar +
//!   bootstrap comparison vs `--baseline-jsonl`, exact token/USD accounting, and SHA-256 receipts
//! - Supports `--dry-run` for offline dataset, zero-leakage, and stats validation.

use std::collections::{BTreeMap, HashSet};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use base64::Engine as _;
use clap::Args;
use flate2::read::ZlibDecoder;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::bench_suite::reward::run_isolated_python_case;
use crate::bench_suite::stats::{
    compare_benchmark_jsonls, wilson_ci, PairedComparison, WilsonCi, Z_95,
};
use crate::bench_suite::{sha256_file, sha256_hex};
use crate::exe;
use crate::solve::{execute_solve, PublicTestCase, SolveCli, SolveEffort, TestMode};

/// Standard coding benchmark dataset row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodingBenchProblem {
    #[serde(alias = "task_id", alias = "question_id")]
    pub id: String,
    #[serde(default = "default_difficulty")]
    pub difficulty: String,
    #[serde(alias = "prompt", alias = "question_content")]
    pub problem: String,
    #[serde(default)]
    pub public_tests: Vec<PublicTestCase>,
    #[serde(default, alias = "hidden_tests")]
    pub private_tests: Vec<PublicTestCase>,
    #[serde(default)]
    pub starter_code: Option<String>,
    #[serde(default)]
    pub func_name: Option<String>,
    #[serde(default)]
    pub test_type: Option<String>,
}

fn default_difficulty() -> String {
    "unknown".to_string()
}

/// Strict zero-leakage view handed to the solver — structurally cannot carry `private_tests`.
#[derive(Debug, Clone)]
pub struct SolverWorkspaceFiles {
    pub problem_path: PathBuf,
    pub public_tests_path: Option<PathBuf>,
    pub starter_code_path: Option<PathBuf>,
    pub output_path: PathBuf,
}

/// Blind grading outcome against `private_tests`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlindGradeOutcome {
    pub passed: bool,
    pub private_passed: usize,
    pub private_total: usize,
    pub timed_out: bool,
    pub runtime_error: bool,
    pub max_case_ms: u64,
    pub detail: String,
}

/// Canonical per-problem result row written to `--out-jsonl`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CodingBenchRecord {
    pub id: String,
    pub difficulty: String,
    pub passed: bool,
    pub public_passed: usize,
    pub public_total: usize,
    pub private_passed: usize,
    pub private_total: usize,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub total_tokens: u64,
    pub api_calls: usize,
    pub wall_ms: u64,
    pub estimated_cost_usd: f64,
    pub winning_branch: String,
    pub grade_detail: String,
    pub dry_run: bool,
    #[serde(default)]
    pub oracle_valid: bool,
    #[serde(default)]
    pub oracle_pairs: usize,
    #[serde(default)]
    pub oracle_dual_checked: bool,
    #[serde(default)]
    pub oracle_dual_verified: bool,
    #[serde(default)]
    pub oracle_dual_replaced: bool,
    #[serde(default)]
    pub oracle_dual_disagreements: usize,
    #[serde(default)]
    pub medium_diff_checked: bool,
    #[serde(default)]
    pub medium_diff_agreed: bool,
    #[serde(default)]
    pub medium_diff_disagreements: usize,
    #[serde(default)]
    pub max_valid: bool,
    #[serde(default)]
    pub early_cancelled: bool,
    #[serde(default)]
    pub consensus_won: bool,
    #[serde(default)]
    pub wave2_escalated: bool,
    #[serde(default)]
    pub adjudicator_ran: bool,
    #[serde(default)]
    pub adjudicator_resolved: bool,
    #[serde(default)]
    pub stage2_ran: bool,
    #[serde(default)]
    pub stage2_improved: bool,
    #[serde(default)]
    pub winning_round: usize,
    #[serde(default)]
    pub max_wall_ms: u64,
    #[serde(default)]
    pub verified_all: bool,
}

/// Per-difficulty accuracy summary with exact Wilson 95% CI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DifficultySummary {
    pub difficulty: String,
    pub passed: usize,
    pub total: usize,
    pub wilson_95: WilsonCi,
}

/// Aggregate benchmark summary receipt written to `--summary-json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodingBenchSummary {
    pub schema: String,
    pub dataset_path: String,
    pub dataset_sha256: String,
    pub model: String,
    pub base_url: String,
    pub dry_run: bool,
    pub total_problems: usize,
    pub resumed_problems: usize,
    pub newly_evaluated: usize,
    pub passed: usize,
    pub overall_wilson_95: WilsonCi,
    pub by_difficulty: Vec<DifficultySummary>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub total_tokens: u64,
    pub total_api_calls: usize,
    pub total_wall_ms: u64,
    pub total_cost_usd: f64,
    pub tokens_per_solved: Option<f64>,
    pub cost_per_solved_usd: Option<f64>,
    pub zero_leakage_verified: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_comparison: Option<PairedComparison>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub results_jsonl_sha256: Option<String>,
    pub summary_sha256: String,
}

/// CLI arguments for `gen bench code`.
#[derive(Args, Debug, Clone)]
pub struct CodeBenchArgs {
    /// Path to coding benchmark dataset JSONL
    #[arg(long)]
    pub dataset: PathBuf,
    /// Output JSONL path for canonical per-problem records
    #[arg(long)]
    pub out_jsonl: PathBuf,
    /// Optional existing JSONL path to resume from (skips already-completed IDs)
    #[arg(long)]
    pub resume_jsonl: Option<PathBuf>,
    /// Optional output path for summary JSON + SHA-256 receipt
    #[arg(long)]
    pub summary_json: Option<PathBuf>,
    /// Optional baseline JSONL for paired McNemar + bootstrap significance testing
    #[arg(long)]
    pub baseline_jsonl: Option<PathBuf>,
    /// Optional cap on number of problems to evaluate
    #[arg(long)]
    pub limit: Option<usize>,
    /// Optional deterministic stratified selection: first N problems per difficulty (`easy`, `medium`, `hard`) sorted by question_id
    #[arg(long)]
    pub per_diff: Option<usize>,
    /// Optional comma-separated list of task IDs or question IDs to evaluate
    #[arg(long)]
    pub task_ids: Option<String>,
    /// Optional cap on number of private tests graded per problem (e.g. 25 for LiveCodeBench v6)
    #[arg(long)]
    pub max_private_tests: Option<usize>,
    /// Optional per-test timeout in ms for blind grading (defaults to --tle-ms)
    #[arg(long)]
    pub grade_tle_ms: Option<u64>,
    /// Validate dataset parsing, zero-leakage split, and stats pipeline without calling a live model server
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,
    /// OpenAI-compatible inference base URL
    #[arg(
        long,
        env = "HANZO_GEN_BASE_URL",
        default_value = "http://127.0.0.1:36900"
    )]
    pub base_url: String,
    /// Model identifier passed to in-process `solve`
    #[arg(long, env = "HANZO_GEN_MODEL", default_value = "default")]
    pub model: String,
    /// Optional Bearer API key
    #[arg(long, env = "OPENAI_API_KEY", default_value = "")]
    pub api_key: String,
    /// Number of concurrent algorithmic branches inside `solve`
    #[arg(long, default_value_t = 4)]
    pub parallel: usize,
    /// Maximum repair rounds per branch
    #[arg(long, default_value_t = 4)]
    pub max_rounds: usize,
    /// Enable Stage 0 differential oracle inside `solve`
    #[arg(long, default_value_t = false)]
    pub oracle: bool,
    /// Enable adaptive Wave 2 high-effort escalation inside `solve`
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set
    )]
    pub adaptive_escalate: bool,
    /// Total solver wall-time cap in seconds when Wave 2 adaptive escalation triggers
    #[arg(long, default_value_t = 360)]
    pub escalate_timeout_secs: u64,
    /// Optional cap on simultaneous in-flight LLM HTTP streams (0 = unlimited / match --parallel)
    #[arg(long, default_value_t = 0)]
    pub max_concurrency: usize,
    /// Reasoning effort level for `solve`
    #[arg(long, value_enum, default_value_t = SolveEffort::Low)]
    pub effort: SolveEffort,
    /// Reasoning effort for Wave 2 escalation, Adjudicator, and Stage 2 synthesis
    #[arg(long, value_enum, default_value_t = SolveEffort::High)]
    pub escalate_effort: SolveEffort,
    /// Per-problem solve wall timeout in seconds
    #[arg(long, default_value_t = 150)]
    pub timeout_secs: u64,
    /// Per-test TLE timeout in milliseconds for solver verification & blind grading
    #[arg(long, default_value_t = 1500)]
    pub tle_ms: u64,
    /// Python interpreter binary for local verification & blind grading
    #[arg(long, default_value = "python3")]
    pub python_bin: String,
    /// Optional USD cost per 1M prompt tokens (overrides local default when > 0)
    #[arg(long, default_value_t = 0.0)]
    pub input_cost_per_mtok: f64,
    /// Optional USD cost per 1M completion tokens (overrides local default when > 0)
    #[arg(long, default_value_t = 0.0)]
    pub output_cost_per_mtok: f64,
    /// Emit machine-readable summary JSON to stdout
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub json: bool,
}

/// Pure-Rust extractor for a single UTF-8 string serialized via Python pickle (protocols 2–5).
/// Used to decode LiveCodeBench `private_test_cases` blobs (`base64` -> `zlib` -> `pickle(json_str)`).
fn extract_pickle_utf8_string(bytes: &[u8]) -> Result<String> {
    let mut pos = 0usize;
    let len = bytes.len();
    let mut extracted: Option<String> = None;

    while pos < len {
        let op = bytes[pos];
        pos += 1;
        match op {
            // PROTO (0x80) + 1 byte version
            0x80 => {
                if pos >= len {
                    bail!("truncated pickle PROTO");
                }
                pos += 1;
            }
            // FRAME (0x95) + 8 byte frame len
            0x95 => {
                if pos + 8 > len {
                    bail!("truncated pickle FRAME");
                }
                pos += 8;
            }
            // BINUNICODE (0x58) + 4 byte u32 LE length
            0x58 => {
                if pos + 4 > len {
                    bail!("truncated pickle BINUNICODE len");
                }
                let n = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                if pos + n > len {
                    bail!("truncated pickle BINUNICODE payload");
                }
                extracted = Some(
                    std::str::from_utf8(&bytes[pos..pos + n])
                        .context("invalid UTF-8 in pickle BINUNICODE")?
                        .to_string(),
                );
                pos += n;
            }
            // SHORT_BINUNICODE (0x8c) + 1 byte u8 length
            0x8c => {
                if pos >= len {
                    bail!("truncated pickle SHORT_BINUNICODE len");
                }
                let n = bytes[pos] as usize;
                pos += 1;
                if pos + n > len {
                    bail!("truncated pickle SHORT_BINUNICODE payload");
                }
                extracted = Some(
                    std::str::from_utf8(&bytes[pos..pos + n])
                        .context("invalid UTF-8 in pickle SHORT_BINUNICODE")?
                        .to_string(),
                );
                pos += n;
            }
            // BINUNICODE8 (0x8d) + 8 byte u64 LE length
            0x8d => {
                if pos + 8 > len {
                    bail!("truncated pickle BINUNICODE8 len");
                }
                let n = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap()) as usize;
                pos += 8;
                if pos + n > len {
                    bail!("truncated pickle BINUNICODE8 payload");
                }
                extracted = Some(
                    std::str::from_utf8(&bytes[pos..pos + n])
                        .context("invalid UTF-8 in pickle BINUNICODE8")?
                        .to_string(),
                );
                pos += n;
            }
            // MEMOIZE (0x94)
            0x94 => {}
            // BINPUT (0x71) + 1 byte
            0x71 => {
                pos = (pos + 1).min(len);
            }
            // LONG_BINPUT (0x72) + 4 bytes
            0x72 => {
                pos = (pos + 4).min(len);
            }
            // STOP (0x2e)
            0x2e => break,
            other => {
                if extracted.is_some() {
                    break;
                }
                bail!("unsupported pickle opcode 0x{other:02x} at byte {}", pos - 1);
            }
        }
    }

    extracted.ok_or_else(|| anyhow::anyhow!("no UTF-8 string found in pickle payload"))
}

/// Decode LiveCodeBench `private_test_cases` (either plain JSON list or base64+zlib+pickle JSON string).
pub fn decode_lcb_private_tests(raw: &str) -> Result<Vec<PublicTestCase>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if let Ok(list) = serde_json::from_str::<Vec<PublicTestCase>>(trimmed) {
        return Ok(list);
    }
    let compressed = base64::engine::general_purpose::STANDARD
        .decode(trimmed.as_bytes())
        .context("base64-decoding LiveCodeBench private_test_cases")?;
    let mut decoder = ZlibDecoder::new(compressed.as_slice());
    let mut decompressed = Vec::new();
    decoder
        .read_to_end(&mut decompressed)
        .context("zlib-decompressing LiveCodeBench private_test_cases")?;

    let json_str = if decompressed.first() == Some(&b'[') {
        String::from_utf8(decompressed).context("UTF-8 decoding JSON private_test_cases")?
    } else {
        extract_pickle_utf8_string(&decompressed)
            .context("extracting pickled JSON string from LiveCodeBench private_test_cases")?
    };
    let parsed: Vec<PublicTestCase> = serde_json::from_str(&json_str)
        .context("parsing decoded LiveCodeBench private_test_cases JSON")?;
    Ok(parsed)
}

fn parse_dataset_row(line: &str) -> Result<CodingBenchProblem> {
    let val: Value = serde_json::from_str(line)?;
    // Support raw LiveCodeBench JSONL (`public_test_cases` / `private_test_cases` string fields).
    if val.get("public_test_cases").is_some() || val.get("private_test_cases").is_some() {
        let qid = val
            .get("question_id")
            .and_then(Value::as_str)
            .or_else(|| val.get("id").and_then(Value::as_str))
            .unwrap_or("unknown")
            .to_string();
        let id = if qid.starts_with("lcbv6_") {
            qid.clone()
        } else {
            format!("lcbv6_{qid}")
        };
        let difficulty = val
            .get("difficulty")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_ascii_lowercase();
        let title = val
            .get("question_title")
            .and_then(Value::as_str)
            .unwrap_or("");
        let platform = val
            .get("platform")
            .and_then(Value::as_str)
            .unwrap_or("livecodebench");
        let content = val
            .get("question_content")
            .and_then(Value::as_str)
            .unwrap_or("");
        let starter_code = val
            .get("starter_code")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

        let public_tests: Vec<PublicTestCase> = match val.get("public_test_cases") {
            Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_default(),
            Some(Value::Array(_)) => {
                serde_json::from_value(val["public_test_cases"].clone()).unwrap_or_default()
            }
            _ => Vec::new(),
        };
        let private_tests: Vec<PublicTestCase> = match val.get("private_test_cases") {
            Some(Value::String(s)) => decode_lcb_private_tests(s)?,
            Some(Value::Array(_)) => {
                serde_json::from_value(val["private_test_cases"].clone()).unwrap_or_default()
            }
            _ => Vec::new(),
        };

        let meta_obj = match val.get("metadata") {
            Some(Value::Object(m)) => Some(Value::Object(m.clone())),
            Some(Value::String(s)) => serde_json::from_str::<Value>(s).ok(),
            _ => None,
        };
        let func_name = meta_obj
            .as_ref()
            .and_then(|m| m.get("func_name"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

        let test_type = public_tests
            .first()
            .and_then(|t| t.testtype.clone())
            .or_else(|| private_tests.first().and_then(|t| t.testtype.clone()))
            .or_else(|| {
                if func_name.is_some() {
                    Some("functional".to_string())
                } else {
                    Some("stdin".to_string())
                }
            });

        let is_func = test_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("functional"));
        let mut problem = format!("Problem ({platform} / {difficulty}): {title}\n\n{content}");
        if !is_func {
            problem.push_str(
                "\n\nWrite a complete standalone Python 3 program that reads from stdin and prints to stdout.",
            );
        }
        problem.push_str("\nReturn ONLY a single ```python ... ``` code block.");

        return Ok(CodingBenchProblem {
            id,
            difficulty,
            problem,
            public_tests,
            private_tests,
            starter_code,
            func_name,
            test_type,
        });
    }

    let p: CodingBenchProblem = serde_json::from_value(val)?;
    Ok(p)
}

/// Parse a coding benchmark dataset JSONL file (supports both standard `CodingBenchProblem`
/// JSONL and raw LiveCodeBench `test6.jsonl` with base64+zlib+pickle `private_test_cases`).
pub fn load_dataset(path: &Path) -> Result<Vec<CodingBenchProblem>> {
    let body = std::fs::read_to_string(path)
        .with_context(|| format!("reading dataset JSONL {}", path.display()))?;
    let mut problems = Vec::new();
    for (idx, line) in body.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let p = parse_dataset_row(trimmed)
            .with_context(|| format!("parsing dataset {} line {}", path.display(), idx + 1))?;
        problems.push(p);
    }
    Ok(problems)
}

/// Deterministically select the first `per_diff` problems per difficulty (`easy`, `medium`, `hard`)
/// sorted ascending by `question_id` (matching LiveCodeBench v6 stratified-36 exactly).
pub fn stratify_by_difficulty(
    problems: Vec<CodingBenchProblem>,
    per_diff: usize,
) -> Vec<CodingBenchProblem> {
    let mut buckets: BTreeMap<String, Vec<CodingBenchProblem>> = BTreeMap::new();
    for p in problems {
        let d = canonical_difficulty(&p.difficulty);
        buckets.entry(d).or_default().push(p);
    }
    let mut out = Vec::new();
    for diff in ["easy", "medium", "hard"] {
        if let Some(mut rows) = buckets.remove(diff) {
            rows.sort_by(|a, b| {
                let qa = a.id.strip_prefix("lcbv6_").unwrap_or(&a.id);
                let qb = b.id.strip_prefix("lcbv6_").unwrap_or(&b.id);
                qa.cmp(qb)
            });
            rows.truncate(per_diff);
            out.extend(rows);
        }
    }
    out
}

/// Load already-completed benchmark records for resumable execution.
pub fn load_existing_records(path: &Path) -> Result<Vec<CodingBenchRecord>> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let body = std::fs::read_to_string(path)
        .with_context(|| format!("reading resume JSONL {}", path.display()))?;
    let mut rows = Vec::new();
    for (idx, line) in body.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: CodingBenchRecord = serde_json::from_str(trimmed)
            .with_context(|| format!("parsing resume {} line {}", path.display(), idx + 1))?;
        rows.push(rec);
    }
    Ok(rows)
}

/// Materialize ONLY public solver inputs into `solver_ws`.
///
/// Structurally guarantees zero leakage: `problem.private_tests` is never read or written here.
pub fn materialize_solver_workspace(
    problem: &CodingBenchProblem,
    solver_ws: &Path,
) -> Result<SolverWorkspaceFiles> {
    std::fs::create_dir_all(solver_ws)?;
    let problem_path = solver_ws.join("problem.md");
    std::fs::write(&problem_path, &problem.problem)?;

    let public_tests_path = if !problem.public_tests.is_empty() {
        let p = solver_ws.join("public_tests.json");
        std::fs::write(&p, serde_json::to_string_pretty(&problem.public_tests)?)?;
        Some(p)
    } else {
        None
    };

    let starter_code_path = if let Some(starter) = &problem.starter_code {
        if !starter.trim().is_empty() {
            let p = solver_ws.join("starter_code.py");
            std::fs::write(&p, starter)?;
            Some(p)
        } else {
            None
        }
    } else {
        None
    };

    let output_path = solver_ws.join("solution.py");
    Ok(SolverWorkspaceFiles {
        problem_path,
        public_tests_path,
        starter_code_path,
        output_path,
    })
}

#[derive(Debug, Deserialize)]
struct FunctionalGradeJson {
    passed: usize,
    total: usize,
    #[serde(default)]
    first_err: String,
    #[serde(default)]
    runtime_error: bool,
}

async fn grade_functional_test_set(
    python_bin: &str,
    solution_code: &str,
    tests: &[PublicTestCase],
    func_name: &str,
    per_test_tle_ms: u64,
) -> Result<BlindGradeOutcome> {
    if tests.is_empty() {
        return Ok(BlindGradeOutcome {
            passed: false,
            private_passed: 0,
            private_total: 0,
            timed_out: false,
            runtime_error: false,
            max_case_ms: 0,
            detail: "no tests provided".into(),
        });
    }

    let grade_dir = tempfile::tempdir().context("creating blind functional grading tempdir")?;
    let preamble = concat!(
        "from typing import *\n",
        "from collections import *\n",
        "from itertools import *\n",
        "from functools import *\n",
        "from heapq import *\n",
        "from bisect import *\n",
        "import math, sys, re, json\n",
        "sys.setrecursionlimit(200000)\n\n"
    );
    let sol_path = grade_dir.path().join("solution.py");
    std::fs::write(&sol_path, format!("{preamble}{solution_code}\n"))?;
    let tests_path = grade_dir.path().join("_tests.json");
    std::fs::write(&tests_path, serde_json::to_string(tests)?)?;

    let fn_json = serde_json::to_string(func_name)?;
    let runner_script = format!(
        r#"import ast, json, math, sys
import solution
FUNC_NAME = {fn_json}
def parse_v(s):
    s = s.strip()
    try: return json.loads(s)
    except Exception:
        try: return ast.literal_eval(s)
        except Exception: return s
def eq(a, b):
    if a == b: return True
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-5)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return all(eq(x, y) for x, y in zip(a, b))
    return False
tests = json.load(open('_tests.json', encoding='utf-8'))
passed = 0
first_err = ''
had_re = False
for idx, t in enumerate(tests):
    try:
        arg_lines = [ln for ln in str(t['input']).splitlines() if ln.strip() != '']
        args = [parse_v(ln) for ln in arg_lines]
        exp = parse_v(str(t['output']))
        if hasattr(solution, 'Solution'):
            fn = getattr(solution.Solution(), FUNC_NAME)
        else:
            fn = getattr(solution, FUNC_NAME)
        got = fn(*args)
        if eq(got, exp):
            passed += 1
        elif not first_err:
            first_err = f'test {{idx}}: expected {{exp!r}}, got {{got!r}}'[:220]
    except Exception as e:
        had_re = True
        if not first_err:
            first_err = f'test {{idx}}: {{type(e).__name__}}: {{e}}'[:220]
print(json.dumps({{'passed': passed, 'total': len(tests), 'first_err': first_err, 'runtime_error': had_re}}))
"#
    );
    let runner_path = grade_dir.path().join("_runner.py");
    std::fs::write(&runner_path, runner_script)?;

    let per_test_s = (per_test_tle_ms as f64 / 1000.0).max(1.0);
    let total_timeout_s = (per_test_s * tests.len() as f64).clamp(8.0, 35.0);
    let timeout = Duration::from_secs_f64(total_timeout_s);
    let resolved_python = exe::find(python_bin).unwrap_or_else(|| PathBuf::from(python_bin));
    let t0 = Instant::now();
    let mut cmd = exe::tokio_command(&resolved_python);
    cmd.arg(&runner_path)
        .current_dir(grade_dir.path())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let child = cmd
        .spawn()
        .with_context(|| format!("spawning `{}` for functional blind grading", resolved_python.display()))?;

    match tokio::time::timeout(timeout, child.wait_with_output()).await {
        Ok(Ok(out)) => {
            let elapsed_ms = t0.elapsed().as_millis() as u64;
            let stdout = String::from_utf8_lossy(&out.stdout);
            let last_line = stdout
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("");
            if out.status.success() {
                if let Ok(parsed) = serde_json::from_str::<FunctionalGradeJson>(last_line) {
                    let all_ok = parsed.passed == parsed.total && parsed.total > 0;
                    return Ok(BlindGradeOutcome {
                        passed: all_ok,
                        private_passed: parsed.passed,
                        private_total: parsed.total,
                        timed_out: false,
                        runtime_error: parsed.runtime_error,
                        max_case_ms: elapsed_ms,
                        detail: if all_ok {
                            format!("all {}/{} tests passed", parsed.passed, parsed.total)
                        } else {
                            parsed.first_err
                        },
                    });
                }
            }
            let stderr = String::from_utf8_lossy(&out.stderr);
            let msg = if !stderr.trim().is_empty() {
                stderr.trim()
            } else {
                stdout.trim()
            };
            let tail: String = msg.chars().rev().take(240).collect::<String>().chars().rev().collect();
            Ok(BlindGradeOutcome {
                passed: false,
                private_passed: 0,
                private_total: tests.len(),
                timed_out: false,
                runtime_error: true,
                max_case_ms: elapsed_ms,
                detail: tail,
            })
        }
        Ok(Err(e)) => Err(e.into()),
        Err(_) => Ok(BlindGradeOutcome {
            passed: false,
            private_passed: 0,
            private_total: tests.len(),
            timed_out: true,
            runtime_error: false,
            max_case_ms: t0.elapsed().as_millis() as u64,
            detail: "TimeLimitExceeded".into(),
        }),
    }
}

/// Blindly grade `solution_code` against `private_tests` in a fresh isolated directory (stdin mode).
pub async fn grade_solution_blind(
    python_bin: &str,
    solution_code: &str,
    private_tests: &[PublicTestCase],
    tle_ms: u64,
) -> Result<BlindGradeOutcome> {
    if solution_code.trim().is_empty() {
        return Ok(BlindGradeOutcome {
            passed: false,
            private_passed: 0,
            private_total: private_tests.len(),
            timed_out: false,
            runtime_error: false,
            max_case_ms: 0,
            detail: "empty solution".into(),
        });
    }
    if private_tests.is_empty() {
        return Ok(BlindGradeOutcome {
            passed: false,
            private_passed: 0,
            private_total: 0,
            timed_out: false,
            runtime_error: false,
            max_case_ms: 0,
            detail: "no private tests provided".into(),
        });
    }

    let grade_dir = tempfile::tempdir().context("creating blind grading tempdir")?;
    let script_path = grade_dir.path().join("blind_solution.py");
    std::fs::write(
        &script_path,
        format!("import sys\nsys.setrecursionlimit(200000)\n{solution_code}\n"),
    )?;
    let resolved_python = exe::find(python_bin).unwrap_or_else(|| PathBuf::from(python_bin));

    let mut passed_count = 0usize;
    let mut max_ms = 0u64;
    for (idx, tc) in private_tests.iter().enumerate() {
        let (ok, timed_out, is_syn, elapsed_ms, detail) = run_isolated_python_case(
            &resolved_python,
            &script_path,
            grade_dir.path(),
            &tc.input,
            &tc.output,
            tle_ms,
        )
        .await?;
        max_ms = max_ms.max(elapsed_ms);
        if ok {
            passed_count += 1;
        } else {
            return Ok(BlindGradeOutcome {
                passed: false,
                private_passed: passed_count,
                private_total: private_tests.len(),
                timed_out,
                runtime_error: is_syn || (!timed_out && !detail.starts_with("mismatch:")),
                max_case_ms: max_ms,
                detail: format!("private case #{idx}: {detail}"),
            });
        }
    }

    Ok(BlindGradeOutcome {
        passed: true,
        private_passed: passed_count,
        private_total: private_tests.len(),
        timed_out: false,
        runtime_error: false,
        max_case_ms: max_ms,
        detail: format!("all {passed_count}/{} private tests passed", private_tests.len()),
    })
}

/// Full blind grader supporting BOTH `stdin` and LeetCode-style `functional` (`class Solution`)
/// problems, matching LiveCodeBench v6 grading semantics (`public_all && private_all`).
#[allow(clippy::too_many_arguments)]
pub async fn grade_solution_blind_with_mode(
    python_bin: &str,
    solution_code: &str,
    public_tests: &[PublicTestCase],
    private_tests: &[PublicTestCase],
    test_mode: TestMode,
    func_name: Option<&str>,
    tle_ms: u64,
    max_private_tests: Option<usize>,
) -> Result<(usize, BlindGradeOutcome)> {
    let active_priv = match max_private_tests {
        Some(cap) if cap > 0 => &private_tests[..private_tests.len().min(cap)],
        _ => private_tests,
    };
    let is_functional = match test_mode {
        TestMode::Functional => true,
        TestMode::Stdin => false,
        TestMode::Auto => {
            func_name.is_some_and(|s| !s.trim().is_empty())
                || public_tests
                    .iter()
                    .chain(active_priv.iter())
                    .any(|t| {
                        t.testtype
                            .as_deref()
                            .is_some_and(|tt| tt.eq_ignore_ascii_case("functional"))
                    })
        }
    };

    if solution_code.trim().is_empty() {
        return Ok((
            0,
            BlindGradeOutcome {
                passed: false,
                private_passed: 0,
                private_total: active_priv.len(),
                timed_out: false,
                runtime_error: false,
                max_case_ms: 0,
                detail: "empty solution".into(),
            },
        ));
    }

    if is_functional {
        let fn_name = func_name
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| anyhow::anyhow!("functional blind grading requires func_name"))?;
        let pub_out = if public_tests.is_empty() {
            BlindGradeOutcome {
                passed: true,
                private_passed: 0,
                private_total: 0,
                timed_out: false,
                runtime_error: false,
                max_case_ms: 0,
                detail: String::new(),
            }
        } else {
            grade_functional_test_set(python_bin, solution_code, public_tests, fn_name, tle_ms)
                .await?
        };
        let mut priv_out =
            grade_functional_test_set(python_bin, solution_code, active_priv, fn_name, tle_ms)
                .await?;
        if !pub_out.passed {
            priv_out.passed = false;
            priv_out.detail = format!("public failed: {} | private: {}", pub_out.detail, priv_out.detail);
        }
        Ok((pub_out.private_passed, priv_out))
    } else {
        let pub_out = if public_tests.is_empty() {
            BlindGradeOutcome {
                passed: true,
                private_passed: 0,
                private_total: 0,
                timed_out: false,
                runtime_error: false,
                max_case_ms: 0,
                detail: String::new(),
            }
        } else {
            grade_solution_blind(python_bin, solution_code, public_tests, tle_ms).await?
        };
        let mut priv_out =
            grade_solution_blind(python_bin, solution_code, active_priv, tle_ms).await?;
        if !pub_out.passed {
            priv_out.passed = false;
            priv_out.detail = format!("public failed: {} | private: {}", pub_out.detail, priv_out.detail);
        }
        Ok((pub_out.private_passed, priv_out))
    }
}

fn parse_test_mode(raw: Option<&str>) -> TestMode {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("stdin") => TestMode::Stdin,
        Some("functional") => TestMode::Functional,
        _ => TestMode::Auto,
    }
}

fn canonical_difficulty(raw: &str) -> String {
    let norm = raw.trim().to_ascii_lowercase();
    if norm.is_empty() {
        "unknown".to_string()
    } else {
        norm
    }
}

/// Build the per-problem `SolveCli` configuration for `gen bench code` (v2.5).
///
/// When `args.adaptive_escalate` is enabled and `difficulty == "hard"`, skips the doomed Wave-1
/// `--effort low` burn and starts directly at `args.escalate_effort` with the full
/// `args.escalate_timeout_secs` budget. Keeps fast Wave-1 `--effort low` strictly for `easy` and
/// `medium` (and any non-hard difficulty).
pub fn build_solve_cli_for_problem(
    args: &CodeBenchArgs,
    problem: &CodingBenchProblem,
    ws_files: &SolverWorkspaceFiles,
    test_mode: TestMode,
) -> SolveCli {
    let is_hard_direct =
        args.adaptive_escalate && canonical_difficulty(&problem.difficulty) == "hard";
    let (effort, timeout_secs, escalate_timeout_secs, adaptive_escalate) = if is_hard_direct {
        let full_budget = args.escalate_timeout_secs.max(args.timeout_secs);
        (args.escalate_effort, full_budget, full_budget, false)
    } else {
        (
            args.effort,
            args.timeout_secs,
            args.escalate_timeout_secs,
            args.adaptive_escalate,
        )
    };
    SolveCli {
        problem: ws_files.problem_path.clone(),
        public_tests: ws_files.public_tests_path.clone(),
        verify_cmd: None,
        starter_code: ws_files.starter_code_path.clone(),
        func_name: problem.func_name.clone(),
        test_type: test_mode,
        output: ws_files.output_path.clone(),
        report_json: None,
        parallel: args.parallel,
        max_rounds: args.max_rounds,
        oracle: args.oracle,
        lean: true,
        stage2: true,
        adaptive_escalate,
        escalate_timeout_secs,
        max_concurrency: args.max_concurrency,
        base_url: args.base_url.clone(),
        model: args.model.clone(),
        api_key: args.api_key.clone(),
        effort,
        escalate_effort: args.escalate_effort,
        timeout_secs,
        tle_ms: args.tle_ms,
        python_bin: args.python_bin.clone(),
        json: false,
    }
}

/// Build summary metrics, difficulty breakdown, Wilson CIs, and deterministic summary SHA-256.
pub fn summarize_records(
    records: &[CodingBenchRecord],
    dataset_path: &Path,
    dataset_sha256: String,
    model: &str,
    base_url: &str,
    dry_run: bool,
    resumed_problems: usize,
    newly_evaluated: usize,
    baseline_comparison: Option<PairedComparison>,
    results_jsonl_sha256: Option<String>,
) -> Result<CodingBenchSummary> {
    let total = records.len();
    let passed = records.iter().filter(|r| r.passed).count();
    let overall_wilson_95 = wilson_ci(passed, total, Z_95);

    let mut diff_buckets: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut prompt_tokens = 0u64;
    let mut completion_tokens = 0u64;
    let mut reasoning_tokens = 0u64;
    let mut total_tokens = 0u64;
    let mut total_api_calls = 0usize;
    let mut total_wall_ms = 0u64;
    let mut total_cost_usd = 0.0f64;

    for r in records {
        let entry = diff_buckets
            .entry(canonical_difficulty(&r.difficulty))
            .or_insert((0, 0));
        entry.1 += 1;
        if r.passed {
            entry.0 += 1;
        }
        prompt_tokens += r.prompt_tokens;
        completion_tokens += r.completion_tokens;
        reasoning_tokens += r.reasoning_tokens;
        total_tokens += r.total_tokens;
        total_api_calls += r.api_calls;
        total_wall_ms += r.wall_ms;
        total_cost_usd += r.estimated_cost_usd;
    }

    let mut ordered_diffs = Vec::new();
    for canonical in ["easy", "medium", "hard"] {
        if let Some((p, t)) = diff_buckets.remove(canonical) {
            ordered_diffs.push(DifficultySummary {
                difficulty: canonical.to_string(),
                passed: p,
                total: t,
                wilson_95: wilson_ci(p, t, Z_95),
            });
        }
    }
    for (diff, (p, t)) in diff_buckets {
        ordered_diffs.push(DifficultySummary {
            difficulty: diff,
            passed: p,
            total: t,
            wilson_95: wilson_ci(p, t, Z_95),
        });
    }

    let mut summary = CodingBenchSummary {
        schema: "hanzo.gen.bench.code.v1".to_string(),
        dataset_path: dataset_path.display().to_string(),
        dataset_sha256,
        model: model.to_string(),
        base_url: base_url.to_string(),
        dry_run,
        total_problems: total,
        resumed_problems,
        newly_evaluated,
        passed,
        overall_wilson_95,
        by_difficulty: ordered_diffs,
        prompt_tokens,
        completion_tokens,
        reasoning_tokens,
        total_tokens,
        total_api_calls,
        total_wall_ms,
        total_cost_usd,
        tokens_per_solved: (passed > 0).then(|| total_tokens as f64 / passed as f64),
        cost_per_solved_usd: (passed > 0).then(|| total_cost_usd / passed as f64),
        zero_leakage_verified: true,
        baseline_comparison,
        results_jsonl_sha256,
        summary_sha256: String::new(),
    };

    let digest_input = serde_json::to_vec(&summary)?;
    summary.summary_sha256 = sha256_hex(&digest_input);
    Ok(summary)
}

/// Execute `gen bench code`.
pub async fn run_code_bench_cli(args: &CodeBenchArgs) -> Result<()> {
    let dataset_sha256 = sha256_file(&args.dataset)?;
    let mut problems = load_dataset(&args.dataset)?;
    if let Some(per_diff) = args.per_diff {
        problems = stratify_by_difficulty(problems, per_diff);
    }
    if let Some(raw_ids) = &args.task_ids {
        let wanted: HashSet<String> = raw_ids
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
        if !wanted.is_empty() {
            problems.retain(|p| {
                let raw_qid = p.id.strip_prefix("lcbv6_").unwrap_or(&p.id);
                wanted.contains(&p.id) || wanted.contains(raw_qid)
            });
        }
    }
    if let Some(lim) = args.limit {
        problems.truncate(lim);
    }

    if let Some(parent) = args.out_jsonl.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    // Load resumed records from `--resume-jsonl` if provided.
    let mut all_records = Vec::new();
    let mut completed_ids: HashSet<String> = HashSet::new();
    if let Some(resume_path) = &args.resume_jsonl {
        for rec in load_existing_records(resume_path)? {
            if completed_ids.insert(rec.id.clone()) {
                all_records.push(rec);
            }
        }
    }
    let resumed_count = all_records.len();

    // Seed output JSONL with resumed records when resuming into a fresh output path.
    let mut out_file = if args.resume_jsonl.as_deref() == Some(args.out_jsonl.as_path())
        && args.out_jsonl.is_file()
    {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&args.out_jsonl)?
    } else {
        let mut f = std::fs::File::create(&args.out_jsonl)?;
        for rec in &all_records {
            writeln!(f, "{}", serde_json::to_string(rec)?)?;
        }
        f.flush()?;
        f
    };

    let mut newly_evaluated = 0usize;
    for problem in &problems {
        if completed_ids.contains(&problem.id) {
            continue;
        }
        let t0 = Instant::now();
        let solver_tmp = tempfile::tempdir().context("creating solver workspace")?;
        let ws_files = materialize_solver_workspace(problem, solver_tmp.path())?;

        // Enforce structural zero-leakage check in both dry-run and live execution.
        debug_assert!(!solver_tmp.path().join("private_tests.json").exists());

        let rec = if args.dry_run {
            let priv_cap = args
                .max_private_tests
                .map(|c| problem.private_tests.len().min(c))
                .unwrap_or(problem.private_tests.len());
            CodingBenchRecord {
                id: problem.id.clone(),
                difficulty: canonical_difficulty(&problem.difficulty),
                passed: false,
                public_passed: 0,
                public_total: problem.public_tests.len(),
                private_passed: 0,
                private_total: priv_cap,
                prompt_tokens: 0,
                completion_tokens: 0,
                reasoning_tokens: 0,
                total_tokens: 0,
                api_calls: 0,
                wall_ms: t0.elapsed().as_millis() as u64,
                estimated_cost_usd: 0.0,
                winning_branch: "dry_run".to_string(),
                grade_detail: "dry_run_validated_zero_leakage".to_string(),
                dry_run: true,
                oracle_valid: false,
                oracle_pairs: 0,
                oracle_dual_checked: false,
                oracle_dual_verified: false,
                oracle_dual_replaced: false,
                oracle_dual_disagreements: 0,
                medium_diff_checked: false,
                medium_diff_agreed: false,
                medium_diff_disagreements: 0,
                max_valid: false,
                early_cancelled: false,
                consensus_won: false,
                wave2_escalated: false,
                adjudicator_ran: false,
                adjudicator_resolved: false,
                stage2_ran: false,
                stage2_improved: false,
                winning_round: 0,
                max_wall_ms: 0,
                verified_all: false,
            }
        } else {
            let test_mode = parse_test_mode(problem.test_type.as_deref());
            let solve_cli = build_solve_cli_for_problem(args, problem, &ws_files, test_mode);

            let report = execute_solve(&solve_cli).await?;
            let sol_code = std::fs::read_to_string(&ws_files.output_path).unwrap_or_default();
            let grade_tle = args.grade_tle_ms.unwrap_or(args.tle_ms);
            let (blind_pub_passed, grade) = grade_solution_blind_with_mode(
                &args.python_bin,
                &sol_code,
                &problem.public_tests,
                &problem.private_tests,
                test_mode,
                problem.func_name.as_deref(),
                grade_tle,
                args.max_private_tests,
            )
            .await?;
            let total_tokens = report
                .prompt_tokens
                .saturating_add(report.completion_tokens);
            let cost_usd = if args.input_cost_per_mtok > 0.0 || args.output_cost_per_mtok > 0.0 {
                (report.prompt_tokens as f64 / 1_000_000.0) * args.input_cost_per_mtok
                    + (report.completion_tokens as f64 / 1_000_000.0) * args.output_cost_per_mtok
            } else {
                report.estimated_cost_usd_local
            };

            CodingBenchRecord {
                id: problem.id.clone(),
                difficulty: canonical_difficulty(&problem.difficulty),
                passed: grade.passed,
                public_passed: blind_pub_passed,
                public_total: problem.public_tests.len(),
                private_passed: grade.private_passed,
                private_total: grade.private_total,
                prompt_tokens: report.prompt_tokens,
                completion_tokens: report.completion_tokens,
                reasoning_tokens: report.reasoning_tokens,
                total_tokens,
                api_calls: report.api_calls,
                wall_ms: t0.elapsed().as_millis() as u64,
                estimated_cost_usd: cost_usd,
                winning_branch: report.winning_branch,
                grade_detail: grade.detail,
                dry_run: false,
                oracle_valid: report.oracle_valid,
                oracle_pairs: report.stage0_report.n_oracle_pairs,
                oracle_dual_checked: report.stage0_report.oracle_dual_checked,
                oracle_dual_verified: report.stage0_report.oracle_dual_verified,
                oracle_dual_replaced: report.stage0_report.oracle_dual_replaced,
                oracle_dual_disagreements: report.stage0_report.oracle_dual_disagreements,
                medium_diff_checked: report.medium_diff_checked,
                medium_diff_agreed: report.medium_diff_agreed,
                medium_diff_disagreements: report.medium_diff_disagreements,
                max_valid: report.stage0_report.max_valid,
                early_cancelled: report.early_cancelled,
                consensus_won: report.consensus_won,
                wave2_escalated: report.wave2_escalated,
                adjudicator_ran: report.adjudicator_ran,
                adjudicator_resolved: report.adjudicator_resolved,
                stage2_ran: report.stage2_report.ran,
                stage2_improved: report.stage2_report.improved,
                winning_round: report.winning_round,
                max_wall_ms: report.max_wall_ms,
                verified_all: report.verified_all,
            }
        };

        writeln!(out_file, "{}", serde_json::to_string(&rec)?)?;
        out_file.flush()?;
        completed_ids.insert(rec.id.clone());
        all_records.push(rec.clone());
        newly_evaluated += 1;

        if !args.dry_run {
            let done = all_records.len();
            let ok = all_records.iter().filter(|r| r.passed).count();
            let e_ok = all_records
                .iter()
                .filter(|r| r.difficulty == "easy" && r.passed)
                .count();
            let m_ok = all_records
                .iter()
                .filter(|r| r.difficulty == "medium" && r.passed)
                .count();
            let h_ok = all_records
                .iter()
                .filter(|r| r.difficulty == "hard" && r.passed)
                .count();
            eprintln!(
                "  [gen bench code {:2}/{:2}] {:12} ({:6}) pass={} pub={}/{} priv={:2}/{:2} or={}({:3}) mx={} ec={} w2={} adj={}/{} s2={}/{} win={}:R{} tok={}/{} wall={:.1}s | running={}/{} ({:.1}%, E={} M={} H={}) | {}",
                done,
                problems.len(),
                rec.id,
                rec.difficulty,
                u8::from(rec.passed),
                rec.public_passed,
                rec.public_total,
                rec.private_passed,
                rec.private_total,
                u8::from(rec.oracle_valid),
                rec.oracle_pairs,
                u8::from(rec.max_valid),
                u8::from(rec.early_cancelled),
                u8::from(rec.wave2_escalated),
                u8::from(rec.adjudicator_ran),
                u8::from(rec.adjudicator_resolved),
                u8::from(rec.stage2_ran),
                u8::from(rec.stage2_improved),
                rec.winning_branch,
                rec.winning_round,
                rec.prompt_tokens,
                rec.completion_tokens,
                rec.wall_ms as f64 / 1000.0,
                ok,
                done,
                100.0 * ok as f64 / done.max(1) as f64,
                e_ok,
                m_ok,
                h_ok,
                if rec.passed { "OK" } else { rec.grade_detail.as_str() }
            );
        }
    }

    drop(out_file);
    let results_sha = sha256_file(&args.out_jsonl)?;

    let baseline_cmp = if let Some(base_path) = &args.baseline_jsonl {
        Some(compare_benchmark_jsonls(&args.out_jsonl, base_path, 2000, 42)?)
    } else {
        None
    };

    let summary = summarize_records(
        &all_records,
        &args.dataset,
        dataset_sha256,
        &args.model,
        &args.base_url,
        args.dry_run,
        resumed_count,
        newly_evaluated,
        baseline_cmp,
        Some(results_sha),
    )?;

    if let Some(sum_path) = &args.summary_json {
        if let Some(parent) = sum_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(sum_path, serde_json::to_string_pretty(&summary)?)
            .with_context(|| format!("writing benchmark summary {}", sum_path.display()))?;
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!(
            "bench code ({}) | {}/{} ({:.1}%, 95% CI [{:.1}%, {:.1}%]) | tokens={} cost=${:.4}",
            if summary.dry_run { "dry-run" } else { "live" },
            summary.passed,
            summary.total_problems,
            summary.overall_wilson_95.rate * 100.0,
            summary.overall_wilson_95.lower * 100.0,
            summary.overall_wilson_95.upper * 100.0,
            summary.total_tokens,
            summary.total_cost_usd
        );
    }
    Ok(())
}
