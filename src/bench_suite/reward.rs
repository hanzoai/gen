//! Parallel native Rust executable GRPO/RLVR reward scorer (`gen bench reward`).
//!
//! Evaluates candidate Python rollouts concurrently across CPU cores using
//! `tokio::sync::Semaphore` + `crate::exe::tokio_command` with isolated `-I`
//! interpreter execution, strict `tle_ms` timeouts, whitespace-normalized stdout
//! matching, static safety checks (forbidden imports & repetition collapse), and
//! exact group-relative GRPO advantage normalization `A_i = (r_i - mean) / (std + 1e-8)`.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Args;
use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::bench_suite::sha256_file;
use crate::exe;
use crate::solve::{extract_code_block, normalize_stdout};

/// Standard RLVR reward levels.
pub const REWARD_ALL_PASS: f64 = 1.0;
pub const REWARD_PUBLIC_ONLY: f64 = 0.25;
pub const REWARD_WRONG_ANSWER: f64 = 0.0;
pub const REWARD_PENALTY: f64 = -0.5;
pub const GRPO_STD_EPS: f64 = 1e-8;

/// Single stdin/stdout test case for reward evaluation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RewardTestCase {
    pub input: String,
    pub output: String,
}

/// Input JSONL row for `gen bench reward`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RewardRolloutInput {
    #[serde(alias = "id")]
    pub prompt_id: String,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub group_id: Option<String>,
    #[serde(default)]
    pub candidate_id: Option<String>,
    #[serde(alias = "code", alias = "solution", alias = "completion")]
    pub candidate_code: String,
    #[serde(default)]
    pub public_tests: Vec<RewardTestCase>,
    #[serde(default, alias = "private_tests")]
    pub hidden_tests: Vec<RewardTestCase>,
    #[serde(default)]
    pub tle_ms: Option<u64>,
    #[serde(default)]
    pub forbid_imports: Vec<String>,
}

/// Terminal reward verdict for a rollout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RewardVerdict {
    AllHiddenPass,
    PublicOnlyPass,
    WrongAnswer,
    Tle,
    RuntimeError,
    SyntaxError,
    ForbiddenImport,
    RepetitionCollapse,
    EmptyCode,
}

impl RewardVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AllHiddenPass => "all_hidden_pass",
            Self::PublicOnlyPass => "public_only_pass",
            Self::WrongAnswer => "wrong_answer",
            Self::Tle => "tle",
            Self::RuntimeError => "runtime_error",
            Self::SyntaxError => "syntax_error",
            Self::ForbiddenImport => "forbidden_import",
            Self::RepetitionCollapse => "repetition_collapse",
            Self::EmptyCode => "empty_code",
        }
    }
}

/// Scored output row emitted per rollout.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RewardRolloutOutput {
    pub prompt_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    pub completion: String,
    pub group_id: String,
    pub candidate_id: String,
    pub reward: f64,
    pub advantage: f64,
    pub group_mean: f64,
    pub group_std: f64,
    pub verdict: RewardVerdict,
    pub detail: String,
    pub public_passed: usize,
    pub public_total: usize,
    pub hidden_passed: usize,
    pub hidden_total: usize,
    pub max_case_ms: u64,
    pub wall_ms: u64,
}

/// Aggregate throughput & reward summary across a scored batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RewardBatchSummary {
    pub schema: String,
    pub total_rollouts: usize,
    pub groups: usize,
    pub workers: usize,
    pub wall_ms: u64,
    pub rollouts_per_sec: f64,
    pub mean_reward: f64,
    pub pass_rate: f64,
    pub public_only_rate: f64,
    pub penalty_rate: f64,
    pub counts_by_verdict: BTreeMap<String, usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_jsonl_sha256: Option<String>,
}

/// Configuration for parallel GRPO/RLVR reward evaluation.
#[derive(Debug, Clone)]
pub struct RewardEvalConfig {
    pub python_bin: String,
    pub default_tle_ms: u64,
    pub workers: usize,
    pub global_forbid_imports: Vec<String>,
}

impl Default for RewardEvalConfig {
    fn default() -> Self {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            python_bin: "python3".to_string(),
            default_tle_ms: 1500,
            workers: cpus,
            global_forbid_imports: Vec::new(),
        }
    }
}

/// CLI arguments for `gen bench reward`.
#[derive(Args, Debug, Clone)]
pub struct RewardArgs {
    /// Input JSONL file of candidate rollouts
    #[arg(long)]
    pub input: PathBuf,
    /// Optional output JSONL path for scored rollouts with GRPO advantages
    #[arg(long)]
    pub out_jsonl: Option<PathBuf>,
    /// Optional output JSON path for batch summary & throughput receipt
    #[arg(long)]
    pub summary_json: Option<PathBuf>,
    /// Concurrency limit (defaults to available CPU cores)
    #[arg(long)]
    pub workers: Option<usize>,
    /// Default per-test TLE timeout in milliseconds when omitted from a row
    #[arg(long, default_value_t = 1500)]
    pub tle_ms: u64,
    /// Python interpreter binary (executed in `-I` isolated mode)
    #[arg(long, default_value = "python3")]
    pub python_bin: String,
    /// Additional forbidden Python module names (repeatable)
    #[arg(long = "forbid-import")]
    pub forbid_imports: Vec<String>,
    /// Emit machine-readable JSON summary to stdout
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub json: bool,
}

/// Extract the candidate program from a model reply with the routine `solve` and `bench code`
/// use. A reply with no fence at all that holds no recognizable program is taken as bare code
/// (RL rollouts are often unfenced); a reply with fences never yields a fence line.
pub fn extract_candidate_python(raw: &str) -> String {
    let extracted = extract_code_block(raw);
    if extracted.is_empty() && !raw.contains("```") {
        return raw.trim().to_string();
    }
    extracted
}

/// Detect degenerate LLM repetition collapse in candidate code.
pub fn detect_repetition_collapse(code: &str) -> Option<String> {
    let lines: Vec<&str> = code
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.is_empty() {
        return None;
    }

    // 1. Consecutive identical non-trivial lines (>= 8 in a row).
    let mut run_len = 1usize;
    for w in lines.windows(2) {
        if w[0] == w[1] && w[0].len() >= 10 {
            run_len += 1;
            if run_len >= 8 {
                return Some(format!("consecutive_repeated_line({run_len}x)"));
            }
        } else {
            run_len = 1;
        }
    }

    // 2. Dominant single line accounting for >60% of >=16 non-empty lines.
    if lines.len() >= 16 {
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for &l in &lines {
            if l.len() >= 10 {
                *counts.entry(l).or_insert(0) += 1;
            }
        }
        if let Some((_, &max_c)) = counts.iter().max_by_key(|(_, c)| *c) {
            if max_c >= 12 && (max_c as f64 / lines.len() as f64) > 0.60 {
                return Some(format!("dominant_repeated_line({max_c}/{})", lines.len()));
            }
        }
    }

    // 3. Single-line token/chunk loop (same >=16-byte chunk repeated >=12 times back-to-back).
    for &line in &lines {
        if line.len() >= 192 {
            let bytes = line.as_bytes();
            for chunk_len in [16usize, 24, 32, 48] {
                if bytes.len() < chunk_len * 12 {
                    continue;
                }
                let mut streak = 1usize;
                let mut pos = chunk_len;
                while pos + chunk_len <= bytes.len() {
                    if bytes[pos - chunk_len..pos] == bytes[pos..pos + chunk_len] {
                        streak += 1;
                        if streak >= 12 {
                            return Some(format!("repeated_inline_chunk({streak}x)"));
                        }
                    } else {
                        streak = 1;
                    }
                    pos += chunk_len;
                }
            }
        }
    }

    None
}

/// Detect forbidden Python imports via static line & dynamic-import scanning.
pub fn detect_forbidden_import(code: &str, forbidden: &[String]) -> Option<String> {
    if forbidden.is_empty() {
        return None;
    }
    let forbid_norm: Vec<String> = forbidden
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if forbid_norm.is_empty() {
        return None;
    }

    let matches_forbidden = |root_mod: &str| -> Option<String> {
        let root = root_mod
            .trim()
            .split('.')
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        forbid_norm.iter().find(|f| f.as_str() == root).cloned()
    };

    for raw_line in code.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        // Strip inline comments naively when not inside quotes.
        let stmt = line.split('#').next().unwrap_or(line).trim();
        for piece in stmt.split(';') {
            let p = piece.trim();
            if let Some(rest) = p.strip_prefix("import ") {
                for item in rest.split(',') {
                    let mod_part = item.split_whitespace().next().unwrap_or("");
                    if let Some(hit) = matches_forbidden(mod_part) {
                        return Some(hit);
                    }
                }
            } else if let Some(rest) = p.strip_prefix("from ") {
                let mod_part = rest.split_whitespace().next().unwrap_or("");
                if let Some(hit) = matches_forbidden(mod_part) {
                    return Some(hit);
                }
            }
            for f in &forbid_norm {
                let dunder_dq = format!("__import__(\"{f}\"");
                let dunder_sq = format!("__import__('{f}'");
                let imp_dq = format!("import_module(\"{f}\"");
                let imp_sq = format!("import_module('{f}'");
                if p.contains(&dunder_dq)
                    || p.contains(&dunder_sq)
                    || p.contains(&imp_dq)
                    || p.contains(&imp_sq)
                {
                    return Some(f.clone());
                }
            }
        }
    }
    None
}

#[derive(Debug)]
enum CaseOutcome {
    Pass,
    WrongAnswer { detail: String },
    Tle { elapsed_ms: u64 },
    SyntaxError { detail: String },
    RuntimeError { detail: String },
}

/// Execute a single stdin/stdout test case using isolated `python3 -I` via `exe::tokio_command`.
pub async fn run_isolated_python_case(
    resolved_python: &Path,
    script_path: &Path,
    cwd: &Path,
    stdin_data: &str,
    expected_stdout: &str,
    tle_ms: u64,
) -> Result<(bool, bool, bool, u64, String)> {
    // Returns (passed, timed_out, is_syntax_error, elapsed_ms, detail_or_stderr)
    let t0 = Instant::now();
    let timeout = Duration::from_millis(tle_ms.max(1));
    let mut cmd = exe::tokio_command(resolved_python);
    cmd.arg("-I")
        .arg(script_path)
        .current_dir(cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawning isolated `{}`", resolved_python.display()))?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(stdin_data.as_bytes()).await;
        let _ = stdin.shutdown().await;
    }

    match tokio::time::timeout(timeout, child.wait_with_output()).await {
        Ok(Ok(out)) => {
            let elapsed_ms = t0.elapsed().as_millis() as u64;
            if !out.status.success() {
                let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                let is_syn = stderr.contains("SyntaxError:")
                    || stderr.contains("IndentationError:")
                    || stderr.contains("TabError:");
                return Ok((false, false, is_syn, elapsed_ms, stderr));
            }
            let got = normalize_stdout(&String::from_utf8_lossy(&out.stdout));
            let want = normalize_stdout(expected_stdout);
            if got == want {
                Ok((true, false, false, elapsed_ms, String::new()))
            } else {
                Ok((
                    false,
                    false,
                    false,
                    elapsed_ms,
                    format!(
                        "mismatch: expected `{}` got `{}`",
                        truncate_preview(&want, 80),
                        truncate_preview(&got, 80)
                    ),
                ))
            }
        }
        Ok(Err(e)) => Err(e.into()),
        Err(_) => Ok((
            false,
            true,
            false,
            t0.elapsed().as_millis() as u64,
            format!("timed out after {tle_ms}ms"),
        )),
    }
}

fn truncate_preview(s: &str, max_chars: usize) -> String {
    let single = s.replace('\n', "\\n");
    if single.chars().count() <= max_chars {
        single
    } else {
        format!("{}...", single.chars().take(max_chars).collect::<String>())
    }
}

async fn eval_case_list(
    resolved_python: &Path,
    script_path: &Path,
    cwd: &Path,
    cases: &[RewardTestCase],
    tle_ms: u64,
) -> (usize, u64, CaseOutcome) {
    let mut passed = 0usize;
    let mut max_ms = 0u64;
    for (idx, tc) in cases.iter().enumerate() {
        match run_isolated_python_case(resolved_python, script_path, cwd, &tc.input, &tc.output, tle_ms).await {
            Ok((true, _, _, ms, _)) => {
                passed += 1;
                max_ms = max_ms.max(ms);
            }
            Ok((false, true, _, ms, _)) => {
                max_ms = max_ms.max(ms);
                return (passed, max_ms, CaseOutcome::Tle { elapsed_ms: ms });
            }
            Ok((false, false, true, ms, err)) => {
                max_ms = max_ms.max(ms);
                return (
                    passed,
                    max_ms,
                    CaseOutcome::SyntaxError {
                        detail: truncate_preview(&err, 160),
                    },
                );
            }
            Ok((false, false, false, ms, detail)) => {
                max_ms = max_ms.max(ms);
                if detail.starts_with("mismatch:") {
                    return (
                        passed,
                        max_ms,
                        CaseOutcome::WrongAnswer {
                            detail: format!("case #{idx} {detail}"),
                        },
                    );
                }
                return (
                    passed,
                    max_ms,
                    CaseOutcome::RuntimeError {
                        detail: format!("case #{idx}: {}", truncate_preview(&detail, 160)),
                    },
                );
            }
            Err(e) => {
                return (
                    passed,
                    max_ms,
                    CaseOutcome::RuntimeError {
                        detail: format!("spawn error: {e}"),
                    },
                );
            }
        }
    }
    (passed, max_ms, CaseOutcome::Pass)
}

/// Evaluate a single rollout into a raw reward before group-relative advantage normalization.
async fn score_single_rollout(
    idx: usize,
    item: &RewardRolloutInput,
    resolved_python: &Path,
    cfg: &RewardEvalConfig,
) -> RewardRolloutOutput {
    let t0 = Instant::now();
    let group_id = item
        .group_id
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| item.prompt_id.clone());
    let candidate_id = item
        .candidate_id
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("{group_id}#{idx}"));
    let public_total = item.public_tests.len();
    let hidden_total = item.hidden_tests.len();

    let make_out = |reward: f64,
                    verdict: RewardVerdict,
                    detail: String,
                    pub_p: usize,
                    hid_p: usize,
                    max_case_ms: u64| RewardRolloutOutput {
        prompt_id: item.prompt_id.clone(),
        prompt: item.prompt.clone(),
        completion: item.candidate_code.clone(),
        group_id: group_id.clone(),
        candidate_id: candidate_id.clone(),
        reward,
        advantage: 0.0,
        group_mean: 0.0,
        group_std: 0.0,
        verdict,
        detail,
        public_passed: pub_p,
        public_total,
        hidden_passed: hid_p,
        hidden_total,
        max_case_ms,
        wall_ms: t0.elapsed().as_millis() as u64,
    };

    let code = extract_candidate_python(&item.candidate_code);
    if code.is_empty() {
        return make_out(
            REWARD_PENALTY,
            RewardVerdict::EmptyCode,
            "empty candidate code".into(),
            0,
            0,
            0,
        );
    }

    if let Some(reason) = detect_repetition_collapse(&code) {
        return make_out(
            REWARD_PENALTY,
            RewardVerdict::RepetitionCollapse,
            reason,
            0,
            0,
            0,
        );
    }

    let mut forbid = cfg.global_forbid_imports.clone();
    forbid.extend(item.forbid_imports.iter().cloned());
    if let Some(hit) = detect_forbidden_import(&code, &forbid) {
        return make_out(
            REWARD_PENALTY,
            RewardVerdict::ForbiddenImport,
            format!("forbidden import: {hit}"),
            0,
            0,
            0,
        );
    }

    let tmp = match tempfile::tempdir() {
        Ok(d) => d,
        Err(e) => {
            return make_out(
                REWARD_PENALTY,
                RewardVerdict::RuntimeError,
                format!("tempdir error: {e}"),
                0,
                0,
                0,
            );
        }
    };
    let script_path = tmp.path().join("candidate.py");
    if let Err(e) = std::fs::write(&script_path, format!("{code}\n")) {
        return make_out(
            REWARD_PENALTY,
            RewardVerdict::RuntimeError,
            format!("write candidate.py error: {e}"),
            0,
            0,
            0,
        );
    }

    let tle_ms = item.tle_ms.unwrap_or(cfg.default_tle_ms);
    let mut max_ms = 0u64;

    // 1. Evaluate public tests first.
    let (pub_passed, pub_max_ms, pub_outcome) = eval_case_list(
        resolved_python,
        &script_path,
        tmp.path(),
        &item.public_tests,
        tle_ms,
    )
    .await;
    max_ms = max_ms.max(pub_max_ms);

    match pub_outcome {
        CaseOutcome::Pass => {}
        CaseOutcome::Tle { elapsed_ms } => {
            return make_out(
                REWARD_PENALTY,
                RewardVerdict::Tle,
                format!("public TLE ({elapsed_ms}ms > {tle_ms}ms)"),
                pub_passed,
                0,
                max_ms,
            );
        }
        CaseOutcome::SyntaxError { detail } => {
            return make_out(
                REWARD_PENALTY,
                RewardVerdict::SyntaxError,
                detail,
                pub_passed,
                0,
                max_ms,
            );
        }
        CaseOutcome::RuntimeError { detail } => {
            return make_out(
                REWARD_PENALTY,
                RewardVerdict::RuntimeError,
                detail,
                pub_passed,
                0,
                max_ms,
            );
        }
        CaseOutcome::WrongAnswer { detail } => {
            return make_out(
                REWARD_WRONG_ANSWER,
                RewardVerdict::WrongAnswer,
                format!("public {detail}"),
                pub_passed,
                0,
                max_ms,
            );
        }
    }

    // 2. Evaluate hidden tests when present.
    if item.hidden_tests.is_empty() {
        return make_out(
            REWARD_ALL_PASS,
            RewardVerdict::AllHiddenPass,
            "all public tests passed (no hidden tests supplied)".into(),
            pub_passed,
            0,
            max_ms,
        );
    }

    let (hid_passed, hid_max_ms, hid_outcome) = eval_case_list(
        resolved_python,
        &script_path,
        tmp.path(),
        &item.hidden_tests,
        tle_ms,
    )
    .await;
    max_ms = max_ms.max(hid_max_ms);

    match hid_outcome {
        CaseOutcome::Pass => make_out(
            REWARD_ALL_PASS,
            RewardVerdict::AllHiddenPass,
            format!("passed all {public_total} public + {hidden_total} hidden tests"),
            pub_passed,
            hid_passed,
            max_ms,
        ),
        CaseOutcome::WrongAnswer { detail } => {
            let (reward, verdict) = if !item.public_tests.is_empty() {
                (REWARD_PUBLIC_ONLY, RewardVerdict::PublicOnlyPass)
            } else {
                (REWARD_WRONG_ANSWER, RewardVerdict::WrongAnswer)
            };
            make_out(
                reward,
                verdict,
                format!("hidden {detail}"),
                pub_passed,
                hid_passed,
                max_ms,
            )
        }
        CaseOutcome::Tle { elapsed_ms } => make_out(
            REWARD_PENALTY,
            RewardVerdict::Tle,
            format!("hidden TLE ({elapsed_ms}ms > {tle_ms}ms)"),
            pub_passed,
            hid_passed,
            max_ms,
        ),
        CaseOutcome::SyntaxError { detail } => make_out(
            REWARD_PENALTY,
            RewardVerdict::SyntaxError,
            detail,
            pub_passed,
            hid_passed,
            max_ms,
        ),
        CaseOutcome::RuntimeError { detail } => make_out(
            REWARD_PENALTY,
            RewardVerdict::RuntimeError,
            detail,
            pub_passed,
            hid_passed,
            max_ms,
        ),
    }
}

/// Compute group-relative GRPO advantages `A_i = (r_i - mean) / (std + 1e-8)` in place.
pub fn apply_grpo_group_advantages(outputs: &mut [RewardRolloutOutput]) -> usize {
    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, row) in outputs.iter().enumerate() {
        groups.entry(row.group_id.clone()).or_default().push(idx);
    }

    for indices in groups.values() {
        let g = indices.len() as f64;
        if g <= 0.0 {
            continue;
        }
        let mean = indices.iter().map(|&i| outputs[i].reward).sum::<f64>() / g;
        let variance = indices
            .iter()
            .map(|&i| (outputs[i].reward - mean).powi(2))
            .sum::<f64>()
            / g;
        let std = variance.max(0.0).sqrt();
        for &i in indices {
            outputs[i].group_mean = mean;
            outputs[i].group_std = std;
            outputs[i].advantage = (outputs[i].reward - mean) / (std + GRPO_STD_EPS);
        }
    }
    groups.len()
}

/// Score a batch of GRPO/RLVR rollouts concurrently across CPU cores.
pub async fn evaluate_reward_batch(
    inputs: Vec<RewardRolloutInput>,
    cfg: &RewardEvalConfig,
) -> Result<(Vec<RewardRolloutOutput>, RewardBatchSummary)> {
    let t0 = Instant::now();
    let workers = cfg.workers.max(1);
    let resolved_python = Arc::new(
        exe::find(&cfg.python_bin).unwrap_or_else(|| PathBuf::from(&cfg.python_bin)),
    );
    let sem = Arc::new(Semaphore::new(workers));
    let cfg_arc = Arc::new(cfg.clone());
    let total = inputs.len();

    let mut join_set = JoinSet::new();
    for (idx, item) in inputs.into_iter().enumerate() {
        let sem = Arc::clone(&sem);
        let py = Arc::clone(&resolved_python);
        let c = Arc::clone(&cfg_arc);
        join_set.spawn(async move {
            let _permit = sem.acquire_owned().await.expect("semaphore open");
            let scored = score_single_rollout(idx, &item, &py, &c).await;
            (idx, scored)
        });
    }

    let mut ordered: Vec<Option<RewardRolloutOutput>> = vec![None; total];
    while let Some(res) = join_set.join_next().await {
        let (idx, scored) = res.context("reward worker task panicked")?;
        ordered[idx] = Some(scored);
    }
    let mut outputs: Vec<RewardRolloutOutput> = ordered.into_iter().flatten().collect();
    let group_count = apply_grpo_group_advantages(&mut outputs);

    let elapsed = t0.elapsed();
    let wall_ms = elapsed.as_millis() as u64;
    let secs = elapsed.as_secs_f64().max(1e-6);
    let rollouts_per_sec = outputs.len() as f64 / secs;

    let mut counts_by_verdict: BTreeMap<String, usize> = BTreeMap::new();
    let mut sum_reward = 0.0;
    let mut pass_count = 0usize;
    let mut public_only_count = 0usize;
    let mut penalty_count = 0usize;

    for row in &outputs {
        *counts_by_verdict
            .entry(row.verdict.as_str().to_string())
            .or_insert(0) += 1;
        sum_reward += row.reward;
        match row.verdict {
            RewardVerdict::AllHiddenPass => pass_count += 1,
            RewardVerdict::PublicOnlyPass => public_only_count += 1,
            RewardVerdict::WrongAnswer => {}
            _ => penalty_count += 1,
        }
    }

    let denom = outputs.len().max(1) as f64;
    let summary = RewardBatchSummary {
        schema: "hanzo.gen.bench.reward.v1".to_string(),
        total_rollouts: outputs.len(),
        groups: group_count,
        workers,
        wall_ms,
        rollouts_per_sec,
        mean_reward: if outputs.is_empty() {
            0.0
        } else {
            sum_reward / denom
        },
        pass_rate: pass_count as f64 / denom,
        public_only_rate: public_only_count as f64 / denom,
        penalty_rate: penalty_count as f64 / denom,
        counts_by_verdict,
        output_jsonl_sha256: None,
    };

    Ok((outputs, summary))
}

/// Execute `gen bench reward` CLI subcommand.
pub async fn run_reward_cli(args: &RewardArgs) -> Result<()> {
    let raw = std::fs::read_to_string(&args.input)
        .with_context(|| format!("reading reward input JSONL {}", args.input.display()))?;
    let mut inputs = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: RewardRolloutInput = serde_json::from_str(trimmed)
            .with_context(|| format!("parsing {} line {}", args.input.display(), idx + 1))?;
        inputs.push(row);
    }

    let default_workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let cfg = RewardEvalConfig {
        python_bin: args.python_bin.clone(),
        default_tle_ms: args.tle_ms,
        workers: args.workers.unwrap_or(default_workers).max(1),
        global_forbid_imports: args.forbid_imports.clone(),
    };

    let (outputs, mut summary) = evaluate_reward_batch(inputs, &cfg).await?;

    if let Some(out_path) = &args.out_jsonl {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut buf = String::new();
        for row in &outputs {
            buf.push_str(&serde_json::to_string(row)?);
            buf.push('\n');
        }
        std::fs::write(out_path, &buf)
            .with_context(|| format!("writing reward JSONL {}", out_path.display()))?;
        summary.output_jsonl_sha256 = Some(sha256_file(out_path)?);
    }

    if let Some(sum_path) = &args.summary_json {
        if let Some(parent) = sum_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(sum_path, serde_json::to_string_pretty(&summary)?)
            .with_context(|| format!("writing reward summary {}", sum_path.display()))?;
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!(
            "scored {} rollouts across {} groups in {}ms ({:.1} rollouts/sec) | pass={:.1}% mean_reward={:.3}",
            summary.total_rollouts,
            summary.groups,
            summary.wall_ms,
            summary.rollouts_per_sec,
            summary.pass_rate * 100.0,
            summary.mean_reward
        );
    }
    Ok(())
}
