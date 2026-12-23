//! Pure-Rust native `hanzo-vm` runner (`gen bench tb`) for Terminal-Bench Science v0.1
//! (15% AA v5.1) and Terminal-Bench 4.1 (10% AA v5.1) — 25% of AA v5.1!
//!
//! ZERO Python, ZERO Docker, ZERO new crates:
//! - Logical Dockerfile parser (line continuations, heredocs, multi-stage `FROM`,
//!   `ENV`, `WORKDIR`, `COPY`/`ADD`, `RUN`, `UV_PROJECT_ENVIRONMENT` rewrite,
//!   legacy `numpy==1.26.4` -> `/opt/py311` detection, `HOME=/root`)
//! - Strict zero-leakage isolation: during agent turns, `tests/` and `solution/` are
//!   NEVER copied into the session workspace or mounted into the guest VM; ONLY after
//!   the agent commits `<done/>` (or exhausts `--max-turns` / `--task-timeout-secs`)
//!   does the harness stage `tests/` into `/tests` and execute `test.sh`
//! - Deterministic zero-orphan-VM process-group teardown (`Command::process_group(0)` +
//!   `kill(-pgid, SIGTERM)` -> `SIGKILL` on timeout, error, or `Drop`)
//! - Pure-Rust OpenAI-compatible streaming SSE agent loop reusing `qa.rs`
//! - Crash-safe incremental `--out-jsonl`, idempotent `--resume-jsonl`, Wilson 95% CI
//!   + paired McNemar/bootstrap vs `--baseline-jsonl` via `stats.rs`, and 0-LLM-call
//!     `--dry-run` validation.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::bench_suite::qa::{
    call_chat_with_retries, resolve_chat_completions_url, strip_think_tags, ChatMessage,
    ChatRequestParams, ToolCallRecord,
};
use crate::bench_suite::stats::{
    compare_benchmark_jsonls, wilson_ci, PairedComparison, WilsonCi, Z_95,
};
use crate::bench_suite::{sha256_file, sha256_hex};
use crate::embedded::minimal::transport::build_http_client;

// ---------------------------------------------------------------------------
// Constants & Canonical Slices
// ---------------------------------------------------------------------------

pub const DEFAULT_CHECKPOINT: &str = "tbench-science";
pub const FALLBACK_CHECKPOINTS: &[&str] = &["tbench-science", "tbench-full", "tbench-base"];
pub const MIN_DISK_MB: u32 = 12_288;
pub const DEFAULT_BUILD_TIMEOUT_SECS: u64 = 600;
pub const HEAVY_BUILD_MIN_TIMEOUT_SECS: u64 = 1800;
pub const VERIFIER_OUTPUT_MAX_BYTES: usize = 32 * 1024;
pub const VERIFIER_TAIL_MAX_CHARS: usize = 500;
pub const REASONING_PREVIEW_MAX_CHARS: usize = 2_000;

/// Deterministic 20-task `core20` across all 20 scientific sub-disciplines of
/// `harbor-framework/terminal-bench-science` v0.1.0 (first alphabetically per sub-discipline).
pub const TBSCI_CORE20_RELPATHS: &[&str] = &[
    "earth-sciences/atmospheric-sciences/sparse-network-assimilation",
    "earth-sciences/environmental-sciences/hysteretic-aquifer-control",
    "earth-sciences/geosciences/duan-thesis",
    "earth-sciences/ocean-sciences/masked-spherical-remap",
    "engineering-sciences/chemical-engineering/reactor-safety-control",
    "engineering-sciences/civil-engineering/rolling-shutter-oma",
    "engineering-sciences/electrical-engineering/microarch-modeling",
    "engineering-sciences/mechanical-engineering/baseline-free-localization",
    "life-sciences/biology/ambient-rna-correction",
    "life-sciences/ecology/animal-reid",
    "life-sciences/medicine/ankle-mri-findings",
    "life-sciences/neuroscience/eeg-erp-recovery",
    "mathematical-sciences/applied-mathematics/amr-poisson-optimize",
    "mathematical-sciences/formal-mathematics/finite-free-stam",
    "mathematical-sciences/operations-research/certified-sparse-regression",
    "mathematical-sciences/statistics/highdim-mediation-debiasing",
    "physical-sciences/astronomy/3x2pt-inference",
    "physical-sciences/chemistry/geometric-pharmacophore-alignment",
    "physical-sciences/materials-science/nanoindentation-property-extraction",
    "physical-sciences/physics/frustrated-heisenberg-nqs",
];

/// Deterministic 5-task `smoke5` (first alphabetically per top-level scientific pillar,
/// matching `science_paths(root, "smoke5")`).
pub const TBSCI_SMOKE5_RELPATHS: &[&str] = &[
    "earth-sciences/atmospheric-sciences/sparse-network-assimilation",
    "engineering-sciences/chemical-engineering/reactor-safety-control",
    "life-sciences/biology/ambient-rna-correction",
    "mathematical-sciences/applied-mathematics/amr-poisson-optimize",
    "physical-sciences/astronomy/3x2pt-inference",
];

static NEXT_REQ_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_nonce(prefix: &str) -> String {
    let seq = NEXT_REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    format!("{prefix}_{pid}_{seq}_{nanos:x}")
}

// ---------------------------------------------------------------------------
// CLI Enums & Arguments
// ---------------------------------------------------------------------------

/// Terminal-Bench suite selector for `gen bench tb`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TbSuite {
    /// Official Terminal-Bench Science v0.1 (70 tasks across 20 sub-disciplines, 15% AA v5.1)
    #[value(
        alias = "tb-science",
        alias = "tb_science",
        alias = "terminal-bench-science",
        alias = "terminal_bench_science"
    )]
    Science,
    /// Official Terminal-Bench 4.1 (66 tasks, 10% AA v5.1)
    #[value(
        alias = "tb-4.1",
        alias = "tb_4_1",
        alias = "4.1",
        alias = "terminal-bench-4.1",
        alias = "terminal_bench_4_1"
    )]
    Tb41,
    /// Custom directory of Harbor/Terminal-Bench tasks
    Custom,
}

impl TbSuite {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Science => "science",
            Self::Tb41 => "tb41",
            Self::Custom => "custom",
        }
    }
}

/// Deterministic task slice for `gen bench tb`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TbSlice {
    /// Deterministic 20-task slice (all 20 sub-disciplines for Science; first 20 for TB-4.1)
    Core20,
    /// Complete task suite (70 for TB-Science, 66 for TB-4.1)
    #[value(alias = "full", alias = "all70", alias = "all66")]
    All,
    /// Fast 5-task smoke slice (1 per pillar for Science; first 5 for TB-4.1)
    Smoke5,
    /// CPU-only tasks (`gpus == 0` in `task.toml`)
    Cpu,
}

impl TbSlice {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Core20 => "core20",
            Self::All => "all",
            Self::Smoke5 => "smoke5",
            Self::Cpu => "cpu",
        }
    }
}

/// Tool calling mode for the Terminal-Bench agent loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TbToolMode {
    /// Send OpenAI native `bash` tool schema and prefer `outcome.tool_calls`, falling back to text tags
    #[default]
    Native,
    /// Auto mode: send OpenAI native `bash` tool schema and accept either native tool calls or text tags
    Auto,
    /// Text-only mode: omit OpenAI `tools` schema and parse `<bash>`, `<tool_call>`, or fenced bash
    Text,
}

impl TbToolMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Auto => "auto",
            Self::Text => "text",
        }
    }

    pub fn sends_native_tools(self) -> bool {
        matches!(self, Self::Native | Self::Auto)
    }
}

/// CLI arguments for `gen bench tb`.
#[derive(Args, Debug, Clone)]
pub struct TbBenchArgs {
    /// Terminal-Bench suite (`science`, `tb41`, or `custom`)
    #[arg(long, value_enum, default_value = "science")]
    pub suite: TbSuite,

    /// Optional explicit path to Terminal-Bench tasks directory (or repo root containing `tasks/`)
    #[arg(long)]
    pub tasks_dir: Option<PathBuf>,

    /// Deterministic slice (`core20`, `all`, `smoke5`, `cpu`)
    #[arg(long, value_enum, default_value = "core20")]
    pub slice: TbSlice,

    /// Optional comma-separated list of task IDs or relative paths to run
    #[arg(long, value_delimiter = ',')]
    pub only_tasks: Vec<String>,

    /// Optional limit on the number of tasks after slice/filter
    #[arg(long)]
    pub limit: Option<usize>,

    /// Output JSONL path for canonical per-task records (optional in `--dry-run`)
    #[arg(long)]
    pub out_jsonl: Option<PathBuf>,

    /// Optional existing JSONL path to resume from (skips already-completed non-error task IDs)
    #[arg(long)]
    pub resume_jsonl: Option<PathBuf>,

    /// Optional output path for summary JSON + SHA-256 receipt
    #[arg(long)]
    pub summary_json: Option<PathBuf>,

    /// Optional baseline JSONL for Wilson 95% CI + paired McNemar comparison via `stats.rs`
    #[arg(long)]
    pub baseline_jsonl: Option<PathBuf>,

    /// OpenAI-compatible inference base URL (supports `http://127.0.0.1:36900` and `*.hanzo.zt`)
    #[arg(
        long,
        env = "HANZO_GEN_BASE_URL",
        default_value = "http://127.0.0.1:36900"
    )]
    pub base_url: String,

    /// Model identifier for `/v1/chat/completions`
    #[arg(long, env = "HANZO_GEN_MODEL", default_value = "default")]
    pub model: String,

    /// Optional Bearer API key
    #[arg(long, env = "OPENAI_API_KEY", default_value = "")]
    pub api_key: String,

    /// Reasoning effort level (`off|none|minimal|low|medium|high|xhigh|max`)
    #[arg(long, default_value = "high")]
    pub effort: String,

    /// Maximum completion tokens per LLM turn
    #[arg(long, default_value_t = 8192)]
    pub max_tokens: u32,

    /// Sampling temperature
    #[arg(long, default_value_t = 0.2)]
    pub temperature: f64,

    /// Nucleus sampling top-p
    #[arg(long, default_value_t = 0.95)]
    pub top_p: f64,

    /// Per-LLM-call streaming HTTP timeout in seconds
    #[arg(long, default_value_t = 300)]
    pub timeout_secs: u64,

    /// Maximum agent bash turns per task (`0` = unlimited, bounded by `--task-timeout-secs`)
    #[arg(long, default_value_t = 0)]
    pub max_turns: usize,

    /// Overall per-task agent wall timeout in seconds
    #[arg(long, default_value_t = 1800)]
    pub task_timeout_secs: u64,

    /// Per-bash-command execution timeout inside the VM in seconds
    #[arg(long, default_value_t = 120)]
    pub cmd_timeout_secs: u64,

    /// Override verifier `test.sh` timeout in seconds (0 = use `task.toml` `[verifier].timeout_sec`)
    #[arg(long, default_value_t = 0)]
    pub verifier_timeout_secs: u64,

    /// Override VM bootstrap timeout in seconds (0 = auto from `task.toml` / heavy-build detection)
    #[arg(long, default_value_t = 0)]
    pub build_timeout_secs: u64,

    /// `hanzo-vm` checkpoint name (default `tbench-science`; pass `auto` to probe available)
    #[arg(long, default_value = DEFAULT_CHECKPOINT)]
    pub checkpoint: String,

    /// Optional explicit path to the `hanzo-vm` binary
    #[arg(long)]
    pub hanzo_vm_bin: Option<PathBuf>,

    /// Number of vCPUs per microVM
    #[arg(long, default_value_t = 4)]
    pub cpus: u32,

    /// Memory in MiB per microVM
    #[arg(long, default_value_t = 8192)]
    pub memory_mb: u32,

    /// Root disk size in MiB per microVM (minimum 12288)
    #[arg(long, default_value_t = MIN_DISK_MB)]
    pub disk_mb: u32,

    /// Enable outbound network inside the guest VM (`--allow-net`)
    #[arg(long, default_value_t = false)]
    pub allow_net: bool,

    /// Maximum concurrent VM tasks
    #[arg(long, default_value_t = 1)]
    pub concurrency: usize,

    /// Maximum characters of combined command stdout/stderr returned per turn
    #[arg(long, default_value_t = 16_000)]
    pub max_output_chars: usize,

    /// Tool calling mode (`native`, `auto`, or `text`; default `native`)
    #[arg(long, value_enum, default_value = "native")]
    pub tool_mode: TbToolMode,

    /// Optional directory to write per-task diagnostic traces (`<trace_dir>/<task_id>.trace.json`)
    #[arg(long)]
    pub trace_dir: Option<PathBuf>,

    /// Offline 0-LLM-call, 0-VM-boot validation of task discovery, `task.toml`, and Dockerfiles
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,
}

// ---------------------------------------------------------------------------
// Logical Dockerfile Parser & Python Venv / Bootstrap Planner
// ---------------------------------------------------------------------------

/// A single logical Dockerfile instruction after joining line continuations and heredocs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DockerfileStatement {
    pub instruction: String,
    pub argument: String,
    pub line_number: usize,
}

/// A single stage of a (potentially multi-stage) Dockerfile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DockerfileStage {
    pub index: usize,
    pub raw_image: String,
    pub resolved_image: String,
    pub alias: Option<String>,
    pub statements: Vec<DockerfileStatement>,
}

/// Parsed COPY/ADD instruction metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopySpec {
    pub from_stage: Option<String>,
    pub sources: Vec<String>,
    pub dest: String,
}

/// Classified Dockerfile `RUN` shell segment for airgapped execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PkgSegmentKind {
    Noop,
    AptUpdate,
    AptClean,
    AptInstall(Vec<String>),
    PipInstall {
        packages: Vec<String>,
        req_files: Vec<String>,
        raw: String,
    },
    Shell(String),
}

/// Complete parsed Dockerfile analysis used for VM bootstrap planning and `--dry-run` checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedDockerfile {
    pub stages: Vec<DockerfileStage>,
    pub statements: Vec<DockerfileStatement>,
    pub final_base_image: String,
    pub final_workdir: String,
    pub env_vars: BTreeMap<String, String>,
    pub target_python_minor: Option<String>,
    pub selected_py_venv: Option<String>,
    pub legacy_numpy_rewrite: bool,
    pub heavy_bootstrap: bool,
    pub has_build_steps: bool,
}

/// Extract heredoc terminators introduced on a line (e.g. `<<'PYEOF'`, `<<EOF`, `<<-END`).
/// Returns `(delimiter, strip_leading_tabs)` pairs in order.
fn detect_heredocs_in_line(line: &str) -> Vec<(String, bool)> {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_double = false;

    while i < n {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            if b == b'\\' && i + 1 < n {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'\'' => {
                in_single = true;
                i += 1;
                continue;
            }
            b'"' => {
                in_double = true;
                i += 1;
                continue;
            }
            b'#' if i == 0 || bytes[i - 1].is_ascii_whitespace() => {
                break;
            }
            b'<' if i + 1 < n && bytes[i + 1] == b'<' => {
                // Skip `<<<` here-string
                if i + 2 < n && bytes[i + 2] == b'<' {
                    i += 3;
                    continue;
                }
                let mut j = i + 2;
                let strip_tabs = if j < n && bytes[j] == b'-' {
                    j += 1;
                    true
                } else {
                    false
                };
                while j < n && (bytes[j] == b' ' || bytes[j] == b'\t') {
                    j += 1;
                }
                if j >= n {
                    i += 2;
                    continue;
                }
                let quote = if bytes[j] == b'\'' || bytes[j] == b'"' {
                    let q = bytes[j];
                    j += 1;
                    Some(q)
                } else if bytes[j] == b'\\' {
                    j += 1;
                    None
                } else {
                    None
                };
                let start = j;
                while j < n
                    && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_' || bytes[j] == b'-')
                {
                    j += 1;
                }
                if j > start {
                    let delim = &line[start..j];
                    let first_ok = delim
                        .as_bytes()
                        .first()
                        .is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_');
                    let quote_ok = match quote {
                        Some(q) => {
                            if j < n && bytes[j] == q {
                                j += 1;
                                true
                            } else {
                                false
                            }
                        }
                        None => true,
                    };
                    let after_ok = j == n
                        || matches!(
                            bytes[j],
                            b' ' | b'\t' | b'\r' | b';' | b'&' | b'|' | b'>' | b')' | b'\\'
                        );
                    if first_ok && quote_ok && after_ok {
                        out.push((delim.to_string(), strip_tabs));
                        i = j;
                        continue;
                    }
                }
                i += 2;
            }
            _ => i += 1,
        }
    }
    out
}

/// Parse a Dockerfile into logical `(INSTRUCTION, argument)` statements.
///
/// Handles:
/// - `# escape=` parser directive
/// - Comments and blank lines (including comment lines inside `\` continuations)
/// - Multi-line backslash continuations
/// - BuildKit / POSIX heredocs (`RUN python - <<'PYEOF' ... PYEOF`, `COPY <<EOF ... EOF`)
/// - Fails closed on dangling line continuations or unterminated heredocs.
pub fn parse_dockerfile_statements(raw: &str) -> Result<Vec<DockerfileStatement>> {
    let text = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut escape_char = '\\';
    let lines: Vec<&str> = text.lines().collect();

    // Check leading parser directives (# escape=...)
    for line in &lines {
        let trimmed = line.trim();
        if !trimmed.starts_with('#') {
            break;
        }
        let rest = trimmed[1..].trim();
        if let Some((k, v)) = rest.split_once('=') {
            if k.trim().eq_ignore_ascii_case("escape") {
                let val = v.trim();
                if val == "`" {
                    escape_char = '`';
                } else if val == "\\" {
                    escape_char = '\\';
                }
            }
        }
    }

    let mut statements = Vec::new();
    let mut buf = String::new();
    let mut stmt_start_line = 0usize;
    let mut pending_heredocs: Vec<(String, bool)> = Vec::new();
    let mut in_continuation = false;

    for (idx, &raw_line) in lines.iter().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim_end_matches('\r');

        // Inside heredoc body: accumulate verbatim until matching terminator line
        if let Some((ref delim, strip_tabs)) = pending_heredocs.first().cloned() {
            buf.push('\n');
            buf.push_str(line);
            let candidate = if strip_tabs {
                line.trim_start_matches('\t')
            } else {
                line
            };
            if candidate == delim {
                pending_heredocs.remove(0);
                if pending_heredocs.is_empty() && !in_continuation {
                    let stmt = buf.trim().to_string();
                    buf.clear();
                    if let Some(parsed) = split_instruction_line(&stmt, stmt_start_line) {
                        statements.push(parsed);
                    }
                }
            }
            continue;
        }

        let trimmed = line.trim();
        if !in_continuation && (trimmed.is_empty() || trimmed.starts_with('#')) {
            continue;
        }
        // Docker BuildKit ignores comment lines embedded inside `\` continuations.
        if in_continuation && trimmed.starts_with('#') {
            continue;
        }

        if buf.is_empty() {
            stmt_start_line = line_no;
        }

        // Check for heredoc markers introduced on this line
        let new_heredocs = detect_heredocs_in_line(line);
        if !new_heredocs.is_empty() {
            pending_heredocs.extend(new_heredocs);
        }

        let rtrimmed = line.trim_end_matches([' ', '\t']);
        if let Some(without_esc) = rtrimmed.strip_suffix(escape_char) {
            buf.push_str(without_esc);
            buf.push(' ');
            in_continuation = true;
        } else {
            buf.push_str(line);
            in_continuation = false;
            if pending_heredocs.is_empty() {
                let stmt = buf.trim().to_string();
                buf.clear();
                if let Some(parsed) = split_instruction_line(&stmt, stmt_start_line) {
                    statements.push(parsed);
                }
            }
        }
    }

    if !pending_heredocs.is_empty() {
        bail!("dockerfile_unterminated_heredoc:{}", pending_heredocs[0].0);
    }
    if in_continuation && !buf.trim().is_empty() {
        bail!("dockerfile_dangling_line_continuation");
    }
    if !buf.trim().is_empty() {
        if let Some(parsed) = split_instruction_line(buf.trim(), stmt_start_line) {
            statements.push(parsed);
        }
    }

    Ok(statements)
}

fn split_instruction_line(stmt: &str, line_number: usize) -> Option<DockerfileStatement> {
    let trimmed = stmt.trim();
    if trimmed.is_empty() {
        return None;
    }
    let split_pos = trimmed.find(|c: char| c.is_whitespace())?;
    let instruction = trimmed[..split_pos].to_ascii_uppercase();
    let argument = trimmed[split_pos..].trim().to_string();
    Some(DockerfileStatement {
        instruction,
        argument,
        line_number,
    })
}

/// Shell-like word splitter supporting single quotes, double quotes, and backslash escapes.
pub fn shell_split(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        match quote {
            Some('\'') => {
                if ch == '\'' {
                    quote = None;
                } else {
                    cur.push(ch);
                }
            }
            Some('"') => {
                if ch == '"' {
                    quote = None;
                } else if ch == '\\' {
                    if let Some(&next) = chars.peek() {
                        if matches!(next, '"' | '\\' | '$' | '`' | '\n') {
                            chars.next();
                            cur.push(next);
                        } else {
                            cur.push(ch);
                        }
                    } else {
                        cur.push(ch);
                    }
                } else {
                    cur.push(ch);
                }
            }
            Some(_) => unreachable!(),
            None => match ch {
                '\'' | '"' => {
                    quote = Some(ch);
                    in_token = true;
                }
                '\\' => {
                    in_token = true;
                    if let Some(next) = chars.next() {
                        cur.push(next);
                    }
                }
                c if c.is_whitespace() => {
                    if in_token {
                        out.push(std::mem::take(&mut cur));
                        in_token = false;
                    }
                }
                _ => {
                    in_token = true;
                    cur.push(ch);
                }
            },
        }
    }
    if in_token {
        out.push(cur);
    }
    out
}

/// Expand `$VAR` and `${VAR}` references against an environment map.
pub fn expand_env_vars(val: &str, env: &BTreeMap<String, String>) -> String {
    let bytes = val.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(val.len());
    let mut i = 0usize;
    while i < n {
        if bytes[i] == b'$' {
            if i + 1 < n && bytes[i + 1] == b'{' {
                if let Some(close_rel) = val[i + 2..].find('}') {
                    let key = &val[i + 2..i + 2 + close_rel];
                    if is_valid_env_ident(key) {
                        if let Some(v) = env.get(key) {
                            out.push_str(v);
                        }
                        i = i + 2 + close_rel + 1;
                        continue;
                    }
                }
            } else if i + 1 < n && (bytes[i + 1].is_ascii_alphabetic() || bytes[i + 1] == b'_') {
                let start = i + 1;
                let mut end = start + 1;
                while end < n && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
                    end += 1;
                }
                let key = &val[start..end];
                if let Some(v) = env.get(key) {
                    out.push_str(v);
                }
                i = end;
                continue;
            }
        }
        let ch = val[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_valid_env_ident(s: &str) -> bool {
    let mut bytes = s.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Normalize a POSIX path (resolving `.` and `..` without touching host filesystem).
pub fn normalize_posix_path(base: &str, target: &str) -> String {
    let combined = if target.starts_with('/') {
        target.to_string()
    } else if base.ends_with('/') {
        format!("{base}{target}")
    } else {
        format!("{base}/{target}")
    };
    let mut stack: Vec<&str> = Vec::new();
    for part in combined.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                stack.pop();
            }
            seg => stack.push(seg),
        }
    }
    if stack.is_empty() {
        "/".to_string()
    } else {
        format!("/{}", stack.join("/"))
    }
}

/// Parse an `ENV` instruction argument into `env`, handling both `KEY=VAL ...` and `KEY VAL`.
pub fn apply_env_instruction(arg: &str, env: &mut BTreeMap<String, String>) {
    let toks = shell_split(arg);
    if toks.is_empty() {
        return;
    }
    if toks[0].contains('=') {
        for tok in toks {
            if let Some((k, v)) = tok.split_once('=') {
                if is_valid_env_ident(k) {
                    let expanded = expand_env_vars(v, env);
                    env.insert(k.to_string(), expanded);
                }
            }
        }
    } else if toks.len() >= 2 && is_valid_env_ident(&toks[0]) {
        // Legacy form: `ENV KEY value with spaces`
        let key = &toks[0];
        let rest = arg.trim_start().strip_prefix(key).unwrap_or("").trim();
        let unquoted = if (rest.starts_with('"') && rest.ends_with('"') && rest.len() >= 2)
            || (rest.starts_with('\'') && rest.ends_with('\'') && rest.len() >= 2)
        {
            &rest[1..rest.len() - 1]
        } else {
            rest
        };
        let expanded = expand_env_vars(unquoted, env);
        env.insert(key.clone(), expanded);
    }
}

/// Parse a `COPY` or `ADD` instruction argument (ignoring `--chown`, `--chmod`, `--link`,
/// preserving `--from=<stage>`).
pub fn parse_copy_instruction(arg: &str) -> Option<CopySpec> {
    let trimmed = arg.trim();
    let mut from_stage: Option<String> = None;

    // Strip leading `--flag` options before JSON array form if present
    let mut rest = trimmed;
    let mut raw_tokens: Vec<String> = Vec::new();
    if trimmed.starts_with('[') {
        if let Ok(arr) = serde_json::from_str::<Vec<String>>(trimmed) {
            raw_tokens = arr;
        }
    }
    if raw_tokens.is_empty() {
        // Handle `--from=... ["src", "dst"]` or standard shell-split tokens
        let toks = shell_split(rest);
        for t in toks {
            if let Some(st) = t.strip_prefix("--from=") {
                from_stage = Some(st.to_string());
            } else if t.starts_with("--") {
                continue;
            } else {
                raw_tokens.push(t);
            }
        }
        let _ = rest;
        rest = "";
    }
    let _ = rest;
    if raw_tokens.len() < 2 {
        return None;
    }
    let dest = raw_tokens.pop()?;
    Some(CopySpec {
        from_stage,
        sources: raw_tokens,
        dest,
    })
}

/// Detect whether Dockerfile / requirements / pyproject contains legacy Python package pins
/// known to break on Python 3.13 (e.g. `numpy==1.26.4`, `numpy<=1.26`, `numpy<2`,
/// `scipy==1.10..1.13`, `torch==2.0..2.5`, `rdkit==2024.03`, `onnxruntime==1.1x`).
pub fn has_legacy_pre_py313_pin(combined: &str) -> bool {
    let lower = combined.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let n = bytes.len();

    let is_ident_char = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-';

    let find_pkg_versions = |pkg: &str| -> Vec<String> {
        let mut specs = Vec::new();
        let pb = pkg.as_bytes();
        let plen = pb.len();
        let mut pos = 0usize;
        while pos + plen <= n {
            let Some(rel) = lower[pos..].find(pkg) else {
                break;
            };
            let idx = pos + rel;
            pos = idx + plen;
            if idx > 0 && is_ident_char(bytes[idx - 1]) {
                continue;
            }
            if idx + plen < n && is_ident_char(bytes[idx + plen]) {
                continue;
            }
            let mut j = idx + plen;
            // Skip optional extras like `[cpu]`
            if j < n && bytes[j] == b'[' {
                if let Some(close) = lower[j..].find(']') {
                    j += close + 1;
                }
            }
            while j < n && (bytes[j] == b' ' || bytes[j] == b'\t') {
                j += 1;
            }
            if j >= n || !matches!(bytes[j], b'=' | b'<' | b'>' | b'~') {
                continue;
            }
            let op_start = j;
            while j < n && matches!(bytes[j], b'=' | b'<' | b'>' | b'~') {
                j += 1;
            }
            let op = &lower[op_start..j];
            while j < n && (bytes[j] == b' ' || bytes[j] == b'\t') {
                j += 1;
            }
            let v_start = j;
            while j < n
                && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'.' | b'+' | b'-'))
            {
                j += 1;
            }
            if j > v_start {
                specs.push(format!("{op}{}", &lower[v_start..j]));
            }
        }
        specs
    };

    for spec in find_pkg_versions("numpy") {
        if let Some(ver) = spec.strip_prefix("==") {
            if is_numpy_1_20_to_1_26(ver) {
                return true;
            }
        } else if let Some(ver) = spec.strip_prefix("<=") {
            if ver == "1.26" || ver.starts_with("1.26.") || is_numpy_1_20_to_1_26(ver) {
                return true;
            }
        } else if let Some(ver) = spec.strip_prefix('<') {
            if ver == "2" || ver == "2.0" || ver.starts_with("2.0.") {
                return true;
            }
        }
    }

    for spec in find_pkg_versions("scipy") {
        if let Some(ver) = spec.strip_prefix("==") {
            if matches!(
                parse_major_minor(ver),
                Some((1, 10)) | Some((1, 11)) | Some((1, 12)) | Some((1, 13))
            ) {
                return true;
            }
        }
    }

    for spec in find_pkg_versions("torch") {
        if let Some(ver) = spec.strip_prefix("==") {
            let clean = ver.split('+').next().unwrap_or(ver);
            if let Some((2, minor)) = parse_major_minor(clean) {
                if minor <= 5 {
                    return true;
                }
            }
        }
    }

    for spec in find_pkg_versions("rdkit") {
        if let Some(ver) = spec.strip_prefix("==") {
            if ver == "2024.03" || ver.starts_with("2024.03.") {
                return true;
            }
        }
    }

    for spec in find_pkg_versions("onnxruntime") {
        if let Some(ver) = spec.strip_prefix("==") {
            if let Some((1, minor)) = parse_major_minor(ver) {
                if (10..=19).contains(&minor) {
                    return true;
                }
            }
        }
    }

    false
}

fn parse_major_minor(ver: &str) -> Option<(u32, u32)> {
    let mut parts = ver.split('.');
    let maj: u32 = parts.next()?.parse().ok()?;
    let min: u32 = parts.next()?.parse().ok()?;
    Some((maj, min))
}

fn is_numpy_1_20_to_1_26(ver: &str) -> bool {
    matches!(parse_major_minor(ver), Some((1, m)) if (20..=26).contains(&m))
}

/// Detect whether Dockerfile requires heavy bootstrap timeout (`1800s` minimum) — e.g.
/// Lean4 (`elan`/`lake`), HuggingFace downloads, `micromamba`/`conda`, `opam`, `sbt`.
pub fn is_heavy_bootstrap(dockerfile_text: &str) -> bool {
    let lower = dockerfile_text.to_ascii_lowercase();
    const PATTERNS: &[&str] = &[
        "elan",
        "lake exe",
        "lake build",
        "lake update",
        "snapshot_download",
        "huggingface_hub",
        "huggingface-hub",
        "fetch_traces",
        "download_dataset",
        "micromamba",
        "miniforge",
        "conda create",
        "conda install",
        "opam ",
        "sbt ",
        "install.pl",
        "--no-binary",
        "pip download",
        "pip3 download",
    ];
    PATTERNS.iter().any(|p| lower.contains(p))
}

/// Extract Python minor version (`"3.11"`, `"3.12"`, `"3.13"`) from `pyproject.toml`
/// `requires-python` bounded range if present.
fn detect_python_from_pyproject(texts: &[String]) -> Option<String> {
    for txt in texts {
        for line in txt.lines() {
            let trimmed = line.trim();
            if !trimmed.starts_with("requires-python") {
                continue;
            }
            let Some((_, rhs)) = trimmed.split_once('=') else {
                continue;
            };
            let spec = rhs.trim().trim_matches(|c| c == '"' || c == '\'');
            // Check exact `==3.XX`
            if let Some(pos) = spec.find("==") {
                let after = spec[pos + 2..].trim_start();
                if let Some(mm) = extract_py3_minor(after) {
                    return Some(mm);
                }
            }
            // Check bounded `>=3.X,<3.(X+1)`
            if let (Some(ge_pos), Some(lt_pos)) = (spec.find(">="), spec.find('<')) {
                if lt_pos > ge_pos && !spec[lt_pos..].starts_with("<=") {
                    if let (Some(lo), Some(hi)) = (
                        extract_py3_minor(spec[ge_pos + 2..].trim_start()),
                        extract_py3_minor(spec[lt_pos + 1..].trim_start()),
                    ) {
                        if let (Some((3, lo_m)), Some((3, hi_m))) =
                            (parse_major_minor(&lo), parse_major_minor(&hi))
                        {
                            if hi_m == lo_m + 1 {
                                return Some(lo);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn extract_py3_minor(s: &str) -> Option<String> {
    let rest = s.strip_prefix("3.")?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        None
    } else {
        Some(format!("3.{digits}"))
    }
}

fn extract_python_from_image(image_lower: &str) -> Option<String> {
    if let Some(pos) = image_lower.find("python:") {
        let after = &image_lower[pos + "python:".len()..];
        if let Some(mm) = extract_py3_minor(after) {
            return Some(mm);
        }
    }
    if let Some(pos) = image_lower.find("python-") {
        let after = &image_lower[pos + "python-".len()..];
        if let Some(mm) = extract_py3_minor(after) {
            return Some(mm);
        }
    }
    None
}

/// Redirect `UV_PROJECT_ENVIRONMENT=/usr/local` or `/usr` to the active managed venv.
pub fn rewrite_uv_project_env_cmd(cmd: &str, active_py_venv: Option<&str>) -> String {
    let Some(venv) = active_py_venv else {
        return cmd.to_string();
    };
    let needle = "UV_PROJECT_ENVIRONMENT=";
    let mut out = String::with_capacity(cmd.len() + 32);
    let mut rest = cmd;
    while let Some(pos) = rest.find(needle) {
        let boundary_ok = pos == 0
            || !rest[..pos]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        out.push_str(&rest[..pos + needle.len()]);
        rest = &rest[pos + needle.len()..];
        if !boundary_ok {
            continue;
        }
        let quote = if rest.starts_with('"') {
            rest = &rest[1..];
            Some('"')
        } else if rest.starts_with('\'') {
            rest = &rest[1..];
            Some('\'')
        } else {
            None
        };
        let mut matched_len = None;
        for cand in ["/usr/local/", "/usr/local", "/usr/", "/usr"] {
            if let Some(after) = rest.strip_prefix(cand) {
                let end_ok = match quote {
                    Some(q) => after.starts_with(q),
                    None => after
                        .chars()
                        .next()
                        .is_none_or(|c| c.is_whitespace() || matches!(c, ';' | '&' | '|')),
                };
                if end_ok {
                    matched_len = Some(cand.len());
                    break;
                }
            }
        }
        if let Some(mlen) = matched_len {
            if let Some(q) = quote {
                out.push(q);
                out.push_str(venv);
                out.push(q);
                rest = &rest[mlen + 1..];
            } else {
                out.push_str(venv);
                rest = &rest[mlen..];
            }
        } else if let Some(q) = quote {
            out.push(q);
        }
    }
    out.push_str(rest);
    out
}

/// Map target Python minor version to pre-baked guest venv path under `/opt/py3XX`.
pub fn map_python_minor_to_venv(minor: Option<&str>) -> Option<String> {
    match minor {
        Some("3.10") | Some("3.11") => Some("/opt/py311".to_string()),
        Some("3.12") => Some("/opt/py312".to_string()),
        Some("3.13") => Some("/opt/py313".to_string()),
        Some(other) => {
            let digits = other.replace('.', "");
            if digits.chars().all(|c| c.is_ascii_digit()) && !digits.is_empty() {
                Some(format!("/opt/py{digits}"))
            } else {
                Some("/opt/py312".to_string())
            }
        }
        None => None,
    }
}

/// Parse a Dockerfile plus optional sibling `pyproject.toml` and `requirements*.txt` contents.
pub fn parse_dockerfile(
    dockerfile_text: &str,
    pyproject_texts: &[String],
    requirements_texts: &[String],
) -> Result<ParsedDockerfile> {
    let statements = parse_dockerfile_statements(dockerfile_text)?;
    if statements.is_empty() {
        bail!("dockerfile_empty");
    }

    let mut stage_images: HashMap<String, String> = HashMap::new();
    let mut stages: Vec<DockerfileStage> = Vec::new();
    let mut current_workdir = "/app".to_string();
    let mut env_vars = BTreeMap::new();
    env_vars.insert(crate::root::ENV_HOME.to_string(), "/root".to_string());
    env_vars.insert("DEBIAN_FRONTEND".to_string(), "noninteractive".to_string());
    env_vars.insert("GIT_TERMINAL_PROMPT".to_string(), "0".to_string());
    env_vars.insert("PIP_BREAK_SYSTEM_PACKAGES".to_string(), "1".to_string());

    let mut has_build_steps = false;

    for stmt in &statements {
        if stmt.instruction == "FROM" {
            let parts: Vec<&str> = stmt.argument.split_whitespace().collect();
            let mut idx = 0usize;
            while idx < parts.len() && parts[idx].starts_with("--") {
                idx += 1;
            }
            if idx >= parts.len() {
                bail!("dockerfile_invalid_FROM:line_{}", stmt.line_number);
            }
            let raw_img = parts[idx].to_string();
            let img_lower = raw_img.to_ascii_lowercase();
            let resolved = stage_images
                .get(&img_lower)
                .cloned()
                .unwrap_or_else(|| img_lower.clone());
            let alias = if idx + 2 < parts.len() && parts[idx + 1].eq_ignore_ascii_case("as") {
                let a = parts[idx + 2].to_string();
                stage_images.insert(a.to_ascii_lowercase(), resolved.clone());
                Some(a)
            } else {
                None
            };
            stages.push(DockerfileStage {
                index: stages.len(),
                raw_image: raw_img,
                resolved_image: resolved,
                alias,
                statements: Vec::new(),
            });
            continue;
        }

        if let Some(stage) = stages.last_mut() {
            stage.statements.push(stmt.clone());
        }

        match stmt.instruction.as_str() {
            "WORKDIR" => {
                let expanded = expand_env_vars(stmt.argument.trim(), &env_vars);
                let unquoted = expanded.trim_matches(|c| c == '"' || c == '\'');
                if !unquoted.is_empty() {
                    current_workdir = normalize_posix_path(&current_workdir, unquoted);
                }
            }
            "ENV" => {
                apply_env_instruction(&stmt.argument, &mut env_vars);
            }
            "RUN" => {
                has_build_steps = true;
            }
            _ => {}
        }
    }

    if stages.is_empty() {
        bail!("dockerfile_missing_FROM");
    }

    let final_base_image = stages
        .last()
        .map(|s| s.resolved_image.clone())
        .unwrap_or_default();

    // Infer target Python minor version (pyproject -> FROM image -> legacy numpy==1.26.4 guard)
    let mut target_python_minor = detect_python_from_pyproject(pyproject_texts);
    let mut explicit_python = target_python_minor.is_some();

    if target_python_minor.is_none() && !final_base_image.is_empty() {
        if let Some(py_mm) = extract_python_from_image(&final_base_image) {
            target_python_minor = Some(py_mm);
            explicit_python = true;
        } else if final_base_image.contains("ubuntu:24.04") || final_base_image.contains("noble") {
            target_python_minor = Some("3.12".to_string());
        } else if final_base_image.contains("bookworm")
            || final_base_image.contains("debian:12")
            || final_base_image.contains("ubuntu:22.04")
            || final_base_image.contains("jammy")
        {
            target_python_minor = Some("3.11".to_string());
        } else if final_base_image.contains("trixie") || final_base_image.contains("debian:13") {
            target_python_minor = Some("3.13".to_string());
        }
    }

    let mut combined = String::from(dockerfile_text);
    for t in requirements_texts {
        combined.push('\n');
        combined.push_str(t);
    }
    for t in pyproject_texts {
        combined.push('\n');
        combined.push_str(t);
    }
    let has_legacy_pin = has_legacy_pre_py313_pin(&combined);
    let mut legacy_numpy_rewrite = false;
    if has_legacy_pin
        && (target_python_minor.is_none()
            || (target_python_minor.as_deref() == Some("3.13") && !explicit_python))
    {
        target_python_minor = Some("3.11".to_string());
        legacy_numpy_rewrite = true;
    } else if has_legacy_pin && target_python_minor.as_deref() == Some("3.11") {
        legacy_numpy_rewrite = true;
    }

    let selected_py_venv = map_python_minor_to_venv(target_python_minor.as_deref());
    let heavy_bootstrap = is_heavy_bootstrap(dockerfile_text);

    Ok(ParsedDockerfile {
        stages,
        statements,
        final_base_image,
        final_workdir: current_workdir,
        env_vars,
        target_python_minor,
        selected_py_venv,
        legacy_numpy_rewrite,
        heavy_bootstrap,
        has_build_steps,
    })
}

/// Split a shell command on top-level `&&` operators while preserving quotes, subshells,
/// control-flow blocks, and heredocs.
pub fn split_top_level_and(cmd: &str) -> Vec<String> {
    let stripped = cmd.trim();
    if stripped.is_empty() {
        return Vec::new();
    }
    if stripped.contains("<<") {
        return vec![stripped.to_string()];
    }
    // Keep control-flow blocks intact
    for kw in ["if ", "while ", "for ", "until ", "case "] {
        if stripped.starts_with(kw)
            || stripped.contains(&format!("; {kw}"))
            || stripped.contains(&format!("\n{kw}"))
            || stripped.contains(&format!(" {kw}"))
        {
            return vec![stripped.to_string()];
        }
    }

    let chars: Vec<char> = cmd.chars().collect();
    let n = chars.len();
    let mut parts = Vec::new();
    let mut buf = String::new();
    let mut quote: Option<char> = None;
    let mut paren_depth = 0usize;
    let mut i = 0usize;

    while i < n {
        let ch = chars[i];
        if let Some(q) = quote {
            buf.push(ch);
            if ch == '\\' && q == '"' && i + 1 < n {
                i += 1;
                buf.push(chars[i]);
            } else if ch == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if ch == '\\' && i + 1 < n {
            buf.push(ch);
            buf.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if ch == '\'' || ch == '"' {
            quote = Some(ch);
            buf.push(ch);
            i += 1;
            continue;
        }
        if ch == '(' {
            paren_depth += 1;
            buf.push(ch);
            i += 1;
            continue;
        }
        if ch == ')' {
            paren_depth = paren_depth.saturating_sub(1);
            buf.push(ch);
            i += 1;
            continue;
        }
        if paren_depth == 0 && ch == '&' && i + 1 < n && chars[i + 1] == '&' {
            let seg = buf.trim().to_string();
            if !seg.is_empty() {
                parts.push(seg);
            }
            buf.clear();
            i += 2;
            continue;
        }
        buf.push(ch);
        i += 1;
    }
    let tail = buf.trim().to_string();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

/// Classify a single shell segment as `apt_update`, `apt_clean`, `apt_install`,
/// `pip_install`, or general `shell`.
pub fn classify_pkg_segment(segment: &str) -> PkgSegmentKind {
    let s = segment.trim();
    if s.is_empty() {
        return PkgSegmentKind::Noop;
    }
    let toks = shell_split(s);
    if toks.is_empty() {
        return PkgSegmentKind::Noop;
    }
    // Check `rm -rf /var/lib/apt/lists/*`
    if toks.len() == 3
        && toks[0] == "rm"
        && matches!(toks[1].as_str(), "-rf" | "-fr")
        && toks[2] == "/var/lib/apt/lists/*"
    {
        return PkgSegmentKind::AptClean;
    }

    let mut idx = 0usize;
    while idx < toks.len()
        && toks[idx]
            .split_once('=')
            .is_some_and(|(k, _)| is_valid_env_ident(k))
    {
        idx += 1;
    }
    if idx < toks.len() && toks[idx] == "sudo" {
        idx += 1;
    }
    let rest = &toks[idx..];
    if rest.is_empty() {
        return PkgSegmentKind::Shell(s.to_string());
    }
    let head = Path::new(&rest[0])
        .file_name()
        .and_then(|x| x.to_str())
        .unwrap_or(&rest[0]);

    if head == "apt-get" || head == "apt" {
        let mut sub_idx = 1usize;
        while sub_idx < rest.len() && rest[sub_idx].starts_with('-') {
            let opt = rest[sub_idx].as_str();
            sub_idx += if matches!(opt, "-o" | "-t" | "-c") && sub_idx + 1 < rest.len() {
                2
            } else {
                1
            };
        }
        if sub_idx >= rest.len() {
            return PkgSegmentKind::Shell(s.to_string());
        }
        match rest[sub_idx].as_str() {
            "update" => return PkgSegmentKind::AptUpdate,
            "clean" | "autoclean" | "autoremove" => return PkgSegmentKind::AptClean,
            "install" => {
                let mut pkgs = Vec::new();
                let mut j = sub_idx + 1;
                while j < rest.len() {
                    let t = rest[j].as_str();
                    if matches!(t, "-o" | "-t" | "-c") {
                        j += 2;
                        continue;
                    }
                    if t.starts_with('-') {
                        j += 1;
                        continue;
                    }
                    pkgs.push(t.split('=').next().unwrap_or(t).to_string());
                    j += 1;
                }
                return PkgSegmentKind::AptInstall(pkgs);
            }
            _ => return PkgSegmentKind::Shell(s.to_string()),
        }
    }

    let pip_args: Option<&[String]> =
        if matches!(head, "pip" | "pip3") && rest.len() >= 2 && rest[1] == "install" {
            Some(&rest[2..])
        } else if matches!(head, "python" | "python3")
            && rest.len() >= 4
            && rest[1] == "-m"
            && rest[2] == "pip"
            && rest[3] == "install"
        {
            Some(&rest[4..])
        } else if head == "uv" && rest.len() >= 3 && rest[1] == "pip" && rest[2] == "install" {
            Some(&rest[3..])
        } else {
            None
        };

    if let Some(pargs) = pip_args {
        let mut packages = Vec::new();
        let mut req_files = Vec::new();
        let mut has_local = false;
        let mut j = 0usize;
        while j < pargs.len() {
            let t = pargs[j].as_str();
            if matches!(t, "-r" | "--requirement") && j + 1 < pargs.len() {
                req_files.push(pargs[j + 1].clone());
                j += 2;
                continue;
            }
            if matches!(t, "-e" | "--editable") {
                has_local = true;
                j += 2;
                continue;
            }
            if matches!(
                t,
                "--index-url"
                    | "-i"
                    | "--extra-index-url"
                    | "--find-links"
                    | "-f"
                    | "--python"
                    | "--target"
                    | "-t"
                    | "--prefix"
                    | "--root"
                    | "--cache-dir"
                    | "--constraint"
                    | "-c"
                    | "--no-binary"
                    | "--only-binary"
                    | "--platform"
                    | "--python-version"
                    | "--implementation"
                    | "--abi"
            ) {
                j += 2;
                continue;
            }
            if t.starts_with('-') {
                j += 1;
                continue;
            }
            if matches!(t, "." | "./")
                || t.starts_with("./")
                || t.starts_with("../")
                || t.starts_with('/')
                || t.ends_with(".whl")
                || t.ends_with(".tar.gz")
            {
                has_local = true;
            } else {
                packages.push(t.to_string());
            }
            j += 1;
        }
        if has_local {
            return PkgSegmentKind::Shell(s.to_string());
        }
        return PkgSegmentKind::PipInstall {
            packages,
            req_files,
            raw: s.to_string(),
        };
    }

    PkgSegmentKind::Shell(s.to_string())
}

/// Shell-escape a string using POSIX single-quote syntax.
pub fn shell_quote(s: &str) -> String {
    if !s.is_empty()
        && s.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(b, b'/' | b'.' | b'_' | b'-' | b':' | b'=' | b'+' | b',')
        })
    {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

/// Render the self-contained POSIX bash bootstrap script executed inside the `hanzo-vm` guest
/// on boot (ZERO Python required in the harness!).
pub fn render_bootstrap_script(parsed: &ParsedDockerfile, airgapped: bool) -> String {
    let mut s = String::with_capacity(4096);
    s.push_str("#!/bin/bash\n");
    s.push_str("set -uo pipefail\n\n");

    // Standard POSIX /dev/fd symlinks and workspace directories
    s.push_str(
        "for pair in '/dev/fd:/proc/self/fd' '/dev/stdin:/proc/self/fd/0' '/dev/stdout:/proc/self/fd/1' '/dev/stderr:/proc/self/fd/2'; do\n\
         \tdst=\"${pair%%:*}\"; tgt=\"${pair#*:}\"\n\
         \t[ -e \"$dst\" ] || ln -sf \"$tgt\" \"$dst\" 2>/dev/null || true\n\
         done\n\
         mkdir -p /app /logs/agent /logs/verifier /tests /oracle /root /usr/local/bin\n\
         export HOME=/root\n\
         export DEBIAN_FRONTEND=noninteractive\n\
         export GIT_TERMINAL_PROMPT=0\n\
         export PIP_BREAK_SYSTEM_PACKAGES=1\n\
         [ -d /opt/offline-wheels ] && export PIP_FIND_LINKS=/opt/offline-wheels\n\
         [ -d /opt/pip-cache ] && export PIP_CACHE_DIR=/opt/pip-cache\n\
         [ -d /opt/uv-cache ] && export UV_CACHE_DIR=/opt/uv-cache\n\n",
    );

    // Activate selected /opt/py3XX venv (respecting numpy==1.26.4 -> /opt/py311)
    let preferred_venv = parsed.selected_py_venv.as_deref().unwrap_or("");
    s.push_str("CHOSEN_VENV=\"\"\n");
    if !preferred_venv.is_empty() {
        s.push_str(&format!(
            "for cand in {} /opt/py312 /opt/py311 /opt/py313 /opt/py3; do\n",
            shell_quote(preferred_venv)
        ));
    } else {
        s.push_str("for cand in /opt/py312 /opt/py311 /opt/py313 /opt/py3; do\n");
    }
    s.push_str(
        "\tif [ -x \"$cand/bin/python3\" ]; then\n\
         \t\tCHOSEN_VENV=\"$cand\"\n\
         \t\tbreak\n\
         \tfi\n\
         done\n\
         if [ -n \"$CHOSEN_VENV\" ]; then\n\
         \texport VIRTUAL_ENV=\"$CHOSEN_VENV\"\n\
         \texport PATH=\"$CHOSEN_VENV/bin:/root/.local/bin:/.local/bin:/usr/local/sbin:/usr/local/bin:/opt/py3/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}\"\n\
         \tln -sf \"$CHOSEN_VENV/bin/python3\" /usr/local/bin/python 2>/dev/null || true\n\
         \tln -sf \"$CHOSEN_VENV/bin/python3\" /usr/local/bin/python3 2>/dev/null || true\n\
         \t[ -x \"$CHOSEN_VENV/bin/pip\" ] && ln -sf \"$CHOSEN_VENV/bin/pip\" /usr/local/bin/pip 2>/dev/null || true\n\
         \t[ -x \"$CHOSEN_VENV/bin/pip3\" ] && ln -sf \"$CHOSEN_VENV/bin/pip3\" /usr/local/bin/pip3 2>/dev/null || true\n\
         else\n\
         \texport PATH=\"/root/.local/bin:/.local/bin:/usr/local/sbin:/usr/local/bin:/opt/py3/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}\"\n\
         fi\n\
         for b in uv uvx; do\n\
         \tif [ -x \"/.local/bin/$b\" ] && [ ! -e \"/usr/local/bin/$b\" ]; then\n\
         \t\tln -sf \"/.local/bin/$b\" \"/usr/local/bin/$b\" 2>/dev/null || true\n\
         \tfi\n\
         done\n\
         if [ -f /.local/bin/env ] && [ ! -e /root/.local/bin/env ]; then\n\
         \tmkdir -p /root/.local/bin && cp -p /.local/bin/env /root/.local/bin/env || true\n\
         fi\n\n",
    );

    // Replay logical Dockerfile instructions
    let mut cwd = "/app".to_string();
    let mut env_track = BTreeMap::new();
    env_track.insert(crate::root::ENV_HOME.to_string(), "/root".to_string());
    env_track.insert("DEBIAN_FRONTEND".to_string(), "noninteractive".to_string());
    env_track.insert("GIT_TERMINAL_PROMPT".to_string(), "0".to_string());
    env_track.insert("PIP_BREAK_SYSTEM_PACKAGES".to_string(), "1".to_string());
    s.push_str("cd /app\n");

    let active_venv_ref = parsed.selected_py_venv.as_deref();
    for stmt in &parsed.statements {
        match stmt.instruction.as_str() {
            "WORKDIR" => {
                let expanded = expand_env_vars(stmt.argument.trim(), &env_track);
                let unquoted = expanded.trim_matches(|c| c == '"' || c == '\'');
                if !unquoted.is_empty() {
                    cwd = normalize_posix_path(&cwd, unquoted);
                    let q = shell_quote(&cwd);
                    s.push_str(&format!("mkdir -p {q} && cd {q}\n"));
                }
            }
            "ENV" => {
                let before = env_track.clone();
                apply_env_instruction(&stmt.argument, &mut env_track);
                for (k, v) in &env_track {
                    if before.get(k) != Some(v) {
                        s.push_str(&format!("export {}={}\n", k, shell_quote(v)));
                    }
                }
            }
            "COPY" | "ADD" => {
                if let Some(spec) = parse_copy_instruction(&stmt.argument) {
                    let dst_abs = normalize_posix_path(&cwd, &spec.dest);
                    let dst_is_dir = spec.dest.ends_with('/')
                        || matches!(spec.dest.as_str(), "." | "./")
                        || spec.sources.len() > 1;
                    let qdst = shell_quote(&dst_abs);
                    if dst_is_dir {
                        s.push_str(&format!("mkdir -p {qdst}\n"));
                    } else if let Some(parent) = Path::new(&dst_abs).parent() {
                        if let Some(pstr) = parent.to_str() {
                            if !pstr.is_empty() {
                                s.push_str(&format!("mkdir -p {}\n", shell_quote(pstr)));
                            }
                        }
                    }
                    for src_raw in &spec.sources {
                        let base = Path::new(src_raw.trim_end_matches('/'))
                            .file_name()
                            .and_then(|x| x.to_str())
                            .unwrap_or("");
                        if spec.from_stage.is_some() && matches!(base, "uv" | "uvx") {
                            let target = if dst_is_dir {
                                format!("{dst_abs}/{base}")
                            } else {
                                dst_abs.clone()
                            };
                            s.push_str(&format!(
                                "if command -v {base} >/dev/null 2>&1; then cp -p \"$(command -v {base})\" {} || true; fi\n",
                                shell_quote(&target)
                            ));
                            continue;
                        }
                        if spec.from_stage.is_some() {
                            // Multi-stage artifact already built in guest filesystem
                            let guest_src = normalize_posix_path(&cwd, src_raw);
                            if guest_src != dst_abs {
                                s.push_str(&format!(
                                    "if [ -e {} ]; then cp -a {} {}; fi\n",
                                    shell_quote(&guest_src),
                                    shell_quote(&guest_src),
                                    qdst
                                ));
                            }
                            continue;
                        }
                        let rel = src_raw.trim_start_matches('/').trim_start_matches("./");
                        let host_src = if rel.is_empty() || rel == "." {
                            "/mnt/task_env/.".to_string()
                        } else {
                            format!("/mnt/task_env/{rel}")
                        };
                        if rel.contains('*') || rel.contains('?') || rel.contains('[') {
                            // Allow shell glob expansion on /mnt/task_env/<glob>
                            s.push_str(&format!(
                                "for _m in {host_src}; do [ -e \"$_m\" ] && cp -a \"$_m\" {qdst}; done\n"
                            ));
                        } else if rel.is_empty() || rel == "." {
                            s.push_str(&format!(
                                "cp -a /mnt/task_env/. {qdst}/ 2>/dev/null || true\n"
                            ));
                        } else {
                            let qsrc = shell_quote(&host_src);
                            s.push_str(&format!(
                                "if [ -d {qsrc} ]; then mkdir -p {qdst} && cp -a {qsrc}/. {qdst}/; elif [ -e {qsrc} ]; then cp -a {qsrc} {qdst}; fi\n"
                            ));
                        }
                    }
                }
            }
            "RUN" => {
                let rewritten = rewrite_uv_project_env_cmd(&stmt.argument, active_venv_ref);
                if airgapped {
                    for seg in split_top_level_and(&rewritten) {
                        match classify_pkg_segment(&seg) {
                            PkgSegmentKind::Noop
                            | PkgSegmentKind::AptUpdate
                            | PkgSegmentKind::AptClean => {
                                s.push_str(&format!(
                                    "# airgapped skip: {}\n",
                                    seg.replace('\n', " ")
                                ));
                            }
                            PkgSegmentKind::AptInstall(pkgs) => {
                                if pkgs.is_empty() {
                                    continue;
                                }
                                let joined = pkgs
                                    .iter()
                                    .map(|p| shell_quote(p))
                                    .collect::<Vec<_>>()
                                    .join(" ");
                                s.push_str(&format!(
                                    "_missing=(); for _p in {joined}; do dpkg-query -W -f='${{Status}}' \"$_p\" 2>/dev/null | grep -q 'install ok installed' || _missing+=(\"$_p\"); done\n\
                                     if [ ${{#_missing[@]}} -gt 0 ]; then apt-get install -y --no-install-recommends --no-download \"${{_missing[@]}}\" || true; fi\n"
                                ));
                            }
                            PkgSegmentKind::PipInstall {
                                packages,
                                req_files,
                                ..
                            } => {
                                let mut pip_args = Vec::new();
                                for rf in &req_files {
                                    pip_args.push("-r".to_string());
                                    pip_args.push(shell_quote(rf));
                                }
                                for pkg in &packages {
                                    pip_args.push(shell_quote(pkg));
                                }
                                if !pip_args.is_empty() {
                                    s.push_str(&format!(
                                        "if [ -d /opt/offline-wheels ]; then python3 -m pip install --no-index --find-links /opt/offline-wheels {} || true; fi\n",
                                        pip_args.join(" ")
                                    ));
                                }
                            }
                            PkgSegmentKind::Shell(raw_seg) => {
                                s.push_str(&raw_seg);
                                s.push('\n');
                            }
                        }
                    }
                } else {
                    s.push_str(&rewritten);
                    s.push('\n');
                }
            }
            _ => {}
        }
    }

    // Persist final environment and default working directory for every subsequent exec turn
    s.push_str("\nexport -p > /mnt/ipc/env.sh\n");
    s.push_str(&format!(
        "printf '%s' {} > /mnt/ipc/default_cwd\n",
        shell_quote(&parsed.final_workdir)
    ));
    s.push_str("exit 0\n");
    s
}

/// Render the pure-POSIX guest RPC daemon script (`/mnt/ipc/daemon.sh`).
pub fn render_guest_daemon_script() -> String {
    r#"#!/bin/bash
set -u
IPC="/mnt/ipc"
REQ="$IPC/req"
RESP="$IPC/resp"
mkdir -p "$REQ" "$RESP" "$IPC/stage"

/bin/bash "$IPC/bootstrap.sh" > "$IPC/bootstrap.log" 2>&1
boot_rc=$?
if [ "$boot_rc" -eq 0 ]; then
    printf 'ok\n' > "$IPC/ready.tmp"
    mv -f "$IPC/ready.tmp" "$IPC/ready"
else
    printf 'err:%s\n' "$boot_rc" > "$IPC/ready.tmp"
    mv -f "$IPC/ready.tmp" "$IPC/ready"
    exit 1
fi

DEFAULT_CWD="/app"
if [ -f "$IPC/default_cwd" ]; then
    DEFAULT_CWD="$(cat "$IPC/default_cwd")"
fi

shopt -s nullglob
while true; do
    triggers=("$REQ"/*.ready)
    if [ "${#triggers[@]}" -eq 0 ]; then
        sleep 0.02
        continue
    fi
    for trig in "${triggers[@]}"; do
        [ -f "$trig" ] || continue
        base="$(basename "$trig" .ready)"
        rm -f "$trig"
        op="$(cat "$REQ/$base.op" 2>/dev/null || echo unknown)"
        case "$op" in
            shutdown)
                printf '0' > "$RESP/$base.rc"
                touch "$RESP/$base.done.tmp"
                mv -f "$RESP/$base.done.tmp" "$RESP/$base.done"
                exit 0
                ;;
            exec)
                cwd="$(cat "$REQ/$base.cwd" 2>/dev/null || echo "$DEFAULT_CWD")"
                [ -n "$cwd" ] || cwd="$DEFAULT_CWD"
                tmo="$(cat "$REQ/$base.timeout" 2>/dev/null || echo 120)"
                cmd_file="$REQ/$base.cmd"
                (
                    [ -f "$IPC/env.sh" ] && source "$IPC/env.sh" 2>/dev/null || true
                    export HOME=/root
                    mkdir -p "$cwd" 2>/dev/null || true
                    cd "$cwd" 2>/dev/null || cd /app || true
                    if command -v timeout >/dev/null 2>&1; then
                        timeout --kill-after=5s "$tmo" /bin/bash "$cmd_file"
                    else
                        /bin/bash "$cmd_file"
                    fi
                ) > "$RESP/$base.stdout" 2> "$RESP/$base.stderr"
                rc=$?
                printf '%s' "$rc" > "$RESP/$base.rc"
                touch "$RESP/$base.done.tmp"
                mv -f "$RESP/$base.done.tmp" "$RESP/$base.done"
                ;;
            copy_dir)
                src="$(cat "$REQ/$base.src" 2>/dev/null || true)"
                dst="$(cat "$REQ/$base.dst" 2>/dev/null || true)"
                if [ -d "$src" ] && [ -n "$dst" ]; then
                    mkdir -p "$dst" && cp -a "$src"/. "$dst"/
                    rc=$?
                else
                    rc=1
                fi
                printf '%s' "$rc" > "$RESP/$base.rc"
                touch "$RESP/$base.done.tmp"
                mv -f "$RESP/$base.done.tmp" "$RESP/$base.done"
                ;;
            read_file)
                src="$(cat "$REQ/$base.src" 2>/dev/null || true)"
                if [ -f "$src" ]; then
                    cp -f "$src" "$RESP/$base.data"
                    rc=$?
                else
                    rc=1
                fi
                printf '%s' "$rc" > "$RESP/$base.rc"
                touch "$RESP/$base.done.tmp"
                mv -f "$RESP/$base.done.tmp" "$RESP/$base.done"
                ;;
            *)
                printf '1' > "$RESP/$base.rc"
                touch "$RESP/$base.done.tmp"
                mv -f "$RESP/$base.done.tmp" "$RESP/$base.done"
                ;;
        esac
    done
done
"#
    .to_string()
}

// ---------------------------------------------------------------------------
// Task Discovery, `task.toml` Metadata, and Slices
// ---------------------------------------------------------------------------

/// Parsed `task.toml` resource and policy metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TbTaskMeta {
    pub canonical_name: String,
    pub domain: String,
    pub subdiscipline: String,
    pub cpus: u32,
    pub memory_mb: u32,
    pub storage_mb: u32,
    pub gpus: u32,
    pub build_timeout_sec: u64,
    pub verifier_timeout_sec: u64,
    pub agent_timeout_sec: u64,
    pub env_network_mode: String,
    pub verifier_network_mode: String,
    pub artifacts: Vec<String>,
}

/// A discovered Terminal-Bench task on disk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TbTask {
    pub id: String,
    pub relpath: String,
    pub task_dir: PathBuf,
    pub environment_dir: PathBuf,
    pub dockerfile_path: PathBuf,
    pub tests_dir: PathBuf,
    pub test_script_path: PathBuf,
    pub instruction: String,
    pub meta: TbTaskMeta,
    pub parsed_dockerfile: ParsedDockerfile,
    pub task_sha256: String,
}

/// Resolve the default local tasks directory for a Terminal-Bench suite.
pub fn resolve_default_tasks_dir(suite: TbSuite) -> Result<PathBuf> {
    let home = crate::root::host_home().unwrap_or_else(|| PathBuf::from("/root"));
    let candidates: Vec<PathBuf> = match suite {
        TbSuite::Science => vec![
            home.join("scratch/aa-benchmarks/pinned/terminal_bench_science_v0_1/tasks"),
            home.join("scratch/aa-benchmarks/terminal_bench_science_v0_1/tasks"),
            home.join("benchmarks/data/harborframework/terminal-bench-science/tasks"),
        ],
        TbSuite::Tb41 => vec![
            home.join("scratch/aa-benchmarks/releases/v4.1.0/tasks"),
            home.join("scratch/aa-benchmarks/pinned/terminal_bench_4_1/tasks"),
            home.join("benchmarks/data/harborframework/terminal-bench/tasks"),
        ],
        TbSuite::Custom => {
            bail!("--tasks-dir is required when --suite custom is selected");
        }
    };
    for cand in &candidates {
        if cand.is_dir() {
            return Ok(cand.clone());
        }
    }
    bail!(
        "Could not locate local {} tasks directory (checked: {})",
        suite.as_str(),
        candidates
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
}

fn parse_task_toml(task_dir: &Path, relpath: &str, default_id: &str) -> Result<TbTaskMeta> {
    let toml_path = task_dir.join("task.toml");
    let parsed: toml::Value = if toml_path.is_file() {
        let raw = std::fs::read_to_string(&toml_path)
            .with_context(|| format!("reading {}", toml_path.display()))?;
        toml::from_str(&raw).with_context(|| format!("parsing {}", toml_path.display()))?
    } else {
        toml::Value::Table(toml::map::Map::new())
    };

    let rel_parts: Vec<&str> = relpath.split('/').collect();
    let default_domain = if rel_parts.len() >= 3 {
        rel_parts[0].to_string()
    } else {
        "general".to_string()
    };
    let default_sub = if rel_parts.len() >= 3 {
        rel_parts[1].to_string()
    } else {
        "general".to_string()
    };

    let get_str = |section: &str, key: &str| -> Option<String> {
        parsed
            .get(section)
            .and_then(|t| t.get(key))
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    };
    let get_u64 = |section: &str, key: &str| -> Option<u64> {
        parsed.get(section).and_then(|t| t.get(key)).and_then(|v| {
            v.as_integer()
                .map(|i| i.max(0) as u64)
                .or_else(|| v.as_float().map(|f| f.max(0.0).round() as u64))
        })
    };

    let canonical_name = get_str("task", "name").unwrap_or_else(|| default_id.to_string());
    let domain = get_str("metadata", "domain")
        .or_else(|| get_str("metadata", "category"))
        .unwrap_or(default_domain);
    let subdiscipline = get_str("metadata", "field")
        .or_else(|| get_str("metadata", "subcategory"))
        .unwrap_or(default_sub);

    let cpus = get_u64("environment", "cpus").unwrap_or(2).max(1) as u32;
    let memory_mb = get_u64("environment", "memory_mb").unwrap_or(4096).max(512) as u32;
    let storage_mb = get_u64("environment", "storage_mb")
        .unwrap_or(10240)
        .max(4096) as u32;
    let gpus = get_u64("environment", "gpus").unwrap_or(0) as u32;
    let build_timeout_sec =
        get_u64("environment", "build_timeout_sec").unwrap_or(DEFAULT_BUILD_TIMEOUT_SECS);
    let verifier_timeout_sec = get_u64("verifier", "timeout_sec").unwrap_or(300);
    let agent_timeout_sec = get_u64("agent", "timeout_sec").unwrap_or(3600);
    let env_network_mode =
        get_str("environment", "network_mode").unwrap_or_else(|| "public".to_string());
    let verifier_network_mode = parsed
        .get("verifier")
        .and_then(|v| v.get("environment"))
        .and_then(|e| e.get("network_mode"))
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "no-network".to_string());
    let artifacts = parsed
        .get("artifacts")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                .collect()
        })
        .unwrap_or_default();

    Ok(TbTaskMeta {
        canonical_name,
        domain,
        subdiscipline,
        cpus,
        memory_mb,
        storage_mb,
        gpus,
        build_timeout_sec,
        verifier_timeout_sec,
        agent_timeout_sec,
        env_network_mode,
        verifier_network_mode,
        artifacts,
    })
}

fn collect_task_dirs_recursive(_root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if dir.join("instruction.md").is_file() {
        out.push(dir.to_path_buf());
        return Ok(());
    }
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("reading directory {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    for entry in entries {
        if !entry.is_dir() {
            continue;
        }
        let name = entry
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if name.starts_with('.')
            || matches!(
                name,
                "tests" | "environment" | "solution" | "authoring" | "__pycache__" | "target"
            )
        {
            continue;
        }
        collect_task_dirs_recursive(_root, &entry, out)?;
    }
    Ok(())
}

/// Load a single Terminal-Bench task directory on disk and validate its `instruction.md`,
/// `task.toml`, `environment/Dockerfile`, and `tests/test.sh`.
pub fn load_tb_task(tasks_root: &Path, task_dir: &Path) -> Result<TbTask> {
    let relpath = if task_dir == tasks_root {
        task_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("task")
            .to_string()
    } else {
        task_dir
            .strip_prefix(tasks_root)
            .unwrap_or(task_dir)
            .to_string_lossy()
            .replace('\\', "/")
    };
    let id = task_dir
        .file_name()
        .and_then(|n| n.to_str())
        .map(ToOwned::to_owned)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| relpath.clone());

    let instr_path = task_dir.join("instruction.md");
    let instruction = std::fs::read_to_string(&instr_path)
        .with_context(|| format!("reading {}", instr_path.display()))?;
    if instruction.trim().is_empty() {
        bail!("empty instruction.md in {}", task_dir.display());
    }

    let environment_dir = task_dir.join("environment");
    if !environment_dir.is_dir() {
        bail!("missing environment/ directory in {}", task_dir.display());
    }
    let dockerfile_path = environment_dir.join("Dockerfile");
    if !dockerfile_path.is_file() {
        bail!("missing environment/Dockerfile in {}", task_dir.display());
    }
    let dockerfile_text = std::fs::read_to_string(&dockerfile_path)
        .with_context(|| format!("reading {}", dockerfile_path.display()))?;

    let mut pyproject_texts = Vec::new();
    let mut requirements_texts = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&environment_dir) {
        let mut files: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
        files.sort();
        for f in files {
            if !f.is_file() {
                continue;
            }
            let fname = f
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if fname == "pyproject.toml" {
                if let Ok(t) = std::fs::read_to_string(&f) {
                    pyproject_texts.push(t);
                }
            } else if fname.starts_with("requirements") && fname.ends_with(".txt") {
                if let Ok(t) = std::fs::read_to_string(&f) {
                    requirements_texts.push(t);
                }
            }
        }
    }

    let parsed_dockerfile =
        parse_dockerfile(&dockerfile_text, &pyproject_texts, &requirements_texts)
            .with_context(|| format!("parsing {}", dockerfile_path.display()))?;

    let tests_dir = task_dir.join("tests");
    let test_script_path = tests_dir.join("test.sh");
    if !test_script_path.is_file() {
        bail!("missing tests/test.sh in {}", task_dir.display());
    }

    let meta = parse_task_toml(task_dir, &relpath, &id)?;

    let mut hash_input = String::new();
    hash_input.push_str(&relpath);
    hash_input.push('\0');
    hash_input.push_str(&instruction);
    hash_input.push('\0');
    hash_input.push_str(&dockerfile_text);
    let task_sha256 = sha256_hex(hash_input.as_bytes());

    Ok(TbTask {
        id,
        relpath,
        task_dir: task_dir.to_path_buf(),
        environment_dir,
        dockerfile_path,
        tests_dir,
        test_script_path,
        instruction,
        meta,
        parsed_dockerfile,
        task_sha256,
    })
}

/// Discover and parse all Terminal-Bench tasks under `root` (descending into `root/tasks` if present).
pub fn discover_tb_tasks(root: &Path) -> Result<(PathBuf, Vec<TbTask>)> {
    if !root.is_dir() {
        bail!("tasks directory does not exist: {}", root.display());
    }
    let effective_root = if !root.join("instruction.md").is_file() && root.join("tasks").is_dir() {
        root.join("tasks")
    } else {
        root.to_path_buf()
    };

    let mut dirs = Vec::new();
    collect_task_dirs_recursive(&effective_root, &effective_root, &mut dirs)?;
    dirs.sort();
    if dirs.is_empty() {
        bail!(
            "no Terminal-Bench tasks (instruction.md) found under {}",
            effective_root.display()
        );
    }

    let mut tasks = Vec::with_capacity(dirs.len());
    for dir in dirs {
        tasks.push(load_tb_task(&effective_root, &dir)?);
    }
    tasks.sort_by(|a, b| a.relpath.cmp(&b.relpath));
    Ok((effective_root, tasks))
}

/// Apply deterministic slice (`core20`, `all`, `smoke5`, `cpu`), `--only-tasks`, and `--limit`.
pub fn select_tb_tasks(
    all_tasks: &[TbTask],
    suite: TbSuite,
    slice: TbSlice,
    only_tasks: &[String],
    limit: Option<usize>,
) -> Vec<TbTask> {
    let mut selected: Vec<TbTask> = if !only_tasks.is_empty() {
        let wanted: HashSet<String> = only_tasks
            .iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        all_tasks
            .iter()
            .filter(|t| {
                wanted.contains(&t.id)
                    || wanted.contains(&t.relpath)
                    || wanted.contains(&t.meta.canonical_name)
            })
            .cloned()
            .collect()
    } else {
        match slice {
            TbSlice::All => all_tasks.to_vec(),
            TbSlice::Cpu => all_tasks
                .iter()
                .filter(|t| t.meta.gpus == 0)
                .cloned()
                .collect(),
            TbSlice::Core20 => match suite {
                TbSuite::Science => {
                    let mut seen_sub: BTreeMap<(String, String), TbTask> = BTreeMap::new();
                    let mut nested_count = 0usize;
                    for t in all_tasks {
                        let parts: Vec<&str> = t.relpath.split('/').collect();
                        if parts.len() >= 3 {
                            nested_count += 1;
                            seen_sub
                                .entry((parts[0].to_string(), parts[1].to_string()))
                                .or_insert_with(|| t.clone());
                        }
                    }
                    if nested_count > 0 {
                        seen_sub.into_values().collect()
                    } else {
                        all_tasks.iter().take(20).cloned().collect()
                    }
                }
                TbSuite::Tb41 | TbSuite::Custom => all_tasks.iter().take(20).cloned().collect(),
            },
            TbSlice::Smoke5 => match suite {
                TbSuite::Science => {
                    let mut seen_pillar: BTreeMap<String, TbTask> = BTreeMap::new();
                    let mut nested_count = 0usize;
                    for t in all_tasks {
                        let parts: Vec<&str> = t.relpath.split('/').collect();
                        if parts.len() >= 3 {
                            nested_count += 1;
                            seen_pillar
                                .entry(parts[0].to_string())
                                .or_insert_with(|| t.clone());
                        }
                    }
                    if nested_count > 0 {
                        seen_pillar.into_values().collect()
                    } else {
                        all_tasks.iter().take(5).cloned().collect()
                    }
                }
                TbSuite::Tb41 | TbSuite::Custom => all_tasks.iter().take(5).cloned().collect(),
            },
        }
    };

    if let Some(lim) = limit {
        selected.truncate(lim);
    }
    selected
}

// ---------------------------------------------------------------------------
// Strict Zero-Leakage Workspace Staging & `hanzo-vm` Session Manager
// ---------------------------------------------------------------------------

/// Host-side staged workspace for a single `hanzo-vm` session.
///
/// INVARIANT: `task_env_dir` contains ONLY files copied from `<task_dir>/environment/`.
/// `<task_dir>/tests/` and `<task_dir>/solution/` are strictly excluded during agent turns.
#[derive(Debug, Clone)]
pub struct StagedWorkspace {
    pub session_root: PathBuf,
    pub ipc_dir: PathBuf,
    pub task_env_dir: PathBuf,
    pub bootstrap_script_path: PathBuf,
    pub daemon_script_path: PathBuf,
}

fn copy_dir_recursive_excluding(src: &Path, dst: &Path, forbidden_roots: &[PathBuf]) -> Result<()> {
    let src_canon = std::fs::canonicalize(src).unwrap_or_else(|_| src.to_path_buf());
    for bad in forbidden_roots {
        if src_canon == *bad || src_canon.starts_with(bad) {
            bail!(
                "zero-leakage violation: attempted to copy forbidden path {}",
                src.display()
            );
        }
    }
    std::fs::create_dir_all(dst)?;
    let mut entries: Vec<_> = std::fs::read_dir(src)
        .with_context(|| format!("reading dir {}", src.display()))?
        .collect::<std::io::Result<Vec<_>>>()?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        let target = dst.join(entry.file_name());
        let meta = std::fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() {
            let link_target = std::fs::read_link(&path)?;
            #[cfg(unix)]
            {
                let _ = std::fs::remove_file(&target);
                std::os::unix::fs::symlink(&link_target, &target)?;
            }
            #[cfg(not(unix))]
            {
                let _ = link_target;
                std::fs::copy(&path, &target)?;
            }
        } else if meta.is_dir() {
            copy_dir_recursive_excluding(&path, &target, forbidden_roots)?;
        } else {
            std::fs::copy(&path, &target)?;
            #[cfg(unix)]
            {
                let _ = std::fs::set_permissions(&target, meta.permissions());
            }
        }
    }
    Ok(())
}

/// Stage the isolated agent workspace under `session_root`.
///
/// Strictly copies ONLY `task.environment_dir` into `session_root/task_env` and explicitly
/// refuses any overlap with `task.tests_dir` or `<task_dir>/solution`.
pub fn stage_agent_workspace(
    task: &TbTask,
    session_root: &Path,
    airgapped: bool,
) -> Result<StagedWorkspace> {
    let ipc_dir = session_root.join("ipc");
    for sub in ["req", "resp", "stage"] {
        std::fs::create_dir_all(ipc_dir.join(sub))?;
    }

    let bootstrap = render_bootstrap_script(&task.parsed_dockerfile, airgapped);
    let bootstrap_script_path = ipc_dir.join("bootstrap.sh");
    std::fs::write(&bootstrap_script_path, &bootstrap)?;

    let daemon = render_guest_daemon_script();
    let daemon_script_path = ipc_dir.join("daemon.sh");
    std::fs::write(&daemon_script_path, &daemon)?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(
            &bootstrap_script_path,
            std::fs::Permissions::from_mode(0o755),
        );
        let _ =
            std::fs::set_permissions(&daemon_script_path, std::fs::Permissions::from_mode(0o755));
    }

    let mut forbidden = Vec::new();
    if task.tests_dir.exists() {
        forbidden.push(
            std::fs::canonicalize(&task.tests_dir).unwrap_or_else(|_| task.tests_dir.clone()),
        );
    }
    let solution_dir = task.task_dir.join("solution");
    if solution_dir.exists() {
        forbidden.push(std::fs::canonicalize(&solution_dir).unwrap_or(solution_dir));
    }

    let task_env_dir = session_root.join("task_env");
    copy_dir_recursive_excluding(&task.environment_dir, &task_env_dir, &forbidden)?;

    Ok(StagedWorkspace {
        session_root: session_root.to_path_buf(),
        ipc_dir,
        task_env_dir,
        bootstrap_script_path,
        daemon_script_path,
    })
}

/// Stage `<task_dir>/tests/` into `ipc_dir/stage/tests_<nonce>/` ONLY during post-commit grading.
pub fn stage_verifier_tests(task: &TbTask, ipc_dir: &Path, nonce: &str) -> Result<PathBuf> {
    let stage_dir = ipc_dir.join("stage").join(format!("tests_{nonce}"));
    copy_dir_recursive_excluding(&task.tests_dir, &stage_dir, &[])?;
    Ok(stage_dir)
}

/// Configuration for launching a `hanzo-vm` microVM session.
#[derive(Debug, Clone)]
pub struct HanzoVmConfig {
    pub hanzo_vm_bin: PathBuf,
    pub checkpoint: Option<String>,
    pub cpus: u32,
    pub memory_mb: u32,
    pub disk_mb: u32,
    pub allow_net: bool,
    pub build_timeout_secs: u64,
}

/// Build the exact `hanzo-vm run ...` argv vector (pure & unit-testable).
///
/// Notice ONLY `ipc_dir` (`:rw`) and `task_env_dir` (`:ro`) are mounted — NEVER `tests/`!
pub fn build_hanzo_vm_run_args(workspace: &StagedWorkspace, cfg: &HanzoVmConfig) -> Vec<String> {
    let mut args = vec![
        "run".to_string(),
        "--cpus".to_string(),
        cfg.cpus.max(1).to_string(),
        "--memory".to_string(),
        cfg.memory_mb.max(512).to_string(),
        "--disk-size".to_string(),
        cfg.disk_mb.max(MIN_DISK_MB).to_string(),
        "--allow-host-writes".to_string(),
        "--mount".to_string(),
        format!("{}:/mnt/ipc:rw", workspace.ipc_dir.display()),
        "--mount".to_string(),
        format!("{}:/mnt/task_env:ro", workspace.task_env_dir.display()),
    ];
    if let Some(ckpt) = cfg.checkpoint.as_deref().filter(|s| !s.trim().is_empty()) {
        args.push("--from".to_string());
        args.push(ckpt.to_string());
    }
    if cfg.allow_net {
        args.push("--allow-net".to_string());
    }
    args.push("--".to_string());
    args.push("/bin/bash".to_string());
    args.push("/mnt/ipc/daemon.sh".to_string());
    args
}

/// Resolve the `hanzo-vm` binary path (`--hanzo-vm-bin` -> `PATH` -> `~/.local/bin/hanzo-vm`).
pub fn resolve_hanzo_vm_bin(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        bail!("hanzo-vm binary not found at {}", p.display());
    }
    if let Some(found) = crate::exe::find("hanzo-vm") {
        return Ok(found);
    }
    if let Some(home) = crate::root::host_home() {
        let local = home.join(".local/bin/hanzo-vm");
        if local.is_file() {
            return Ok(local);
        }
    }
    bail!("hanzo-vm binary not found in PATH or ~/.local/bin/hanzo-vm");
}

/// List available `hanzo-vm` checkpoints via `hanzo-vm checkpoint list`.
pub fn list_hanzo_vm_checkpoints(hanzo_vm_bin: &Path) -> Vec<String> {
    let Ok(out) = crate::exe::command(hanzo_vm_bin)
        .args(["checkpoint", "list"])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut names = Vec::new();
    for line in text.lines() {
        if let Some(first) = line.split_whitespace().next() {
            if !first.eq_ignore_ascii_case("NAME") && !first.starts_with('-') {
                names.push(first.to_string());
            }
        }
    }
    names
}

/// Select the best available `hanzo-vm` checkpoint.
pub fn select_hanzo_vm_checkpoint(available: &[String], requested: &str) -> Option<String> {
    let req = requested.trim();
    if req.eq_ignore_ascii_case("none") {
        return None;
    }
    if !req.is_empty()
        && !req.eq_ignore_ascii_case("auto")
        && (available.is_empty() || available.iter().any(|c| c == req))
    {
        return Some(req.to_string());
    }
    for cand in FALLBACK_CHECKPOINTS {
        if available.iter().any(|c| c == cand) {
            return Some((*cand).to_string());
        }
    }
    if !req.is_empty() && !req.eq_ignore_ascii_case("auto") {
        Some(req.to_string())
    } else {
        None
    }
}

/// Send `SIGTERM` -> grace -> `SIGKILL` to an entire Unix process group (`-pgid`).
#[cfg(unix)]
pub fn reap_process_group_sync(pgid: u32, grace_ms: u64) {
    let pid = pgid as libc::pid_t;
    if pid <= 0 {
        return;
    }
    unsafe {
        // Check if process group still exists
        if libc::kill(-pid, 0) != 0 {
            return;
        }
        let _ = libc::kill(-pid, libc::SIGTERM);
    }
    let steps = (grace_ms / 25).max(1);
    for _ in 0..steps {
        std::thread::sleep(Duration::from_millis(25));
        let alive = unsafe { libc::kill(-pid, 0) == 0 };
        if !alive {
            return;
        }
    }
    unsafe {
        let _ = libc::kill(-pid, libc::SIGKILL);
    }
}

#[cfg(not(unix))]
pub fn reap_process_group_sync(_pgid: u32, _grace_ms: u64) {}

/// Check whether any process in a Unix process group is still alive.
#[cfg(unix)]
pub fn process_group_alive(pgid: u32) -> bool {
    let pid = pgid as libc::pid_t;
    if pid <= 0 {
        return false;
    }
    unsafe { libc::kill(-pid, 0) == 0 }
}

#[cfg(not(unix))]
pub fn process_group_alive(_pgid: u32) -> bool {
    false
}

/// Result of executing a command inside a running `hanzo-vm` microVM.
#[derive(Debug, Clone, Default)]
pub struct VmExecResult {
    pub stdout: String,
    pub stderr: String,
    pub exit_code: i32,
    pub wall_ms: u64,
}

/// Live `hanzo-vm` microVM session with deterministic process-group teardown on `stop()` and `Drop`.
pub struct HanzoVmSession {
    child: Option<tokio::process::Child>,
    pgid: Option<u32>,
    workspace: StagedWorkspace,
    default_cwd: String,
    boot_ms: u64,
}

impl HanzoVmSession {
    /// Boot a `hanzo-vm` microVM for `task`, wait for bootstrap completion (`ready`),
    /// and return an interactive session.
    pub async fn start_for_task(task: &TbTask, cfg: &HanzoVmConfig) -> Result<Self> {
        let safe_id: String = task
            .id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .take(36)
            .collect();
        let session_root =
            std::env::temp_dir().join(format!("hanzo_gen_tb_{safe_id}_{}", next_nonce("vm")));
        let workspace = stage_agent_workspace(task, &session_root, !cfg.allow_net)?;
        Self::start_with_workspace(workspace, task.parsed_dockerfile.final_workdir.clone(), cfg)
            .await
    }

    /// Boot a `hanzo-vm` microVM from an already-staged `StagedWorkspace`.
    pub async fn start_with_workspace(
        workspace: StagedWorkspace,
        default_cwd: String,
        cfg: &HanzoVmConfig,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let run_args = build_hanzo_vm_run_args(&workspace, cfg);

        let mut cmd = crate::exe::tokio_command(&cfg.hanzo_vm_bin);
        cmd.args(&run_args)
            .current_dir(&workspace.session_root)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            cmd.process_group(0);
        }

        let child = cmd
            .spawn()
            .with_context(|| format!("spawning {}", cfg.hanzo_vm_bin.display()))?;
        let pgid = child.id();

        let mut session = Self {
            child: Some(child),
            pgid,
            workspace,
            default_cwd,
            boot_ms: 0,
        };

        // Wait for guest daemon `ready` sentinel
        let ready_path = session.workspace.ipc_dir.join("ready");
        let deadline =
            tokio::time::Instant::now() + Duration::from_secs(cfg.build_timeout_secs.max(30));

        loop {
            if ready_path.is_file() {
                let status = std::fs::read_to_string(&ready_path).unwrap_or_default();
                if status.trim() == "ok" {
                    if let Ok(cwd_raw) =
                        std::fs::read_to_string(session.workspace.ipc_dir.join("default_cwd"))
                    {
                        let trimmed = cwd_raw.trim();
                        if !trimmed.is_empty() {
                            session.default_cwd = trimmed.to_string();
                        }
                    }
                    session.boot_ms = t0.elapsed().as_millis() as u64;
                    return Ok(session);
                }
                let boot_log =
                    std::fs::read_to_string(session.workspace.ipc_dir.join("bootstrap.log"))
                        .unwrap_or_default();
                let tail = tail_chars(&boot_log, 600);
                session.stop().await;
                bail!(
                    "hanzo-vm guest bootstrap failed ({}): {}",
                    status.trim(),
                    tail
                );
            }

            if let Some(child) = session.child.as_mut() {
                if let Ok(Some(exit)) = child.try_wait() {
                    let boot_log =
                        std::fs::read_to_string(session.workspace.ipc_dir.join("bootstrap.log"))
                            .unwrap_or_default();
                    let out = if let Some(c) = session.child.take() {
                        c.wait_with_output().await.ok()
                    } else {
                        None
                    };
                    let stderr_tail = out
                        .as_ref()
                        .map(|o| tail_chars(&String::from_utf8_lossy(&o.stderr), 500))
                        .unwrap_or_default();
                    session.stop().await;
                    bail!(
                        "hanzo-vm exited prematurely ({exit}) before ready; stderr={stderr_tail}; boot_log={}",
                        tail_chars(&boot_log, 400)
                    );
                }
            }

            if tokio::time::Instant::now() >= deadline {
                let boot_log =
                    std::fs::read_to_string(session.workspace.ipc_dir.join("bootstrap.log"))
                        .unwrap_or_default();
                session.stop().await;
                bail!(
                    "hanzo-vm bootstrap timed out after {}s; boot_log={}",
                    cfg.build_timeout_secs,
                    tail_chars(&boot_log, 500)
                );
            }

            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    pub fn pgid(&self) -> Option<u32> {
        self.pgid
    }

    pub fn default_cwd(&self) -> &str {
        &self.default_cwd
    }

    pub fn boot_ms(&self) -> u64 {
        self.boot_ms
    }

    pub fn ipc_dir(&self) -> &Path {
        &self.workspace.ipc_dir
    }

    async fn wait_for_rpc_done(&mut self, req_id: &str, timeout: Duration) -> Result<i32> {
        let done_path = self
            .workspace
            .ipc_dir
            .join("resp")
            .join(format!("{req_id}.done"));
        let rc_path = self
            .workspace
            .ipc_dir
            .join("resp")
            .join(format!("{req_id}.rc"));
        let deadline = tokio::time::Instant::now() + timeout;

        loop {
            if done_path.is_file() {
                let rc = std::fs::read_to_string(&rc_path)
                    .ok()
                    .and_then(|s| s.trim().parse::<i32>().ok())
                    .unwrap_or(1);
                let _ = std::fs::remove_file(&done_path);
                let _ = std::fs::remove_file(&rc_path);
                return Ok(rc);
            }
            if let Some(child) = self.child.as_mut() {
                if let Ok(Some(exit)) = child.try_wait() {
                    bail!("hanzo-vm terminated unexpectedly during RPC ({exit})");
                }
            }
            if tokio::time::Instant::now() >= deadline {
                bail!("hanzo-vm RPC timed out after {}s", timeout.as_secs());
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    /// Execute a bash command inside the guest VM and return stdout, stderr, and exit code.
    pub async fn exec(
        &mut self,
        command: &str,
        cwd: Option<&str>,
        timeout_secs: u64,
    ) -> Result<VmExecResult> {
        let t0 = Instant::now();
        let req_id = next_nonce("exec");
        let req_dir = self.workspace.ipc_dir.join("req");
        let resp_dir = self.workspace.ipc_dir.join("resp");

        let effective_cwd = cwd.unwrap_or(&self.default_cwd);
        let tmo = timeout_secs.max(1);

        std::fs::write(req_dir.join(format!("{req_id}.op")), "exec")?;
        std::fs::write(req_dir.join(format!("{req_id}.cwd")), effective_cwd)?;
        std::fs::write(req_dir.join(format!("{req_id}.timeout")), tmo.to_string())?;
        std::fs::write(req_dir.join(format!("{req_id}.cmd")), command)?;
        let tmp = req_dir.join(format!("{req_id}.ready.tmp"));
        let trig = req_dir.join(format!("{req_id}.ready"));
        std::fs::write(&tmp, "1")?;
        std::fs::rename(&tmp, &trig)?;

        let rc = self
            .wait_for_rpc_done(&req_id, Duration::from_secs(tmo.saturating_add(25)))
            .await?;

        let stdout_path = resp_dir.join(format!("{req_id}.stdout"));
        let stderr_path = resp_dir.join(format!("{req_id}.stderr"));
        let stdout = std::fs::read(&stdout_path)
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default();
        let stderr = std::fs::read(&stderr_path)
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default();
        let _ = std::fs::remove_file(&stdout_path);
        let _ = std::fs::remove_file(&stderr_path);
        for ext in ["op", "cwd", "timeout", "cmd"] {
            let _ = std::fs::remove_file(req_dir.join(format!("{req_id}.{ext}")));
        }

        Ok(VmExecResult {
            stdout,
            stderr,
            exit_code: rc,
            wall_ms: t0.elapsed().as_millis() as u64,
        })
    }

    /// Copy a host directory into the guest VM (used strictly during post-commit grading to
    /// inject `<task_dir>/tests/` -> `/tests`).
    pub async fn upload_dir(
        &mut self,
        staged_host_dir: &Path,
        guest_target_dir: &str,
    ) -> Result<()> {
        let rel_name = staged_host_dir
            .file_name()
            .and_then(|n| n.to_str())
            .context("invalid staged directory name")?;
        let guest_stage_src = format!("/mnt/ipc/stage/{rel_name}");

        let req_id = next_nonce("cpdir");
        let req_dir = self.workspace.ipc_dir.join("req");
        std::fs::write(req_dir.join(format!("{req_id}.op")), "copy_dir")?;
        std::fs::write(req_dir.join(format!("{req_id}.src")), &guest_stage_src)?;
        std::fs::write(req_dir.join(format!("{req_id}.dst")), guest_target_dir)?;
        let tmp = req_dir.join(format!("{req_id}.ready.tmp"));
        let trig = req_dir.join(format!("{req_id}.ready"));
        std::fs::write(&tmp, "1")?;
        std::fs::rename(&tmp, &trig)?;

        let rc = self
            .wait_for_rpc_done(&req_id, Duration::from_secs(60))
            .await?;
        for ext in ["op", "src", "dst"] {
            let _ = std::fs::remove_file(req_dir.join(format!("{req_id}.{ext}")));
        }
        if rc != 0 {
            bail!("guest copy_dir into {guest_target_dir} failed with rc={rc}");
        }
        Ok(())
    }

    /// Read a file from the guest VM filesystem (returns `Ok(None)` if file does not exist).
    pub async fn read_guest_file(&mut self, guest_path: &str) -> Result<Option<String>> {
        let req_id = next_nonce("readf");
        let req_dir = self.workspace.ipc_dir.join("req");
        let resp_dir = self.workspace.ipc_dir.join("resp");
        std::fs::write(req_dir.join(format!("{req_id}.op")), "read_file")?;
        std::fs::write(req_dir.join(format!("{req_id}.src")), guest_path)?;
        let tmp = req_dir.join(format!("{req_id}.ready.tmp"));
        let trig = req_dir.join(format!("{req_id}.ready"));
        std::fs::write(&tmp, "1")?;
        std::fs::rename(&tmp, &trig)?;

        let rc = self
            .wait_for_rpc_done(&req_id, Duration::from_secs(30))
            .await?;
        for ext in ["op", "src"] {
            let _ = std::fs::remove_file(req_dir.join(format!("{req_id}.{ext}")));
        }
        let data_path = resp_dir.join(format!("{req_id}.data"));
        if rc != 0 || !data_path.is_file() {
            let _ = std::fs::remove_file(&data_path);
            return Ok(None);
        }
        let raw = std::fs::read(&data_path)?;
        let _ = std::fs::remove_file(&data_path);
        Ok(Some(String::from_utf8_lossy(&raw).into_owned()))
    }

    /// Gracefully shut down the guest daemon, reap the entire Unix process group, and remove
    /// the temporary session directory.
    pub async fn stop(&mut self) {
        if self.child.is_some() {
            // Best-effort graceful guest shutdown RPC
            let req_id = next_nonce("stop");
            let req_dir = self.workspace.ipc_dir.join("req");
            if std::fs::write(req_dir.join(format!("{req_id}.op")), "shutdown").is_ok() {
                let tmp = req_dir.join(format!("{req_id}.ready.tmp"));
                let trig = req_dir.join(format!("{req_id}.ready"));
                if std::fs::write(&tmp, "1").is_ok() {
                    let _ = std::fs::rename(&tmp, &trig);
                    let _ = self
                        .wait_for_rpc_done(&req_id, Duration::from_secs(3))
                        .await;
                }
            }
        }

        if let Some(mut child) = self.child.take() {
            let waited = tokio::time::timeout(Duration::from_secs(4), child.wait()).await;
            if waited.is_err() {
                if let Some(pgid) = self.pgid {
                    reap_process_group_sync(pgid, 1500);
                }
                let _ = child.kill().await;
                let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
            }
        }

        if let Some(pgid) = self.pgid.take() {
            reap_process_group_sync(pgid, 500);
        }

        let _ = std::fs::remove_dir_all(&self.workspace.session_root);
    }
}

impl Drop for HanzoVmSession {
    fn drop(&mut self) {
        if let Some(pgid) = self.pgid.take() {
            reap_process_group_sync(pgid, 250);
        }
        if let Some(mut child) = self.child.take() {
            let _ = child.start_kill();
            let _ = child.try_wait();
        }
        if self.workspace.session_root.exists() {
            let _ = std::fs::remove_dir_all(&self.workspace.session_root);
        }
    }
}

// ---------------------------------------------------------------------------
// Agent Command Extraction, Output Truncation & Verifier Reward Parsing
// ---------------------------------------------------------------------------

/// Parsed action from an LLM turn in the Terminal-Bench agent loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentAction {
    /// Execute a bash command and continue the loop.
    Bash(String),
    /// Execute a final bash command, then terminate cleanly.
    BashAndDone(String),
    /// Agent signaled completion with `<done/>`.
    Done,
    /// Model emitted neither a bash command nor `<done/>`.
    NoAction,
}

fn find_tag_block(text: &str, open_tag: &str, close_tag: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    let start = lower.find(open_tag)?;
    let body_start = start + open_tag.len();
    let close_rel = lower[body_start..].find(close_tag)?;
    let body = text[body_start..body_start + close_rel].trim();
    if body.is_empty() {
        None
    } else {
        Some(body.to_string())
    }
}

fn is_standalone_done_line(line: &str) -> bool {
    let trimmed = line.trim().to_ascii_lowercase();
    matches!(trimmed.as_str(), "<done/>" | "<done />" | "<done></done>")
}

fn strip_trailing_done_tag(line_trimmed_end: &str) -> Option<&str> {
    let lower = line_trimmed_end.to_ascii_lowercase();
    for tag in ["<done/>", "<done />", "<done></done>"] {
        if lower.ends_with(tag) {
            return Some(&line_trimmed_end[..line_trimmed_end.len() - tag.len()]);
        }
    }
    None
}

/// Detect a genuine standalone `<done/>` completion signal (ignoring code fences,
/// backtick/quoted mentions like `` `<done/>` `` or `"<done/>"`, and prose mentions
/// such as `"I will emit <done/> when finished."`).
fn has_done_marker(text: &str) -> bool {
    let mut in_fence = false;
    let mut last_non_empty_outside_fence: Option<&str> = None;

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        if trimmed.is_empty() {
            continue;
        }
        if is_standalone_done_line(trimmed) {
            return true;
        }
        last_non_empty_outside_fence = Some(trimmed);
    }

    // Also allow `<done/>` at the very end of the final non-empty line outside code fences,
    // provided it is NOT quoted/backticked and NOT preceded by a prose mention cue.
    if !in_fence {
        if let Some(last_line) = last_non_empty_outside_fence {
            if let Some(prefix) = strip_trailing_done_tag(last_line) {
                // Reject if inside backticks or quotes (e.g. `` `<done/>` ``, `"<done/>"`, `'<done/>'`)
                let backtick_count = prefix.chars().filter(|&c| c == '`').count();
                if backtick_count % 2 != 0 {
                    return false;
                }
                if let Some(last_ch) = prefix.chars().last() {
                    if matches!(last_ch, '`' | '"' | '\'' | '(' | '[') {
                        return false;
                    }
                    // Must be separated by whitespace or sentence punctuation, not glued to an identifier
                    if last_ch.is_ascii_alphanumeric() || last_ch == '_' || last_ch == '-' {
                        return false;
                    }
                }
                let last_word = prefix
                    .split_whitespace()
                    .last()
                    .unwrap_or("")
                    .trim_matches(|c: char| !c.is_ascii_alphanumeric())
                    .to_ascii_lowercase();
                if matches!(
                    last_word.as_str(),
                    "emit"
                        | "output"
                        | "respond"
                        | "with"
                        | "return"
                        | "send"
                        | "write"
                        | "print"
                        | "use"
                        | "say"
                        | "type"
                        | "include"
                        | "call"
                        | "marker"
                        | "tag"
                        | "token"
                ) {
                    return false;
                }
                return true;
            }
        }
    }

    false
}

fn extract_fenced_bash(text: &str) -> Option<String> {
    let mut best_tagged: Option<String> = None;
    let mut best_untagged: Option<String> = None;

    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let trimmed = lines[i].trim_start();
        if let Some(after_ticks) = trimmed.strip_prefix("```") {
            let lang = after_ticks
                .split_whitespace()
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            let mut body_lines = Vec::new();
            i += 1;
            let mut closed = false;
            while i < lines.len() {
                if lines[i].trim_start().starts_with("```") {
                    closed = true;
                    break;
                }
                body_lines.push(lines[i]);
                i += 1;
            }
            if closed {
                let body = body_lines.join("\n").trim().to_string();
                if !body.is_empty() {
                    if matches!(lang.as_str(), "bash" | "sh" | "shell" | "zsh") {
                        best_tagged = Some(body);
                    } else if lang.is_empty() && best_untagged.is_none() {
                        best_untagged = Some(body);
                    }
                }
            }
        }
        i += 1;
    }

    best_tagged.or(best_untagged)
}

fn extract_xml_or_json_tool_call_cmd(text: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    // 1) Try Qwen/Zen native XML tool calls:
    //    <tool_call> ... <function=bash> <parameter=command>...</parameter> </function> </tool_call>
    //    (also tolerates standalone <function=bash>...</function> without outer <tool_call>)
    let block_slice = if let Some(tc_start) = lower.find("<tool_call>") {
        let after_open = tc_start + "<tool_call>".len();
        let end = lower[after_open..]
            .find("</tool_call>")
            .map(|rel| after_open + rel)
            .unwrap_or(text.len());
        &text[after_open..end]
    } else if lower.contains("<function=") {
        text
    } else {
        return None;
    };

    let block_trim = block_slice.trim();
    if block_trim.is_empty() {
        return None;
    }

    // 1a) JSON payload inside <tool_call>{...}</tool_call>
    if block_trim.starts_with('{') {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(block_trim) {
            let args = v.get("arguments").unwrap_or(&v);
            for key in ["command", "cmd", "script", "bash", "code", "input"] {
                if let Some(s) = args.get(key).and_then(|x| x.as_str()) {
                    let trimmed = s.trim();
                    if !trimmed.is_empty() {
                        return Some(trimmed.to_string());
                    }
                }
            }
        }
    }

    // 1b) XML <parameter=command>...</parameter> (or cmd/script/bash/code, or any single parameter)
    let bl = block_slice.to_ascii_lowercase();
    for param in ["command", "cmd", "script", "bash", "code"] {
        let open_pat = format!("<parameter={param}>");
        if let Some(p_start) = bl.find(&open_pat) {
            let body_start = p_start + open_pat.len();
            if let Some(close_rel) = bl[body_start..].find("</parameter>") {
                let body = block_slice[body_start..body_start + close_rel].trim();
                if !body.is_empty() {
                    return Some(body.to_string());
                }
            }
        }
    }
    // Generic <parameter=...>...</parameter> fallback inside <function=...>
    if let Some(p_start) = bl.find("<parameter=") {
        if let Some(gt_rel) = bl[p_start..].find('>') {
            let body_start = p_start + gt_rel + 1;
            if let Some(close_rel) = bl[body_start..].find("</parameter>") {
                let body = block_slice[body_start..body_start + close_rel].trim();
                if !body.is_empty() {
                    return Some(body.to_string());
                }
            }
        }
    }
    None
}

/// Standard OpenAI function tool schema for executing bash commands inside the guest microVM.
pub fn tb_bash_tool_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash command inside the Linux microVM workspace",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to execute"
                    }
                },
                "required": ["command"]
            }
        }
    })
}

/// Extract a bash command string from a native OpenAI tool call's JSON arguments payload.
pub fn extract_cmd_from_tool_call_args(raw_args: &str) -> Option<String> {
    let trimmed = raw_args.trim();
    if trimmed.is_empty() {
        return None;
    }
    let parsed: serde_json::Value = serde_json::from_str(trimmed).ok()?;
    let obj = match parsed {
        serde_json::Value::Object(_) => parsed,
        serde_json::Value::String(inner) => serde_json::from_str(inner.trim()).ok()?,
        _ => return None,
    };
    let args = obj.get("arguments").unwrap_or(&obj);
    for key in ["command", "cmd", "script", "bash", "code", "input"] {
        if let Some(s) = args.get(key).and_then(|x| x.as_str()) {
            let c = s.trim();
            if !c.is_empty() {
                return Some(c.to_string());
            }
        }
    }
    None
}

/// Inspect native OpenAI `tool_calls` first and return `(index, command)` for the first
/// executable command found.
pub fn extract_cmd_from_tool_calls(tool_calls: &[ToolCallRecord]) -> Option<(usize, String)> {
    for (idx, tc) in tool_calls.iter().enumerate() {
        if let Some(cmd) = extract_cmd_from_tool_call_args(&tc.arguments) {
            return Some((idx, cmd));
        }
    }
    None
}

/// Extract structured bash command (`<bash>...</bash>`, native Qwen/Zen `<tool_call>` XML/JSON,
/// or fenced ```` ```bash ... ``` ````) and/or standalone `<done/>` termination from an assistant
/// turn after stripping `<think>...</think>`.
///
/// Safety invariant: whenever a bash command is present, ALWAYS return `AgentAction::Bash(cmd)`
/// so the harness executes the command and shows its output to the model before allowing
/// termination on a subsequent turn.
pub fn extract_agent_action(raw_response: &str) -> AgentAction {
    let cleaned = strip_think_tags(raw_response);
    let done = has_done_marker(&cleaned);

    let cmd = find_tag_block(&cleaned, "<bash>", "</bash>")
        .or_else(|| extract_xml_or_json_tool_call_cmd(&cleaned))
        .or_else(|| {
            // If `<done/>` is present without an explicit `<bash>` tag, only accept explicitly
            // tagged bash/sh/shell fences (avoid executing arbitrary summary code blocks).
            if done {
                extract_explicit_bash_fence(&cleaned)
            } else {
                extract_fenced_bash(&cleaned)
            }
        });

    match (cmd, done) {
        (Some(c), _) => AgentAction::Bash(c),
        (None, true) => AgentAction::Done,
        (None, false) => AgentAction::NoAction,
    }
}

fn extract_explicit_bash_fence(text: &str) -> Option<String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0usize;
    let mut found = None;
    while i < lines.len() {
        let trimmed = lines[i].trim_start();
        if let Some(after_ticks) = trimmed.strip_prefix("```") {
            let lang = after_ticks
                .split_whitespace()
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            let mut body_lines = Vec::new();
            i += 1;
            let mut closed = false;
            while i < lines.len() {
                if lines[i].trim_start().starts_with("```") {
                    closed = true;
                    break;
                }
                body_lines.push(lines[i]);
                i += 1;
            }
            if closed && matches!(lang.as_str(), "bash" | "sh" | "shell" | "zsh") {
                let body = body_lines.join("\n").trim().to_string();
                if !body.is_empty() {
                    found = Some(body);
                }
            }
        }
        i += 1;
    }
    found
}

/// UTF-8 safe head+tail truncation for command output returned to the agent.
pub fn truncate_command_output(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars || max_chars < 64 {
        return text.to_string();
    }
    let head_len = (max_chars * 60) / 100;
    let tail_len = max_chars.saturating_sub(head_len + 48);
    let dropped = total.saturating_sub(head_len + tail_len);
    let head: String = text.chars().take(head_len).collect();
    let tail: String = text.chars().skip(total.saturating_sub(tail_len)).collect();
    format!("{head}\n... [truncated {dropped} chars] ...\n{tail}")
}

fn tail_chars(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        text.to_string()
    } else {
        text.chars().skip(total - max_chars).collect()
    }
}

fn floor_char_boundary_idx(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary_idx(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

/// UTF-8 safe byte truncation preserving head (40%) and tail (60%) within `max_bytes`.
pub fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    if max_bytes < 96 {
        let end = floor_char_boundary_idx(text, max_bytes);
        return text[..end].to_string();
    }
    let marker_reserve = 48usize;
    let budget = max_bytes.saturating_sub(marker_reserve);
    let head_budget = (budget * 40) / 100;
    let tail_budget = budget.saturating_sub(head_budget);
    let head_end = floor_char_boundary_idx(text, head_budget);
    let tail_start = ceil_char_boundary_idx(text, text.len().saturating_sub(tail_budget));
    if head_end >= tail_start {
        let end = floor_char_boundary_idx(text, max_bytes);
        return text[..end].to_string();
    }
    let dropped = tail_start.saturating_sub(head_end);
    format!(
        "{}\n... [truncated {dropped} bytes] ...\n{}",
        &text[..head_end],
        &text[tail_start..]
    )
}

/// Format the last `max_chars` characters of verifier stdout/stderr for concise JSONL diagnostics.
pub fn format_verifier_tail(stdout: &str, stderr: &str, max_chars: usize) -> Option<String> {
    let out = stdout.trim();
    let err = stderr.trim();
    let combined = match (out.is_empty(), err.is_empty()) {
        (true, true) => return None,
        (false, true) => out.to_string(),
        (true, false) => format!("STDERR:\n{err}"),
        (false, false) => format!("{out}\nSTDERR:\n{err}"),
    };
    Some(tail_chars(&combined, max_chars))
}

/// Verifier grading outcome derived from `/logs/verifier/reward.txt`,
/// `/logs/verifier/reward.json`, and `test.sh` exit code.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifierOutcome {
    pub passed: bool,
    pub score: f64,
    pub source: String,
    pub exit_code: i32,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub stdout: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub stderr: String,
}

/// Parse official Terminal-Bench / Harbor verifier reward in canonical priority order:
/// 1. `/logs/verifier/reward.txt` (numeric float, e.g. `1`, `0`, `1.0`, `0.75`)
/// 2. `/logs/verifier/reward.json` (`reward`, `rewards.reward`, or `score`)
/// 3. Fallback to `test.sh` exit code (`0` -> `1.0`, non-zero -> `0.0`).
pub fn parse_verifier_reward(
    reward_txt: Option<&str>,
    reward_json: Option<&str>,
    exit_code: i32,
) -> VerifierOutcome {
    if let Some(raw_txt) = reward_txt {
        for line in raw_txt.lines().rev() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(val) = trimmed.parse::<f64>() {
                if val.is_finite() {
                    let clamped = val.clamp(0.0, 1.0);
                    return VerifierOutcome {
                        passed: clamped >= 1.0 - 1e-9,
                        score: clamped,
                        source: "reward.txt".to_string(),
                        exit_code,
                        stdout: String::new(),
                        stderr: String::new(),
                    };
                }
            }
        }
    }

    if let Some(raw_json) = reward_json {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(raw_json) {
            let extracted = extract_json_reward_val(v.get("reward"))
                .or_else(|| {
                    v.get("rewards")
                        .and_then(|r| extract_json_reward_val(r.get("reward")))
                })
                .or_else(|| extract_json_reward_val(v.get("score")));
            if let Some(val) = extracted {
                let clamped = val.clamp(0.0, 1.0);
                return VerifierOutcome {
                    passed: clamped >= 1.0 - 1e-9,
                    score: clamped,
                    source: "reward.json".to_string(),
                    exit_code,
                    stdout: String::new(),
                    stderr: String::new(),
                };
            }
        }
    }

    let passed = exit_code == 0;
    VerifierOutcome {
        passed,
        score: if passed { 1.0 } else { 0.0 },
        source: "exit_code".to_string(),
        exit_code,
        stdout: String::new(),
        stderr: String::new(),
    }
}

fn extract_json_reward_val(val: Option<&serde_json::Value>) -> Option<f64> {
    let v = val?;
    if let Some(f) = v.as_f64() {
        if f.is_finite() {
            return Some(f);
        }
    }
    if let Some(b) = v.as_bool() {
        return Some(if b { 1.0 } else { 0.0 });
    }
    if let Some(s) = v.as_str() {
        if let Ok(f) = s.trim().parse::<f64>() {
            if f.is_finite() {
                return Some(f);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// JSONL Records, Summary, Agent Loop, and Post-Commit Verifier Grading
// ---------------------------------------------------------------------------

/// Canonical per-task Terminal-Bench record written to `--out-jsonl`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TbBenchRecord {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub task_id: String,
    #[serde(default)]
    pub relpath: String,
    #[serde(default)]
    pub suite: String,
    #[serde(default)]
    pub domain: String,
    #[serde(default)]
    pub subdiscipline: String,
    #[serde(default)]
    pub passed: bool,
    #[serde(default)]
    pub score: f64,
    #[serde(default)]
    pub reward_source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier_exit_code: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_verifier_tail: Option<String>,
    #[serde(default)]
    pub turns: usize,
    #[serde(default)]
    pub max_turns: usize,
    #[serde(default)]
    pub done_signaled: bool,
    #[serde(default)]
    pub timed_out: bool,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub reasoning_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    #[serde(default)]
    pub api_calls: usize,
    #[serde(default)]
    pub wall_ms: u64,
    #[serde(default)]
    pub wall_s: f64,
    #[serde(default)]
    pub vm_boot_ms: u64,
    #[serde(default)]
    pub verifier_ms: u64,
    #[serde(default)]
    pub checkpoint: String,
    #[serde(default)]
    pub base_image: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_py_venv: Option<String>,
    #[serde(default)]
    pub workdir: String,
    #[serde(default)]
    pub task_sha256: String,
    #[serde(default)]
    pub dry_run: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl TbBenchRecord {
    pub fn canonical_id(&self) -> String {
        if !self.id.trim().is_empty() {
            self.id.trim().to_string()
        } else {
            self.task_id.trim().to_string()
        }
    }
}

/// Per-domain breakdown with Wilson 95% CI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TbDomainSummary {
    pub domain: String,
    pub passed: usize,
    pub total: usize,
    pub pass_rate_pct: f64,
    pub mean_score: f64,
    pub wilson_95: WilsonCi,
}

/// Aggregate Terminal-Bench summary receipt written to `--summary-json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TbBenchSummary {
    pub schema: String,
    pub suite: String,
    pub slice: String,
    pub tasks_dir: String,
    pub checkpoint: String,
    pub model: String,
    pub base_url: String,
    pub effort: String,
    pub max_tokens: u32,
    pub max_turns: usize,
    pub cpus: u32,
    pub memory_mb: u32,
    pub disk_mb: u32,
    pub allow_net: bool,
    pub dry_run: bool,
    pub total_tasks: usize,
    pub resumed_tasks: usize,
    pub newly_evaluated: usize,
    pub passed: usize,
    pub pass_rate_pct: f64,
    pub mean_score: f64,
    pub error_count: usize,
    pub overall_wilson_95: WilsonCi,
    pub by_domain: Vec<TbDomainSummary>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub total_tokens: u64,
    pub total_api_calls: usize,
    pub total_wall_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_comparison: Option<PairedComparison>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub results_jsonl_sha256: Option<String>,
    pub summary_sha256: String,
}

/// Single message entry in `<trace_dir>/<task_id>.trace.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TbTraceMessage {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallRecord>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_preview: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u64>,
}

/// Complete per-task diagnostic trace written to `<trace_dir>/<task_id>.trace.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TbTaskTrace {
    pub task_id: String,
    pub turns: usize,
    pub api_calls: usize,
    pub passed: bool,
    pub score: f64,
    pub done_signaled: bool,
    pub timed_out: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub messages: Vec<TbTraceMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier_exit_code: Option<i32>,
    pub verifier_stdout: String,
    pub verifier_stderr: String,
}

/// Write a per-task trace JSON file to `<trace_dir>/<task_id>.trace.json`.
pub fn write_task_trace(trace_dir: &Path, trace: &TbTaskTrace) -> Result<PathBuf> {
    std::fs::create_dir_all(trace_dir)
        .with_context(|| format!("creating trace directory {}", trace_dir.display()))?;
    let safe_id: String = trace
        .task_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let filename = if safe_id.is_empty() || safe_id == "." || safe_id == ".." {
        "task.trace.json".to_string()
    } else {
        format!("{safe_id}.trace.json")
    };
    let out_path = trace_dir.join(filename);
    let body = serde_json::to_string_pretty(trace)?;
    std::fs::write(&out_path, body)
        .with_context(|| format!("writing trace file {}", out_path.display()))?;
    Ok(out_path)
}

pub fn tb_agent_system_prompt(workdir: &str, max_turns: usize) -> String {
    tb_agent_system_prompt_for_mode(workdir, max_turns, TbToolMode::Native)
}

pub fn tb_agent_system_prompt_for_mode(
    workdir: &str,
    max_turns: usize,
    tool_mode: TbToolMode,
) -> String {
    let budget = if max_turns == 0 {
        "unlimited (bounded only by task wall time) — take as many turns as needed to verify thoroughly".to_string()
    } else {
        format!("up to {max_turns} bash turns")
    };
    let step1 = if tool_mode.sends_native_tools() {
        "1. To execute a bash command, invoke the `bash` tool with `{\"command\": \"...\"}` (or emit a single <bash>...</bash> block)."
    } else {
        "1. To execute a bash command, emit a single <bash>...</bash> block (or a ```bash ... ``` fenced block)."
    };
    format!(
        "You are an autonomous expert software & scientific computing engineer solving a Linux terminal task inside an isolated microVM.\n\
         Working directory: {workdir}\n\
         Turn budget: {budget}.\n\n\
         Protocol:\n\
         {step1}\n\
         2. Each command runs in a fresh /bin/bash shell starting in {workdir}; all files you create or edit persist across turns.\n\
         3. After each command you will receive its exit code, stdout, and stderr.\n\
         4. Inspect the workspace, implement a complete, accurate solution, and thoroughly verify your outputs against every requirement.\n\
         5. When you are completely finished and verified (and need no further commands), respond with <done/> on its own line."
    )
}

/// Strictly post-commit grading: copies `<task_dir>/tests/` into `/tests` ONLY AFTER the agent
/// finishes, executes `/tests/test.sh`, and reads `/logs/verifier/reward.{txt,json}` + exit code.
pub async fn grade_task_in_vm(
    vm: &mut HanzoVmSession,
    task: &TbTask,
    verifier_timeout_secs: u64,
) -> Result<(VerifierOutcome, u64)> {
    let t0 = Instant::now();
    let nonce = next_nonce("grade");
    let staged = stage_verifier_tests(task, vm.ipc_dir(), &nonce)?;
    let upload_res = vm.upload_dir(&staged, "/tests").await;
    let _ = std::fs::remove_dir_all(&staged);
    upload_res?;

    let tmo = if verifier_timeout_secs > 0 {
        verifier_timeout_secs
    } else {
        task.meta.verifier_timeout_sec.max(60)
    };
    let exec_res = vm
        .exec(
            "mkdir -p /logs/verifier && chmod +x /tests/test.sh && bash /tests/test.sh",
            Some(vm.default_cwd().to_string().as_str()),
            tmo,
        )
        .await?;

    let reward_txt = vm
        .read_guest_file("/logs/verifier/reward.txt")
        .await
        .ok()
        .flatten();
    let reward_json = vm
        .read_guest_file("/logs/verifier/reward.json")
        .await
        .ok()
        .flatten();

    let mut outcome = parse_verifier_reward(
        reward_txt.as_deref(),
        reward_json.as_deref(),
        exec_res.exit_code,
    );
    outcome.stdout = truncate_utf8_bytes(&exec_res.stdout, VERIFIER_OUTPUT_MAX_BYTES);
    outcome.stderr = truncate_utf8_bytes(&exec_res.stderr, VERIFIER_OUTPUT_MAX_BYTES);
    Ok((outcome, t0.elapsed().as_millis() as u64))
}

/// Execute a single Terminal-Bench task end-to-end inside an isolated `hanzo-vm` microVM.
pub async fn run_single_tb_task(
    task: &TbTask,
    args: &TbBenchArgs,
    client: &reqwest::Client,
    chat_url: &str,
    hanzo_vm_bin: &Path,
    resolved_checkpoint: Option<String>,
) -> TbBenchRecord {
    let t_task = Instant::now();
    let mut rec = TbBenchRecord {
        id: task.id.clone(),
        task_id: task.id.clone(),
        relpath: task.relpath.clone(),
        suite: args.suite.as_str().to_string(),
        domain: task.meta.domain.clone(),
        subdiscipline: task.meta.subdiscipline.clone(),
        max_turns: args.max_turns,
        checkpoint: resolved_checkpoint.clone().unwrap_or_default(),
        base_image: task.parsed_dockerfile.final_base_image.clone(),
        selected_py_venv: task.parsed_dockerfile.selected_py_venv.clone(),
        workdir: task.parsed_dockerfile.final_workdir.clone(),
        task_sha256: task.task_sha256.clone(),
        ..Default::default()
    };

    let mut trace_messages: Vec<TbTraceMessage> = Vec::new();
    let mut verifier_stdout = String::new();
    let mut verifier_stderr = String::new();

    let build_timeout = if args.build_timeout_secs > 0 {
        args.build_timeout_secs
    } else {
        let base = task.meta.build_timeout_sec.max(DEFAULT_BUILD_TIMEOUT_SECS);
        if task.parsed_dockerfile.heavy_bootstrap {
            base.max(HEAVY_BUILD_MIN_TIMEOUT_SECS)
        } else {
            base
        }
    };

    let vm_cfg = HanzoVmConfig {
        hanzo_vm_bin: hanzo_vm_bin.to_path_buf(),
        checkpoint: resolved_checkpoint,
        cpus: args.cpus.max(task.meta.cpus),
        memory_mb: args.memory_mb.max(task.meta.memory_mb),
        disk_mb: args.disk_mb.max(task.meta.storage_mb).max(MIN_DISK_MB),
        allow_net: args.allow_net,
        build_timeout_secs: build_timeout,
    };

    let mut vm = match HanzoVmSession::start_for_task(task, &vm_cfg).await {
        Ok(s) => s,
        Err(err) => {
            rec.reward_source = "error".to_string();
            rec.error = Some(format!("vm_boot_error: {err}"));
            rec.wall_ms = t_task.elapsed().as_millis() as u64;
            rec.wall_s = (rec.wall_ms as f64) / 1000.0;
            if let Some(trace_dir) = args.trace_dir.as_deref() {
                let trace = TbTaskTrace {
                    task_id: rec.task_id.clone(),
                    turns: rec.turns,
                    api_calls: rec.api_calls,
                    passed: rec.passed,
                    score: rec.score,
                    done_signaled: rec.done_signaled,
                    timed_out: rec.timed_out,
                    error: rec.error.clone(),
                    messages: trace_messages,
                    verifier_exit_code: rec.verifier_exit_code,
                    verifier_stdout,
                    verifier_stderr,
                };
                if let Err(e) = write_task_trace(trace_dir, &trace) {
                    eprintln!(
                        "[tb] warning: failed writing trace for {}: {e}",
                        rec.task_id
                    );
                }
            }
            return rec;
        }
    };
    rec.vm_boot_ms = vm.boot_ms();
    rec.workdir = vm.default_cwd().to_string();

    // Multi-turn pure-Rust agent loop (STRICT ZERO LEAKAGE: `tests/` is NOT in VM!)
    let system_prompt =
        tb_agent_system_prompt_for_mode(vm.default_cwd(), args.max_turns, args.tool_mode);
    let user_prompt = format!(
        "Task ID: {}\n\nInstructions:\n{}",
        task.id, task.instruction
    );
    let mut messages = vec![
        ChatMessage::system(system_prompt.clone()),
        ChatMessage::user(user_prompt.clone()),
    ];
    trace_messages.push(TbTraceMessage {
        role: "system".to_string(),
        content: system_prompt,
        turn: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
        reasoning_preview: None,
        action: None,
        finish_reason: None,
        prompt_tokens: None,
        completion_tokens: None,
    });
    trace_messages.push(TbTraceMessage {
        role: "user".to_string(),
        content: user_prompt,
        turn: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
        reasoning_preview: None,
        action: None,
        finish_reason: None,
        prompt_tokens: None,
        completion_tokens: None,
    });

    let native_tools = args
        .tool_mode
        .sends_native_tools()
        .then(|| vec![tb_bash_tool_schema()]);

    let agent_deadline = tokio::time::Instant::now() + Duration::from_secs(args.task_timeout_secs);
    let mut consecutive_no_action = 0usize;

    for turn in 1usize.. {
        if args.max_turns > 0 && turn > args.max_turns {
            break;
        }
        if tokio::time::Instant::now() >= agent_deadline {
            rec.timed_out = true;
            break;
        }
        let remaining = agent_deadline
            .saturating_duration_since(tokio::time::Instant::now())
            .as_secs()
            .max(1);
        let call_timeout = Duration::from_secs(args.timeout_secs.min(remaining));

        let params = ChatRequestParams {
            model: args.model.clone(),
            messages: messages.clone(),
            max_tokens: args.max_tokens,
            temperature: args.temperature,
            top_p: args.top_p,
            effort: Some(args.effort.clone()),
            passes: None,
            seed: None,
            enable_thinking: !matches!(
                args.effort.trim().to_ascii_lowercase().as_str(),
                "" | "off" | "none"
            ),
            tools: native_tools.clone(),
            timeout: call_timeout,
        };

        let (outcome, calls) =
            call_chat_with_retries(client, chat_url, &args.api_key, &params, 2).await;
        rec.api_calls += calls;
        rec.prompt_tokens += outcome.prompt_tokens;
        rec.completion_tokens += outcome.completion_tokens;
        rec.reasoning_tokens += outcome.reasoning_tokens;
        rec.total_tokens = rec.prompt_tokens + rec.completion_tokens;

        let reasoning_preview = (!outcome.reasoning.is_empty())
            .then(|| truncate_command_output(&outcome.reasoning, REASONING_PREVIEW_MAX_CHARS));
        let finish_reason_opt =
            (!outcome.finish_reason.is_empty()).then(|| outcome.finish_reason.clone());

        if let Some(err) = outcome.error {
            rec.error = Some(format!("llm_turn_{turn}: {err}"));
            trace_messages.push(TbTraceMessage {
                role: "assistant".to_string(),
                content: outcome.content,
                turn: Some(turn),
                tool_calls: (!outcome.tool_calls.is_empty()).then_some(outcome.tool_calls),
                tool_call_id: None,
                name: None,
                reasoning_preview,
                action: Some("error".to_string()),
                finish_reason: finish_reason_opt,
                prompt_tokens: Some(outcome.prompt_tokens),
                completion_tokens: Some(outcome.completion_tokens),
            });
            break;
        }

        let assistant_text = outcome.content.clone();

        // 1) Prefer native OpenAI tool_calls when returned by the server/model.
        if !outcome.tool_calls.is_empty() {
            let normalized_tcs: Vec<ToolCallRecord> = outcome
                .tool_calls
                .iter()
                .enumerate()
                .map(|(idx, tc)| ToolCallRecord {
                    id: if tc.id.trim().is_empty() {
                        format!("call_t{turn}_{idx}")
                    } else {
                        tc.id.clone()
                    },
                    name: if tc.name.trim().is_empty() {
                        "bash".to_string()
                    } else {
                        tc.name.clone()
                    },
                    arguments: tc.arguments.clone(),
                })
                .collect();

            messages.push(ChatMessage::assistant_with_tool_calls(
                assistant_text.clone(),
                &normalized_tcs,
            ));

            if let Some((matched_idx, cmd)) = extract_cmd_from_tool_calls(&normalized_tcs) {
                let tool_name = normalized_tcs[matched_idx].name.clone();
                trace_messages.push(TbTraceMessage {
                    role: "assistant".to_string(),
                    content: assistant_text,
                    turn: Some(turn),
                    tool_calls: Some(normalized_tcs.clone()),
                    tool_call_id: None,
                    name: None,
                    reasoning_preview,
                    action: Some(format!("tool_call:{tool_name}")),
                    finish_reason: finish_reason_opt,
                    prompt_tokens: Some(outcome.prompt_tokens),
                    completion_tokens: Some(outcome.completion_tokens),
                });

                consecutive_no_action = 0;
                rec.turns = turn;

                let rem_exec = agent_deadline
                    .saturating_duration_since(tokio::time::Instant::now())
                    .as_secs();
                if rem_exec == 0 {
                    rec.timed_out = true;
                    break;
                }
                let cmd_tmo = args.cmd_timeout_secs.min(rem_exec).max(1);
                match vm.exec(&cmd, None, cmd_tmo).await {
                    Ok(res) => {
                        let mut combined = String::new();
                        if !res.stdout.is_empty() {
                            combined.push_str("STDOUT:\n");
                            combined.push_str(&res.stdout);
                            if !combined.ends_with('\n') {
                                combined.push('\n');
                            }
                        }
                        if !res.stderr.is_empty() {
                            combined.push_str("STDERR:\n");
                            combined.push_str(&res.stderr);
                            if !combined.ends_with('\n') {
                                combined.push('\n');
                            }
                        }
                        if combined.is_empty() {
                            combined.push_str("(no output)\n");
                        }
                        let truncated = truncate_command_output(&combined, args.max_output_chars);
                        let turn_label = if args.max_turns == 0 {
                            format!("turn {turn}")
                        } else {
                            format!("turn {turn}/{}", args.max_turns)
                        };
                        let tool_output = format!(
                            "Exit code: {} ({turn_label})\n{}",
                            res.exit_code, truncated
                        );
                        for (idx, tc) in normalized_tcs.iter().enumerate() {
                            let body = if idx == matched_idx {
                                tool_output.clone()
                            } else {
                                "(deferred: only one bash command is executed per turn; re-issue if still needed)".to_string()
                            };
                            messages.push(ChatMessage::tool_result(&tc.id, &tc.name, body.clone()));
                            trace_messages.push(TbTraceMessage {
                                role: "tool".to_string(),
                                content: body,
                                turn: Some(turn),
                                tool_calls: None,
                                tool_call_id: Some(tc.id.clone()),
                                name: Some(tc.name.clone()),
                                reasoning_preview: None,
                                action: None,
                                finish_reason: None,
                                prompt_tokens: None,
                                completion_tokens: None,
                            });
                        }
                    }
                    Err(err) => {
                        rec.error = Some(format!("vm_exec_turn_{turn}: {err}"));
                        break;
                    }
                }
            } else {
                trace_messages.push(TbTraceMessage {
                    role: "assistant".to_string(),
                    content: assistant_text,
                    turn: Some(turn),
                    tool_calls: Some(normalized_tcs.clone()),
                    tool_call_id: None,
                    name: None,
                    reasoning_preview,
                    action: Some("invalid_tool_call".to_string()),
                    finish_reason: finish_reason_opt,
                    prompt_tokens: Some(outcome.prompt_tokens),
                    completion_tokens: Some(outcome.completion_tokens),
                });
                consecutive_no_action += 1;
                let err_body =
                    "Error: `bash` tool requires a JSON object with a non-empty `command` string."
                        .to_string();
                for tc in &normalized_tcs {
                    messages.push(ChatMessage::tool_result(&tc.id, &tc.name, err_body.clone()));
                    trace_messages.push(TbTraceMessage {
                        role: "tool".to_string(),
                        content: err_body.clone(),
                        turn: Some(turn),
                        tool_calls: None,
                        tool_call_id: Some(tc.id.clone()),
                        name: Some(tc.name.clone()),
                        reasoning_preview: None,
                        action: None,
                        finish_reason: None,
                        prompt_tokens: None,
                        completion_tokens: None,
                    });
                }
                if consecutive_no_action >= 2 {
                    break;
                }
            }
            continue;
        }

        // 2) Fallback to text-based command extraction (`<bash>`, `<tool_call>`, fenced bash, `<done/>`).
        messages.push(ChatMessage::assistant(assistant_text.clone()));
        let action = extract_agent_action(&assistant_text);
        let action_label = match &action {
            AgentAction::Bash(_) | AgentAction::BashAndDone(_) => "bash",
            AgentAction::Done => "done",
            AgentAction::NoAction => "no_action",
        };
        trace_messages.push(TbTraceMessage {
            role: "assistant".to_string(),
            content: assistant_text,
            turn: Some(turn),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_preview,
            action: Some(action_label.to_string()),
            finish_reason: finish_reason_opt,
            prompt_tokens: Some(outcome.prompt_tokens),
            completion_tokens: Some(outcome.completion_tokens),
        });

        match action {
            AgentAction::Done => {
                rec.done_signaled = true;
                break;
            }
            AgentAction::NoAction => {
                consecutive_no_action += 1;
                if consecutive_no_action >= 2 {
                    break;
                }
                let nudge = if args.tool_mode.sends_native_tools() {
                    "No bash tool call, <bash>...</bash> command, or standalone <done/> marker was detected. \
                     Call the `bash` tool (or emit a <bash>...</bash> command) to inspect/solve the task, \
                     or respond with <done/> on its own line if finished."
                } else {
                    "No <bash>...</bash> command or standalone <done/> marker was detected. \
                     Emit a <bash>...</bash> command to inspect/solve the task, or <done/> on its own line if finished."
                };
                messages.push(ChatMessage::user(nudge));
                trace_messages.push(TbTraceMessage {
                    role: "user".to_string(),
                    content: nudge.to_string(),
                    turn: Some(turn),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    reasoning_preview: None,
                    action: None,
                    finish_reason: None,
                    prompt_tokens: None,
                    completion_tokens: None,
                });
            }
            AgentAction::Bash(cmd) | AgentAction::BashAndDone(cmd) => {
                consecutive_no_action = 0;
                rec.turns = turn;

                let rem_exec = agent_deadline
                    .saturating_duration_since(tokio::time::Instant::now())
                    .as_secs();
                if rem_exec == 0 {
                    rec.timed_out = true;
                    break;
                }
                let cmd_tmo = args.cmd_timeout_secs.min(rem_exec).max(1);
                match vm.exec(&cmd, None, cmd_tmo).await {
                    Ok(res) => {
                        let mut combined = String::new();
                        if !res.stdout.is_empty() {
                            combined.push_str("STDOUT:\n");
                            combined.push_str(&res.stdout);
                            if !combined.ends_with('\n') {
                                combined.push('\n');
                            }
                        }
                        if !res.stderr.is_empty() {
                            combined.push_str("STDERR:\n");
                            combined.push_str(&res.stderr);
                            if !combined.ends_with('\n') {
                                combined.push('\n');
                            }
                        }
                        if combined.is_empty() {
                            combined.push_str("(no output)\n");
                        }
                        let truncated = truncate_command_output(&combined, args.max_output_chars);
                        let reply = format!(
                            "Exit code: {} (turn {}/{})\n{}",
                            res.exit_code, turn, args.max_turns, truncated
                        );
                        messages.push(ChatMessage::user(reply.clone()));
                        trace_messages.push(TbTraceMessage {
                            role: "user".to_string(),
                            content: reply,
                            turn: Some(turn),
                            tool_calls: None,
                            tool_call_id: None,
                            name: None,
                            reasoning_preview: None,
                            action: None,
                            finish_reason: None,
                            prompt_tokens: None,
                            completion_tokens: None,
                        });
                    }
                    Err(err) => {
                        rec.error = Some(format!("vm_exec_turn_{turn}: {err}"));
                        break;
                    }
                }
            }
        }
    }

    // Post-commit grading: inject `tests/` into VM ONLY NOW and run `/tests/test.sh`
    if rec.error.is_none() || rec.timed_out {
        match grade_task_in_vm(&mut vm, task, args.verifier_timeout_secs).await {
            Ok((verdict, ver_ms)) => {
                rec.passed = verdict.passed;
                rec.score = verdict.score;
                rec.reward_source = verdict.source;
                rec.verifier_exit_code = Some(verdict.exit_code);
                rec.last_verifier_tail =
                    format_verifier_tail(&verdict.stdout, &verdict.stderr, VERIFIER_TAIL_MAX_CHARS);
                rec.verifier_ms = ver_ms;
                verifier_stdout = verdict.stdout;
                verifier_stderr = verdict.stderr;
            }
            Err(err) => {
                rec.reward_source = "error".to_string();
                rec.error = Some(format!("verifier_error: {err}"));
            }
        }
    } else {
        rec.reward_source = "error".to_string();
    }

    // Deterministically shut down and reap the VM process group
    vm.stop().await;

    rec.wall_ms = t_task.elapsed().as_millis() as u64;
    rec.wall_s = ((rec.wall_ms as f64) / 1000.0 * 1000.0).round() / 1000.0;

    if let Some(trace_dir) = args.trace_dir.as_deref() {
        let trace = TbTaskTrace {
            task_id: rec.task_id.clone(),
            turns: rec.turns,
            api_calls: rec.api_calls,
            passed: rec.passed,
            score: rec.score,
            done_signaled: rec.done_signaled,
            timed_out: rec.timed_out,
            error: rec.error.clone(),
            messages: trace_messages,
            verifier_exit_code: rec.verifier_exit_code,
            verifier_stdout,
            verifier_stderr,
        };
        if let Err(e) = write_task_trace(trace_dir, &trace) {
            eprintln!(
                "[tb] warning: failed writing trace for {}: {e}",
                rec.task_id
            );
        }
    }

    rec
}

fn load_resumed_records(path: &Path) -> Result<HashMap<String, TbBenchRecord>> {
    let mut map = HashMap::new();
    if !path.is_file() {
        return Ok(map);
    }
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading resume JSONL {}", path.display()))?;
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: TbBenchRecord = serde_json::from_str(trimmed)
            .with_context(|| format!("parsing resume JSONL {}:{}", path.display(), idx + 1))?;
        if rec.error.is_none() && !rec.dry_run {
            let cid = rec.canonical_id();
            if !cid.is_empty() {
                map.insert(cid, rec);
            }
        }
    }
    Ok(map)
}

fn build_tb_summary(
    args: &TbBenchArgs,
    tasks_dir: &Path,
    resolved_checkpoint: &str,
    records: &[TbBenchRecord],
    resumed_count: usize,
    newly_evaluated: usize,
    out_jsonl_path: Option<&Path>,
) -> Result<TbBenchSummary> {
    let total = records.len();
    let passed = records.iter().filter(|r| r.passed).count();
    let pass_rate_pct = if total > 0 {
        (passed as f64) * 100.0 / (total as f64)
    } else {
        0.0
    };
    let mean_score = if total > 0 {
        records.iter().map(|r| r.score).sum::<f64>() / (total as f64)
    } else {
        0.0
    };
    let error_count = records.iter().filter(|r| r.error.is_some()).count();
    let overall_wilson_95 = wilson_ci(passed, total, Z_95);

    let mut by_dom_map: BTreeMap<String, Vec<&TbBenchRecord>> = BTreeMap::new();
    for r in records {
        let dom = if r.domain.trim().is_empty() {
            "general".to_string()
        } else {
            r.domain.clone()
        };
        by_dom_map.entry(dom).or_default().push(r);
    }
    let by_domain = by_dom_map
        .into_iter()
        .map(|(domain, rows)| {
            let dtot = rows.len();
            let dpass = rows.iter().filter(|r| r.passed).count();
            let dmean = if dtot > 0 {
                rows.iter().map(|r| r.score).sum::<f64>() / (dtot as f64)
            } else {
                0.0
            };
            TbDomainSummary {
                domain,
                passed: dpass,
                total: dtot,
                pass_rate_pct: if dtot > 0 {
                    (dpass as f64) * 100.0 / (dtot as f64)
                } else {
                    0.0
                },
                mean_score: dmean,
                wilson_95: wilson_ci(dpass, dtot, Z_95),
            }
        })
        .collect();

    let prompt_tokens = records.iter().map(|r| r.prompt_tokens).sum();
    let completion_tokens = records.iter().map(|r| r.completion_tokens).sum();
    let reasoning_tokens = records.iter().map(|r| r.reasoning_tokens).sum();
    let total_tokens = records.iter().map(|r| r.total_tokens).sum();
    let total_api_calls = records.iter().map(|r| r.api_calls).sum();
    let total_wall_ms = records.iter().map(|r| r.wall_ms).sum();

    let results_jsonl_sha256 = match out_jsonl_path {
        Some(p) if p.is_file() => Some(sha256_file(p)?),
        _ => None,
    };

    let baseline_comparison = match (args.baseline_jsonl.as_deref(), out_jsonl_path) {
        (Some(base), Some(cand)) if base.is_file() && cand.is_file() => {
            Some(compare_benchmark_jsonls(cand, base, 2000, 42)?)
        }
        _ => None,
    };

    let mut summary = TbBenchSummary {
        schema: "hanzo-gen.bench.tb.v1".to_string(),
        suite: args.suite.as_str().to_string(),
        slice: args.slice.as_str().to_string(),
        tasks_dir: tasks_dir.display().to_string(),
        checkpoint: resolved_checkpoint.to_string(),
        model: args.model.clone(),
        base_url: args.base_url.clone(),
        effort: args.effort.clone(),
        max_tokens: args.max_tokens,
        max_turns: args.max_turns,
        cpus: args.cpus,
        memory_mb: args.memory_mb,
        disk_mb: args.disk_mb.max(MIN_DISK_MB),
        allow_net: args.allow_net,
        dry_run: args.dry_run,
        total_tasks: total,
        resumed_tasks: resumed_count,
        newly_evaluated,
        passed,
        pass_rate_pct,
        mean_score,
        error_count,
        overall_wilson_95,
        by_domain,
        prompt_tokens,
        completion_tokens,
        reasoning_tokens,
        total_tokens,
        total_api_calls,
        total_wall_ms,
        baseline_comparison,
        results_jsonl_sha256,
        summary_sha256: String::new(),
    };

    let digest_json = serde_json::to_vec(&summary)?;
    summary.summary_sha256 = sha256_hex(&digest_json);
    Ok(summary)
}

/// Main CLI entrypoint for `gen bench tb`.
pub async fn run_tb_bench_cli(args: &TbBenchArgs) -> Result<()> {
    let raw_tasks_dir = match args.tasks_dir.as_ref() {
        Some(p) => p.clone(),
        None => resolve_default_tasks_dir(args.suite)?,
    };
    let (tasks_root, all_tasks) = discover_tb_tasks(&raw_tasks_dir)?;
    let selected = select_tb_tasks(
        &all_tasks,
        args.suite,
        args.slice,
        &args.only_tasks,
        args.limit,
    );
    if selected.is_empty() {
        bail!(
            "no tasks matched suite={} slice={} under {}",
            args.suite.as_str(),
            args.slice.as_str(),
            tasks_root.display()
        );
    }

    if !args.dry_run && args.out_jsonl.is_none() {
        bail!("--out-jsonl is required unless --dry-run is set");
    }

    let resumed_map = match args.resume_jsonl.as_deref() {
        Some(p) => load_resumed_records(p)?,
        None => HashMap::new(),
    };

    let mut records_by_id: HashMap<String, TbBenchRecord> = HashMap::new();
    let mut pending: Vec<TbTask> = Vec::new();
    let mut resumed_count = 0usize;

    for task in &selected {
        if let Some(prev) = resumed_map.get(&task.id) {
            records_by_id.insert(task.id.clone(), prev.clone());
            resumed_count += 1;
        } else {
            pending.push(task.clone());
        }
    }

    // Prepare incremental JSONL writer if `--out-jsonl` is specified
    let out_file = if let Some(out_path) = args.out_jsonl.as_ref() {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut f = std::fs::File::create(out_path)
            .with_context(|| format!("creating {}", out_path.display()))?;
        for task in &selected {
            if let Some(prev) = records_by_id.get(&task.id) {
                writeln!(f, "{}", serde_json::to_string(prev)?)?;
            }
        }
        f.flush()?;
        Some(Arc::new(tokio::sync::Mutex::new(f)))
    } else {
        None
    };

    let mut newly_evaluated = 0usize;
    let resolved_checkpoint_label: String;

    if args.dry_run {
        resolved_checkpoint_label = args.checkpoint.clone();
        for task in &pending {
            let rec = TbBenchRecord {
                id: task.id.clone(),
                task_id: task.id.clone(),
                relpath: task.relpath.clone(),
                suite: args.suite.as_str().to_string(),
                domain: task.meta.domain.clone(),
                subdiscipline: task.meta.subdiscipline.clone(),
                passed: false,
                score: 0.0,
                reward_source: "dry_run".to_string(),
                max_turns: args.max_turns,
                checkpoint: args.checkpoint.clone(),
                base_image: task.parsed_dockerfile.final_base_image.clone(),
                selected_py_venv: task.parsed_dockerfile.selected_py_venv.clone(),
                workdir: task.parsed_dockerfile.final_workdir.clone(),
                task_sha256: task.task_sha256.clone(),
                dry_run: true,
                ..Default::default()
            };
            if let Some(ref f_arc) = out_file {
                let mut f = f_arc.lock().await;
                writeln!(f, "{}", serde_json::to_string(&rec)?)?;
                f.flush()?;
            }
            records_by_id.insert(task.id.clone(), rec);
            newly_evaluated += 1;
        }
    } else {
        let hanzo_vm_bin = resolve_hanzo_vm_bin(args.hanzo_vm_bin.as_deref())?;
        let available_ckpts = list_hanzo_vm_checkpoints(&hanzo_vm_bin);
        let chosen_ckpt = select_hanzo_vm_checkpoint(&available_ckpts, &args.checkpoint);
        resolved_checkpoint_label = chosen_ckpt.clone().unwrap_or_else(|| "none".to_string());

        let client = build_http_client(false, Duration::from_secs(args.timeout_secs.max(30)))?;
        let chat_url = resolve_chat_completions_url(&args.base_url);
        let sem = Arc::new(Semaphore::new(args.concurrency.max(1)));
        let args_arc = Arc::new(args.clone());
        let client_arc = Arc::new(client);
        let url_arc = Arc::new(chat_url);
        let vm_bin_arc = Arc::new(hanzo_vm_bin);

        let mut join_set = JoinSet::new();
        for task in pending {
            let permit = sem.clone().acquire_owned().await?;
            let args_c = args_arc.clone();
            let client_c = client_arc.clone();
            let url_c = url_arc.clone();
            let vm_bin_c = vm_bin_arc.clone();
            let ckpt_c = chosen_ckpt.clone();
            let out_f_c = out_file.clone();

            join_set.spawn(async move {
                let _permit = permit;
                let rec =
                    run_single_tb_task(&task, &args_c, &client_c, &url_c, &vm_bin_c, ckpt_c).await;
                if let Some(ref f_arc) = out_f_c {
                    let mut f = f_arc.lock().await;
                    if let Ok(line) = serde_json::to_string(&rec) {
                        let _ = writeln!(f, "{line}");
                        let _ = f.flush();
                    }
                }
                rec
            });
        }

        while let Some(joined) = join_set.join_next().await {
            let rec = joined.context("tb task worker panicked")?;
            records_by_id.insert(rec.id.clone(), rec);
            newly_evaluated += 1;
        }
    }

    let ordered_records: Vec<TbBenchRecord> = selected
        .iter()
        .filter_map(|t| records_by_id.get(&t.id).cloned())
        .collect();

    let summary = build_tb_summary(
        args,
        &tasks_root,
        &resolved_checkpoint_label,
        &ordered_records,
        resumed_count,
        newly_evaluated,
        args.out_jsonl.as_deref(),
    )?;

    if let Some(summary_path) = args.summary_json.as_ref() {
        if let Some(parent) = summary_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(summary_path, serde_json::to_string_pretty(&summary)?)?;
    }

    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

/// Helper to check whether a relative path stays strictly inside a root directory (no `..` escape).
pub fn is_safe_relative_path(path: &Path) -> bool {
    !path.is_absolute()
        && path.components().all(|c| {
            !matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
}

#[cfg(test)]
mod tool_call_parser_tests {
    use super::*;

    #[test]
    fn parses_native_qwen_xml_tool_call() {
        let resp = "<think>Check files</think>\n<tool_call>\n<function=bash>\n<parameter=command>\nls -la /app\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(
            extract_agent_action(resp),
            AgentAction::Bash("ls -la /app".to_string())
        );
    }

    #[test]
    fn parses_json_tool_call() {
        let resp = "<tool_call>\n{\"name\":\"bash\",\"arguments\":{\"command\":\"python3 solve.py\"}}\n</tool_call>";
        assert_eq!(
            extract_agent_action(resp),
            AgentAction::Bash("python3 solve.py".to_string())
        );
    }

    #[test]
    fn parses_tool_call_with_done_marker_executes_bash_without_terminating() {
        let resp = "<tool_call><function=shell><parameter=cmd>cat /app/out.txt</parameter></function></tool_call>\n<done/>";
        assert_eq!(
            extract_agent_action(resp),
            AgentAction::Bash("cat /app/out.txt".to_string())
        );
    }

    #[test]
    fn done_marker_in_backticks_quotes_or_prose_does_not_terminate_early() {
        // Backticks / quotes / prose without bash -> NoAction (NEVER Done!)
        assert_eq!(
            extract_agent_action(
                "I will inspect the workspace first and emit <done/> when finished."
            ),
            AgentAction::NoAction
        );
        assert_eq!(
            extract_agent_action("Once complete, I will output `<done/>`."),
            AgentAction::NoAction
        );
        assert_eq!(
            extract_agent_action("Once complete, I will output `<done/>`"),
            AgentAction::NoAction
        );
        assert_eq!(
            extract_agent_action("When verified, respond with \"<done/>\""),
            AgentAction::NoAction
        );
        assert_eq!(
            extract_agent_action("When verified, I will emit <done/>"),
            AgentAction::NoAction
        );
        assert_eq!(
            extract_agent_action("Example marker:\n```\n<done/>\n```"),
            AgentAction::Bash("<done/>".to_string())
        );
        assert_eq!(
            extract_agent_action("Example:\n```text\n<done/>\n```"),
            AgentAction::NoAction
        );

        // Genuine standalone <done/> at end or on its own line -> Done
        assert_eq!(extract_agent_action("<done/>"), AgentAction::Done);
        assert_eq!(extract_agent_action("  <done />  "), AgentAction::Done);
        assert_eq!(
            extract_agent_action("All tests pass and outputs are verified.\n<done/>"),
            AgentAction::Done
        );
        assert_eq!(
            extract_agent_action("All tests pass and outputs are verified. <done/>"),
            AgentAction::Done
        );
    }

    #[test]
    fn bash_command_with_prose_mentioning_done_executes_bash_only() {
        let resp =
            "I will inspect the workspace first and emit <done/> once everything is verified.\n\
                    <bash>\nls -la /app\n</bash>";
        assert_eq!(
            extract_agent_action(resp),
            AgentAction::Bash("ls -la /app".to_string())
        );

        let resp2 = "<bash>python3 solve.py</bash>\n<done/>";
        assert_eq!(
            extract_agent_action(resp2),
            AgentAction::Bash("python3 solve.py".to_string())
        );
    }

    #[test]
    fn extracts_command_from_native_tool_calls() {
        let tcs = vec![
            ToolCallRecord {
                id: "call_1".to_string(),
                name: "bash".to_string(),
                arguments: r#"{"command":"ls -la /app"}"#.to_string(),
            },
            ToolCallRecord {
                id: "call_2".to_string(),
                name: "bash".to_string(),
                arguments: r#"{"cmd":"pwd"}"#.to_string(),
            },
        ];
        assert_eq!(
            extract_cmd_from_tool_calls(&tcs),
            Some((0, "ls -la /app".to_string()))
        );

        // Handles `script` key and double-encoded JSON arguments
        let tcs_script = vec![ToolCallRecord {
            id: "call_3".to_string(),
            name: "bash".to_string(),
            arguments: r#""{\"script\":\"echo ok\"}""#.to_string(),
        }];
        assert_eq!(
            extract_cmd_from_tool_calls(&tcs_script),
            Some((0, "echo ok".to_string()))
        );

        // Rejects empty/malformed JSON
        let tcs_bad = vec![ToolCallRecord {
            id: "call_4".to_string(),
            name: "bash".to_string(),
            arguments: "{not json".to_string(),
        }];
        assert_eq!(extract_cmd_from_tool_calls(&tcs_bad), None);

        // Verify schema definition
        let schema = tb_bash_tool_schema();
        assert_eq!(schema["type"], "function");
        assert_eq!(schema["function"]["name"], "bash");
        assert_eq!(schema["function"]["parameters"]["required"][0], "command");
    }

    #[test]
    fn trace_dir_json_output_and_verifier_truncation() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let trace_dir = tmp.path().join("traces");

        // Verify 32 KiB UTF-8 safe byte truncation on multibyte output
        let big_out = format!("HEAD:{}\nTAIL:AssertionError", "λ".repeat(25_000));
        let trunc = truncate_utf8_bytes(&big_out, VERIFIER_OUTPUT_MAX_BYTES);
        assert!(trunc.len() <= VERIFIER_OUTPUT_MAX_BYTES);
        assert!(trunc.starts_with("HEAD:"));
        assert!(trunc.ends_with("TAIL:AssertionError"));
        assert!(trunc.contains("[truncated"));

        // Verify 500-char last_verifier_tail helper
        let tail = format_verifier_tail(&big_out, "err line\n", VERIFIER_TAIL_MAX_CHARS)
            .expect("non-empty tail");
        assert!(tail.chars().count() <= VERIFIER_TAIL_MAX_CHARS);
        assert!(tail.ends_with("STDERR:\nerr line"));
        assert!(format_verifier_tail("   ", "\n", VERIFIER_TAIL_MAX_CHARS).is_none());

        let trace = TbTaskTrace {
            task_id: "reactor-safety-control".to_string(),
            turns: 2,
            api_calls: 2,
            passed: false,
            score: 0.0,
            done_signaled: true,
            timed_out: false,
            error: None,
            messages: vec![
                TbTraceMessage {
                    role: "system".to_string(),
                    content: "sys".to_string(),
                    turn: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    reasoning_preview: None,
                    action: None,
                    finish_reason: None,
                    prompt_tokens: None,
                    completion_tokens: None,
                },
                TbTraceMessage {
                    role: "assistant".to_string(),
                    content: String::new(),
                    turn: Some(1),
                    tool_calls: Some(vec![ToolCallRecord {
                        id: "call_1".to_string(),
                        name: "bash".to_string(),
                        arguments: r#"{"command":"ls -la"}"#.to_string(),
                    }]),
                    tool_call_id: None,
                    name: None,
                    reasoning_preview: Some("Inspect workspace first".to_string()),
                    action: Some("tool_call:bash".to_string()),
                    finish_reason: Some("tool_calls".to_string()),
                    prompt_tokens: Some(400),
                    completion_tokens: Some(32),
                },
            ],
            verifier_exit_code: Some(1),
            verifier_stdout: trunc.clone(),
            verifier_stderr: "pytest failed".to_string(),
        };

        let out_path = write_task_trace(&trace_dir, &trace).expect("write trace json");
        assert_eq!(
            out_path,
            trace_dir.join("reactor-safety-control.trace.json")
        );
        assert!(out_path.is_file());

        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&out_path).unwrap()).unwrap();
        assert_eq!(parsed["task_id"], "reactor-safety-control");
        assert_eq!(parsed["turns"], 2);
        assert_eq!(parsed["api_calls"], 2);
        assert_eq!(parsed["passed"], false);
        assert_eq!(parsed["done_signaled"], true);
        assert_eq!(parsed["verifier_exit_code"], 1);
        assert_eq!(parsed["verifier_stderr"], "pytest failed");
        assert_eq!(parsed["messages"][1]["action"], "tool_call:bash");
        assert_eq!(parsed["messages"][1]["finish_reason"], "tool_calls");
        assert_eq!(parsed["messages"][1]["prompt_tokens"], 400);
        assert_eq!(parsed["messages"][1]["completion_tokens"], 32);
        assert_eq!(
            parsed["messages"][1]["reasoning_preview"],
            "Inspect workspace first"
        );
    }

    #[test]
    fn tb_cli_parses_trace_dir_and_tool_mode_flags() {
        use crate::bench_suite::{BenchCli, BenchSubcommand};
        use clap::Parser;

        let cli_default = BenchCli::try_parse_from(["gen bench", "tb", "--dry-run"])
            .expect("parse default tb cli");
        match cli_default.command {
            BenchSubcommand::Tb(a) => {
                assert_eq!(a.tool_mode, TbToolMode::Native);
                assert!(a.trace_dir.is_none());
            }
            other => panic!("unexpected subcommand: {other:?}"),
        }

        let cli_custom = BenchCli::try_parse_from([
            "gen bench",
            "tb",
            "--suite",
            "science",
            "--slice",
            "smoke5",
            "--tool-mode",
            "text",
            "--trace-dir",
            "/tmp/tb-traces",
            "--dry-run",
        ])
        .expect("parse custom tb cli");
        match cli_custom.command {
            BenchSubcommand::Tb(a) => {
                assert_eq!(a.tool_mode, TbToolMode::Text);
                assert_eq!(a.trace_dir, Some(PathBuf::from("/tmp/tb-traces")));
                assert_eq!(a.slice, TbSlice::Smoke5);
            }
            other => panic!("unexpected subcommand: {other:?}"),
        }
    }
}
