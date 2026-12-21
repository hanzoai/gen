//! Composable Domain Toolkits (`--toolkit solve | rsi | factory | ops`, composable via `+`).
//!
//! Orthogonal, deterministic, zero-bloat tool surface composition:
//! - `solve` (default minimal): `["shell", "repl"]` — 0 extra schema bytes over baseline.
//! - `rsi` (Full Zen 8 Neural Hacking / Recursive Self-Improvement):
//!   `["shell", "repl", "corpus", "probe", "edit", "quant", "memory", "harness", "eval"]`
//! - `factory` (Software Factory): `["shell", "repl", "fs", "code", "memory", "hanzo"]`
//!   (plus lazy capability tags `["browser", "computer"]` with zero eager schema tax)
//! - `ops` (Operations): `["shell", "hanzo"]`

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fmt;
use std::path::Path;
use std::str::FromStr;

use crate::contract::{
    serialized_tool_schema_bytes, PLATFORM_REPL_TOOL_NAME, PLATFORM_SHELL_TOOL_NAME,
};

use super::repl::platform_repl_tool_schema;
use super::rsi::boundary::{atomic_write_bytes, resolve_workspace_path, sha256_bytes};
use super::rsi::{is_rsi_tool, rsi_tool_schema, RsiExecCtx};
use super::shell::{minimal_tools_json, platform_shell_tool_schema};

/// Canonical domain toolkit identifiers (strict one-way naming, zero aliases).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolkitName {
    Solve,
    Rsi,
    Factory,
    Ops,
}

impl ToolkitName {
    pub const fn as_str(self) -> &'static str {
        match self {
            ToolkitName::Solve => "solve",
            ToolkitName::Rsi => "rsi",
            ToolkitName::Factory => "factory",
            ToolkitName::Ops => "ops",
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "solve" => Ok(ToolkitName::Solve),
            "rsi" => Ok(ToolkitName::Rsi),
            "factory" => Ok(ToolkitName::Factory),
            "ops" => Ok(ToolkitName::Ops),
            other => bail!(
                "unknown toolkit '{other}' (expected: solve | rsi | factory | ops, composable with '+')"
            ),
        }
    }

    /// Tools enabled by this individual toolkit in canonical order.
    pub const fn tools(self) -> &'static [&'static str] {
        match self {
            ToolkitName::Solve => &[PLATFORM_SHELL_TOOL_NAME, PLATFORM_REPL_TOOL_NAME],
            ToolkitName::Rsi => &[
                PLATFORM_SHELL_TOOL_NAME,
                PLATFORM_REPL_TOOL_NAME,
                "corpus",
                "probe",
                "edit",
                "quant",
                "memory",
                "harness",
                "eval",
            ],
            ToolkitName::Factory => &[
                PLATFORM_SHELL_TOOL_NAME,
                PLATFORM_REPL_TOOL_NAME,
                "fs",
                "code",
                "memory",
                "hanzo",
            ],
            ToolkitName::Ops => &[PLATFORM_SHELL_TOOL_NAME, "hanzo"],
        }
    }

    /// Lazy capability tags associated with this toolkit (zero eager schema tax).
    pub const fn lazy_capabilities(self) -> &'static [&'static str] {
        match self {
            ToolkitName::Factory => &["browser", "computer"],
            ToolkitName::Solve | ToolkitName::Rsi | ToolkitName::Ops => &[],
        }
    }
}

/// Composable toolkit specification parsed from `--toolkit <expr>` (e.g., `solve`, `rsi`, `rsi+factory`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ToolkitSpec {
    toolkits: Vec<ToolkitName>,
}

impl Default for ToolkitSpec {
    fn default() -> Self {
        Self::solve()
    }
}

impl ToolkitSpec {
    pub fn solve() -> Self {
        Self {
            toolkits: vec![ToolkitName::Solve],
        }
    }

    pub fn rsi() -> Self {
        Self {
            toolkits: vec![ToolkitName::Rsi],
        }
    }

    pub fn factory() -> Self {
        Self {
            toolkits: vec![ToolkitName::Factory],
        }
    }

    pub fn ops() -> Self {
        Self {
            toolkits: vec![ToolkitName::Ops],
        }
    }

    /// Parse a composable toolkit expression (`solve`, `rsi`, `factory`, `ops`, or `a+b`),
    /// deterministically deduplicated while failing closed on empty or unknown tokens.
    pub fn parse(expr: &str) -> Result<Self> {
        let trimmed = expr.trim();
        if trimmed.is_empty() {
            bail!("toolkit expression cannot be empty (expected: solve | rsi | factory | ops)");
        }
        let mut toolkits = Vec::new();
        let mut seen = HashSet::new();
        for part in trimmed.split('+') {
            let token = part.trim();
            if token.is_empty() {
                bail!("malformed toolkit expression '{expr}': empty segment around '+'");
            }
            let name = ToolkitName::parse(token)?;
            if seen.insert(name) {
                toolkits.push(name);
            }
        }
        Ok(Self { toolkits })
    }

    /// Underlying deduplicated toolkit list.
    pub fn toolkits(&self) -> &[ToolkitName] {
        &self.toolkits
    }

    /// Canonical `+`-joined toolkit expression (e.g. `"solve"`, `"rsi+factory"`).
    pub fn canonical_expr(&self) -> String {
        self.toolkits
            .iter()
            .map(|t| t.as_str())
            .collect::<Vec<_>>()
            .join("+")
    }

    /// True iff this specification matches the exact default minimal pair (`["shell", "repl"]`).
    pub fn is_default_minimal(&self) -> bool {
        let names = self.tool_names();
        names.as_slice() == [PLATFORM_SHELL_TOOL_NAME, PLATFORM_REPL_TOOL_NAME]
    }

    /// Deterministic deduplicated union of model-facing tool names across all composed toolkits.
    pub fn tool_names(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for tk in &self.toolkits {
            for &tool in tk.tools() {
                if seen.insert(tool) {
                    out.push(tool);
                }
            }
        }
        out
    }

    /// Deterministic deduplicated union of optional lazy capability tags.
    pub fn lazy_capabilities(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for tk in &self.toolkits {
            for &cap in tk.lazy_capabilities() {
                if seen.insert(cap) {
                    out.push(cap);
                }
            }
        }
        out
    }

    /// True iff `tool_name` is permitted by this active toolkit specification.
    pub fn allows_tool(&self, tool_name: &str) -> bool {
        self.tool_names().contains(&tool_name)
    }

    /// Compute exact wire schema-byte accounting for Science Ledger ablations.
    pub fn accounting(&self) -> ToolkitAccounting {
        let tools_val = toolkit_tools_json(self);
        let tools: Vec<String> = self.tool_names().into_iter().map(str::to_string).collect();
        let lazy_capabilities: Vec<String> = self
            .lazy_capabilities()
            .into_iter()
            .map(str::to_string)
            .collect();
        ToolkitAccounting {
            toolkit: self.canonical_expr(),
            effective_tool_count: tools.len(),
            tool_schema_bytes: serialized_tool_schema_bytes(&tools_val),
            tools,
            lazy_capabilities,
        }
    }
}

impl fmt::Display for ToolkitSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.canonical_expr())
    }
}

impl FromStr for ToolkitSpec {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

/// Clap value parser for `--toolkit`.
pub fn parse_cli_toolkit(raw: &str) -> std::result::Result<ToolkitSpec, String> {
    ToolkitSpec::parse(raw).map_err(|e| e.to_string())
}

/// Exact serialized tool schema accounting for a [`ToolkitSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolkitAccounting {
    pub toolkit: String,
    pub effective_tool_count: usize,
    pub tool_schema_bytes: usize,
    pub tools: Vec<String>,
    pub lazy_capabilities: Vec<String>,
}

/// Build the OpenAI-compatible `tools` JSON array for `spec`.
///
/// For default `solve` (`["shell", "repl"]`), delegates verbatim to [`minimal_tools_json()`]
/// with zero extra schema bytes.
pub fn toolkit_tools_json(spec: &ToolkitSpec) -> Value {
    if spec.is_default_minimal() {
        return minimal_tools_json();
    }
    let arr: Vec<Value> = spec
        .tool_names()
        .into_iter()
        .filter_map(schema_for_tool)
        .collect();
    Value::Array(arr)
}

fn schema_for_tool(name: &str) -> Option<Value> {
    match name {
        PLATFORM_SHELL_TOOL_NAME => Some(platform_shell_tool_schema()),
        PLATFORM_REPL_TOOL_NAME => Some(platform_repl_tool_schema()),
        n if is_rsi_tool(n) => rsi_tool_schema(n),
        "fs" => Some(json!({
            "type": "function",
            "function": {
                "name": "fs",
                "description": "Workspace-confined filesystem operations (read|write|list|stat) enforcing HIP-0369 §14 immutable safety boundaries.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "op": { "type": "string", "enum": ["read", "write", "list", "stat"] },
                        "path": { "type": "string" },
                        "content": { "type": "string" },
                        "max_bytes": { "type": "integer" }
                    },
                    "required": ["op", "path"]
                }
            }
        })),
        "code" => Some(json!({
            "type": "function",
            "function": {
                "name": "code",
                "description": "Workspace-confined code search, symbol index, and exact string patch enforcing HIP-0369 §14 immutable boundaries.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "op": { "type": "string", "enum": ["search", "symbols", "patch"] },
                        "path": { "type": "string" },
                        "pattern": { "type": "string" },
                        "old_text": { "type": "string" },
                        "new_text": { "type": "string" }
                    },
                    "required": ["op"]
                }
            }
        })),
        "hanzo" => Some(json!({
            "type": "function",
            "function": {
                "name": "hanzo",
                "description": "Read-only Hanzo platform/workspace diagnostics: active toolkit accounting, workspace status, and Science Ledger status.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "op": { "type": "string", "enum": ["status", "capabilities", "ledger_info"] }
                    },
                    "required": ["op"]
                }
            }
        })),
        _ => None,
    }
}

/// Optional byte-stable system prompt addendum for non-minimal toolkits.
/// Always `None` for `solve` so `MINIMAL_SYSTEM_PROMPT` stays 100% byte-identical.
pub fn toolkit_system_prompt_section(spec: &ToolkitSpec) -> Option<String> {
    if spec.is_default_minimal() {
        return None;
    }
    let extra: Vec<&str> = spec
        .tool_names()
        .into_iter()
        .filter(|&t| t != PLATFORM_SHELL_TOOL_NAME && t != PLATFORM_REPL_TOOL_NAME)
        .collect();
    if extra.is_empty() {
        return None;
    }
    let mut lines = vec![format!(
        "Active toolkit `{}` adds domain primitives: {}. All primitives enforce HIP-0369 §14 immutable safety boundaries (verifiers, sealed benchmarks, exclusion manifests, audit logs, and promotion gates cannot be mutated).",
        spec.canonical_expr(),
        extra.join(", ")
    )];
    let lazy = spec.lazy_capabilities();
    if !lazy.is_empty() {
        lines.push(format!("Lazy capabilities available on demand: {}.", lazy.join(", ")));
    }
    Some(lines.join("\n"))
}

/// True iff `name` is a native domain tool handled by [`execute_domain_tool`].
pub fn is_domain_tool(name: &str) -> bool {
    matches!(name, "fs" | "code" | "hanzo")
}

/// Execute `fs`, `code`, or `hanzo` natively inside workspace confinement.
pub fn execute_domain_tool(ctx: &RsiExecCtx<'_>, tool_name: &str, args: &Value) -> Result<Value> {
    match tool_name {
        "fs" => exec_fs(ctx, args),
        "code" => exec_code(ctx, args),
        "hanzo" => exec_hanzo(ctx, args),
        other => bail!("unknown domain tool '{other}'"),
    }
}

fn exec_fs(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let op = args
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("fs requires string 'op' (read | write | list | stat)"))?;
    let raw_path = args
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("fs requires string 'path'"))?;

    match op {
        "read" => {
            let p = resolve_workspace_path(ctx.workspace, raw_path, ctx.sandbox_mode, false)?;
            let max_bytes = args
                .get("max_bytes")
                .and_then(Value::as_u64)
                .unwrap_or(64 * 1024) as usize;
            let data = std::fs::read(&p)
                .with_context(|| format!("reading '{}'", p.display()))?;
            let truncated = data.len() > max_bytes;
            let slice = &data[..data.len().min(max_bytes)];
            Ok(json!({
                "op": "read",
                "path": raw_path,
                "bytes": data.len(),
                "truncated": truncated,
                "sha256": sha256_bytes(&data),
                "content": String::from_utf8_lossy(slice),
            }))
        }
        "write" => {
            if ctx.sandbox_mode.eq_ignore_ascii_case("read-only") {
                bail!("fs write refused in read-only sandbox");
            }
            let p = resolve_workspace_path(ctx.workspace, raw_path, ctx.sandbox_mode, true)?;
            let content = args
                .get("content")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("fs write requires string 'content'"))?;
            atomic_write_bytes(&p, content.as_bytes())?;
            Ok(json!({
                "op": "write",
                "path": raw_path,
                "bytes": content.len(),
                "sha256": sha256_bytes(content.as_bytes()),
            }))
        }
        "list" => {
            let p = resolve_workspace_path(ctx.workspace, raw_path, ctx.sandbox_mode, false)?;
            let mut entries = Vec::new();
            for entry in std::fs::read_dir(&p)
                .with_context(|| format!("listing '{}'", p.display()))?
                .filter_map(std::result::Result::ok)
            {
                let name = entry.file_name().to_string_lossy().into_owned();
                let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
                entries.push(json!({ "name": name, "is_dir": is_dir }));
            }
            entries.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
            Ok(json!({
                "op": "list",
                "path": raw_path,
                "count": entries.len(),
                "entries": entries,
            }))
        }
        "stat" => {
            let p = resolve_workspace_path(ctx.workspace, raw_path, ctx.sandbox_mode, false)?;
            let meta = std::fs::metadata(&p)
                .with_context(|| format!("stat '{}'", p.display()))?;
            Ok(json!({
                "op": "stat",
                "path": raw_path,
                "is_file": meta.is_file(),
                "is_dir": meta.is_dir(),
                "bytes": meta.len(),
            }))
        }
        other => bail!("unknown fs op '{other}' (expected: read | write | list | stat)"),
    }
}

fn exec_code(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let op = args
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("code requires string 'op' (search | symbols | patch)"))?;

    match op {
        "search" => {
            let pattern = args
                .get("pattern")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow!("code search requires non-empty 'pattern'"))?;
            let root_raw = args.get("path").and_then(Value::as_str).unwrap_or(".");
            let root = resolve_workspace_path(ctx.workspace, root_raw, ctx.sandbox_mode, false)?;
            let mut matches = Vec::new();
            search_dir_text(ctx.workspace, &root, pattern, &mut matches, 100);
            Ok(json!({
                "op": "search",
                "pattern": pattern,
                "count": matches.len(),
                "matches": matches,
            }))
        }
        "symbols" => {
            let raw_path = args
                .get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("code symbols requires string 'path'"))?;
            let p = resolve_workspace_path(ctx.workspace, raw_path, ctx.sandbox_mode, false)?;
            let text = std::fs::read_to_string(&p)
                .with_context(|| format!("reading '{}'", p.display()))?;
            let mut syms = Vec::new();
            for (idx, line) in text.lines().enumerate() {
                let t = line.trim_start();
                let is_sym = [
                    "pub fn ", "fn ", "pub async fn ", "async fn ", "pub struct ", "struct ",
                    "pub enum ", "enum ", "pub trait ", "trait ", "def ", "class ", "func ",
                    "export function ", "function ",
                ]
                .iter()
                .any(|kw| t.starts_with(kw));
                if is_sym {
                    syms.push(json!({ "line": idx + 1, "signature": t.chars().take(120).collect::<String>() }));
                }
            }
            Ok(json!({
                "op": "symbols",
                "path": raw_path,
                "count": syms.len(),
                "symbols": syms,
            }))
        }
        "patch" => {
            if ctx.sandbox_mode.eq_ignore_ascii_case("read-only") {
                bail!("code patch refused in read-only sandbox");
            }
            let raw_path = args
                .get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("code patch requires string 'path'"))?;
            let old_text = args
                .get("old_text")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("code patch requires string 'old_text'"))?;
            let new_text = args
                .get("new_text")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("code patch requires string 'new_text'"))?;
            let p = resolve_workspace_path(ctx.workspace, raw_path, ctx.sandbox_mode, true)?;
            let original = std::fs::read_to_string(&p)
                .with_context(|| format!("reading '{}'", p.display()))?;
            if old_text.is_empty() {
                bail!("code patch requires non-empty 'old_text'");
            }
            if !original.contains(old_text) {
                bail!("code patch FAILED CLOSED: 'old_text' not found in '{raw_path}'");
            }
            let updated = original.replacen(old_text, new_text, 1);
            atomic_write_bytes(&p, updated.as_bytes())?;
            Ok(json!({
                "op": "patch",
                "path": raw_path,
                "patched": true,
                "sha256": sha256_bytes(updated.as_bytes()),
            }))
        }
        other => bail!("unknown code op '{other}' (expected: search | symbols | patch)"),
    }
}

fn search_dir_text(
    workspace: &Path,
    dir: &Path,
    pattern: &str,
    out: &mut Vec<Value>,
    limit: usize,
) {
    if out.len() >= limit {
        return;
    }
    if dir.is_file() {
        if let Ok(text) = std::fs::read_to_string(dir) {
            let rel = dir.strip_prefix(workspace).unwrap_or(dir).display().to_string();
            for (idx, line) in text.lines().enumerate() {
                if line.contains(pattern) {
                    out.push(json!({
                        "file": rel,
                        "line": idx + 1,
                        "text": line.trim().chars().take(160).collect::<String>(),
                    }));
                    if out.len() >= limit {
                        return;
                    }
                }
            }
        }
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<_> = entries.filter_map(std::result::Result::ok).map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        if out.len() >= limit {
            break;
        }
        if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
            if matches!(name, ".git" | "target" | "node_modules") {
                continue;
            }
        }
        search_dir_text(workspace, &p, pattern, out, limit);
    }
}

fn exec_hanzo(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let op = args
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("hanzo requires string 'op' (status | capabilities | ledger_info)"))?;
    match op {
        "status" => Ok(json!({
            "op": "status",
            "workspace": ctx.workspace.display().to_string(),
            "sandbox_mode": ctx.sandbox_mode,
            "checkpoint_sha256": ctx.checkpoint_sha256,
            "toolkit": ctx.toolkit.accounting(),
        })),
        "capabilities" => Ok(json!({
            "op": "capabilities",
            "toolkits": ["solve", "rsi", "factory", "ops"],
            "active": ctx.toolkit.accounting(),
        })),
        "ledger_info" => {
            let rsi_dir = ctx.workspace.join(".hanzo/rsi");
            let has_memory = rsi_dir.join("memory.jsonl").is_file();
            let has_harness_cfg = rsi_dir.join("harness_config.json").is_file();
            Ok(json!({
                "op": "ledger_info",
                "workspace_rsi_dir": rsi_dir.display().to_string(),
                "has_memory_ledger": has_memory,
                "has_harness_config": has_harness_cfg,
                "active_toolkit": ctx.toolkit.canonical_expr(),
            }))
        }
        other => bail!("unknown hanzo op '{other}' (expected: status | capabilities | ledger_info)"),
    }
}
