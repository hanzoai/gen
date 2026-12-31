//! Composable Domain Toolkits (`--toolkit solve | factory | ops`, composable via `+`,
//! plus `--lazy` progressive tool mounting via `mount_tool`).
//!
//! Orthogonal, deterministic, zero-bloat tool surface composition:
//! - `solve` (default minimal): `["shell", "repl"]` — 0 extra schema bytes over baseline.
//! - `factory` (Software Factory): `["shell", "repl", "fs", "code", "memory", "hanzo"]`
//!   (plus lazy capability tags `["browser", "computer"]` with zero eager schema tax)
//! - `factory_lazy` (`--toolkit factory --lazy`): starts with core `["shell", "repl"]` +
//!   compact `mount_tool(name)` loader; `fs`, `code`, `memory`, `hanzo`, `browser`, `computer`
//!   attach to the wire `tools` array ONLY when mounted.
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

use super::boundary::{assert_engine_direct_url, resolve_workspace_path};
use super::repl::platform_repl_tool_schema;
use super::shell::{minimal_tools_json, platform_shell_tool_schema};

mod code_tool;
mod fs_tool;
mod memory_tool;

/// Canonical progressive loader tool name used in `--lazy` mode.
pub const MOUNT_TOOL_NAME: &str = "mount_tool";

/// Resolve any known tool identifier to its canonical `&'static str`.
pub fn canonical_tool_name(name: &str) -> Option<&'static str> {
    match name.trim() {
        "shell" => Some(PLATFORM_SHELL_TOOL_NAME),
        "repl" => Some(PLATFORM_REPL_TOOL_NAME),
        "fs" => Some("fs"),
        "code" => Some("code"),
        "hanzo" => Some("hanzo"),
        "browser" => Some("browser"),
        "computer" => Some("computer"),
        "mount_tool" => Some(MOUNT_TOOL_NAME),
        "memory" => Some("memory"),
        _ => None,
    }
}

/// Canonical domain toolkit identifiers (strict one-way naming, zero aliases).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolkitName {
    Solve,
    Factory,
    Ops,
}

impl ToolkitName {
    pub const fn as_str(self) -> &'static str {
        match self {
            ToolkitName::Solve => "solve",
            ToolkitName::Factory => "factory",
            ToolkitName::Ops => "ops",
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "solve" => Ok(ToolkitName::Solve),
            "factory" => Ok(ToolkitName::Factory),
            "ops" => Ok(ToolkitName::Ops),
            other => bail!(
                "unknown toolkit '{other}' (expected: solve | factory | ops, composable with '+')"
            ),
        }
    }

    /// Tools enabled by this individual toolkit in canonical order.
    pub const fn tools(self) -> &'static [&'static str] {
        match self {
            ToolkitName::Solve => &[PLATFORM_SHELL_TOOL_NAME, PLATFORM_REPL_TOOL_NAME],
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
            ToolkitName::Solve | ToolkitName::Ops => &[],
        }
    }
}

/// Composable toolkit specification parsed from `--toolkit <expr>` (e.g., `solve`, `factory`, `solve+ops`),
/// supporting both eager flat mounting and progressive `--lazy` mounting via `mount_tool`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ToolkitSpec {
    toolkits: Vec<ToolkitName>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    custom_label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    custom_eager: Option<Vec<String>>,
    #[serde(default)]
    lazy: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    lazy_pool: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    mounted: Vec<String>,
}

impl Default for ToolkitSpec {
    fn default() -> Self {
        Self::solve()
    }
}

impl ToolkitSpec {
    fn from_toolkits(toolkits: Vec<ToolkitName>) -> Self {
        Self {
            toolkits,
            custom_label: None,
            custom_eager: None,
            lazy: false,
            lazy_pool: Vec::new(),
            mounted: Vec::new(),
        }
    }

    pub fn solve() -> Self {
        Self::from_toolkits(vec![ToolkitName::Solve])
    }

    pub fn factory() -> Self {
        Self::from_toolkits(vec![ToolkitName::Factory])
    }

    /// Progressive lazy `factory` preset: starts with core `["shell", "repl"]` + compact
    /// `mount_tool(name)` loader so `fs`, `code`, `memory`, `hanzo`, `browser`, `computer`
    /// attach ONLY when invoked.
    pub fn factory_lazy() -> Self {
        Self::factory().with_lazy(true)
    }

    pub fn ops() -> Self {
        Self::from_toolkits(vec![ToolkitName::Ops])
    }

    /// Construct an explicit custom tool surface (used by pre-registered ablation arms `V0–V7`).
    pub fn from_explicit_tools(
        label: impl Into<String>,
        eager_tools: &[&str],
        lazy_tools: &[&str],
        lazy_mode: bool,
    ) -> Result<Self> {
        let mut eager = Vec::new();
        let mut seen = HashSet::new();
        for &raw in eager_tools {
            let name = canonical_tool_name(raw)
                .ok_or_else(|| anyhow!("unknown tool '{raw}' in explicit toolkit"))?;
            if seen.insert(name) {
                eager.push(name.to_string());
            }
        }
        let mut pool = Vec::new();
        let mut seen_lazy = HashSet::new();
        for &raw in lazy_tools {
            let name = canonical_tool_name(raw)
                .ok_or_else(|| anyhow!("unknown lazy tool '{raw}' in explicit toolkit"))?;
            if !seen.contains(name) && seen_lazy.insert(name) {
                pool.push(name.to_string());
            }
        }
        let effective_lazy = lazy_mode && !pool.is_empty();
        Ok(Self {
            toolkits: Vec::new(),
            custom_label: Some(label.into()),
            custom_eager: Some(eager),
            lazy: effective_lazy,
            lazy_pool: pool,
            mounted: Vec::new(),
        })
    }

    /// Enable or disable progressive lazy tool mounting (`--lazy`).
    ///
    /// When enabled on a toolkit with non-core tools or lazy capabilities, only core
    /// `shell` (and `repl` if included) plus `mount_tool` are advertised initially;
    /// all other domain/lazy tools move into the on-demand mount pool.
    pub fn with_lazy(mut self, enable: bool) -> Self {
        if !enable {
            self.lazy = false;
            return self;
        }
        if self.lazy {
            return self;
        }
        let current_tools = self.tool_names();
        let current_lazy = self.lazy_capabilities();
        let mut core = Vec::new();
        let mut pool = Vec::new();
        let mut seen_pool = HashSet::new();
        for tool in current_tools {
            if tool == PLATFORM_SHELL_TOOL_NAME || tool == PLATFORM_REPL_TOOL_NAME {
                core.push(tool.to_string());
            } else if tool != MOUNT_TOOL_NAME && seen_pool.insert(tool) {
                pool.push(tool.to_string());
            }
        }
        for cap in current_lazy {
            if seen_pool.insert(cap) {
                pool.push(cap.to_string());
            }
        }
        if pool.is_empty() {
            return self;
        }
        let base_expr = self.canonical_expr();
        self.custom_label = Some(format!("{base_expr}:lazy"));
        self.custom_eager = Some(core);
        self.lazy = true;
        self.lazy_pool = pool;
        self.mounted.clear();
        self
    }

    /// Parse a composable toolkit expression (`solve`, `factory`, `ops`, or `a+b`),
    /// deterministically deduplicated while failing closed on empty or unknown tokens.
    pub fn parse(expr: &str) -> Result<Self> {
        let trimmed = expr.trim();
        if trimmed.is_empty() {
            bail!("toolkit expression cannot be empty (expected: solve | factory | ops)");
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
        Ok(Self::from_toolkits(toolkits))
    }

    /// Underlying deduplicated toolkit list.
    pub fn toolkits(&self) -> &[ToolkitName] {
        &self.toolkits
    }

    /// True iff progressive lazy mounting via `mount_tool` is active.
    pub fn is_lazy(&self) -> bool {
        self.lazy
    }

    /// Tools currently dynamically mounted during this session.
    pub fn mounted_tools(&self) -> &[String] {
        &self.mounted
    }

    /// Tools available to be mounted via `mount_tool(name)` (not yet mounted).
    pub fn mountable_tools(&self) -> Vec<&'static str> {
        if !self.lazy {
            return Vec::new();
        }
        self.lazy_pool
            .iter()
            .filter(|t| !self.mounted.iter().any(|m| m == *t))
            .filter_map(|t| canonical_tool_name(t))
            .collect()
    }

    /// Dynamically mount a lazy tool by name so subsequent turns attach its schema on the wire.
    pub fn mount(&mut self, raw_name: &str) -> Result<Value> {
        let trimmed = raw_name.trim();
        if trimmed.is_empty() {
            bail!("mount_tool requires non-empty string 'name'");
        }
        let Some(name) = canonical_tool_name(trimmed) else {
            bail!(
                "mount_tool FAILED CLOSED: unknown tool '{trimmed}' (available: {:?})",
                self.mountable_tools()
            );
        };
        if !self.lazy_pool.iter().any(|t| t == name) {
            bail!(
                "mount_tool FAILED CLOSED: tool '{name}' is not in this session's lazy pool {:?}",
                self.lazy_pool
            );
        }
        let already_mounted = self.mounted.iter().any(|m| m == name);
        if !already_mounted {
            self.mounted.push(name.to_string());
        }
        let schema = schema_for_tool(name).unwrap_or(Value::Null);
        let acct = self.accounting();
        Ok(json!({
            "mounted": name,
            "already_mounted": already_mounted,
            "active_tools": acct.tools,
            "tool_schema_bytes": acct.tool_schema_bytes,
            "remaining_mountable": self.mountable_tools(),
            "schema": schema,
        }))
    }

    /// Canonical `+`-joined toolkit expression (e.g. `"solve"`, `"solve+ops"`, `"factory:lazy"`).
    pub fn canonical_expr(&self) -> String {
        if let Some(label) = &self.custom_label {
            return label.clone();
        }
        self.toolkits
            .iter()
            .map(|t| t.as_str())
            .collect::<Vec<_>>()
            .join("+")
    }

    /// True iff this specification matches the exact default minimal pair (`["shell", "repl"]`).
    pub fn is_default_minimal(&self) -> bool {
        if self.lazy || !self.lazy_pool.is_empty() || !self.mounted.is_empty() {
            return false;
        }
        let names = self.tool_names();
        names.as_slice() == [PLATFORM_SHELL_TOOL_NAME, PLATFORM_REPL_TOOL_NAME]
    }

    /// Deterministic deduplicated union of active model-facing tool names sent on the wire.
    pub fn tool_names(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        if let Some(eager) = &self.custom_eager {
            for raw in eager {
                if let Some(name) = canonical_tool_name(raw) {
                    if seen.insert(name) {
                        out.push(name);
                    }
                }
            }
        } else {
            for tk in &self.toolkits {
                for &tool in tk.tools() {
                    if seen.insert(tool) {
                        out.push(tool);
                    }
                }
            }
        }
        if self.lazy && seen.insert(MOUNT_TOOL_NAME) {
            out.push(MOUNT_TOOL_NAME);
        }
        for raw in &self.mounted {
            if let Some(name) = canonical_tool_name(raw) {
                if seen.insert(name) {
                    out.push(name);
                }
            }
        }
        out
    }

    /// Deterministic deduplicated union of lazy capability tags (zero eager schema tax).
    pub fn lazy_capabilities(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        if self.lazy || !self.lazy_pool.is_empty() {
            for raw in &self.lazy_pool {
                if let Some(name) = canonical_tool_name(raw) {
                    if seen.insert(name) {
                        out.push(name);
                    }
                }
            }
            return out;
        }
        for tk in &self.toolkits {
            for &cap in tk.lazy_capabilities() {
                if seen.insert(cap) {
                    out.push(cap);
                }
            }
        }
        out
    }

    /// True iff `tool_name` is permitted on the active wire surface right now.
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

/// What a domain tool runs against.
pub struct ToolCtx<'a> {
    pub workspace: &'a Path,
    pub sandbox_mode: &'a str,
    pub toolkit: &'a ToolkitSpec,
    pub checkpoint_sha256: Option<&'a str>,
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

/// Compact wire schema for a single tool by canonical name.
pub fn schema_for_tool(name: &str) -> Option<Value> {
    match name {
        PLATFORM_SHELL_TOOL_NAME => Some(platform_shell_tool_schema()),
        PLATFORM_REPL_TOOL_NAME => Some(platform_repl_tool_schema()),
        MOUNT_TOOL_NAME => Some(json!({
            "type": "function",
            "function": {
                "name": MOUNT_TOOL_NAME,
                "description": "Mount an on-demand lazy tool by name for subsequent turns.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string" }
                    },
                    "required": ["name"]
                }
            }
        })),
        "fs" => Some(json!({
            "type": "function",
            "function": {
                "name": "fs",
                "description": "Workspace-confined fs ops (read|edit|write|glob|grep|list|stat) with line ranges, atomic multi-hunk unique edit, spill-to-file, and HIP-0369 §14 safety boundaries.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "op": { "type": "string", "enum": ["read", "edit", "write", "glob", "grep", "list", "stat"] },
                        "path": { "type": "string" },
                        "start_line": { "type": "integer", "minimum": 1 },
                        "end_line": { "type": "integer", "minimum": 1 },
                        "content": { "type": "string" },
                        "old_text": { "type": "string" },
                        "new_text": { "type": "string" },
                        "edits": { "type": "array", "items": { "type": "object", "properties": { "old_text": { "type": "string" }, "new_text": { "type": "string" } }, "required": ["old_text", "new_text"] } },
                        "pattern": { "type": "string" },
                        "glob": { "type": "string" },
                        "case_insensitive": { "type": "boolean" },
                        "max_bytes": { "type": "integer" },
                        "max_results": { "type": "integer" }
                    },
                    "required": ["op"]
                }
            }
        })),
        "code" => Some(json!({
            "type": "function",
            "function": {
                "name": "code",
                "description": "Pure-Rust workspace symbol indexer & outline helper over .rs/.ts/.tsx/.py/.go (symbols|find_def|find_refs|outline|search|patch).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "op": { "type": "string", "enum": ["symbols", "find_def", "find_refs", "outline", "search", "patch"] },
                        "path": { "type": "string" },
                        "symbol": { "type": "string" },
                        "kind": { "type": "string" },
                        "query": { "type": "string" },
                        "pattern": { "type": "string" },
                        "old_text": { "type": "string" },
                        "new_text": { "type": "string" }
                    },
                    "required": ["op"]
                }
            }
        })),
        "memory" => Some(json!({
            "type": "function",
            "function": {
                "name": "memory",
                "description": "HMEM 2.0 5-timescale workspace memory store (ephemeral|session|project|skill|canonical) with provenance, tags, confidence, tombstones, SHA-256 integrity, and sealed-benchmark refusal.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "op": { "type": "string", "enum": ["recall", "store", "invalidate", "list", "verify"] },
                        "id": { "type": "string" },
                        "timescale": { "type": "string", "enum": ["ephemeral", "session", "project", "skill", "canonical"] },
                        "content": { "type": "string" },
                        "query": { "type": "string" },
                        "provenance": { "type": "string" },
                        "tags": { "type": "array", "items": { "type": "string" } },
                        "confidence": { "type": "number" },
                        "reason": { "type": "string" },
                        "limit": { "type": "integer" }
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
        "browser" => Some(json!({
            "type": "function",
            "function": {
                "name": "browser",
                "description": "Confined HTML/DOM inspector and loopback page verifier (status|inspect_html|check_loopback).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "op": { "type": "string", "enum": ["status", "inspect_html", "check_loopback"] },
                        "path": { "type": "string" },
                        "url": { "type": "string" }
                    },
                    "required": ["op"]
                }
            }
        })),
        "computer" => Some(json!({
            "type": "function",
            "function": {
                "name": "computer",
                "description": "Confined host/display environment diagnostics (status|env_check).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "op": { "type": "string", "enum": ["status", "env_check"] }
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
    let lazy = spec.lazy_capabilities();
    if extra.is_empty() && lazy.is_empty() {
        return None;
    }
    let mut lines = Vec::new();
    if !extra.is_empty() {
        lines.push(format!(
            "Active toolkit `{}` adds domain primitives: {}. All primitives enforce HIP-0369 §14 immutable safety boundaries (verifiers, sealed benchmarks, exclusion manifests, audit logs, and promotion gates cannot be mutated).",
            spec.canonical_expr(),
            extra.join(", ")
        ));
    }
    if !lazy.is_empty() {
        if spec.is_lazy() {
            lines.push(format!(
                "Lazy tools available on demand via `mount_tool(name)`: {}.",
                lazy.join(", ")
            ));
        } else {
            lines.push(format!(
                "Lazy capabilities available on demand: {}.",
                lazy.join(", ")
            ));
        }
    }
    Some(lines.join("\n"))
}

/// True iff `name` is a native domain tool handled by [`execute_domain_tool`].
pub fn is_domain_tool(name: &str) -> bool {
    matches!(name, "fs" | "code" | "memory" | "hanzo" | "browser" | "computer")
}

/// Execute `fs`, `code`, `memory`, `hanzo`, `browser`, or `computer` natively inside workspace confinement.
pub fn execute_domain_tool(ctx: &ToolCtx<'_>, tool_name: &str, args: &Value) -> Result<Value> {
    match tool_name {
        "fs" => fs_tool::exec_fs(ctx, args),
        "code" => code_tool::exec_code(ctx, args),
        "memory" => memory_tool::exec_memory(ctx, args),
        "hanzo" => exec_hanzo(ctx, args),
        "browser" => exec_browser(ctx, args),
        "computer" => exec_computer(ctx, args),
        other => bail!("unknown domain tool '{other}'"),
    }
}

fn exec_hanzo(ctx: &ToolCtx<'_>, args: &Value) -> Result<Value> {
    let op = args
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            anyhow!("hanzo requires string 'op' (status | capabilities | ledger_info)")
        })?;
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
            "toolkits": ["solve", "factory", "factory:lazy", "ops"],
            "active": ctx.toolkit.accounting(),
        })),
        "ledger_info" => {
            let rsi_dir = ctx.workspace.join(".hanzo/rsi");
            let has_memory = rsi_dir.join("memory.jsonl").is_file();
            Ok(json!({
                "op": "ledger_info",
                "workspace_rsi_dir": rsi_dir.display().to_string(),
                "has_memory_ledger": has_memory,
                "active_toolkit": ctx.toolkit.canonical_expr(),
            }))
        }
        other => bail!("unknown hanzo op '{other}' (expected: status | capabilities | ledger_info)"),
    }
}

fn exec_browser(ctx: &ToolCtx<'_>, args: &Value) -> Result<Value> {
    let op = args
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("browser requires string 'op' (status | inspect_html | check_loopback)"))?;
    match op {
        "status" => Ok(json!({
            "op": "status",
            "confined": !ctx.sandbox_mode.eq_ignore_ascii_case("danger-full-access"),
            "workspace": ctx.workspace.display().to_string(),
        })),
        "inspect_html" => {
            let raw_path = args
                .get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("browser inspect_html requires string 'path'"))?;
            let p = resolve_workspace_path(ctx.workspace, raw_path, ctx.sandbox_mode, false)?;
            let html = std::fs::read_to_string(&p)
                .with_context(|| format!("reading HTML '{}'", p.display()))?;
            let lower = html.to_ascii_lowercase();
            let title = lower.find("<title>").and_then(|s| {
                let start = s + 7;
                lower[start..].find("</title>").map(|e| html[start..start + e].trim().to_string())
            });
            let links = lower.matches("<a ").count() + lower.matches("<a>").count();
            let forms = lower.matches("<form").count();
            let scripts = lower.matches("<script").count();
            Ok(json!({
                "op": "inspect_html",
                "path": raw_path,
                "bytes": html.len(),
                "title": title,
                "links": links,
                "forms": forms,
                "scripts": scripts,
            }))
        }
        "check_loopback" => {
            let url = args
                .get("url")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("browser check_loopback requires string 'url'"))?;
            let clean = assert_engine_direct_url(url)?;
            Ok(json!({
                "op": "check_loopback",
                "url": clean,
                "direct_allowed": true,
            }))
        }
        other => bail!("unknown browser op '{other}' (expected: status | inspect_html | check_loopback)"),
    }
}

fn exec_computer(ctx: &ToolCtx<'_>, args: &Value) -> Result<Value> {
    let op = args
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("computer requires string 'op' (status | env_check)"))?;
    match op {
        "status" => Ok(json!({
            "op": "status",
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "sandbox_mode": ctx.sandbox_mode,
            "display_present": std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some(),
        })),
        "env_check" => Ok(json!({
            "op": "env_check",
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "cpus": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
            "workspace": ctx.workspace.display().to_string(),
        })),
        other => bail!("unknown computer op '{other}' (expected: status | env_check)"),
    }
}
