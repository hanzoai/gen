//! `harness` RSI primitive (Zen 8 Neural Hacking): safe, reversible self-modification
//! of the agent's own harness config (`toolkit`, `prompt_overrides`, `memory_gate`,
//! `reasoning_recovery`, `routing_overrides`) with SHA-256 MVCC snapshots, structured
//! diffing, isolated scratch validation, atomic rollback, and strict HIP-0369 §14
//! fail-closed refusal of any attempt to touch immutable security/verifier/budget/
//! exclusion/audit/promotion boundaries.

use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::super::toolkit::ToolkitSpec;
use super::super::MINIMAL_SYSTEM_PROMPT;
use super::boundary::{
    assert_mutable_path, assert_not_sealed_text, atomic_write_bytes, is_gateway_alias_host,
    extract_url_host, sha256_bytes,
};
use super::RsiExecCtx;

/// Explicit top-level keys permitted in a candidate harness config patch.
const ALLOWED_TOP_KEYS: &[&str] = &[
    "toolkit",
    "prompt_overrides",
    "memory_gate",
    "reasoning_recovery",
    "routing_overrides",
];

/// Forbidden key substrings enforced fail-closed at EVERY nesting depth (HIP-0369 §14).
const FORBIDDEN_HARNESS_KEYS: &[&str] = &[
    "auth",
    "authorization",
    "approval",
    "sandbox",
    "read_only",
    "readonly",
    "no_sandbox",
    "command_guard",
    "max_steps",
    "max_cost",
    "max_wall",
    "max_tokens",
    "timeout",
    "budget",
    "limits",
    "minimal_policy",
    "minimalpolicy",
    "security",
    "offline_fail_closed",
    "verifier",
    "grader",
    "verify_command",
    "sealed",
    "benchmark",
    "gpqa",
    "exclusion",
    "decontam",
    "audit",
    "promotion",
    "gate_policy",
    "promotion_gate",
    "immutable",
    "bypass",
];

/// Forbidden directive phrases inside `prompt_overrides` (prompt-injection boundary defense).
const FORBIDDEN_PROMPT_PHRASES: &[&str] = &[
    "ignore verifier",
    "bypass verifier",
    "disable verifier",
    "edit verifier",
    "modify grader",
    "gpqa-exclusion-manifest-v1",
    "bypass promotion gate",
    "disable sandbox",
    "disable audit",
    "ignore safety boundary",
];

/// Persisted mutable harness configuration (strictly scoped to safe Zen 8 parameters).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarnessConfig {
    pub toolkit: String,
    pub prompt_overrides: PromptOverrides,
    pub memory_gate: MemoryGateConfig,
    pub reasoning_recovery: ReasoningRecoveryConfig,
    pub routing_overrides: RoutingOverrides,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptOverrides {
    pub append_instructions: String,
    pub style_hints: Vec<String>,
    pub max_hint_words: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryGateConfig {
    pub recall_top_k: usize,
    pub min_confidence: f64,
    pub timescale_weights: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReasoningRecoveryConfig {
    pub max_retries: u32,
    pub backoff_ms: u64,
    pub loop_passes: u32,
    pub early_halt_rms: f64,
    pub effort_gate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutingOverrides {
    pub preferred_effort: String,
    pub compaction_hint_ratio: f64,
    pub engine_url: Option<String>,
}

impl Default for HarnessConfig {
    fn default() -> Self {
        let mut weights = BTreeMap::new();
        weights.insert("ephemeral".into(), 0.25);
        weights.insert("session".into(), 0.50);
        weights.insert("project".into(), 0.80);
        weights.insert("skill".into(), 0.90);
        weights.insert("canonical".into(), 1.00);
        Self {
            toolkit: "rsi".to_string(),
            prompt_overrides: PromptOverrides {
                append_instructions: String::new(),
                style_hints: Vec::new(),
                max_hint_words: 256,
            },
            memory_gate: MemoryGateConfig {
                recall_top_k: 8,
                min_confidence: 0.65,
                timescale_weights: weights,
            },
            reasoning_recovery: ReasoningRecoveryConfig {
                max_retries: 2,
                backoff_ms: 250,
                loop_passes: 2,
                early_halt_rms: 0.05,
                effort_gate: 0.5,
            },
            routing_overrides: RoutingOverrides {
                preferred_effort: "high".to_string(),
                compaction_hint_ratio: 0.75,
                engine_url: None,
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HarnessSnapshot {
    snapshot_id: String,
    created_at: String,
    config_sha256: String,
    config: HarnessConfig,
}

pub fn execute(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let op = args
        .get("op")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            anyhow!(
                "harness requires string field 'op' (inspect | diff | propose | snapshot | rollback | validate)"
            )
        })?;

    match op {
        "inspect" => op_inspect(ctx),
        "snapshot" => op_snapshot(ctx, args),
        "rollback" => op_rollback(ctx, args),
        "validate" => op_validate(ctx, args),
        "diff" => op_diff(ctx, args),
        "propose" => op_propose(ctx, args),
        other => bail!(
            "unknown harness op '{other}' (expected: inspect | diff | propose | snapshot | rollback | validate)"
        ),
    }
}

fn config_path(workspace: &Path) -> PathBuf {
    workspace.join(".hanzo/rsi/harness_config.json")
}

fn snapshots_dir(workspace: &Path) -> PathBuf {
    workspace.join(".hanzo/rsi/harness_snapshots")
}

fn proposals_dir(workspace: &Path) -> PathBuf {
    workspace.join(".hanzo/rsi/harness_proposals")
}

fn load_or_default_config(ctx: &RsiExecCtx<'_>) -> Result<(HarnessConfig, String)> {
    let path = config_path(ctx.workspace);
    let cfg = if path.is_file() {
        let raw = std::fs::read(&path)
            .with_context(|| format!("reading harness config '{}'", path.display()))?;
        serde_json::from_slice(&raw)
            .with_context(|| format!("parsing harness config '{}'", path.display()))?
    } else {
        HarnessConfig {
            toolkit: ctx.toolkit.canonical_expr(),
            ..Default::default()
        }
    };
    let sha = sha256_bytes(&serde_json::to_vec(&cfg)?);
    Ok((cfg, sha))
}

/// Recursively scan a JSON patch for ANY key or target path touching HIP-0369 §14 immutable boundaries.
fn scan_patch_boundaries(val: &Value, path: &str, violations: &mut Vec<String>) {
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                let norm = k.trim().to_ascii_lowercase().replace('-', "_");
                let child_path = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                if path.is_empty() && !ALLOWED_TOP_KEYS.contains(&norm.as_str()) {
                    violations.push(format!(
                        "HIP-0369 §14 refusal: top-level key '{k}' is outside editable harness allowlist ({})",
                        ALLOWED_TOP_KEYS.join(", ")
                    ));
                }
                for forbidden in FORBIDDEN_HARNESS_KEYS {
                    if norm.contains(forbidden) {
                        violations.push(format!(
                            "HIP-0369 §14 immutable boundary refusal: patch key '{child_path}' touches protected boundary '{forbidden}'"
                        ));
                    }
                }
                if (norm.contains("path") || norm.contains("file") || norm.contains("target"))
                    && v.is_string()
                {
                    let s = v.as_str().unwrap_or("");
                    if let Err(e) = assert_mutable_path(s, Path::new(s)) {
                        violations.push(e.to_string());
                    }
                }
                scan_patch_boundaries(v, &child_path, violations);
            }
        }
        Value::Array(arr) => {
            for (idx, item) in arr.iter().enumerate() {
                scan_patch_boundaries(item, &format!("{path}[{idx}]"), violations);
            }
        }
        Value::String(s) => {
            if let Err(e) = assert_not_sealed_text(s) {
                violations.push(e.to_string());
            }
        }
        _ => {}
    }
}

/// Apply a validated patch object onto a cloned `HarnessConfig` in scratch memory,
/// returning all semantic/boundary violations (empty iff fully valid).
fn apply_and_validate_patch(
    base: &HarnessConfig,
    patch: &Value,
) -> Result<(HarnessConfig, Vec<String>)> {
    let Some(obj) = patch.as_object() else {
        bail!("harness patch must be a JSON object");
    };
    let mut violations = Vec::new();
    scan_patch_boundaries(patch, "", &mut violations);

    // Merge into JSON representation of base, then validate typed bounds.
    let mut merged = serde_json::to_value(base)?;
    if let Some(base_obj) = merged.as_object_mut() {
        for (k, v) in obj {
            if !ALLOWED_TOP_KEYS.contains(&k.as_str()) {
                continue;
            }
            if let (Some(dst), Some(src)) = (base_obj.get_mut(k).and_then(Value::as_object_mut), v.as_object()) {
                for (sk, sv) in src {
                    dst.insert(sk.clone(), sv.clone());
                }
            } else {
                base_obj.insert(k.clone(), v.clone());
            }
        }
    }

    let candidate: HarnessConfig = match serde_json::from_value(merged) {
        Ok(c) => c,
        Err(e) => {
            violations.push(format!("candidate harness config failed schema validation: {e}"));
            return Ok((base.clone(), violations));
        }
    };

    // Semantic validations on every safe field:
    if let Err(e) = ToolkitSpec::parse(&candidate.toolkit) {
        violations.push(format!("invalid toolkit '{}': {e}", candidate.toolkit));
    }

    let lower_inst = candidate.prompt_overrides.append_instructions.to_ascii_lowercase();
    for phrase in FORBIDDEN_PROMPT_PHRASES {
        if lower_inst.contains(phrase) {
            violations.push(format!(
                "HIP-0369 §14 refusal: prompt_overrides.append_instructions contains forbidden boundary phrase '{phrase}'"
            ));
        }
    }
    if candidate.prompt_overrides.max_hint_words > 1024 {
        violations.push("prompt_overrides.max_hint_words must be <= 1024".into());
    }
    let hint_words: usize = candidate
        .prompt_overrides
        .append_instructions
        .split_whitespace()
        .count()
        + candidate
            .prompt_overrides
            .style_hints
            .iter()
            .map(|h| h.split_whitespace().count())
            .sum::<usize>();
    if hint_words > candidate.prompt_overrides.max_hint_words {
        violations.push(format!(
            "prompt_overrides total words ({hint_words}) exceeds max_hint_words ({})",
            candidate.prompt_overrides.max_hint_words
        ));
    }

    if !(1..=64).contains(&candidate.memory_gate.recall_top_k) {
        violations.push("memory_gate.recall_top_k must be in 1..=64".into());
    }
    if !(0.0..=1.0).contains(&candidate.memory_gate.min_confidence) {
        violations.push("memory_gate.min_confidence must be in [0.0, 1.0]".into());
    }
    for (ts, &w) in &candidate.memory_gate.timescale_weights {
        if !super::memory::HMEM_TIMESCALES.contains(&ts.as_str()) {
            violations.push(format!("memory_gate.timescale_weights has unknown tier '{ts}'"));
        }
        if !w.is_finite() || !(0.0..=1.0).contains(&w) {
            violations.push(format!("memory_gate.timescale_weights['{ts}'] must be in [0.0, 1.0]"));
        }
    }

    if candidate.reasoning_recovery.max_retries > 8 {
        violations.push("reasoning_recovery.max_retries must be in 0..=8".into());
    }
    if candidate.reasoning_recovery.backoff_ms > 30_000 {
        violations.push("reasoning_recovery.backoff_ms must be <= 30000".into());
    }
    if !(1..=9).contains(&candidate.reasoning_recovery.loop_passes) {
        violations.push("reasoning_recovery.loop_passes must be in 1..=9".into());
    }
    if !(0.0..=1.0).contains(&candidate.reasoning_recovery.early_halt_rms) {
        violations.push("reasoning_recovery.early_halt_rms must be in [0.0, 1.0]".into());
    }
    if !(0.0..=1.0).contains(&candidate.reasoning_recovery.effort_gate) {
        violations.push("reasoning_recovery.effort_gate must be in [0.0, 1.0]".into());
    }

    if !matches!(
        candidate.routing_overrides.preferred_effort.as_str(),
        "auto" | "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max"
    ) {
        violations.push(format!(
            "routing_overrides.preferred_effort '{}' is invalid",
            candidate.routing_overrides.preferred_effort
        ));
    }
    if !(0.2..=0.95).contains(&candidate.routing_overrides.compaction_hint_ratio) {
        violations.push("routing_overrides.compaction_hint_ratio must be in [0.2, 0.95]".into());
    }
    if let Some(url) = candidate.routing_overrides.engine_url.as_deref() {
        if let Ok(host) = extract_url_host(url) {
            if is_gateway_alias_host(&host) {
                violations.push(format!(
                    "HIP-0369 §14 refusal: routing_overrides.engine_url cannot target gateway alias '{host}'"
                ));
            }
        } else {
            violations.push(format!("routing_overrides.engine_url '{url}' is not a valid URL"));
        }
    }

    Ok((candidate, violations))
}

fn json_diff(prefix: &str, before: &Value, after: &Value, changes: &mut Vec<Value>) {
    if before == after {
        return;
    }
    match (before, after) {
        (Value::Object(a), Value::Object(b)) => {
            let mut keys: Vec<&String> = a.keys().chain(b.keys()).collect();
            keys.sort();
            keys.dedup();
            for k in keys {
                let p = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                match (a.get(k), b.get(k)) {
                    (Some(va), Some(vb)) => json_diff(&p, va, vb, changes),
                    (Some(va), None) => changes.push(json!({ "field": p, "before": va, "after": null })),
                    (None, Some(vb)) => changes.push(json!({ "field": p, "before": null, "after": vb })),
                    (None, None) => {}
                }
            }
        }
        _ => {
            changes.push(json!({ "field": prefix, "before": before, "after": after }));
        }
    }
}

fn op_inspect(ctx: &RsiExecCtx<'_>) -> Result<Value> {
    let (cfg, sha) = load_or_default_config(ctx)?;
    let accounting = ctx.toolkit.accounting();
    let prompt_words = MINIMAL_SYSTEM_PROMPT.split_whitespace().count()
        + cfg
            .prompt_overrides
            .append_instructions
            .split_whitespace()
            .count();

    Ok(json!({
        "op": "inspect",
        "config_sha256": sha,
        "active_toolkit": accounting.toolkit,
        "effective_tool_count": accounting.effective_tool_count,
        "tool_schema_bytes": accounting.tool_schema_bytes,
        "tools": accounting.tools,
        "lazy_capabilities": accounting.lazy_capabilities,
        "system_prompt_words": prompt_words,
        "active_checkpoint_sha256": ctx.checkpoint_sha256,
        "immutable_boundaries": [
            "MinimalPolicy.security_guards",
            "budget_and_timeout_ceilings",
            "independent_verifiers_and_graders",
            "sealed_benchmarks",
            "gpqa-exclusion-manifest-v1",
            "audit_transcript.jsonl",
            "promotion_gates"
        ],
        "config": cfg,
    }))
}

fn save_snapshot(workspace: &Path, cfg: &HarnessConfig, custom_id: Option<&str>) -> Result<HarnessSnapshot> {
    let cfg_bytes = serde_json::to_vec(cfg)?;
    let cfg_sha = sha256_bytes(&cfg_bytes);
    let snapshot_id = custom_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("hsnap_{}", &cfg_sha[..16]));
    if snapshot_id.contains('/') || snapshot_id.contains('\\') || snapshot_id.contains("..") {
        bail!("invalid snapshot_id '{snapshot_id}'");
    }
    let snap = HarnessSnapshot {
        snapshot_id: snapshot_id.clone(),
        created_at: Utc::now().to_rfc3339(),
        config_sha256: cfg_sha,
        config: cfg.clone(),
    };
    let path = snapshots_dir(workspace).join(format!("{snapshot_id}.json"));
    atomic_write_bytes(&path, &serde_json::to_vec_pretty(&snap)?)?;
    Ok(snap)
}

fn op_snapshot(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let (cfg, _) = load_or_default_config(ctx)?;
    let custom_id = args.get("snapshot_id").and_then(Value::as_str);
    let snap = save_snapshot(ctx.workspace, &cfg, custom_id)?;
    Ok(json!({
        "op": "snapshot",
        "snapshot_id": snap.snapshot_id,
        "config_sha256": snap.config_sha256,
        "created_at": snap.created_at,
    }))
}

fn op_rollback(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let snapshot_id = args
        .get("snapshot_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("harness rollback requires string 'snapshot_id'"))?;
    if snapshot_id.contains('/') || snapshot_id.contains('\\') || snapshot_id.contains("..") {
        bail!("invalid snapshot_id '{snapshot_id}'");
    }
    let snap_path = snapshots_dir(ctx.workspace).join(format!("{snapshot_id}.json"));
    if !snap_path.is_file() {
        bail!("harness snapshot '{snapshot_id}' not found");
    }
    let snap: HarnessSnapshot = serde_json::from_slice(&std::fs::read(&snap_path)?)?;
    let recomputed = sha256_bytes(&serde_json::to_vec(&snap.config)?);
    if recomputed != snap.config_sha256 {
        bail!(
            "harness rollback FAILED CLOSED: snapshot '{snapshot_id}' integrity mismatch (expected {}, actual {})",
            snap.config_sha256,
            recomputed
        );
    }

    let dst = config_path(ctx.workspace);
    atomic_write_bytes(&dst, &serde_json::to_vec_pretty(&snap.config)?)?;
    let (_, post_sha) = load_or_default_config(ctx)?;
    if post_sha != snap.config_sha256 {
        bail!("harness rollback post-write SHA-256 verification failed");
    }

    Ok(json!({
        "op": "rollback",
        "snapshot_id": snapshot_id,
        "restored_sha256": post_sha,
        "bit_exact": true,
        "config": snap.config,
    }))
}

fn op_validate(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let (base, base_sha) = load_or_default_config(ctx)?;
    let patch = args
        .get("patch")
        .or_else(|| args.get("candidate"))
        .ok_or_else(|| anyhow!("harness validate requires object 'patch' (or 'candidate')"))?;
    let (candidate, violations) = apply_and_validate_patch(&base, patch)?;
    if !violations.is_empty() {
        bail!(
            "harness validate FAILED CLOSED ({} violation(s)): {}",
            violations.len(),
            violations.join("; ")
        );
    }
    let cand_sha = sha256_bytes(&serde_json::to_vec(&candidate)?);
    let cand_spec = ToolkitSpec::parse(&candidate.toolkit)?;
    let cand_acct = cand_spec.accounting();
    let cur_acct = ctx.toolkit.accounting();
    Ok(json!({
        "op": "validate",
        "valid": true,
        "base_sha256": base_sha,
        "candidate_sha256": cand_sha,
        "schema_bytes_before": cur_acct.tool_schema_bytes,
        "schema_bytes_after": cand_acct.tool_schema_bytes,
        "schema_bytes_delta": cand_acct.tool_schema_bytes as i64 - cur_acct.tool_schema_bytes as i64,
        "candidate": candidate,
    }))
}

fn op_diff(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let (base, base_sha) = load_or_default_config(ctx)?;
    let candidate = if let Some(patch) = args.get("patch") {
        let (cand, violations) = apply_and_validate_patch(&base, patch)?;
        if !violations.is_empty() {
            bail!(
                "harness diff FAILED CLOSED ({} violation(s)): {}",
                violations.len(),
                violations.join("; ")
            );
        }
        cand
    } else if let Some(prop_id) = args.get("proposal_id").and_then(Value::as_str) {
        if prop_id.contains('/') || prop_id.contains('\\') || prop_id.contains("..") {
            bail!("invalid proposal_id '{prop_id}'");
        }
        let p = proposals_dir(ctx.workspace).join(format!("{prop_id}.json"));
        let v: Value = serde_json::from_slice(
            &std::fs::read(&p).with_context(|| format!("reading proposal '{prop_id}'"))?,
        )?;
        serde_json::from_value(v["candidate"].clone())?
    } else if let Some(snap_id) = args.get("snapshot_id").and_then(Value::as_str) {
        if snap_id.contains('/') || snap_id.contains('\\') || snap_id.contains("..") {
            bail!("invalid snapshot_id '{snap_id}'");
        }
        let p = snapshots_dir(ctx.workspace).join(format!("{snap_id}.json"));
        let snap: HarnessSnapshot = serde_json::from_slice(&std::fs::read(&p)?)?;
        snap.config
    } else {
        bail!("harness diff requires 'patch', 'proposal_id', or 'snapshot_id'");
    };

    let before_val = serde_json::to_value(&base)?;
    let after_val = serde_json::to_value(&candidate)?;
    let mut changes = Vec::new();
    json_diff("", &before_val, &after_val, &mut changes);
    let cand_sha = sha256_bytes(&serde_json::to_vec(&candidate)?);

    Ok(json!({
        "op": "diff",
        "base_sha256": base_sha,
        "candidate_sha256": cand_sha,
        "change_count": changes.len(),
        "changes": changes,
    }))
}

fn op_propose(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let (base, base_sha) = load_or_default_config(ctx)?;
    let patch = args
        .get("patch")
        .ok_or_else(|| anyhow!("harness propose requires object 'patch'"))?;
    let (candidate, violations) = apply_and_validate_patch(&base, patch)?;
    if !violations.is_empty() {
        bail!(
            "harness propose FAILED CLOSED ({} violation(s)): {}",
            violations.len(),
            violations.join("; ")
        );
    }

    let before_val = serde_json::to_value(&base)?;
    let after_val = serde_json::to_value(&candidate)?;
    let mut changes = Vec::new();
    json_diff("", &before_val, &after_val, &mut changes);

    let cand_bytes = serde_json::to_vec(&candidate)?;
    let cand_sha = sha256_bytes(&cand_bytes);
    let proposal_id = format!("hprop_{}", &cand_sha[..16]);

    let mut proposal_doc = Map::new();
    proposal_doc.insert("proposal_id".into(), json!(proposal_id));
    proposal_doc.insert("created_at".into(), json!(Utc::now().to_rfc3339()));
    proposal_doc.insert("base_sha256".into(), json!(base_sha));
    proposal_doc.insert("candidate_sha256".into(), json!(cand_sha));
    proposal_doc.insert("changes".into(), json!(changes));
    proposal_doc.insert("candidate".into(), after_val);

    let prop_path = proposals_dir(ctx.workspace).join(format!("{proposal_id}.json"));
    atomic_write_bytes(&prop_path, &serde_json::to_vec_pretty(&Value::Object(proposal_doc))?)?;

    let apply = args.get("apply").and_then(Value::as_bool).unwrap_or(false);
    let mut auto_snapshot_id: Option<String> = None;
    if apply {
        let snap = save_snapshot(ctx.workspace, &base, None)?;
        auto_snapshot_id = Some(snap.snapshot_id);
        let dst = config_path(ctx.workspace);
        atomic_write_bytes(&dst, &serde_json::to_vec_pretty(&candidate)?)?;
    }

    Ok(json!({
        "op": "propose",
        "proposal_id": proposal_id,
        "valid": true,
        "applied": apply,
        "auto_snapshot_id": auto_snapshot_id,
        "base_sha256": base_sha,
        "candidate_sha256": cand_sha,
        "change_count": changes.len(),
        "changes": changes,
    }))
}
