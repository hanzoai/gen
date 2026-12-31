//! `memory`: HMEM 2.0 5-timescale workspace-scoped JSONL memory store
//! (`ephemeral | session | project | skill | canonical`) with provenance, applicability
//! tags, confidence scores, append-only invalidation tombstones, SHA-256 content integrity
//! verification, and strict fail-closed refusal of sealed benchmark text.

use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use super::super::boundary::{
    assert_not_sealed_text, hashed_ngrams, resolve_workspace_path, word_tokens,
};
use super::ToolCtx;
use crate::learning::sha256_bytes;

/// Canonical HMEM 2.0 5-timescale tiers.
const HMEM_TIMESCALES: &[&str] = &["ephemeral", "session", "project", "skill", "canonical"];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum MemoryLedgerEvent {
    Store {
        id: String,
        timescale: String,
        content: String,
        provenance: String,
        tags: Vec<String>,
        confidence: f64,
        version: u64,
        created_at: String,
        content_sha256: String,
    },
    Invalidate {
        id: String,
        reason: String,
        invalidated_at: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MemoryRecord {
    id: String,
    timescale: String,
    content: String,
    provenance: String,
    tags: Vec<String>,
    confidence: f64,
    version: u64,
    created_at: String,
    content_sha256: String,
    invalidated: bool,
    invalidated_reason: Option<String>,
}

pub(super) fn exec_memory(ctx: &ToolCtx<'_>, args: &Value) -> Result<Value> {
    let op = args
        .get("op")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            anyhow!("memory requires string field 'op' (recall | store | invalidate | list | verify)")
        })?;

    match op {
        "store" => op_store(ctx, args),
        "recall" => op_recall(ctx, args),
        "invalidate" => op_invalidate(ctx, args),
        "list" => op_list(ctx, args),
        "verify" => op_verify(ctx),
        other => bail!(
            "unknown memory op '{other}' (expected: recall | store | invalidate | list | verify)"
        ),
    }
}

fn ledger_path(workspace: &Path) -> PathBuf {
    workspace.join(".hanzo/rsi/memory.jsonl")
}

fn canonical_content_hash(timescale: &str, content: &str, provenance: &str, tags: &[String]) -> String {
    let mut payload = String::new();
    payload.push_str(timescale);
    payload.push('\n');
    payload.push_str(provenance);
    payload.push('\n');
    payload.push_str(&tags.join(","));
    payload.push('\n');
    payload.push_str(content);
    sha256_bytes(payload.as_bytes())
}

fn validate_timescale(raw: &str) -> Result<String> {
    let norm = raw.trim().to_ascii_lowercase();
    if HMEM_TIMESCALES.contains(&norm.as_str()) {
        Ok(norm)
    } else {
        bail!(
            "invalid HMEM timescale '{raw}' (expected one of: {})",
            HMEM_TIMESCALES.join(" | ")
        )
    }
}

fn load_events(path: &Path) -> Result<Vec<MemoryLedgerEvent>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading memory ledger '{}'", path.display()))?;
    let mut out = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ev: MemoryLedgerEvent = serde_json::from_str(trimmed)
            .with_context(|| format!("corrupted memory ledger entry at line {}", idx + 1))?;
        out.push(ev);
    }
    Ok(out)
}

fn materialize(events: &[MemoryLedgerEvent]) -> BTreeMap<String, MemoryRecord> {
    let mut map: BTreeMap<String, MemoryRecord> = BTreeMap::new();
    for ev in events {
        match ev {
            MemoryLedgerEvent::Store {
                id,
                timescale,
                content,
                provenance,
                tags,
                confidence,
                version,
                created_at,
                content_sha256,
            } => {
                map.insert(
                    id.clone(),
                    MemoryRecord {
                        id: id.clone(),
                        timescale: timescale.clone(),
                        content: content.clone(),
                        provenance: provenance.clone(),
                        tags: tags.clone(),
                        confidence: *confidence,
                        version: *version,
                        created_at: created_at.clone(),
                        content_sha256: content_sha256.clone(),
                        invalidated: false,
                        invalidated_reason: None,
                    },
                );
            }
            MemoryLedgerEvent::Invalidate { id, reason, .. } => {
                if let Some(rec) = map.get_mut(id) {
                    rec.invalidated = true;
                    rec.invalidated_reason = Some(reason.clone());
                }
            }
        }
    }
    map
}

fn append_event(path: &Path, ev: &MemoryLedgerEvent) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("opening memory ledger '{}'", path.display()))?;
    let line = serde_json::to_string(ev)?;
    writeln!(file, "{line}")?;
    Ok(())
}

fn op_store(ctx: &ToolCtx<'_>, args: &Value) -> Result<Value> {
    let content = args
        .get("content")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("memory store requires non-empty string 'content'"))?;

    // HIP-0369 §14: strictly refuse storing sealed benchmark text!
    assert_not_sealed_text(content)?;

    // Optional sealed reference 13-gram overlap guard if caller passes sealed_paths.
    if let Some(sealed_paths) = args.get("sealed_paths").and_then(Value::as_array) {
        let mut sealed_set: HashSet<String> = HashSet::new();
        for sp in sealed_paths.iter().filter_map(Value::as_str) {
            let resolved = resolve_workspace_path(ctx.workspace, sp, ctx.sandbox_mode, false)?;
            if resolved.is_file() {
                let raw = std::fs::read_to_string(&resolved)?;
                for h in hashed_ngrams(&raw, 13) {
                    sealed_set.insert(h);
                }
            }
        }
        for h in hashed_ngrams(content, 13) {
            if sealed_set.contains(&h) {
                bail!("HIP-0369 §14 sealed-data refusal: memory content overlaps sealed benchmark 13-gram");
            }
        }
    }

    let timescale = validate_timescale(
        args.get("timescale")
            .and_then(Value::as_str)
            .unwrap_or("project"),
    )?;
    let provenance = args
        .get("provenance")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("workspace-agent")
        .to_string();
    assert_not_sealed_text(&provenance)?;

    let confidence = args
        .get("confidence")
        .and_then(Value::as_f64)
        .unwrap_or(0.8);
    if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
        bail!("memory store confidence must be in [0.0, 1.0], got {confidence}");
    }

    let mut tags: Vec<String> = args
        .get("tags")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();
    tags.sort();
    tags.dedup();
    for tag in &tags {
        assert_not_sealed_text(tag)?;
        if tag.contains("sealed") || tag.contains("gpqa") {
            bail!("HIP-0369 §14 sealed-data refusal: tag '{tag}' references sealed benchmark");
        }
    }

    let path = ledger_path(ctx.workspace);
    let existing = materialize(&load_events(&path)?);

    let content_sha256 = canonical_content_hash(&timescale, content, &provenance, &tags);
    let id = args
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("mem_{}", &content_sha256[..16]));
    let version = existing.get(&id).map_or(1, |r| r.version + 1);
    let created_at = Utc::now().to_rfc3339();

    let ev = MemoryLedgerEvent::Store {
        id: id.clone(),
        timescale: timescale.clone(),
        content: content.to_string(),
        provenance: provenance.clone(),
        tags: tags.clone(),
        confidence,
        version,
        created_at: created_at.clone(),
        content_sha256: content_sha256.clone(),
    };
    append_event(&path, &ev)?;

    Ok(json!({
        "op": "store",
        "id": id,
        "timescale": timescale,
        "version": version,
        "confidence": confidence,
        "tags": tags,
        "provenance": provenance,
        "content_sha256": content_sha256,
        "created_at": created_at,
    }))
}

fn op_recall(ctx: &ToolCtx<'_>, args: &Value) -> Result<Value> {
    let query = args.get("query").and_then(Value::as_str).unwrap_or("").trim();
    let timescale_filter = args
        .get("timescale")
        .and_then(Value::as_str)
        .map(validate_timescale)
        .transpose()?;
    let tag_filter: HashSet<String> = args
        .get("tags")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let min_conf = args
        .get("min_confidence")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(10).clamp(1, 100) as usize;

    let query_tokens: HashSet<String> = word_tokens(query).into_iter().collect();
    let records = materialize(&load_events(&ledger_path(ctx.workspace))?);

    let mut scored: Vec<(f64, &MemoryRecord)> = Vec::new();
    for rec in records.values() {
        if rec.invalidated || rec.confidence < min_conf {
            continue;
        }
        if let Some(ts) = &timescale_filter {
            if &rec.timescale != ts {
                continue;
            }
        }
        if !tag_filter.is_empty() && !rec.tags.iter().any(|t| tag_filter.contains(t)) {
            continue;
        }

        let score = if query_tokens.is_empty() {
            rec.confidence
        } else {
            let rec_tokens: HashSet<String> = word_tokens(&rec.content)
                .into_iter()
                .chain(rec.tags.iter().cloned())
                .collect();
            let hits = query_tokens.intersection(&rec_tokens).count();
            if hits == 0 {
                continue;
            }
            (hits as f64 / query_tokens.len() as f64) * 0.7 + rec.confidence * 0.3
        };
        scored.push((score, rec));
    }

    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.id.cmp(&b.1.id))
    });
    scored.truncate(limit);

    let items: Vec<Value> = scored
        .into_iter()
        .map(|(score, r)| {
            json!({
                "id": r.id,
                "score": (score * 10_000.0).round() / 10_000.0,
                "timescale": r.timescale,
                "content": r.content,
                "provenance": r.provenance,
                "tags": r.tags,
                "confidence": r.confidence,
                "version": r.version,
                "content_sha256": r.content_sha256,
            })
        })
        .collect();

    Ok(json!({
        "op": "recall",
        "count": items.len(),
        "items": items,
    }))
}

fn op_invalidate(ctx: &ToolCtx<'_>, args: &Value) -> Result<Value> {
    let id = args
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("memory invalidate requires non-empty string 'id'"))?;
    let reason = args
        .get("reason")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("superseded")
        .to_string();

    let path = ledger_path(ctx.workspace);
    let existing = materialize(&load_events(&path)?);
    if !existing.contains_key(id) {
        bail!("memory invalidate: record '{id}' not found");
    }

    let invalidated_at = Utc::now().to_rfc3339();
    append_event(
        &path,
        &MemoryLedgerEvent::Invalidate {
            id: id.to_string(),
            reason: reason.clone(),
            invalidated_at: invalidated_at.clone(),
        },
    )?;

    Ok(json!({
        "op": "invalidate",
        "id": id,
        "invalidated": true,
        "reason": reason,
        "invalidated_at": invalidated_at,
    }))
}

fn op_list(ctx: &ToolCtx<'_>, args: &Value) -> Result<Value> {
    let include_invalidated = args
        .get("include_invalidated")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let timescale_filter = args
        .get("timescale")
        .and_then(Value::as_str)
        .map(validate_timescale)
        .transpose()?;

    let records = materialize(&load_events(&ledger_path(ctx.workspace))?);
    let mut items = Vec::new();
    for rec in records.values() {
        if !include_invalidated && rec.invalidated {
            continue;
        }
        if let Some(ts) = &timescale_filter {
            if &rec.timescale != ts {
                continue;
            }
        }
        items.push(serde_json::to_value(rec)?);
    }

    Ok(json!({
        "op": "list",
        "timescales": HMEM_TIMESCALES,
        "count": items.len(),
        "items": items,
    }))
}

fn op_verify(ctx: &ToolCtx<'_>) -> Result<Value> {
    let path = ledger_path(ctx.workspace);
    let events = load_events(&path)?;
    let mut violations = Vec::new();
    let mut store_count = 0usize;
    let mut tombstone_count = 0usize;

    for (idx, ev) in events.iter().enumerate() {
        match ev {
            MemoryLedgerEvent::Store {
                id,
                timescale,
                content,
                provenance,
                tags,
                confidence,
                content_sha256,
                ..
            } => {
                store_count += 1;
                if validate_timescale(timescale).is_err() {
                    violations.push(format!("event[{idx}] '{id}' has invalid timescale '{timescale}'"));
                }
                if !(0.0..=1.0).contains(confidence) {
                    violations.push(format!("event[{idx}] '{id}' has out-of-range confidence"));
                }
                if let Err(e) = assert_not_sealed_text(content) {
                    violations.push(format!("event[{idx}] '{id}' sealed violation: {e}"));
                }
                let expected = canonical_content_hash(timescale, content, provenance, tags);
                if expected != *content_sha256 {
                    violations.push(format!(
                        "event[{idx}] '{id}' SHA-256 tamper detected: expected {expected}, stored {content_sha256}"
                    ));
                }
            }
            MemoryLedgerEvent::Invalidate { .. } => {
                tombstone_count += 1;
            }
        }
    }

    if !violations.is_empty() {
        bail!(
            "memory verify FAILED CLOSED ({} violation(s)): {}",
            violations.len(),
            violations.join("; ")
        );
    }

    let active = materialize(&events)
        .values()
        .filter(|r| !r.invalidated)
        .count();

    Ok(json!({
        "op": "verify",
        "verified": true,
        "events_checked": events.len(),
        "store_events": store_count,
        "tombstone_events": tombstone_count,
        "active_records": active,
    }))
}
