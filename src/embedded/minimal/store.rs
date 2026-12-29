//! Session persistence separating mutable model-owned working context
//! (`working_context.json`) from the append-only immutable audit transcript
//! (`audit_transcript.jsonl`) and deterministic output spill directory (`scratch/`).

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;

use crate::root::Root;

use super::shell::take_utf8_prefix;

/// Model-owned working context stored separately from the immutable audit trail.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkingContext {
    pub session_id: String,
    pub turn: u64,
    pub compactions: u64,
    pub messages: Vec<Value>,
}

impl WorkingContext {
    pub(super) fn new(session_id: String, system_prompt: &str) -> Self {
        Self {
            session_id,
            turn: 0,
            compactions: 0,
            messages: vec![json!({
                "role": "system",
                "content": system_prompt,
            })],
        }
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        serde_json::to_string(&self.messages)
            .map(|s| s.len())
            .unwrap_or(0)
    }

    /// Keep instructions, the active request and the last tool exchange intact.
    /// Each successful retry must reduce the serialized working context.
    pub fn compact(&mut self) -> bool {
        let Some(task) = self.messages.iter().rposition(|m| m["role"] == "user") else {
            return false;
        };
        let tail = self.messages.iter().rposition(|m| m["role"] != "tool").unwrap_or(task);
        let keep = |i: usize, m: &Value| {
            i == task || i >= tail || matches!(m["role"].as_str(), Some("system" | "developer"))
        };
        let mut dropped = 0;
        let mut bytes = 0;
        let mut insert = 0;
        let mut bullets = Vec::new();
        for (i, msg) in self.messages.iter().enumerate() {
            if keep(i, msg) {
                continue;
            }
            if dropped == 0 {
                insert = i;
            }
            dropped += 1;
            bytes += msg.to_string().len();
            if bullets.len() >= 8 {
                continue;
            }
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("unknown");
            let content = msg
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if !content.is_empty() {
                let excerpt = take_utf8_prefix(content, 160).replace('\n', " ");
                bullets.push(format!("- [{role}] {excerpt}"));
            } else if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                bullets.push(format!("- [{role}] invoked {} tool call(s)", tcs.len()));
            }
        }
        if dropped == 0 {
            return false;
        }
        let mut i = 0;
        self.messages.retain(|msg| {
            let preserve = keep(i, msg);
            i += 1;
            preserve
        });
        // Quoted tool output must never become a new user instruction.
        let summary = json!({
            "role": "assistant",
            "content": format!("Earlier context ({dropped} messages, excerpts only)\n{}", bullets.join("\n")),
        });
        if dropped > 1 && summary.to_string().len() < bytes {
            self.messages.insert(insert, summary);
        }
        self.compactions += 1;
        true
    }
}

/// On-disk layout separating mutable working context from immutable audit trail.
pub struct SessionStore {
    pub dir: PathBuf,
    pub context_dir: PathBuf,
    pub working_context_path: PathBuf,
    pub audit_transcript_path: PathBuf,
    pub scratch_dir: PathBuf,
    pub tmp_dir: PathBuf,
}

impl SessionStore {
    pub fn open(root: &Root, session_id: &str) -> Result<Self> {
        let safe: String = session_id
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .collect();
        if safe.is_empty() {
            bail!("invalid minimal session id '{session_id}'");
        }
        let dir = root.data().join("minimal-sessions").join(safe);
        let context_dir = dir.join("context");
        let scratch_dir = dir.join("scratch");
        let tmp_dir = scratch_dir.join("tmp");
        std::fs::create_dir_all(&context_dir)
            .with_context(|| format!("creating minimal context dir {}", context_dir.display()))?;
        std::fs::create_dir_all(&tmp_dir)
            .with_context(|| format!("creating minimal session tmp dir {}", tmp_dir.display()))?;
        Ok(Self {
            working_context_path: context_dir.join("working_context.json"),
            audit_transcript_path: dir.join("audit_transcript.jsonl"),
            context_dir,
            scratch_dir,
            tmp_dir,
            dir,
        })
    }

    pub fn load_context(&self) -> Result<Option<WorkingContext>> {
        let path = if self.working_context_path.exists() {
            &self.working_context_path
        } else {
            let legacy = self.dir.join("working_context.json");
            if legacy.exists() {
                let raw = std::fs::read_to_string(&legacy)
                    .context("reading legacy minimal working_context.json")?;
                return Ok(Some(
                    serde_json::from_str(&raw).context("parsing minimal working_context.json")?,
                ));
            }
            &self.working_context_path
        };
        match std::fs::read_to_string(path) {
            Ok(raw) => Ok(Some(
                serde_json::from_str(&raw).context("parsing minimal working_context.json")?,
            )),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e).context("reading minimal working_context.json"),
        }
    }

    pub fn save_context(&self, ctx: &WorkingContext) -> Result<()> {
        let bytes =
            serde_json::to_vec_pretty(ctx).context("serializing minimal working_context.json")?;
        crate::private::write(&self.working_context_path, &bytes)
            .context("writing minimal working_context.json")
    }

    /// Append one immutable audit record to `audit_transcript.jsonl`.
    pub fn append_audit(&self, entry: &Value) -> Result<()> {
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.audit_transcript_path)
            .with_context(|| format!("opening {}", self.audit_transcript_path.display()))?;
        let line = serde_json::to_string(entry).context("serializing audit entry")?;
        writeln!(file, "{line}")
            .with_context(|| format!("appending {}", self.audit_transcript_path.display()))?;
        Ok(())
    }

    pub fn spill_path(&self, turn: u64, step: u32, call_idx: usize) -> PathBuf {
        self.scratch_dir
            .join(format!("spill-t{turn:04}-s{step:04}-c{call_idx:02}.log"))
    }

    /// Snapshot `working_context.json` before shell execution and return its bytes.
    pub fn snapshot_context(&self, ctx: &WorkingContext) -> Result<Vec<u8>> {
        let bytes =
            serde_json::to_vec_pretty(ctx).context("serializing minimal working_context.json")?;
        crate::private::write(&self.working_context_path, &bytes)
            .context("writing minimal working_context.json")?;
        Ok(bytes)
    }

    /// Reload `$GEN_HISTORY_FILE` if the model edited it; revert and return Err if malformed.
    pub fn sync_model_history_edit(&self, ctx: &mut WorkingContext, before: &[u8]) -> std::result::Result<bool, String> {
        let Ok(after) = std::fs::read(&self.working_context_path) else {
            return Ok(false);
        };
        if after == before {
            return Ok(false);
        }
        let parsed: Option<Vec<Value>> = serde_json::from_slice::<WorkingContext>(&after)
            .ok()
            .map(|wc| wc.messages)
            .or_else(|| serde_json::from_slice::<Vec<Value>>(&after).ok());
        let Some(mut msgs) = parsed.filter(|m| !m.is_empty()) else {
            let _ = crate::private::write(&self.working_context_path, before);
            return Err("invalid JSON or empty message array; reverted $GEN_HISTORY_FILE".into());
        };
        if let Some(s) = ctx.messages.first().cloned() {
            if msgs.first() != Some(&s) {
                msgs.insert(0, s);
            }
        }
        ctx.messages = msgs;
        Ok(true)
    }
}

pub use super::send::*;

/// Format the 1-line execution meter (`ctx=P%` when budgeted, else `ctx=~NKt`).
pub fn format_live_meter(
    turn: u64,
    input_tokens: u64,
    output_tokens: u64,
    cached_tokens: u64,
    context_bytes: usize,
    context_budget_bytes: usize,
    elapsed_secs: u64,
) -> String {
    let ctx = if context_budget_bytes > 0 {
        format!("{}%", context_bytes.saturating_mul(100).checked_div(context_budget_bytes).unwrap_or(0).min(100))
    } else {
        let est = context_bytes / 4;
        if est >= 1000 { format!("~{:.1}kt", est as f64 / 1000.0) } else { format!("~{est}t") }
    };
    if cached_tokens > 0 {
        format!("[meter] turn={turn} in={input_tokens} out={output_tokens} cached={cached_tokens} ctx={ctx} elapsed={elapsed_secs}s")
    } else {
        format!("[meter] turn={turn} in={input_tokens} out={output_tokens} ctx={ctx} elapsed={elapsed_secs}s")
    }
}
