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

    /// Compact older non-system messages into a deterministic summary checkpoint
    /// while preserving index 0 (the stable system prompt prefix for prefix caching)
    /// and the most recent message(s). Does NOT touch the immutable audit transcript.
    pub fn compact(&mut self) -> bool {
        if self.messages.len() <= 2 {
            return false;
        }
        let system = self.messages[0].clone();
        let tail_keep = if self.messages.len() >= 4 { 2 } else { 1 };
        let split_at = self.messages.len().saturating_sub(tail_keep);
        if split_at <= 1 {
            return false;
        }
        let dropped = &self.messages[1..split_at];
        let mut bullets = Vec::new();
        for msg in dropped {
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
            if bullets.len() >= 8 {
                break;
            }
        }
        self.compactions += 1;
        let summary = format!(
            "[compacted working context #{}: summarized {} earlier message(s); immutable audit log preserved]\n{}",
            self.compactions,
            dropped.len(),
            bullets.join("\n")
        );
        let tail = self.messages[split_at..].to_vec();
        let mut next = Vec::with_capacity(2 + tail.len());
        next.push(system);
        next.push(json!({
            "role": "user",
            "content": summary,
        }));
        next.extend(tail);
        self.messages = next;
        true
    }
}

/// On-disk layout separating mutable working context from immutable audit trail.
pub struct SessionStore {
    pub dir: PathBuf,
    pub working_context_path: PathBuf,
    pub audit_transcript_path: PathBuf,
    pub scratch_dir: PathBuf,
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
        let scratch_dir = dir.join("scratch");
        std::fs::create_dir_all(&scratch_dir)
            .with_context(|| format!("creating minimal session dir {}", dir.display()))?;
        Ok(Self {
            working_context_path: dir.join("working_context.json"),
            audit_transcript_path: dir.join("audit_transcript.jsonl"),
            scratch_dir,
            dir,
        })
    }

    pub fn load_context(&self) -> Result<Option<WorkingContext>> {
        match std::fs::read_to_string(&self.working_context_path) {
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

    /// If the model edited `$GEN_HISTORY_FILE` during a shell call (accepting
    /// either a `WorkingContext` object or a plain JSON message array), reload
    /// `ctx.messages` while keeping index 0's static system prompt intact for
    /// prefix-cache stability. Returns `true` if modified.
    pub fn sync_model_history_edit(&self, ctx: &mut WorkingContext, before: &[u8]) -> bool {
        let Ok(after) = std::fs::read(&self.working_context_path) else {
            return false;
        };
        if after == before {
            return false;
        }
        let parsed: Option<Vec<Value>> = serde_json::from_slice::<WorkingContext>(&after)
            .ok()
            .map(|wc| wc.messages)
            .or_else(|| serde_json::from_slice::<Vec<Value>>(&after).ok());
        let Some(mut msgs) = parsed else {
            return false;
        };
        if msgs.is_empty() {
            return false;
        }
        let sys = ctx.messages.first().cloned();
        if let Some(s) = sys {
            let keeps_sys = msgs.first().is_some_and(|m| m == &s);
            if !keeps_sys {
                msgs.insert(0, s);
            }
        }
        ctx.messages = msgs;
        true
    }
}

/// Format the concise Freehand 1-line execution meter appended after tool output:
/// `[meter] turn=N in=X out=Y ctx=P% elapsed=Zs`.
pub fn format_live_meter(
    turn: u64,
    input_tokens: u64,
    output_tokens: u64,
    context_bytes: usize,
    context_budget_bytes: usize,
    elapsed_secs: u64,
) -> String {
    let ctx_pct = context_bytes
        .saturating_mul(100)
        .checked_div(context_budget_bytes)
        .unwrap_or(0)
        .min(100);
    format!(
        "[meter] turn={turn} in={input_tokens} out={output_tokens} ctx={ctx_pct}% elapsed={elapsed_secs}s"
    )
}
