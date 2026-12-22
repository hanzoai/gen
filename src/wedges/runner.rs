//! Shared crash-resumable, bounded-concurrency, hard-timeout, circuit-breaker
//! execution engine for all Frontier Wedge evaluators (`gen eval wedge`).
//!
//! Guarantees:
//! - Atomic `0600` JSONL checkpointing at `<out>.items.jsonl` via `crate::private::write`.
//! - `--resume` skips already-completed (non-infra-error) item IDs with zero duplicates.
//! - Bounded async concurrency (`tokio::sync::Semaphore`) with deterministic suite ordering.
//! - Hard per-item timeout (`--item-timeout-s`, default `180s`).
//! - Fail-fast 5-consecutive-infra-error circuit breaker (`CIRCUIT_BREAKER_TRIPPED`).

use std::collections::{BTreeMap, HashMap};
use std::ffi::OsString;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use tokio::sync::{Mutex, Semaphore};

use crate::learning::engine_identity::Drift;

use super::{WedgeItemRecord, WedgeRunConfig};

/// Default hard per-item wall-clock timeout (seconds).
pub const DEFAULT_ITEM_TIMEOUT_SECS: u64 = 180;

/// Fail-fast circuit breaker threshold for consecutive infrastructure errors.
pub const MAX_CONSECUTIVE_INFRA_ERRORS: usize = 5;

/// Derive the atomic `0600` JSONL checkpoint path `<out>.items.jsonl` for a receipt `--out`.
pub fn checkpoint_path_for(out_path: &Path) -> PathBuf {
    let mut os = OsString::from(out_path.as_os_str());
    os.push(".items.jsonl");
    PathBuf::from(os)
}

/// Load completed (non-infra-error) item records from an existing `<out>.items.jsonl` checkpoint.
/// Deduplicates by item ID (last valid completed record wins).
pub fn load_checkpoint(path: &Path) -> Result<HashMap<String, WedgeItemRecord>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading wedge checkpoint '{}'", path.display()))?;
    let mut map = HashMap::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: WedgeItemRecord = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "parsing wedge checkpoint JSONL line {} in '{}'",
                idx + 1,
                path.display()
            )
        })?;
        if rec.id.trim().is_empty() {
            continue;
        }
        if rec.infra_error.is_none() {
            map.insert(rec.id.clone(), rec);
        }
    }
    Ok(map)
}

/// Atomically persist all completed records in deterministic suite order to `<out>.items.jsonl`
/// with `0600` owner-only permissions.
pub fn write_checkpoint_atomic(
    path: &Path,
    ordered: &BTreeMap<usize, WedgeItemRecord>,
) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating checkpoint dir '{}'", parent.display()))?;
    }
    let mut buf = Vec::with_capacity(ordered.len() * 256);
    for rec in ordered.values() {
        serde_json::to_writer(&mut buf, rec).context("serializing checkpoint item record")?;
        buf.push(b'\n');
    }
    crate::private::write(path, &buf)
        .with_context(|| format!("writing atomic 0600 checkpoint '{}'", path.display()))?;
    Ok(())
}

struct RunnerState {
    completed: BTreeMap<usize, WedgeItemRecord>,
    consecutive_infra: usize,
    fatal_error: Option<String>,
}

/// Execute suite items with optional `--resume`, bounded `--concurrency`,
/// hard per-item `--item-timeout-s`, atomic `0600` JSONL checkpointing,
/// deterministic receipt ordering, and a 5-consecutive-infra-error circuit breaker.
pub async fn run_items_bounded<T, IdFn, GroupFn, EvalFn, Fut>(
    items: &[T],
    item_id: IdFn,
    item_group: GroupFn,
    cfg: &WedgeRunConfig,
    eval_fn: EvalFn,
) -> Result<Vec<WedgeItemRecord>>
where
    T: Clone + Send + Sync + 'static,
    IdFn: Fn(&T) -> String,
    GroupFn: Fn(&T) -> Option<String>,
    EvalFn: Fn(T, Duration) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<WedgeItemRecord>> + Send + 'static,
{
    if cfg.concurrency == 0 {
        bail!("--concurrency must be >= 1");
    }
    if cfg.item_timeout_s == 0 {
        bail!("--item-timeout-s must be >= 1");
    }

    let checkpoint_path = cfg.out.as_deref().map(checkpoint_path_for);
    if cfg.resume && checkpoint_path.is_none() {
        bail!("--resume requires --out <receipt.json> (checkpoint stored at <out>.items.jsonl)");
    }

    let mut initial_completed = BTreeMap::new();
    if cfg.resume {
        if let Some(cp) = checkpoint_path.as_deref().filter(|p| p.exists()) {
            let loaded = load_checkpoint(cp)?;
            for (idx, item) in items.iter().enumerate() {
                let id = item_id(item);
                if let Some(rec) = loaded.get(&id) {
                    initial_completed.insert(idx, rec.clone());
                }
            }
        }
    }

    let state = Arc::new(Mutex::new(RunnerState {
        completed: initial_completed,
        consecutive_infra: 0,
        fatal_error: None,
    }));
    let cancelled = Arc::new(AtomicBool::new(false));
    let sem = Arc::new(Semaphore::new(cfg.concurrency));
    let eval_fn = Arc::new(eval_fn);
    let item_timeout = Duration::from_secs(cfg.item_timeout_s);
    let cp_shared = Arc::new(checkpoint_path);

    let mut handles = Vec::new();

    for (idx, item) in items.iter().enumerate() {
        {
            let guard = state.lock().await;
            if guard.completed.contains_key(&idx) {
                continue;
            }
        }
        if cancelled.load(Ordering::Acquire) {
            break;
        }

        let permit = sem
            .clone()
            .acquire_owned()
            .await
            .context("acquiring wedge concurrency semaphore")?;

        if cancelled.load(Ordering::Acquire) {
            drop(permit);
            break;
        }

        let item_owned = item.clone();
        let id = item_id(item);
        let group = item_group(item);
        let state_bg = Arc::clone(&state);
        let cancelled_bg = Arc::clone(&cancelled);
        let eval_bg = Arc::clone(&eval_fn);
        let cp_bg = Arc::clone(&cp_shared);

        handles.push(tokio::spawn(async move {
            let _permit = permit;
            if cancelled_bg.load(Ordering::Acquire) {
                return;
            }

            let outcome = tokio::time::timeout(item_timeout, eval_bg(item_owned, item_timeout)).await;

            let mut guard = state_bg.lock().await;
            if cancelled_bg.load(Ordering::Acquire) {
                return;
            }

            let record = match outcome {
                Ok(Ok(rec)) => rec,
                Ok(Err(err)) => {
                    if err.downcast_ref::<Drift>().is_some() {
                        cancelled_bg.store(true, Ordering::Release);
                        guard.fatal_error = Some(err.to_string());
                        return;
                    }
                    infra_error_record(id.clone(), group, err.to_string())
                }
                Err(_) => infra_error_record(
                    id.clone(),
                    group,
                    format!(
                        "ITEM_TIMEOUT: item '{id}' exceeded {}s hard per-item timeout",
                        item_timeout.as_secs()
                    ),
                ),
            };

            let is_infra = record.infra_error.is_some();
            let err_detail = record.infra_error.clone();
            guard.completed.insert(idx, record);

            if let Some(cp) = cp_bg.as_deref() {
                if let Err(err) = write_checkpoint_atomic(cp, &guard.completed) {
                    cancelled_bg.store(true, Ordering::Release);
                    guard.fatal_error = Some(err.to_string());
                    return;
                }
            }

            if is_infra {
                guard.consecutive_infra += 1;
                if guard.consecutive_infra >= MAX_CONSECUTIVE_INFRA_ERRORS {
                    cancelled_bg.store(true, Ordering::Release);
                    guard.fatal_error = Some(format!(
                        "CIRCUIT_BREAKER_TRIPPED: {} consecutive infra errors reached cap ({}) at item '{}': {}",
                        guard.consecutive_infra,
                        MAX_CONSECUTIVE_INFRA_ERRORS,
                        id,
                        err_detail.unwrap_or_default()
                    ));
                }
            } else {
                guard.consecutive_infra = 0;
            }
        }));
    }

    for h in handles {
        h.await.context("joining wedge worker task")?;
    }

    let guard = state.lock().await;
    if let Some(err) = &guard.fatal_error {
        return Err(anyhow!("{err}"));
    }

    // Re-sync checkpoint once more when all items were already completed on resume.
    if let Some(cp) = cp_shared.as_deref() {
        if !guard.completed.is_empty() && !cp.exists() {
            write_checkpoint_atomic(cp, &guard.completed)?;
        }
    }

    let ordered: Vec<WedgeItemRecord> = guard.completed.values().cloned().collect();
    if ordered.len() != items.len() {
        bail!(
            "incomplete wedge execution: recorded {} of {} items",
            ordered.len(),
            items.len()
        );
    }
    Ok(ordered)
}

fn infra_error_record(id: String, group: Option<String>, msg: String) -> WedgeItemRecord {
    WedgeItemRecord {
        id,
        group,
        passed: false,
        verdict: "infra_error".to_string(),
        infra_error: Some(msg.clone()),
        request_id: None,
        ttft_ms: 0.0,
        itl_ms: 0.0,
        wall_ms: 0,
        output_tokens: 0,
        detail: msg,
        citation_matched: None,
        abstained_by_policy: None,
        confidence: None,
        margin: None,
        py_verified: None,
        turns_used: None,
        session_memory_evidence: None,
    }
}
