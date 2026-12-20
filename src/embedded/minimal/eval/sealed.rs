//! Sealed test-set tasks (GPQA / HLE style).
//!
//! A task with `sealed: true` is benchmark content that must never leave the
//! run. Its result row names it by id and category only: no title, no verifier
//! output, no error text. `spec/fixtures/receipt.json` is the contract.

use super::{EvalTaskResult, EvalTaskSpec};

/// What replaces every free-text field of a sealed task's receipt row.
pub(crate) const SEALED: &str = "sealed";

/// The receipt row for a finished task: unchanged unless the task is sealed.
pub(crate) fn conceal(task: &EvalTaskSpec, mut result: EvalTaskResult) -> EvalTaskResult {
    if task.sealed {
        result.title = SEALED.to_string();
        result.verify_summary = format!("exit={}", result.verify_exit_code);
        result.error = result.error.map(|_| SEALED.to_string());
    }
    result
}
