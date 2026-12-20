//! Sealed test-set tasks (GPQA / HLE style).
//!
//! A task with `sealed: true` is benchmark content that must never leave the
//! run. Its receipt row names it by id and category only: no title, no verifier
//! output, no error text. A receipt holding a sealed task is private (never
//! shared in plaintext) and `trainable: false`. `trainable` is also false for any
//! suite read from a file, whose provenance is unknown; only our own built-in
//! suites can say yes. `spec/fixtures/receipt.json` is the contract.

use super::{EvalTaskResult, EvalTaskSpec};

/// What replaces every free-text field of a sealed task's receipt row.
pub(crate) const SEALED: &str = "sealed";

pub(crate) fn any(tasks: &[EvalTaskSpec]) -> bool {
    tasks.iter().any(|t| t.sealed)
}

/// A run may feed training only if a model really answered, for a suite that is ours and holds
/// no test content, and every grader ran in the kernel sandbox (`confined`). A sample must also
/// have had an engine serve every call (`provenance::Stamp::measure`).
pub(crate) fn trainable(live: bool, builtin: bool, confined: bool, tasks: &[EvalTaskSpec]) -> bool {
    live && builtin && confined && !any(tasks)
}

/// The receipt row for a finished task: unchanged unless the task is sealed.
pub(crate) fn conceal(task: &EvalTaskSpec, mut result: EvalTaskResult) -> EvalTaskResult {
    if task.sealed {
        result.title = SEALED.to_string();
        result.verify_summary = format!("exit={}", result.verify_exit_code);
        result.error = result.error.map(|_| SEALED.to_string());
    }
    result
}
