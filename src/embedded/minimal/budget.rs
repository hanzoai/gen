//! Run budget: the ceiling on model/tool rounds in one turn, the proactive
//! warning near it, the spend and wall-clock caps, the abort on a command that
//! keeps failing, and the bounds every override is held to.
//!
//! Pure functions; `spec/fixtures/steps.json` is their contract and the Python
//! mirror (`hanzo_gen.budget`) must return the same answers.

use anyhow::{bail, Result};

use super::shell::{DEFAULT_MAX_STEPS, HARD_MAX_STEPS};

/// Default spend ceiling for one run, in USD. Applies when the route reports cost.
pub const DEFAULT_MAX_COST_USD: f64 = 20.0;

/// Default wall-clock ceiling for one run, in seconds (a tool timeout is per command, this is per run).
pub const DEFAULT_MAX_WALL_SECS: u64 = 1800;

/// Default count of identical consecutive failing commands after which a run aborts.
pub const DEFAULT_MAX_REPEAT_FAILURES: u32 = 5;

/// The ceiling a turn actually runs under: `configured` held to `1..=HARD_MAX_STEPS`.
pub fn effective(configured: u32) -> u32 {
    configured.clamp(1, HARD_MAX_STEPS)
}

/// Whether round `step` (1-based, counted after the model asks for tools) is past the ceiling.
pub fn exceeded(step: u32, ceiling: u32) -> bool {
    step > effective(ceiling)
}

/// The nudge appended to a tool result when at most 20 rounds, and at most half
/// the ceiling, remain. `None` while there is room, and for a one-round budget.
pub fn warning(step: u32, ceiling: u32) -> Option<String> {
    let ceiling = effective(ceiling);
    let remaining = ceiling.saturating_sub(step);
    (ceiling > 1 && remaining > 0 && remaining <= 20 && remaining <= ceiling / 2).then(|| {
        format!(
            "{remaining} step(s) remaining before step ceiling ({ceiling}); wrap up and verify final output"
        )
    })
}

/// Fail closed on an explicit ceiling outside `1..=HARD_MAX_STEPS` (a flag or a manifest field).
pub fn check(configured: u32, what: &str) -> Result<u32> {
    if !(1..=HARD_MAX_STEPS).contains(&configured) {
        bail!("{what} must be between 1 and {HARD_MAX_STEPS} steps, got {configured} (default {DEFAULT_MAX_STEPS})");
    }
    Ok(configured)
}

/// The abort message when the run has spent more than `cap`. `None` while within
/// it, with no cap, and when the route reports no cost: unknown spend is not zero
/// spend, but it cannot be compared either, so the wall-clock and step ceilings bound it.
pub fn cost_exceeded(spent: Option<f64>, cap: Option<f64>) -> Option<String> {
    let (spent, cap) = (spent?, cap?);
    (spent > cap).then(|| format!("budget ceiling exceeded: cost ${spent:.4} > max ${cap:.4}"))
}

/// The abort message when the run has been going longer than `cap_secs`.
pub fn wall_exceeded(elapsed_secs: u64, cap_secs: Option<u64>) -> Option<String> {
    let cap = cap_secs?;
    (elapsed_secs > cap).then(|| format!("wall-clock ceiling exceeded: {elapsed_secs}s > max {cap}s"))
}

/// Counts identical consecutive failing commands; any success or different command resets it.
#[derive(Debug, Default)]
pub struct RepeatGuard {
    last: Option<String>,
    count: u32,
}

impl RepeatGuard {
    pub fn observe(&mut self, command: &str, failed: bool) {
        if !failed {
            self.last = None;
            self.count = 0;
        } else if self.last.as_deref() == Some(command) {
            self.count += 1;
        } else {
            self.last = Some(command.to_string());
            self.count = 1;
        }
    }

    /// The abort message once the same command has failed `cap` times in a row.
    pub fn tripped(&self, cap: Option<u32>) -> Option<String> {
        let cap = cap?;
        (self.count >= cap.max(1)).then(|| {
            format!("loop abort: the same command failed {} times in a row", self.count)
        })
    }
}
