//! Run budget: the ceiling on model/tool rounds in one turn, the proactive
//! warning near it, the spend, token and wall-clock caps of a turn and of a whole
//! run, the abort on a command that keeps failing, and the bounds every override
//! is held to.
//!
//! Pure functions; `spec/fixtures/steps.json` is their contract and the Python
//! mirror (`hanzo_gen.budget`) must return the same answers.

use anyhow::{bail, Result};

use super::shell::{MinimalPolicy, DEFAULT_MAX_STEPS, HARD_MAX_STEPS};

/// Default spend ceiling for one run, in USD. Applies when the route reports cost.
pub const DEFAULT_MAX_COST_USD: f64 = 20.0;

/// Default wall-clock ceiling for one run, in seconds (a tool timeout is per command, this is per run).
pub const DEFAULT_MAX_WALL_SECS: u64 = 1800;

/// Default count of identical consecutive failing commands after which a run aborts.
pub const DEFAULT_MAX_REPEAT_FAILURES: u32 = 5;

/// Default token ceiling for one turn (input plus output, every call). It is what bounds a
/// route that reports no cost, where the spend cap can never trip.
pub const DEFAULT_MAX_TOKENS: u64 = 2_000_000;

/// No turn may be raised past this many seconds, whatever the flag says.
pub const HARD_MAX_WALL_SECS: u64 = 86_400;

/// Nor past this spend or these tokens: a flag may raise a default, not remove the cap.
pub const HARD_MAX_COST_USD: f64 = 1_000.0;
pub const HARD_MAX_TOKENS: u64 = 100_000_000;

/// Default spend, token and wall-clock ceilings for a whole run of many tasks (a suite, an RSI matrix).
pub const DEFAULT_RUN_MAX_COST_USD: f64 = 200.0;
pub const DEFAULT_RUN_MAX_TOKENS: u64 = 50_000_000;
pub const DEFAULT_RUN_MAX_WALL_SECS: u64 = 6 * 3600;

/// What no flag raises a run's spend or tokens past (the wall clock is held to [`HARD_MAX_WALL_SECS`]).
pub const HARD_RUN_MAX_COST_USD: f64 = 10_000.0;
pub const HARD_RUN_MAX_TOKENS: u64 = 2_000_000_000;

// A run holds at least one turn, and no default is past its own ceiling.
const _: () = assert!(HARD_RUN_MAX_COST_USD >= HARD_MAX_COST_USD && HARD_RUN_MAX_TOKENS >= HARD_MAX_TOKENS);
const _: () = assert!(DEFAULT_MAX_TOKENS <= HARD_MAX_TOKENS && DEFAULT_RUN_MAX_COST_USD <= HARD_RUN_MAX_COST_USD && DEFAULT_RUN_MAX_TOKENS <= HARD_RUN_MAX_TOKENS);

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

/// The abort message when the turn has used more than `cap` tokens, input and output together.
/// The spend cap needs a reported cost; this one needs only the token counts every route returns.
pub fn tokens_exceeded(used: u64, cap: Option<u64>) -> Option<String> {
    let cap = cap?;
    (used > cap).then(|| format!("token ceiling exceeded: {used} > max {cap}"))
}

/// Fail closed on a wall-clock override outside `1..=HARD_MAX_WALL_SECS`.
pub fn check_wall(secs: u64, what: &str) -> Result<u64> {
    if !(1..=HARD_MAX_WALL_SECS).contains(&secs) {
        bail!("{what} must be between 1 and {HARD_MAX_WALL_SECS} seconds, got {secs} (default {DEFAULT_MAX_WALL_SECS})");
    }
    Ok(secs)
}

/// Fail closed on a spend ceiling that is not a positive, finite number of dollars, or is past `ceiling`.
pub fn check_usd(usd: f64, ceiling: f64, what: &str) -> Result<f64> {
    if !usd.is_finite() || usd <= 0.0 || usd > ceiling {
        bail!("{what} must be a positive number of dollars, at most {ceiling}, got {usd}");
    }
    Ok(usd)
}

/// Fail closed on a token ceiling outside `1..=ceiling`.
pub fn check_tokens(tokens: u64, ceiling: u64, what: &str) -> Result<u64> {
    if !(1..=ceiling).contains(&tokens) {
        bail!("{what} must be between 1 and {ceiling} tokens, got {tokens}");
    }
    Ok(tokens)
}

/// What a user may raise or lower for one turn, by flag (`--max-steps 300`) or `-c max_steps=300`.
/// Unset keeps the default; every value is held to its bound before the turn starts.
#[derive(Debug, Clone, Copy, Default, PartialEq, clap::Args)]
pub struct Limits {
    /// Most model rounds in one turn (default 100, at most 1000)
    #[arg(long)]
    pub max_steps: Option<u32>,
    /// Most seconds one turn may run (default 1800, at most 86400)
    #[arg(long)]
    pub max_wall_secs: Option<u64>,
    /// Most dollars one turn may spend, when the route reports cost (default 20, at most 1000)
    #[arg(long)]
    pub max_cost_usd: Option<f64>,
    /// Most tokens one turn may use, input and output (default 2000000, at most 100000000)
    #[arg(long)]
    pub max_tokens: Option<u64>,
}

impl Limits {
    /// Read one `key=value` (a flag spelled `--max-steps` or a `-c` key `max_steps`).
    /// `Ok(false)` when the key is not a limit; an unparsable value is an error.
    pub fn set(&mut self, key: &str, value: &str) -> Result<bool> {
        let name = key.trim_start_matches('-').replace('-', "_");
        let bad = |what: &str| anyhow::anyhow!("--{} must be {what}, got `{value}`", name.replace('_', "-"));
        match name.as_str() {
            "max_steps" => self.max_steps = Some(value.trim().parse().map_err(|_| bad("an integer"))?),
            "max_wall_secs" => self.max_wall_secs = Some(value.trim().parse().map_err(|_| bad("an integer"))?),
            "max_cost_usd" => self.max_cost_usd = Some(value.trim().parse().map_err(|_| bad("a number"))?),
            "max_tokens" => self.max_tokens = Some(value.trim().parse().map_err(|_| bad("an integer"))?),
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// These limits where set, else `other`'s.
    pub fn or(self, other: Limits) -> Limits {
        Limits {
            max_steps: self.max_steps.or(other.max_steps),
            max_wall_secs: self.max_wall_secs.or(other.max_wall_secs),
            max_cost_usd: self.max_cost_usd.or(other.max_cost_usd),
            max_tokens: self.max_tokens.or(other.max_tokens),
        }
    }

    /// Hold every set limit to its bound and put it on the policy; one outside its bound is an error.
    pub fn apply(&self, policy: &mut MinimalPolicy) -> Result<()> {
        if let Some(n) = self.max_steps {
            policy.max_steps = check(n, "--max-steps")?;
        }
        if let Some(s) = self.max_wall_secs {
            policy.max_wall_secs = Some(check_wall(s, "--max-wall-secs")?);
        }
        if let Some(usd) = self.max_cost_usd {
            policy.max_cost_usd = Some(check_usd(usd, HARD_MAX_COST_USD, "--max-cost-usd")?);
        }
        if let Some(n) = self.max_tokens {
            policy.max_tokens = Some(check_tokens(n, HARD_MAX_TOKENS, "--max-tokens")?);
        }
        Ok(())
    }
}

/// The ceilings of a whole run. `None` removes one; the default has all three.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RunCaps {
    pub max_cost_usd: Option<f64>,
    pub max_tokens: Option<u64>,
    pub max_wall_secs: Option<u64>,
}

impl Default for RunCaps {
    fn default() -> Self {
        Self {
            max_cost_usd: Some(DEFAULT_RUN_MAX_COST_USD),
            max_tokens: Some(DEFAULT_RUN_MAX_TOKENS),
            max_wall_secs: Some(DEFAULT_RUN_MAX_WALL_SECS),
        }
    }
}

/// The abort message when a run has gone past any of its ceilings: spend (known costs only),
/// tokens, or wall clock, in that order. `None` while within all of them.
/// `spec/fixtures/steps.json` (`run`) is the contract.
pub fn run_exceeded(spent_usd: f64, tokens: u64, elapsed_secs: u64, caps: &RunCaps) -> Option<String> {
    cost_exceeded(Some(spent_usd), caps.max_cost_usd)
        .or_else(|| tokens_exceeded(tokens, caps.max_tokens))
        .or_else(|| wall_exceeded(elapsed_secs, caps.max_wall_secs))
        .map(|m| format!("run {m}"))
}

/// What a run has spent so far, checked before each task so the next one is not started over a ceiling.
#[derive(Debug)]
pub struct RunBudget {
    caps: RunCaps,
    started: std::time::Instant,
    usd: f64,
    tokens: u64,
}

impl RunBudget {
    pub fn new(caps: RunCaps) -> Self {
        Self { caps, started: std::time::Instant::now(), usd: 0.0, tokens: 0 }
    }

    /// Add one finished task. An unknown cost adds nothing to the spend (it is not zero, it is
    /// not known): the tokens, which every route reports, bound it.
    pub fn charge(&mut self, cost_usd: Option<f64>, tokens: Option<u64>) {
        self.usd += cost_usd.unwrap_or(0.0);
        self.tokens = self.tokens.saturating_add(tokens.unwrap_or(0));
    }

    /// Refuse to go on when a ceiling has been passed.
    pub fn check(&self) -> Result<()> {
        match run_exceeded(self.usd, self.tokens, self.started.elapsed().as_secs(), &self.caps) {
            Some(msg) => bail!("{msg}; the tasks not yet run were not run and nothing is reported"),
            None => Ok(()),
        }
    }
}

/// A command with its whitespace collapsed, a trailing `;` or `&` and a trailing `# comment` dropped:
/// what two attempts at the same thing have in common when only the spelling changed.
pub fn normalise_command(command: &str) -> String {
    let mut text = command.trim();
    if let Some(i) = text.find(" #") {
        text = text[..i].trim_end();
    }
    let text = text.trim_end_matches([';', '&']).trim_end();
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Counts identical consecutive failing commands; any success or different command resets it.
/// Commands are compared as [`normalise_command`] spells them.
#[derive(Debug, Default)]
pub struct RepeatGuard {
    last: Option<String>,
    count: u32,
}

impl RepeatGuard {
    pub fn observe(&mut self, command: &str, failed: bool) {
        let command = &normalise_command(command);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_raise_the_defaults_up_to_the_hard_ceiling_and_no_further() {
        let mut policy = MinimalPolicy::default();
        assert_eq!((policy.max_steps, policy.max_wall_secs), (DEFAULT_MAX_STEPS, Some(DEFAULT_MAX_WALL_SECS)));
        let mut l = Limits::default();
        for (key, value) in [("--max-steps", "1000"), ("max_wall_secs", "86400"), ("--max-cost-usd", "75.5"), ("max-tokens", "9000000")] {
            assert!(l.set(key, value).unwrap(), "{key}");
        }
        l.apply(&mut policy).unwrap();
        assert_eq!(policy.max_steps, 1000);
        assert_eq!(policy.max_wall_secs, Some(86_400));
        assert_eq!(policy.max_cost_usd, Some(75.5));
        assert_eq!(policy.max_tokens, Some(9_000_000));

        for limits in [
            Limits { max_steps: Some(1001), ..Default::default() },
            Limits { max_steps: Some(0), ..Default::default() },
            Limits { max_wall_secs: Some(86_401), ..Default::default() },
            Limits { max_wall_secs: Some(0), ..Default::default() },
            Limits { max_cost_usd: Some(0.0), ..Default::default() },
            Limits { max_cost_usd: Some(f64::NAN), ..Default::default() },
            Limits { max_tokens: Some(0), ..Default::default() },
            Limits { max_tokens: Some(HARD_MAX_TOKENS + 1), ..Default::default() },
            Limits { max_cost_usd: Some(HARD_MAX_COST_USD + 0.01), ..Default::default() },
            Limits { max_cost_usd: Some(1e12), ..Default::default() },
            Limits { max_tokens: Some(u64::MAX), ..Default::default() },
        ] {
            assert!(limits.apply(&mut MinimalPolicy::default()).is_err(), "{limits:?}");
        }
    }

    #[test]
    fn a_limit_at_the_hard_ceiling_is_allowed() {
        let mut policy = MinimalPolicy::default();
        Limits { max_tokens: Some(HARD_MAX_TOKENS), max_cost_usd: Some(HARD_MAX_COST_USD), ..Default::default() }.apply(&mut policy).unwrap();
        assert_eq!((policy.max_tokens, policy.max_cost_usd), (Some(HARD_MAX_TOKENS), Some(HARD_MAX_COST_USD)));
    }

    #[test]
    fn a_limit_that_is_not_set_leaves_the_default_and_a_flag_beats_a_config_value() {
        let mut policy = MinimalPolicy::default();
        Limits::default().apply(&mut policy).unwrap();
        assert_eq!(policy.max_steps, DEFAULT_MAX_STEPS);
        let flag = Limits { max_steps: Some(300), ..Default::default() };
        let config = Limits { max_steps: Some(50), max_tokens: Some(7), ..Default::default() };
        let merged = flag.or(config);
        assert_eq!((merged.max_steps, merged.max_tokens), (Some(300), Some(7)));
    }

    #[test]
    fn a_value_that_is_not_a_number_is_an_error_and_another_key_is_not_a_limit() {
        let mut l = Limits::default();
        assert!(l.set("--max-steps", "many").unwrap_err().to_string().contains("--max-steps must be an integer"));
        assert!(l.set("--max-cost-usd", "lots").is_err());
        assert!(!l.set("--model", "zen7").unwrap());
        assert_eq!(l, Limits::default());
    }
}
