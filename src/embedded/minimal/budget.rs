//! What may stop a run, and nothing else: an optional step count, spend, token and wall-clock
//! limit for a turn and for a whole run, each set by the caller and each absent unless set. A
//! run with no limit is a run that goes on; the platform's spend cap at the billing layer bounds
//! an account, not this harness. A command that keeps failing earns the model a note, never an
//! end.
//!
//! Pure functions; `spec/fixtures/steps.json` is their contract and the Python mirror
//! (`hanzo_gen.budget`) must return the same answers.

use anyhow::{bail, Result};

use super::shell::MinimalPolicy;

/// The note after this many identical consecutive failing commands, and after every multiple of it.
pub const REPEAT_NUDGE_EVERY: u32 = 5;

/// Whether round `step` (1-based, counted after the model asks for tools) is past `limit`. No
/// limit is never past.
pub fn exceeded(step: u32, limit: Option<u32>) -> bool {
    limit.is_some_and(|limit| step > limit)
}

/// An explicit step limit must allow at least one round; nothing bounds it from above.
pub fn steps(limit: u32, what: &str) -> Result<u32> {
    if limit == 0 {
        bail!("{what} must be at least 1 step, got 0 (leave it unset for no limit)");
    }
    Ok(limit)
}

/// An explicit token limit must allow at least one token.
pub fn tokens(limit: u64, what: &str) -> Result<u64> {
    if limit == 0 {
        bail!("{what} must be at least 1 token, got 0 (leave it unset for no limit)");
    }
    Ok(limit)
}

/// An explicit wall-clock limit must allow at least one second.
pub fn seconds(limit: u64, what: &str) -> Result<u64> {
    if limit == 0 {
        bail!("{what} must be at least 1 second, got 0 (leave it unset for no limit)");
    }
    Ok(limit)
}

/// An explicit spend limit must be a positive, finite number of dollars.
pub fn usd(limit: f64, what: &str) -> Result<f64> {
    if !limit.is_finite() || limit <= 0.0 {
        bail!("{what} must be a positive number of dollars, got {limit} (leave it unset for no limit)");
    }
    Ok(limit)
}

/// The abort message when the run has spent more than `cap`. `None` while within
/// it, with no cap, and when the route reports no cost: unknown spend is not zero
/// spend, but it cannot be compared either.
pub fn cost_exceeded(spent: Option<f64>, cap: Option<f64>) -> Option<String> {
    let (spent, cap) = (spent?, cap?);
    (spent > cap).then(|| format!("budget limit exceeded: cost ${spent:.4} > max ${cap:.4}"))
}

/// The abort message when the run has been going longer than `cap_secs`.
pub fn wall_exceeded(elapsed_secs: u64, cap_secs: Option<u64>) -> Option<String> {
    let cap = cap_secs?;
    (elapsed_secs > cap).then(|| format!("wall-clock limit exceeded: {elapsed_secs}s > max {cap}s"))
}

/// The abort message when the turn has used more than `cap` tokens, input and output together.
/// The spend cap needs a reported cost; this one needs only the token counts every route returns.
pub fn tokens_exceeded(used: u64, cap: Option<u64>) -> Option<String> {
    let cap = cap?;
    (used > cap).then(|| format!("token limit exceeded: {used} > max {cap}"))
}

/// What a user may set for one turn, by flag (`--max-steps 300`) or `-c max_steps=300`. A limit
/// that is not set is no limit; one that is set is held only to be a positive number.
#[derive(Debug, Clone, Copy, Default, PartialEq, clap::Args)]
pub struct Limits {
    /// Most model rounds in one turn (unset: no limit)
    #[arg(long)]
    pub max_steps: Option<u32>,
    /// Most seconds one turn may run (unset: no limit)
    #[arg(long)]
    pub max_wall_secs: Option<u64>,
    /// Most dollars one turn may spend, when the route reports cost (unset: no limit)
    #[arg(long)]
    pub max_cost_usd: Option<f64>,
    /// Most tokens one turn may use, input and output (unset: no limit)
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

    /// Put every set limit on the policy; one that is not a positive number is an error.
    pub fn apply(&self, policy: &mut MinimalPolicy) -> Result<()> {
        if let Some(n) = self.max_steps {
            policy.max_steps = Some(steps(n, "--max-steps")?);
        }
        if let Some(s) = self.max_wall_secs {
            policy.max_wall_secs = Some(seconds(s, "--max-wall-secs")?);
        }
        if let Some(d) = self.max_cost_usd {
            policy.max_cost_usd = Some(usd(d, "--max-cost-usd")?);
        }
        if let Some(n) = self.max_tokens {
            policy.max_tokens = Some(tokens(n, "--max-tokens")?);
        }
        Ok(())
    }
}

/// The limits of a whole run. `None` is no limit, and it is what every one is unless set.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RunCaps {
    pub max_cost_usd: Option<f64>,
    pub max_tokens: Option<u64>,
    pub max_wall_secs: Option<u64>,
}

/// The abort message when a run has gone past any of its limits: spend (known costs only),
/// tokens, or wall clock, in that order. `None` while within all of them.
/// `spec/fixtures/steps.json` (`run`) is the contract.
pub fn run_exceeded(spent_usd: f64, tokens: u64, elapsed_secs: u64, caps: &RunCaps) -> Option<String> {
    cost_exceeded(Some(spent_usd), caps.max_cost_usd)
        .or_else(|| tokens_exceeded(tokens, caps.max_tokens))
        .or_else(|| wall_exceeded(elapsed_secs, caps.max_wall_secs))
        .map(|m| format!("run {m}"))
}

/// What a run has spent so far, checked before each task so the next one is not started over a limit.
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

    /// Refuse to go on when a limit has been passed.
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

    /// The note for the model once the same command has failed [`REPEAT_NUDGE_EVERY`] times in a
    /// row, and again at every multiple of it. The run goes on.
    pub fn nudge(&self) -> Option<String> {
        (self.count > 0 && self.count.is_multiple_of(REPEAT_NUDGE_EVERY))
            .then(|| format!("the same command has now failed {} times in a row; try a different approach", self.count))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_is_limited_until_a_caller_sets_a_limit() {
        let policy = MinimalPolicy::default();
        assert_eq!((policy.max_steps, policy.max_wall_secs, policy.max_cost_usd, policy.max_tokens), (None, None, None, None));
        assert_eq!(RunCaps::default(), RunCaps { max_cost_usd: None, max_tokens: None, max_wall_secs: None });
        assert!(!exceeded(u32::MAX, None));
        assert!(run_exceeded(1e12, u64::MAX, u64::MAX, &RunCaps::default()).is_none());
    }

    #[test]
    fn a_limit_a_caller_sets_goes_on_the_policy_whatever_its_size() {
        let mut policy = MinimalPolicy::default();
        let mut l = Limits::default();
        for (key, value) in [("--max-steps", "4000000000"), ("max_wall_secs", "999999999"), ("--max-cost-usd", "1e9"), ("max-tokens", "18446744073709551615")] {
            assert!(l.set(key, value).unwrap(), "{key}");
        }
        l.apply(&mut policy).unwrap();
        assert_eq!(policy.max_steps, Some(4_000_000_000));
        assert_eq!(policy.max_wall_secs, Some(999_999_999));
        assert_eq!(policy.max_cost_usd, Some(1e9));
        assert_eq!(policy.max_tokens, Some(u64::MAX));
    }

    #[test]
    fn a_limit_that_allows_nothing_is_an_error() {
        for limits in [
            Limits { max_steps: Some(0), ..Default::default() },
            Limits { max_wall_secs: Some(0), ..Default::default() },
            Limits { max_cost_usd: Some(0.0), ..Default::default() },
            Limits { max_cost_usd: Some(-1.0), ..Default::default() },
            Limits { max_cost_usd: Some(f64::NAN), ..Default::default() },
            Limits { max_cost_usd: Some(f64::INFINITY), ..Default::default() },
            Limits { max_tokens: Some(0), ..Default::default() },
        ] {
            assert!(limits.apply(&mut MinimalPolicy::default()).is_err(), "{limits:?}");
        }
    }

    #[test]
    fn a_limit_that_is_not_set_stays_unlimited_and_a_flag_beats_a_config_value() {
        let mut policy = MinimalPolicy::default();
        Limits::default().apply(&mut policy).unwrap();
        assert_eq!(policy.max_steps, None);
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

    #[test]
    fn the_same_command_failing_earns_a_note_every_fifth_time_and_never_an_end() {
        let mut g = RepeatGuard::default();
        let mut notes = Vec::new();
        for n in 1..=12 {
            g.observe("make", true);
            if let Some(note) = g.nudge() {
                notes.push((n, note));
            }
        }
        assert_eq!(notes.iter().map(|(n, _)| *n).collect::<Vec<_>>(), vec![5, 10]);
        assert!(notes[0].1.contains("failed 5 times"), "{}", notes[0].1);
        g.observe("make", false);
        assert!(g.nudge().is_none());
    }
}
