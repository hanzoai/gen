//! Which harness an eval runs its tasks with.

use anyhow::{bail, Result};

use crate::backend::BackendKind;

/// The loop that works on the tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Harness {
    /// Gen's own: one shell tool, or the toolkit the run names.
    Minimal,
    /// The multi-tool reference it is compared with.
    Structured,
    /// An outside agent, run as its maker ships it.
    Agent(BackendKind),
}

impl Harness {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Structured => "structured",
            Self::Agent(kind) => kind.as_str(),
        }
    }
}

/// Which harness an eval runs its tasks with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalProfileMode {
    Minimal,
    Structured,
    Both,
    Agent(BackendKind),
}

impl EvalProfileMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "minimal" => Ok(Self::Minimal),
            "structured" => Ok(Self::Structured),
            "both" | "ab" | "a/b" | "paired" => Ok(Self::Both),
            other => match BackendKind::parse(other) {
                Ok(kind @ (BackendKind::Codex | BackendKind::Dev | BackendKind::Interpreter)) => Ok(Self::Agent(kind)),
                _ => bail!(
                    "invalid eval profile '{other}' (expected: minimal | structured | both, or an agent: codex | dev | interpreter)"
                ),
            },
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Both => "both",
            Self::Minimal => Harness::Minimal.as_str(),
            Self::Structured => Harness::Structured.as_str(),
            Self::Agent(kind) => kind.as_str(),
        }
    }

    pub fn harnesses(self) -> Vec<Harness> {
        match self {
            Self::Minimal => vec![Harness::Minimal],
            Self::Structured => vec![Harness::Structured],
            Self::Both => vec![Harness::Minimal, Harness::Structured],
            Self::Agent(kind) => vec![Harness::Agent(kind)],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_profile_is_a_loop_of_ours_or_an_agent_we_can_measure() {
        assert_eq!(EvalProfileMode::parse(" Minimal ").unwrap().harnesses(), [Harness::Minimal]);
        assert_eq!(EvalProfileMode::parse("both").unwrap().harnesses(), [Harness::Minimal, Harness::Structured]);
        let codex = EvalProfileMode::parse("codex").unwrap();
        assert_eq!(codex.harnesses(), [Harness::Agent(BackendKind::Codex)]);
        assert_eq!(codex.as_str(), "codex");
        for other in ["", "claude", "cursor", "nobody"] {
            assert!(EvalProfileMode::parse(other).is_err(), "{other}");
        }
    }
}
