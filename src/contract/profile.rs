//! Shared harness profile and verification contract (`hanzoai/gen#28`).
//!
//! Defines the wire-stable [`HarnessProfile`], [`HarnessVerificationStatus`],
//! and [`HarnessProfileStatus`] types shared across `hanzoai/gen`, `hanzoai/dev`,
//! and `hanzod`.
//!
//! Security & honesty invariants:
//! - Zero-config default is [`HarnessProfile::Adaptive`]: frontier
//!   models automatically run verified native minimal (single-shell),
//!   while smaller/fast-tier models and external backends use structured mode.
//! - `verified_minimal` is `true` **only** when a native engine inspects the
//!   actual serialized model request `tools` array and proves
//!   `model_facing_tool_count == 1` with the platform shell tool exclusively.
//! - External harnesses (`codex`, `claude`, ACP/CLI agents, external `dev`
//!   subprocesses) MUST report [`HarnessVerificationStatus::ExternalUnverified`]
//!   and `verified_minimal: false` — never inferred from MCP configuration.
//! - Adaptive fallback MUST record a non-empty `fallback_reason` (never silent).

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;
use std::str::FromStr;

use super::ConformanceCheck;

/// Canonical name of the platform shell tool exposed in native minimal mode.
pub const PLATFORM_SHELL_TOOL_NAME: &str = "shell";

/// Canonical name of the persistent stateful workspace REPL tool exposed in native minimal mode.
pub const PLATFORM_REPL_TOOL_NAME: &str = "repl";

/// Harness execution profile configured via `--profile` or `~/.hanzo/settings.json`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HarnessProfile {
    /// Native minimal harness: exactly one model-facing execution tool (platform shell).
    Minimal,
    /// Zero-config default: frontier models run verified
    /// native minimal (single-shell); smaller/fast models and external
    /// backends fall back explicitly (with recorded `fallback_reason`) to structured.
    #[default]
    Adaptive,
    /// Structured harness: explicit full multi-tool / external backend wiring.
    Structured,
}

impl HarnessProfile {
    /// Canonical lowercase wire string.
    pub const fn as_str(self) -> &'static str {
        match self {
            HarnessProfile::Minimal => "minimal",
            HarnessProfile::Adaptive => "adaptive",
            HarnessProfile::Structured => "structured",
        }
    }

    /// Parse a profile name (`minimal` | `adaptive` | `structured`), case-insensitive.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "minimal" => Ok(HarnessProfile::Minimal),
            "adaptive" => Ok(HarnessProfile::Adaptive),
            "structured" => Ok(HarnessProfile::Structured),
            other => bail!(
                "invalid harness profile '{other}' (expected: minimal | adaptive | structured)"
            ),
        }
    }

    /// Adaptive model-tier routing (`--profile adaptive`, the default):
    /// frontier models run unrestricted single-shell (`Minimal`), while smaller or
    /// fast-tier models keep structured scaffolding (`Structured`) where
    /// single-shell minimal mode empirically drops 5–7 points (arXiv:2612.02442).
    pub fn select_for_model(model: &str) -> Self {
        let m = model.trim().to_ascii_lowercase();
        if m.is_empty() {
            return HarnessProfile::Minimal;
        }
        const SMALL_TIER: &[&str] = &[
            "flash", "mini", "nano", "haiku", "small", "tiny", "lite", "instant",
            "1.5b", "3b", "4b", "7b", "8b", "9b", "14b",
        ];
        if SMALL_TIER.iter().any(|k| m.contains(k)) {
            HarnessProfile::Structured
        } else {
            HarnessProfile::Minimal
        }
    }
}

impl fmt::Display for HarnessProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for HarnessProfile {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

/// Clap value parser for `--profile`.
pub fn parse_cli_profile(raw: &str) -> std::result::Result<HarnessProfile, String> {
    HarnessProfile::parse(raw).map_err(|e| e.to_string())
}

/// Verification status for the effective harness execution surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HarnessVerificationStatus {
    /// Native engine verified on the actual serialized JSON request that
    /// `model_facing_tool_count == 1` with the platform shell tool only.
    VerifiedMinimal,
    /// Native engine running in structured multi-tool mode.
    Structured,
    /// External subprocess / ACP / Codex / Claude harness whose built-in model-facing
    /// tool manifest cannot be verified by `hanzo-gen` (never labeled minimal).
    ExternalUnverified,
}

impl HarnessVerificationStatus {
    /// Canonical kebab-case wire string.
    pub const fn as_str(self) -> &'static str {
        match self {
            HarnessVerificationStatus::VerifiedMinimal => "verified-minimal",
            HarnessVerificationStatus::Structured => "structured",
            HarnessVerificationStatus::ExternalUnverified => "external-unverified",
        }
    }
}

impl fmt::Display for HarnessVerificationStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Shared harness profile & verification status contract emitted on session
/// start, resume, compaction, and benchmark records (`hanzoai/gen`, `hanzoai/dev`, `hanzod`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarnessProfileStatus {
    #[serde(alias = "requestedProfile")]
    pub requested_profile: HarnessProfile,
    #[serde(alias = "effectiveProfile")]
    pub effective_profile: HarnessProfile,
    #[serde(alias = "modelFacingToolCount")]
    pub model_facing_tool_count: usize,
    #[serde(alias = "toolNames")]
    pub tool_names: Vec<String>,
    #[serde(alias = "toolSchemaBytes")]
    pub tool_schema_bytes: usize,
    #[serde(alias = "verifiedMinimal")]
    pub verified_minimal: bool,
    #[serde(alias = "verificationStatus")]
    pub verification_status: HarnessVerificationStatus,
    pub provider: String,
    #[serde(alias = "sandboxMode")]
    pub sandbox_mode: String,
    #[serde(default, alias = "fallbackReason")]
    pub fallback_reason: Option<String>,
}

/// Whether `name` identifies the platform shell tool.
pub fn is_platform_shell_tool(name: &str) -> bool {
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "shell" | "bash" | "sh" | "powershell"
    )
}

/// Whether `name` identifies the persistent stateful workspace REPL tool.
pub fn is_platform_repl_tool(name: &str) -> bool {
    name.trim().eq_ignore_ascii_case(PLATFORM_REPL_TOOL_NAME)
}

/// Whether `tool_names` is a valid verified minimal tool set: either `[shell]`
/// or the compact native pair `[shell, repl]` (no duplicates, no extra tools).
pub fn is_minimal_tool_set(tool_names: &[String]) -> bool {
    match tool_names {
        [only] => is_platform_shell_tool(only),
        [a, b] => {
            (is_platform_shell_tool(a) && is_platform_repl_tool(b))
                || (is_platform_repl_tool(a) && is_platform_shell_tool(b))
        }
        _ => false,
    }
}

/// Extract tool names from a serialized OpenAI-compatible `tools` JSON array.
pub fn extract_tool_names(tools: &Value) -> Vec<String> {
    let Some(arr) = tools.as_array() else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|item| {
            item.pointer("/function/name")
                .or_else(|| item.get("name"))
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .collect()
}

/// Compute exact UTF-8 byte length of the compact serialized `tools` JSON value.
pub fn serialized_tool_schema_bytes(tools: &Value) -> usize {
    serde_json::to_string(tools).map(|s| s.len()).unwrap_or(0)
}

impl HarnessProfileStatus {
    /// Build a [`HarnessProfileStatus`] directly from the ACTUAL serialized `tools`
    /// JSON array sent by the native engine.
    ///
    /// `verified_minimal` is set to `true` **iff**:
    /// - `tools` is a JSON array whose extracted tool names form a valid minimal set
    ///   (`[shell]` or `[shell, repl]`) with no extra tools
    /// - `model_facing_tool_count == tool_names.len()`
    /// - `tool_schema_bytes > 0`
    pub fn from_serialized_native_tools(
        requested_profile: HarnessProfile,
        tools: &Value,
        provider: impl Into<String>,
        sandbox_mode: impl Into<String>,
        fallback_reason: Option<String>,
    ) -> Self {
        let tool_names = extract_tool_names(tools);
        let model_facing_tool_count = tools.as_array().map_or(0, Vec::len);
        let tool_schema_bytes = serialized_tool_schema_bytes(tools);
        let is_minimal = model_facing_tool_count == tool_names.len()
            && is_minimal_tool_set(&tool_names)
            && tool_schema_bytes > 0;

        let (effective_profile, verified_minimal, verification_status) = if is_minimal {
            (
                HarnessProfile::Minimal,
                true,
                HarnessVerificationStatus::VerifiedMinimal,
            )
        } else {
            (
                HarnessProfile::Structured,
                false,
                HarnessVerificationStatus::Structured,
            )
        };

        Self {
            requested_profile,
            effective_profile,
            model_facing_tool_count,
            tool_names,
            tool_schema_bytes,
            verified_minimal,
            verification_status,
            provider: provider.into(),
            sandbox_mode: sandbox_mode.into(),
            fallback_reason,
        }
    }

    /// Build a status record for an external subprocess / ACP / Codex / Claude
    /// harness whose internal built-in tools cannot be verified by `hanzo-gen`.
    ///
    /// Always reports `verification_status: ExternalUnverified`, `verified_minimal: false`,
    /// and `effective_profile: Structured` (never infers minimal from MCP configuration).
    pub fn external_unverified(
        requested_profile: HarnessProfile,
        provider: impl Into<String>,
        sandbox_mode: impl Into<String>,
        fallback_reason: Option<String>,
    ) -> Self {
        Self {
            requested_profile,
            effective_profile: HarnessProfile::Structured,
            model_facing_tool_count: 0,
            tool_names: Vec::new(),
            tool_schema_bytes: 0,
            verified_minimal: false,
            verification_status: HarnessVerificationStatus::ExternalUnverified,
            provider: provider.into(),
            sandbox_mode: sandbox_mode.into(),
            fallback_reason,
        }
    }

    /// Validate all contract invariants on this profile status record.
    pub fn validate(&self) -> ConformanceCheck {
        let mut violations = Vec::new();

        if self.provider.trim().is_empty() {
            violations.push("provider must be non-empty".to_string());
        }
        if self.sandbox_mode.trim().is_empty() {
            violations.push("sandbox_mode must be non-empty".to_string());
        }

        if self.verified_minimal {
            if self.verification_status != HarnessVerificationStatus::VerifiedMinimal {
                violations.push(
                    "verified_minimal == true requires verification_status == 'verified-minimal'"
                        .to_string(),
                );
            }
            if self.effective_profile != HarnessProfile::Minimal {
                violations.push(
                    "verified_minimal == true requires effective_profile == 'minimal'".to_string(),
                );
            }
            if !(1..=2).contains(&self.model_facing_tool_count)
                || self.model_facing_tool_count != self.tool_names.len()
            {
                violations.push(format!(
                    "verified_minimal == true requires model_facing_tool_count in 1..=2 matching tool_names, got count={} names={:?}",
                    self.model_facing_tool_count, self.tool_names
                ));
            }
            if !is_minimal_tool_set(&self.tool_names) {
                violations.push(format!(
                    "verified_minimal == true requires tool_names to be [shell] or [shell, repl], got {:?}",
                    self.tool_names
                ));
            }
            if self.tool_schema_bytes == 0 {
                violations.push(
                    "verified_minimal == true requires tool_schema_bytes > 0".to_string(),
                );
            }
        } else if self.verification_status == HarnessVerificationStatus::VerifiedMinimal {
            violations.push(
                "verification_status == 'verified-minimal' requires verified_minimal == true"
                    .to_string(),
            );
        }

        if self.verification_status == HarnessVerificationStatus::ExternalUnverified
            && (self.verified_minimal || self.effective_profile == HarnessProfile::Minimal)
        {
            violations.push(
                "external-unverified harness must never claim verified_minimal or effective_profile == 'minimal'"
                    .to_string(),
            );
        }

        // Adaptive selecting Minimal natively is not a fallback; downgrading to Structured
        // when Minimal or Adaptive was requested requires a recorded non-empty fallback_reason.
        let downgraded = matches!(
            (self.requested_profile, self.effective_profile),
            (HarnessProfile::Minimal, HarnessProfile::Structured)
                | (HarnessProfile::Adaptive, HarnessProfile::Structured)
        );
        if downgraded
            && self
                .fallback_reason
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_none()
        {
            violations.push(
                "downgrade to structured profile requires a non-empty fallback_reason (no silent fallback)"
                    .to_string(),
            );
        }

        ConformanceCheck::from_violations("harness_profile_status.semantic", violations)
    }
}
