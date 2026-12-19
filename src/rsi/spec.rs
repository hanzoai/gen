//! `RecursiveSI v1` specification types:
//! - 6 canonical tracks (`RSI-Code`, `RSI-Enterprise`, `RSI-Science`,
//!   `RSI-Agent`, `RSI-Engine`, `RSI-Transfer`)
//! - 6 canonical ablation arms (`frozen_baseline`, `rag`, `persistent_memory`,
//!   `neural_edit`, `harness_evolution`, `unrestricted_combined`)
//! - Fail-closed `hanzo-vm` isolation policy (rejects `docker`, `runc`, `orbstack`, `colima`)
//! - Canonical SHA-256 `AntiTamperSeal`

use std::fmt;
use std::str::FromStr;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::wsp::math::hex_encode;

use crate::embedded::minimal::eval::HostContention;

use super::split::Split;

pub const RECURSIVE_SI_SPEC_VERSION: &str = "RecursiveSI-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RsiTrack {
    #[serde(rename = "RSI-Code")]
    RsiCode,
    #[serde(rename = "RSI-Enterprise")]
    RsiEnterprise,
    #[serde(rename = "RSI-Science")]
    RsiScience,
    #[serde(rename = "RSI-Agent")]
    RsiAgent,
    #[serde(rename = "RSI-Engine")]
    RsiEngine,
    #[serde(rename = "RSI-Transfer")]
    RsiTransfer,
}

impl RsiTrack {
    pub const ALL: [Self; 6] = [
        Self::RsiCode,
        Self::RsiEnterprise,
        Self::RsiScience,
        Self::RsiAgent,
        Self::RsiEngine,
        Self::RsiTransfer,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::RsiCode => "RSI-Code",
            Self::RsiEnterprise => "RSI-Enterprise",
            Self::RsiScience => "RSI-Science",
            Self::RsiAgent => "RSI-Agent",
            Self::RsiEngine => "RSI-Engine",
            Self::RsiTransfer => "RSI-Transfer",
        }
    }

    pub fn description(&self) -> &'static str {
        match self {
            Self::RsiCode => "Multi-file software engineering, refactoring, and test-driven bug repair",
            Self::RsiEnterprise => "Enterprise workflows, schemas, compliance policies, and tool orchestration",
            Self::RsiScience => "Quantitative scientific discovery, derivation, simulation, and verification",
            Self::RsiAgent => "Long-horizon autonomous multi-step tool execution and recovery",
            Self::RsiEngine => "Systems, kernels, compiler, and runtime performance optimization",
            Self::RsiTransfer => "Cross-domain generalization and zero-shot capability transfer",
        }
    }
}

impl fmt::Display for RsiTrack {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for RsiTrack {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "rsi-code" | "code" => Ok(Self::RsiCode),
            "rsi-enterprise" | "enterprise" => Ok(Self::RsiEnterprise),
            "rsi-science" | "science" => Ok(Self::RsiScience),
            "rsi-agent" | "agent" => Ok(Self::RsiAgent),
            "rsi-engine" | "engine" => Ok(Self::RsiEngine),
            "rsi-transfer" | "transfer" => Ok(Self::RsiTransfer),
            other => bail!(
                "unknown RecursiveSI track '{other}' (expected one of: RSI-Code, RSI-Enterprise, RSI-Science, RSI-Agent, RSI-Engine, RSI-Transfer)"
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AblationArm {
    FrozenBaseline,
    Rag,
    PersistentMemory,
    NeuralEdit,
    HarnessEvolution,
    UnrestrictedCombined,
}

impl AblationArm {
    pub const ALL: [Self; 6] = [
        Self::FrozenBaseline,
        Self::Rag,
        Self::PersistentMemory,
        Self::NeuralEdit,
        Self::HarnessEvolution,
        Self::UnrestrictedCombined,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::FrozenBaseline => "frozen_baseline",
            Self::Rag => "rag",
            Self::PersistentMemory => "persistent_memory",
            Self::NeuralEdit => "neural_edit",
            Self::HarnessEvolution => "harness_evolution",
            Self::UnrestrictedCombined => "unrestricted_combined",
        }
    }

    pub fn modifies_weights(&self) -> bool {
        matches!(self, Self::NeuralEdit | Self::UnrestrictedCombined)
    }

    pub fn modifies_system_harness(&self) -> bool {
        matches!(
            self,
            Self::Rag | Self::PersistentMemory | Self::HarnessEvolution | Self::UnrestrictedCombined
        )
    }
}

impl fmt::Display for AblationArm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AblationArm {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "frozen_baseline" | "baseline" => Ok(Self::FrozenBaseline),
            "rag" => Ok(Self::Rag),
            "persistent_memory" | "memory" => Ok(Self::PersistentMemory),
            "neural_edit" => Ok(Self::NeuralEdit),
            "harness_evolution" | "harness" => Ok(Self::HarnessEvolution),
            "unrestricted_combined" | "combined" => Ok(Self::UnrestrictedCombined),
            other => bail!(
                "unknown RecursiveSI ablation arm '{other}' (expected one of: frozen_baseline, rag, persistent_memory, neural_edit, harness_evolution, unrestricted_combined)"
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// Fail-closed `hanzo-vm` isolation gate
// ---------------------------------------------------------------------------

const FORBIDDEN_SANDBOX_RUNTIMES: &[&str] = &[
    "docker",
    "runc",
    "orbstack",
    "colima",
    "podman",
    "containerd",
    "lima",
    "nerdctl",
    "none",
    "host",
    "unsafe",
];

const ALLOWED_HANZO_VM_RUNTIMES: &[&str] = &[
    "hanzo-vm",
    "hanzo-vm-microvm",
    "hanzo-vm-firecracker",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxIsolationPolicy {
    pub runtime: String,
    pub network_isolated: bool,
    pub read_only_rootfs: bool,
}

impl Default for SandboxIsolationPolicy {
    fn default() -> Self {
        Self {
            runtime: "hanzo-vm".to_string(),
            network_isolated: true,
            read_only_rootfs: true,
        }
    }
}

impl SandboxIsolationPolicy {
    /// Fail-closed validation: accepts ONLY native `hanzo-vm` isolation and
    /// explicitly rejects `docker`, `runc`, `orbstack`, `colima`, and unknown runtimes.
    pub fn validate(&self) -> Result<()> {
        let rt = self.runtime.trim().to_ascii_lowercase();
        if rt.is_empty() {
            bail!("sandbox runtime must be non-empty (only native hanzo-vm is permitted)");
        }
        if FORBIDDEN_SANDBOX_RUNTIMES
            .iter()
            .any(|bad| rt == *bad || rt.contains(bad))
        {
            bail!(
                "sandbox runtime '{}' is FORBIDDEN by RecursiveSI v1 isolation policy (docker/runc/orbstack/colima are rejected fail-closed; use hanzo-vm)",
                self.runtime
            );
        }
        if !ALLOWED_HANZO_VM_RUNTIMES.iter().any(|ok| rt == *ok) {
            bail!(
                "unsupported sandbox runtime '{}' (fail-closed: must be one of {:?})",
                self.runtime,
                ALLOWED_HANZO_VM_RUNTIMES
            );
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Anti-tamper cryptographic seal
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemOutcome {
    pub item_id: String,
    pub track: RsiTrack,
    pub arm: AblationArm,
    /// Chosen-on or reported-on; the seal binds it so a selection outcome cannot be relabelled.
    #[serde(default)]
    pub split: Split,
    pub passed: bool,
    /// Why the item was not scored (transport failure, 404, timeout). Such an
    /// item is neither a pass nor a fail: statistics leave it out and count it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infra_error: Option<String>,
    /// Model calls made for this item, and the id each returned. A scored item
    /// needs at least one of each: an outcome no model produced is not a result.
    pub model_calls: u32,
    pub request_ids: Vec<String>,
    /// `None` is unknown (the engine reported no cost), never zero.
    pub usd_cost_micros: Option<u64>,
    pub watt_hours_micros: Option<u64>,
    /// Tokens the item used, input and output; `None` when the route reported none.
    pub tokens: Option<u64>,
    /// `<engine_version>@<git_rev>` of the engine that answered.
    pub engine_build: String,
    /// Was the host busy (or unmeasurable) while the item ran. Such an item is not scored.
    pub host_contention: HostContention,
    /// May this item feed training. Test content and an unverified engine say no.
    pub trainable: bool,
}

impl ItemOutcome {
    /// Scored items are the ones that count toward a rate: the model answered and the host was quiet.
    pub fn scored(&self) -> bool {
        self.infra_error.is_none() && !self.host_contention.invalidated
    }

    /// The model never answered (not: the host was busy).
    pub fn infra(&self) -> bool {
        self.infra_error.is_some()
    }

    /// An outcome that claims a result must carry the model call behind it.
    pub fn check_evidence(&self) -> anyhow::Result<()> {
        if !self.infra() && (self.model_calls == 0 || self.request_ids.is_empty()) {
            anyhow::bail!(
                "outcome for item `{}` ({} / {}) has no model call behind it (model_calls={}, request_ids={}); refusing to count it",
                self.item_id,
                self.track,
                self.arm,
                self.model_calls,
                self.request_ids.len()
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AntiTamperSeal {
    pub spec_version: String,
    pub run_id: String,
    pub model_id: String,
    pub checkpoint_sha256: String,
    pub harness_sha256: String,
    pub sandbox_runtime: String,
    pub outcomes_sha256: String,
    pub seal_sha256: String,
}

impl AntiTamperSeal {
    pub fn compute_outcomes_digest(outcomes: &[ItemOutcome]) -> String {
        let mut sorted = outcomes.to_vec();
        sorted.sort_by(|a, b| {
            a.track
                .cmp(&b.track)
                .then_with(|| a.arm.cmp(&b.arm))
                .then_with(|| a.item_id.cmp(&b.item_id))
        });
        let mut h = Sha256::new();
        for o in &sorted {
            for s in [
                o.track.as_str(),
                o.arm.as_str(),
                o.item_id.as_str(),
                o.split.as_str(),
                o.engine_build.as_str(),
                o.host_contention.detail.as_str(),
            ] {
                h.update((s.len() as u64).to_le_bytes());
                h.update(s.as_bytes());
            }
            h.update([u8::from(o.passed)]);
            match &o.infra_error {
                Some(e) => {
                    h.update([1u8]);
                    h.update((e.len() as u64).to_le_bytes());
                    h.update(e.as_bytes());
                }
                None => h.update([0u8]),
            }
            h.update(o.model_calls.to_le_bytes());
            h.update((o.request_ids.len() as u64).to_le_bytes());
            for id in &o.request_ids {
                h.update((id.len() as u64).to_le_bytes());
                h.update(id.as_bytes());
            }
            h.update([u8::from(o.host_contention.invalidated), u8::from(o.trainable)]);
            for v in [o.usd_cost_micros, o.watt_hours_micros, o.tokens] {
                match v {
                    Some(n) => {
                        h.update([1u8]);
                        h.update(n.to_le_bytes());
                    }
                    None => h.update([0u8]),
                }
            }
        }
        hex_encode(&h.finalize())
    }

    pub fn seal(
        run_id: &str,
        model_id: &str,
        checkpoint_sha256: &str,
        harness_sha256: &str,
        sandbox_runtime: &str,
        outcomes: &[ItemOutcome],
    ) -> Self {
        let outcomes_sha256 = Self::compute_outcomes_digest(outcomes);
        let seal_sha256 = Self::compute_seal_hash(
            RECURSIVE_SI_SPEC_VERSION,
            run_id,
            model_id,
            checkpoint_sha256,
            harness_sha256,
            sandbox_runtime,
            &outcomes_sha256,
        );
        Self {
            spec_version: RECURSIVE_SI_SPEC_VERSION.to_string(),
            run_id: run_id.to_string(),
            model_id: model_id.to_string(),
            checkpoint_sha256: checkpoint_sha256.to_string(),
            harness_sha256: harness_sha256.to_string(),
            sandbox_runtime: sandbox_runtime.to_string(),
            outcomes_sha256,
            seal_sha256,
        }
    }

    fn compute_seal_hash(
        spec_version: &str,
        run_id: &str,
        model_id: &str,
        checkpoint_sha256: &str,
        harness_sha256: &str,
        sandbox_runtime: &str,
        outcomes_sha256: &str,
    ) -> String {
        let mut h = Sha256::new();
        for field in [
            spec_version,
            run_id,
            model_id,
            checkpoint_sha256,
            harness_sha256,
            sandbox_runtime,
            outcomes_sha256,
        ] {
            h.update((field.len() as u64).to_le_bytes());
            h.update(field.as_bytes());
        }
        hex_encode(&h.finalize())
    }

    /// Verify that neither the metadata nor any item outcome has been tampered with.
    pub fn verify(&self, outcomes: &[ItemOutcome]) -> Result<()> {
        let recomputed_outcomes = Self::compute_outcomes_digest(outcomes);
        if recomputed_outcomes != self.outcomes_sha256 {
            bail!(
                "anti-tamper seal FAILED: outcomes digest mismatch (expected {}, computed {recomputed_outcomes})",
                self.outcomes_sha256
            );
        }
        let recomputed_seal = Self::compute_seal_hash(
            &self.spec_version,
            &self.run_id,
            &self.model_id,
            &self.checkpoint_sha256,
            &self.harness_sha256,
            &self.sandbox_runtime,
            &self.outcomes_sha256,
        );
        if recomputed_seal != self.seal_sha256 {
            bail!(
                "anti-tamper seal FAILED: header digest mismatch (expected {}, computed {recomputed_seal})",
                self.seal_sha256
            );
        }
        Ok(())
    }
}
