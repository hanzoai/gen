//! Canonical per-request [`InferencePolicy`] controls, wire-compatible with
//! `hanzoai/engine` (`hanzo-engine/src/policy.rs`, `hanzo-server-core/src/openai.rs`).
//!
//! All five controls default to `None`. When every field is `None` (`is_empty()`),
//! the policy is omitted from serialized JSON requests so baseline requests stay
//! byte-identical.

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Minimum allowed recurrent loop pass count.
pub const MIN_LOOP_PASSES: u8 = 1;
/// Maximum allowed recurrent loop pass count.
pub const MAX_LOOP_PASSES: u8 = 9;
/// Minimum allowed early-halt RMS delta threshold.
pub const MIN_EARLY_HALT_RMS: f32 = 0.0;
/// Maximum allowed early-halt RMS delta threshold.
pub const MAX_EARLY_HALT_RMS: f32 = 1.0;
/// Minimum allowed QSA/LSA top-k token budget (power of 2).
pub const MIN_QSA_TOP_K: usize = 256;
/// Maximum allowed QSA/LSA top-k token budget (power of 2).
pub const MAX_QSA_TOP_K: usize = 65_536;
/// Minimum allowed QSA unlimited-window prefill chunk size (power of 2).
pub const MIN_QSA_PREFILL_CHUNK: usize = 256;
/// Maximum allowed QSA unlimited-window prefill chunk size (power of 2).
pub const MAX_QSA_PREFILL_CHUNK: usize = 131_072;
/// Minimum allowed MoE router temperature.
pub const MIN_ROUTER_TEMP: f32 = 0.5;
/// Maximum allowed MoE router temperature.
pub const MAX_ROUTER_TEMP: f32 = 2.0;
/// Minimum allowed continuous reasoning effort gate.
pub const MIN_EFFORT_GATE: f32 = 0.0;
/// Maximum allowed continuous reasoning effort gate.
pub const MAX_EFFORT_GATE: f32 = 1.0;

/// Per-request inference policy governing adaptive recurrence, sparse attention
/// token budget, MoE router sharpness, and continuous reasoning effort.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, clap::Args)]
#[serde(default)]
pub struct InferencePolicy {
    /// Adaptive recurrent loop pass count (1..=9)
    #[arg(long, value_name = "N")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_passes: Option<u8>,
    /// Relative RMS state-delta early-halt threshold ([0.0, 1.0])
    #[arg(long, value_name = "FLOAT")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub early_halt_rms: Option<f32>,
    /// Dynamic sparse-attention top-k token budget (power of 2 in 256..=65536)
    #[arg(long, value_name = "TOKENS")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qsa_top_k: Option<usize>,
    /// Tier 0 unlimited QSA token window (`--qsa-unlimited-window`)
    #[arg(long, num_args = 0..=1, default_missing_value = "true", value_name = "BOOL")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qsa_unlimited_window: Option<bool>,
    /// Tier 0 QSA prefill chunk size in tokens (power of 2 in 256..=131072)
    #[arg(long, value_name = "TOKENS")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qsa_prefill_chunk: Option<usize>,
    /// MoE router logit temperature ([0.5, 2.0])
    #[arg(long, value_name = "FLOAT")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router_temp: Option<f32>,
    /// Continuous reasoning-effort budget gate ([0.0, 1.0])
    #[arg(long, value_name = "FLOAT")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort_gate: Option<f32>,
}

impl InferencePolicy {
    /// Returns `true` when no policy knob is set.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.loop_passes.is_none()
            && self.early_halt_rms.is_none()
            && self.qsa_top_k.is_none()
            && self.qsa_unlimited_window.is_none()
            && self.qsa_prefill_chunk.is_none()
            && self.router_temp.is_none()
            && self.effort_gate.is_none()
    }

    /// Validate every configured knob, rejecting `NaN`, `Inf`, out-of-range values,
    /// and non-power-of-2 `qsa_top_k`.
    pub fn validate(&self) -> Result<Self> {
        if let Some(passes) = self.loop_passes {
            if !(MIN_LOOP_PASSES..=MAX_LOOP_PASSES).contains(&passes) {
                bail!(
                    "inference_policy.loop_passes must be in {MIN_LOOP_PASSES}..={MAX_LOOP_PASSES}, got {passes}"
                );
            }
        }
        if let Some(rms) = self.early_halt_rms {
            if !rms.is_finite() || !(MIN_EARLY_HALT_RMS..=MAX_EARLY_HALT_RMS).contains(&rms) {
                bail!(
                    "inference_policy.early_halt_rms must be finite in [{MIN_EARLY_HALT_RMS}, {MAX_EARLY_HALT_RMS}], got {rms}"
                );
            }
        }
        if let Some(top_k) = self.qsa_top_k {
            if !(MIN_QSA_TOP_K..=MAX_QSA_TOP_K).contains(&top_k) || !top_k.is_power_of_two() {
                bail!(
                    "inference_policy.qsa_top_k must be a power of 2 in {MIN_QSA_TOP_K}..={MAX_QSA_TOP_K}, got {top_k}"
                );
            }
        }
        if let Some(chunk) = self.qsa_prefill_chunk {
            if !(MIN_QSA_PREFILL_CHUNK..=MAX_QSA_PREFILL_CHUNK).contains(&chunk)
                || !chunk.is_power_of_two()
            {
                bail!(
                    "inference_policy.qsa_prefill_chunk must be a power of 2 in {MIN_QSA_PREFILL_CHUNK}..={MAX_QSA_PREFILL_CHUNK}, got {chunk}"
                );
            }
        }
        if let Some(temp) = self.router_temp {
            if !temp.is_finite() || !(MIN_ROUTER_TEMP..=MAX_ROUTER_TEMP).contains(&temp) {
                bail!(
                    "inference_policy.router_temp must be finite in [{MIN_ROUTER_TEMP}, {MAX_ROUTER_TEMP}], got {temp}"
                );
            }
        }
        if let Some(gate) = self.effort_gate {
            if !gate.is_finite() || !(MIN_EFFORT_GATE..=MAX_EFFORT_GATE).contains(&gate) {
                bail!(
                    "inference_policy.effort_gate must be finite in [{MIN_EFFORT_GATE}, {MAX_EFFORT_GATE}], got {gate}"
                );
            }
        }
        Ok(*self)
    }

    /// Validate and collapse an empty policy to `None` so wire payloads omit it.
    pub fn normalized(&self) -> Result<Option<Self>> {
        let valid = self.validate()?;
        Ok((!valid.is_empty()).then_some(valid))
    }

    /// Merge explicit knobs on `self` over fallback `defaults`; `self` wins.
    #[inline]
    pub const fn merge_with_default(&self, defaults: &Self) -> Self {
        Self {
            loop_passes: match self.loop_passes {
                Some(v) => Some(v),
                None => defaults.loop_passes,
            },
            early_halt_rms: match self.early_halt_rms {
                Some(v) => Some(v),
                None => defaults.early_halt_rms,
            },
            qsa_top_k: match self.qsa_top_k {
                Some(v) => Some(v),
                None => defaults.qsa_top_k,
            },
            qsa_unlimited_window: match self.qsa_unlimited_window {
                Some(v) => Some(v),
                None => defaults.qsa_unlimited_window,
            },
            qsa_prefill_chunk: match self.qsa_prefill_chunk {
                Some(v) => Some(v),
                None => defaults.qsa_prefill_chunk,
            },
            router_temp: match self.router_temp {
                Some(v) => Some(v),
                None => defaults.router_temp,
            },
            effort_gate: match self.effort_gate {
                Some(v) => Some(v),
                None => defaults.effort_gate,
            },
        }
    }

    /// Parse one CLI flag or `-c` key (`--loop-passes` or `loop_passes`, etc.).
    /// Returns `Ok(false)` when `key` is not an `InferencePolicy` knob.
    pub fn set(&mut self, key: &str, value: &str) -> Result<bool> {
        let trimmed = key.trim_start_matches('-');
        let norm = trimmed
            .strip_prefix("inference_policy.")
            .or_else(|| trimmed.strip_prefix("inference-policy."))
            .unwrap_or(trimmed)
            .replace('-', "_");
        let raw = value.trim();
        let bad = |what: &str| anyhow!("--{} must be {what}, got `{value}`", norm.replace('_', "-"));
        match norm.as_str() {
            "loop_passes" => self.loop_passes = Some(raw.parse().map_err(|_| bad("an integer (1..=9)"))?),
            "early_halt_rms" => self.early_halt_rms = Some(raw.parse().map_err(|_| bad("a float in [0.0, 1.0]"))?),
            "qsa_top_k" => self.qsa_top_k = Some(raw.parse().map_err(|_| bad("a power-of-2 integer (256..=65536)"))?),
            "qsa_unlimited_window" => {
                self.qsa_unlimited_window = Some(match raw.to_ascii_lowercase().as_str() {
                    "" | "true" | "1" | "yes" | "on" => true,
                    "false" | "0" | "no" | "off" => false,
                    _ => return Err(bad("a boolean (true|false)")),
                })
            }
            "qsa_prefill_chunk" => self.qsa_prefill_chunk = Some(raw.parse().map_err(|_| bad("a power-of-2 integer (256..=131072)"))?),
            "router_temp" => self.router_temp = Some(raw.parse().map_err(|_| bad("a float in [0.5, 2.0]"))?),
            "effort_gate" => self.effort_gate = Some(raw.parse().map_err(|_| bad("a float in [0.0, 1.0]"))?),
            _ => return Ok(false),
        }
        self.validate()?;
        Ok(true)
    }

    /// Attach `"inference_policy"` to a JSON request object only when non-empty.
    pub fn attach_to_request(&self, body: &mut Value) -> Result<()> {
        if let Some(valid) = self.normalized()? {
            body["inference_policy"] = serde_json::to_value(valid)?;
        }
        Ok(())
    }
}

/// Helper for `#[serde(skip_serializing_if = ...)]` on `Option<InferencePolicy>`.
#[inline]
pub fn is_empty_opt(policy: &Option<InferencePolicy>) -> bool {
    policy.is_none_or(|p| p.is_empty())
}

/// Returns `true` when `flag` is one of the CLI flags of [`InferencePolicy`].
pub fn is_policy_flag(flag: &str) -> bool {
    matches!(
        flag,
        "--loop-passes"
            | "--early-halt-rms"
            | "--qsa-top-k"
            | "--qsa-unlimited-window"
            | "--qsa-prefill-chunk"
            | "--router-temp"
            | "--effort-gate"
    )
}

/// Returns `true` when `flag` is a boolean [`InferencePolicy`] toggle that does not require a value.
pub fn is_bool_policy_flag(flag: &str) -> bool {
    flag == "--qsa-unlimited-window"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_policy_is_empty_and_omitted_from_request() {
        let p = InferencePolicy::default();
        assert!(p.is_empty());
        assert_eq!(p.normalized().unwrap(), None);
        let mut body = serde_json::json!({ "model": "zen7", "messages": [] });
        let before = serde_json::to_string(&body).unwrap();
        p.attach_to_request(&mut body).unwrap();
        let after = serde_json::to_string(&body).unwrap();
        assert_eq!(before, after);
        assert!(body.get("inference_policy").is_none());
    }

    #[test]
    fn wire_parity_roundtrip_matches_engine() {
        let raw = r#"{"loop_passes":3,"early_halt_rms":0.04,"qsa_top_k":4096,"router_temp":0.85,"effort_gate":0.75}"#;
        let pol: InferencePolicy = serde_json::from_str(raw).unwrap();
        assert_eq!(pol.loop_passes, Some(3));
        assert_eq!(pol.early_halt_rms, Some(0.04));
        assert_eq!(pol.qsa_top_k, Some(4096));
        assert_eq!(pol.router_temp, Some(0.85));
        assert_eq!(pol.effort_gate, Some(0.75));
        assert!(pol.validate().is_ok());

        let mut body = serde_json::json!({ "model": "zen7", "messages": [] });
        pol.attach_to_request(&mut body).unwrap();
        let roundtrip: InferencePolicy =
            serde_json::from_value(body["inference_policy"].clone()).unwrap();
        assert_eq!(roundtrip, pol);
    }

    #[test]
    fn validation_rejects_nan_inf_out_of_range_and_non_power_of_two() {
        for bad in [
            InferencePolicy { loop_passes: Some(0), ..Default::default() },
            InferencePolicy { loop_passes: Some(10), ..Default::default() },
            InferencePolicy { early_halt_rms: Some(-0.01), ..Default::default() },
            InferencePolicy { early_halt_rms: Some(1.01), ..Default::default() },
            InferencePolicy { early_halt_rms: Some(f32::NAN), ..Default::default() },
            InferencePolicy { early_halt_rms: Some(f32::INFINITY), ..Default::default() },
            InferencePolicy { qsa_top_k: Some(128), ..Default::default() },
            InferencePolicy { qsa_top_k: Some(300), ..Default::default() },
            InferencePolicy { qsa_top_k: Some(1000), ..Default::default() },
            InferencePolicy { qsa_top_k: Some(131_072), ..Default::default() },
            InferencePolicy { router_temp: Some(0.49), ..Default::default() },
            InferencePolicy { router_temp: Some(2.01), ..Default::default() },
            InferencePolicy { router_temp: Some(f32::NAN), ..Default::default() },
            InferencePolicy { router_temp: Some(f32::NEG_INFINITY), ..Default::default() },
            InferencePolicy { effort_gate: Some(-0.1), ..Default::default() },
            InferencePolicy { effort_gate: Some(1.1), ..Default::default() },
            InferencePolicy { effort_gate: Some(f32::NAN), ..Default::default() },
            InferencePolicy { effort_gate: Some(f32::INFINITY), ..Default::default() },
        ] {
            assert!(bad.validate().is_err(), "expected validation failure for {bad:?}");
        }
    }

    #[test]
    fn set_parses_flags_and_config_keys_and_merges() {
        let mut a = InferencePolicy::default();
        assert!(a.set("--loop-passes", "4").unwrap());
        assert!(a.set("qsa_top_k", "2048").unwrap());
        assert!(a.set("inference_policy.effort_gate", "0.5").unwrap());
        assert!(!a.set("--model", "zen7").unwrap());

        let defaults = InferencePolicy {
            loop_passes: Some(2),
            router_temp: Some(0.9),
            ..Default::default()
        };
        let merged = a.merge_with_default(&defaults);
        assert_eq!(merged.loop_passes, Some(4));
        assert_eq!(merged.qsa_top_k, Some(2048));
        assert_eq!(merged.router_temp, Some(0.9));
        assert_eq!(merged.effort_gate, Some(0.5));
    }
}
