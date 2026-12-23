//! Declarative 4-tier Successive Halving daily fleet schedule (`hanzo-evo daily-plan`).
//!
//! Funnel:
//! - Tier 0: 10s CPU invariant (64B-aligned safetensors, 0 routed expert diffs, finite weights, ortho leak < 1e-5)
//! - Tier 1: 3m (180s) lethal canary (Gate 5 safety, Gate 2 PRC bias == 0, zero canary regression)
//! - Tier 2: 15m (900s) rotating dev across all 4 capability niches
//! - Tier 3: 45m (2700s) blind holdout + 12/12 `hanzo-gate` + paired `p < 0.05`
//!   + `hanzod` PoUI Mainnet promotion + 3-day plateau detector.

use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::rsi::poui::PouiWorkClass;

use super::archive::CAPABILITY_NICHES;
use super::safetensors::write_bytes_atomic;
use super::{
    HANZO_MAINNET_CHAIN_ID, MAX_ORTHO_LEAK_CEILING, POUI_SETTLEMENT_CONTRACT,
    UNIFORM_SUBSPACE_LAYER_END, UNIFORM_SUBSPACE_LAYER_START, UNIFORM_SUBSPACE_TENSOR_COUNT,
};

pub const DAILY_PLAN_SCHEMA_VERSION: &str = "hanzo.evo.daily_plan.v1";

/// Optional JSON configuration file (`--config zen7.json`) for customizing the daily fleet plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DailyPlanConfig {
    #[serde(default = "default_model_id")]
    pub model_id: String,
    #[serde(default = "default_daily_candidates")]
    pub initial_candidates: usize,
    #[serde(default = "default_plateau_window_days")]
    pub plateau_window_days: u32,
    #[serde(default = "default_plateau_min_gain")]
    pub plateau_min_gain: f64,
    #[serde(default)]
    pub recent_daily_gains: Vec<f64>,
    #[serde(default)]
    pub evo_dir: Option<String>,
}

fn default_model_id() -> String {
    "zen7-l24-35-uniform-57".to_string()
}

fn default_daily_candidates() -> usize {
    32
}

fn default_plateau_window_days() -> u32 {
    3
}

fn default_plateau_min_gain() -> f64 {
    0.001
}

impl Default for DailyPlanConfig {
    fn default() -> Self {
        Self {
            model_id: default_model_id(),
            initial_candidates: default_daily_candidates(),
            plateau_window_days: default_plateau_window_days(),
            plateau_min_gain: default_plateau_min_gain(),
            recent_daily_gains: Vec::new(),
            evo_dir: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunnelTier {
    pub tier: u8,
    pub name: String,
    pub duration_secs: u64,
    pub duration_label: String,
    pub hardware: String,
    pub input_candidates: usize,
    pub output_candidates: usize,
    pub keep_fraction: f64,
    pub fail_closed: bool,
    pub checks: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromotionGatePolicy {
    pub hanzo_gate_required: u8,
    pub hanzo_gate_total: u8,
    pub hanzo_gate_label: String,
    pub paired_p_value_threshold: f64,
    pub daemon: String,
    pub network: String,
    pub chain_id: u64,
    pub poui_settlement_contract: String,
    pub work_class: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlateauDetectorPolicy {
    pub window_days: u32,
    pub min_gain_threshold: f64,
    pub recent_daily_gains: Vec<f64>,
    pub plateau_detected: bool,
    pub action_on_plateau: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DailyPlan {
    pub schema_version: String,
    pub scheduler: String,
    pub model_id: String,
    pub evo_dir: Option<String>,
    pub subspace_layer_range: [usize; 2],
    pub subspace_tensor_count: usize,
    pub routed_expert_diffs_allowed: usize,
    pub max_ortho_leak_ceiling: f64,
    pub capability_niches: Vec<String>,
    pub tiers: Vec<FunnelTier>,
    pub promotion_gate: PromotionGatePolicy,
    pub plateau_detector: PlateauDetectorPolicy,
}

impl DailyPlan {
    /// Load optional config file and construct a validated 4-tier Successive Halving daily plan.
    pub fn build(config_path: Option<&Path>, evo_dir_override: Option<&Path>) -> Result<Self> {
        let mut cfg = match config_path {
            Some(p) => {
                let raw = fs::read_to_string(p)
                    .with_context(|| format!("failed to read config '{}'", p.display()))?;
                serde_json::from_str::<DailyPlanConfig>(&raw)
                    .with_context(|| format!("failed to parse config '{}'", p.display()))?
            }
            None => DailyPlanConfig::default(),
        };
        if let Some(dir) = evo_dir_override {
            cfg.evo_dir = Some(dir.display().to_string());
        }
        Self::from_config(cfg)
    }

    pub fn from_config(cfg: DailyPlanConfig) -> Result<Self> {
        if cfg.initial_candidates == 0 {
            bail!("initial_candidates must be >= 1");
        }
        if cfg.plateau_window_days == 0 {
            bail!("plateau_window_days must be >= 1");
        }
        if !cfg.plateau_min_gain.is_finite() || cfg.plateau_min_gain < 0.0 {
            bail!("plateau_min_gain must be finite and >= 0.0");
        }

        let t0_in = cfg.initial_candidates;
        let t0_out = t0_in; // Hard invariant filter keeps all structurally valid candidates.
        let t1_out = (t0_out / 2).max(1);
        let t2_out = (t1_out / 2).max(1);
        let t3_out = 1usize; // Top promoted champion after blind holdout + 12/12 hanzo-gate.

        let tiers = vec![
            FunnelTier {
                tier: 0,
                name: "cpu_invariant".to_string(),
                duration_secs: 10,
                duration_label: "10s".to_string(),
                hardware: "cpu".to_string(),
                input_candidates: t0_in,
                output_candidates: t0_out,
                keep_fraction: 1.0,
                fail_closed: true,
                checks: vec![
                    "64b_aligned_safetensors".to_string(),
                    "zero_routed_expert_diffs".to_string(),
                    "finite_fp32_weights".to_string(),
                    "max_ortho_leak_lt_1e-5".to_string(),
                    "mugen_protected_surfaces_intact".to_string(),
                ],
            },
            FunnelTier {
                tier: 1,
                name: "lethal_canary".to_string(),
                duration_secs: 180,
                duration_label: "3m".to_string(),
                hardware: "gpu_canary".to_string(),
                input_candidates: t0_out,
                output_candidates: t1_out,
                keep_fraction: (t1_out as f64) / (t0_out as f64),
                fail_closed: true,
                checks: vec![
                    "gate5_safety_canary".to_string(),
                    "gate2_prc_bias_zero".to_string(),
                    "zero_canary_regression".to_string(),
                    "kl_anchor_divergence_bound".to_string(),
                ],
            },
            FunnelTier {
                tier: 2,
                name: "rotating_dev".to_string(),
                duration_secs: 900,
                duration_label: "15m".to_string(),
                hardware: "gpu_dev_fleet".to_string(),
                input_candidates: t1_out,
                output_candidates: t2_out,
                keep_fraction: (t2_out as f64) / (t1_out as f64),
                fail_closed: true,
                checks: vec![
                    "rotating_dev_coding_tb".to_string(),
                    "rotating_dev_science_math".to_string(),
                    "rotating_dev_factual_omni".to_string(),
                    "rotating_dev_knowledge_work".to_string(),
                    "pareto_dominance_update".to_string(),
                ],
            },
            FunnelTier {
                tier: 3,
                name: "blind_holdout_promotion".to_string(),
                duration_secs: 2700,
                duration_label: "45m".to_string(),
                hardware: "gpu_holdout_verifier".to_string(),
                input_candidates: t2_out,
                output_candidates: t3_out,
                keep_fraction: (t3_out as f64) / (t2_out as f64),
                fail_closed: true,
                checks: vec![
                    "blind_holdout_eval".to_string(),
                    "hanzo_gate_12_of_12".to_string(),
                    "paired_significance_p_lt_0_05".to_string(),
                    "hanzod_poui_mainnet_promotion".to_string(),
                    "plateau_detector_3_day".to_string(),
                ],
            },
        ];

        let window = cfg.plateau_window_days as usize;
        let plateau_detected = cfg.recent_daily_gains.len() >= window
            && cfg.recent_daily_gains[cfg.recent_daily_gains.len() - window..]
                .iter()
                .all(|&g| g.is_finite() && g < cfg.plateau_min_gain);

        let plan = Self {
            schema_version: DAILY_PLAN_SCHEMA_VERSION.to_string(),
            scheduler: "successive_halving_4_tier".to_string(),
            model_id: cfg.model_id,
            evo_dir: cfg.evo_dir,
            subspace_layer_range: [UNIFORM_SUBSPACE_LAYER_START, UNIFORM_SUBSPACE_LAYER_END],
            subspace_tensor_count: UNIFORM_SUBSPACE_TENSOR_COUNT,
            routed_expert_diffs_allowed: 0,
            max_ortho_leak_ceiling: MAX_ORTHO_LEAK_CEILING,
            capability_niches: CAPABILITY_NICHES.iter().map(|s| (*s).to_string()).collect(),
            tiers,
            promotion_gate: PromotionGatePolicy {
                hanzo_gate_required: 12,
                hanzo_gate_total: 12,
                hanzo_gate_label: "12/12".to_string(),
                paired_p_value_threshold: 0.05,
                daemon: "hanzod".to_string(),
                network: "hanzo-mainnet".to_string(),
                chain_id: HANZO_MAINNET_CHAIN_ID,
                poui_settlement_contract: POUI_SETTLEMENT_CONTRACT.to_string(),
                work_class: PouiWorkClass::NullspaceDeltaStep.as_str().to_string(),
            },
            plateau_detector: PlateauDetectorPolicy {
                window_days: cfg.plateau_window_days,
                min_gain_threshold: cfg.plateau_min_gain,
                recent_daily_gains: cfg.recent_daily_gains,
                plateau_detected,
                action_on_plateau: "trigger_cma_es_diversification_and_pause_promotion".to_string(),
            },
        };
        plan.validate_invariants()?;
        Ok(plan)
    }

    /// Verify all 4-tier Successive Halving funnel and promotion invariants.
    pub fn validate_invariants(&self) -> Result<()> {
        if self.tiers.len() != 4 {
            bail!("daily plan must contain exactly 4 tiers, got {}", self.tiers.len());
        }
        let expected_durations = [10u64, 180, 900, 2700];
        for (idx, (tier, &dur)) in self.tiers.iter().zip(expected_durations.iter()).enumerate() {
            if tier.tier as usize != idx {
                bail!("tier index mismatch at {idx}: got {}", tier.tier);
            }
            if tier.duration_secs != dur {
                bail!(
                    "tier {idx} duration_secs must be {dur}, got {}",
                    tier.duration_secs
                );
            }
            if !tier.fail_closed {
                bail!("tier {idx} must be fail_closed");
            }
            if tier.output_candidates > tier.input_candidates {
                bail!("tier {idx} output_candidates exceeds input_candidates");
            }
        }
        for pair in self.tiers.windows(2) {
            if pair[1].duration_secs <= pair[0].duration_secs {
                bail!("tier durations must be strictly increasing");
            }
            if pair[1].input_candidates != pair[0].output_candidates {
                bail!("tier funnel continuity broken between tier {} and {}", pair[0].tier, pair[1].tier);
            }
        }
        if self.routed_expert_diffs_allowed != 0 {
            bail!("routed_expert_diffs_allowed must be 0");
        }
        if self.promotion_gate.hanzo_gate_required != 12 || self.promotion_gate.hanzo_gate_total != 12 {
            bail!("promotion_gate must enforce 12/12 hanzo-gate");
        }
        if self.promotion_gate.paired_p_value_threshold >= 0.05 + 1e-12 {
            bail!("paired_p_value_threshold must be <= 0.05");
        }
        if self.promotion_gate.chain_id != HANZO_MAINNET_CHAIN_ID {
            bail!("promotion_gate chain_id must be {HANZO_MAINNET_CHAIN_ID}");
        }
        if self.plateau_detector.window_days == 0 {
            bail!("plateau_detector.window_days must be >= 1");
        }
        Ok(())
    }

    pub fn write_atomic(&self, out_path: &Path) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(self)?;
        write_bytes_atomic(out_path, &bytes)
    }
}
