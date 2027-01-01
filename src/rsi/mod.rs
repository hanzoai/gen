//! Native Rust `gen rsi` (`RecursiveSI v1` runner) — 6-track x
//! 6-ablation-arm harness, every outcome from a model call on a verified engine, with fail-closed `hanzo-vm` isolation, exact paired
//! McNemar & Wilson 95% CI statistics, `$/pp` & `kWh/pp` efficiency,
//! weight-vs-system attribution, and SHA-256 `AntiTamperSeal`.

pub mod cli;
pub mod engine;
pub mod gate;
pub mod poui;
pub mod publish;
pub mod runner;
pub mod spec;
pub mod split;
pub mod stats;
pub mod zap_wire;

#[cfg(test)]
mod engine_tests;
#[cfg(test)]
mod tests;

pub use gate::{
    compare_reports, compare_rsi_reports, extract_item_regressions, DomainScoreReport,
    GateRefusalReason, ItemOutcomeRef, ItemOutcomeStatus, ItemRegressionSummary, NonRegressionGate,
    NonRegressionVerdict, RegressedItem, TrackDelta, TrackItemRegressions, BOUNDARY_EPS_PP,
    DEFAULT_MAX_TRACK_LOSS_PP, DOMAIN_SCORE_REPORT_SCHEMA, NON_REGRESSION_GATE_SCHEMA,
};
pub use runner::{
    analyze_outcomes, run_recursive_si, GenHarnessExecutor, RecursiveSiReport, RsiRunConfig, RsiTask, RsiTaskExecutor,
    TrackArmSummary,
};
pub use spec::{
    AblationArm, AntiTamperSeal, ItemOutcome, RsiTrack, SandboxIsolationPolicy,
    RECURSIVE_SI_SPEC_VERSION,
};
pub use split::{
    assign_family, build_sealed_fingerprints, partition_items, partition_items_stratified,
    SealedFingerprintManifest, Split, SplitPartition, StratumSplitCounts,
    CANONICAL_PRIVATE_REPORT_PER_MILLE, MAX_PRIVATE_REPORT_PER_MILLE,
    MAX_REALIZED_PRIVATE_SHARE_PCT, MIN_PRIVATE_REPORT_PER_MILLE, MIN_REALIZED_PRIVATE_SHARE_PCT,
    SEALED_FINGERPRINT_SCHEMA,
};
pub use stats::{
    compare, compute_efficiency, compute_weight_vs_system_attribution, paired_mcnemar,
    wilson_ci_95, EfficiencyMetrics, McNemarResult, Pair, Refusal, WeightVsSystemAttribution,
    WilsonCi95, MIN_PAIRED_ITEMS,
};
