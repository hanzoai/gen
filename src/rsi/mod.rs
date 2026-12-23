//! Native Rust `gen rsi` (`RecursiveSI v1` runner) — model-agnostic 6-track x
//! 6-ablation-arm harness with fail-closed `hanzo-vm` isolation, exact paired
//! McNemar & Wilson 95% CI statistics, `$/pp` & `kWh/pp` efficiency,
//! weight-vs-system attribution, and SHA-256 `AntiTamperSeal`.

pub mod cli;
pub mod poui;
pub mod publish;
pub mod runner;
pub mod spec;
pub mod stats;

#[cfg(test)]
mod tests;

pub use runner::{
    analyze_outcomes, run_recursive_si, smoke_tasks_for_tracks, DryRunExecutor,
    GenHarnessExecutor, RecursiveSiReport, RsiRunConfig, RsiTask, RsiTaskExecutor,
    TrackArmSummary,
};
pub use spec::{
    AblationArm, AntiTamperSeal, ItemOutcome, RsiTrack, SandboxIsolationPolicy,
    RECURSIVE_SI_SPEC_VERSION,
};
pub use stats::{
    compute_efficiency, compute_weight_vs_system_attribution, paired_mcnemar, wilson_ci_95,
    EfficiencyMetrics, McNemarResult, WeightVsSystemAttribution, WilsonCi95,
};
