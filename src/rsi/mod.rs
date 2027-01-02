//! Native Rust `gen rsi` (`RecursiveSI v1` runner) — 6-track x
//! 6-ablation-arm harness, every outcome from a model call on a verified engine, with fail-closed `hanzo-vm` isolation, exact paired
//! McNemar & Wilson 95% CI statistics, `$/pp` & `kWh/pp` efficiency,
//! weight-vs-system attribution, and SHA-256 `AntiTamperSeal`.

pub mod cli;
pub mod engine;
pub mod factorial;
pub mod factorial_runner;
pub mod gate;
pub mod poui;
pub mod publish;
pub mod runner;
pub mod spec;
pub mod split;
pub mod stats;
pub mod witness_arms;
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
pub use factorial::{
    evaluate_factorial_comparisons, EnsoSweScore, FactorialArm, FactorialComparisonResult,
    FactorialPowerAssessment, Hip0311Track, KaiDecisionScore, RsiFactorialConfig, ScoreFamily,
    SeparatedFactorialBenchReport, SeparatedTrackPanel, StudyMode, ZenRsiLcbScore,
    RSI_FACTORIAL_REPORT_SCHEMA,
};
pub use factorial_runner::{
    ArmEvaluator, ArmFiveDimensionSummary, ComputeBudget, RsiFactorialReceipt, RsiFactorialRunner,
    ScoreFamilyComparisons, SeedArmObservation, RSI_FACTORIAL_RECEIPT_SCHEMA,
};
pub use witness_arms::{
    decode_exact_with_witness, derive_mldsa65_verifying_key_hex, encode_exact_with_witness,
    sign_mldsa65_envelope, verify_mldsa65_envelope, ApproximationGuarantee, CandidateTransition,
    EncodedProjection, ExactFiberWitness, MlDsa65Envelope, QuantizedBoundWitness, RootKernelPin,
    TransitionAuditRecord, TypedTenGateCertificate, WitnessedStateStore, CANONICAL_LEAN_VERSION,
    CANONICAL_VERIFIER_POLICY_VERSION, CANONICAL_Z3_VERSION, MLDSA65_CANDIDATE_DOMAIN,
    MLDSA65_PUBLIC_KEY_BYTES, MLDSA65_RSI_RECEIPT_DOMAIN, MLDSA65_SIGNATURE_BYTES,
};
pub use stats::{
    compare, compute_efficiency, compute_weight_vs_system_attribution,
    exact_paired_sign_flip_permutation, holm_bonferroni_adjust, min_two_sided_sign_flip_p,
    paired_mcnemar, paired_sign_flip_from_scores, wilson_ci_95, EfficiencyMetrics, McNemarResult,
    Pair, Refusal, SignFlipPermutationResult, WeightVsSystemAttribution, WilsonCi95,
    MAX_HOLM_COMPARISONS_AT_N12, MIN_CONFIRMATORY_SEEDS, MIN_EXPLORATORY_SEEDS, MIN_PAIRED_ITEMS,
};
