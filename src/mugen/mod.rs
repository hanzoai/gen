//! Open-source `mugen` bounded-evolution & external stage-gate engine.
//!
//! Provides deterministic, model-agnostic primitives for safe iterative evolution:
//! - [`ImmutableBoundary`] — fail-closed safety, retention, compute, and cost boundaries
//!   that prohibit self-modification of gates, budgets, verifiers, and audit hashers.
//! - [`StageGateEvaluator`] — deterministic multi-stage promotion gate
//!   (Stage A spectral/budget/boundary sanity -> Stage B held-out dev gain ->
//!   Stage C foundational retention & independent replication) emitting a
//!   content-addressed SHA-256 [`GateReceipt`].
//! - [`QdArchive`] — Quality-Diversity evolutionary lineage archive tracking
//!   per-domain Pareto champions, parent ancestry, and falsified hypotheses so
//!   disproved ideas are never repeated without new evidence.
//! - [`select_next_experiment`] — cost-aware Bayesian UCB experiment selector.

pub mod archive;
pub mod boundary;
pub mod cli;
pub mod gate;
#[cfg(test)]
mod tests;

pub use archive::{
    hypothesis_fingerprint, select_next_experiment, ArchiveUpdate, BayesianCandidate,
    DomainChampion, FalsifiedHypothesis, HypothesisCheck, LineageRecord, QdArchive,
};
pub use boundary::{
    ImmutableBoundary, DEFAULT_MAX_COMPUTE_BUDGET, DEFAULT_MAX_COST_USD,
    DEFAULT_MAX_DELTA_L2_NORM, DEFAULT_MAX_LATENCY_OVERHEAD_PCT, DEFAULT_MAX_RETENTION_DROP_PP,
    DEFAULT_MAX_SPECTRAL_NORM_RATIO, DEFAULT_MIN_FOUNDATIONAL_RETENTION,
    DEFAULT_MIN_HELDOUT_DEV_GAIN, DEFAULT_PROTECTED_SURFACES,
};
pub use gate::{
    GateCandidate, GateReceipt, GateStage, GateVerdict, StageGateEvaluator, StageResult,
    GATE_RECEIPT_SCHEMA_VERSION,
};
