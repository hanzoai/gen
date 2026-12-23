//! Native Rust Weight-Space Programming (`gen wsp`) — 12 model-agnostic,
//! sub-second pure-Rust FP64/FP32 weight-space primitives with zero Python
//! runtime dependency.

pub mod cli;
pub mod diagnostics;
pub mod guard;
pub mod math;
pub mod mugen_guard;
pub mod primitives;
#[cfg(test)]
mod tests;

pub use diagnostics::{
    analytical_scale_migrate, block_2_4_obs_prune, dead_neuron_certify_prune,
    rope_positional_kernel, weight_oracle_diagnostics, Block24ObsResult, DeadNeuronPruneResult,
    DiagnosticQuestion, OutlierLocation, QuantFormat, RopeChannelBand, RopeKernelForensics,
    ScaleMigrationResult, WeightOracleReport,
};
pub use guard::{
    compute_checkpoint_sha256, inspect_delta_patch, AtomicRollbackStore, DeltaInspectionReport,
    DeltaPatch, DeltaPatchPolicy, RevisionSnapshot, RollbackReceipt, TensorDelta,
};
pub use math::{
    dot, invert_spd, jacobi_symmetric_eigen, l2_norm, normalize, orthonormal_basis_from_columns,
    outer, rel_frob_diff, sha256_hex_bytes, singular_values, Matrix,
};
pub use primitives::{
    contrast_residual_profile, contrast_residual_profile_from_file, dominant_layer_prefix,
    gdn_timescale_tune, linearized_swiglu_steer, moe_expert_attribute_and_shard,
    nullspace_projected_edit, residual_rank1_edit, ActivationBundle, ActivationSample,
    ContrastResidualProfile, DominantLayerPrefix, ExpertAttribution, GdnTimescaleConfig,
    GdnTimescaleResult, LayerContrastScore, MoeShardReport, NullspaceEditResult, Rank1EditResult,
    SwiGluSteerResult,
};
