//! Zen 8 / Satori Collective Recursive Intelligence Engine (Pure Native Rust).
//!
//! Implements the bounded Milestone-1 and Phase-2 end-to-end scientific loops:
//! - [`lexicon`]: Semantic Universe ($\mathcal{L}$), morphisms, and exact equivalence `equiv(a, b)`
//! - [`geometry`]: Conformal Geometric Algebra $Cl(4,1)$ and Cayley–Dickson tower $\mathbb{R}..\mathbb{S}$
//! - [`fast_cga`]: Static precomputed sparse $Cl(4,1)$ Cayley tables & Campaign 10 complexity scaling
//! - [`witness`]: Witness-augmented encoding $\widetilde{E}(x)=(E(x), W(x))$, ResidualBench A–F, LexiconBench
//! - [`horns`]: Collective Horn Registry, 8-variant obstruction taxonomy, HornBench & federated sheaf descent
//! - [`category`]: Pushout knowledge editing ($L_1 \sqcup_{L_0} L_2$), $\beta_0/\beta_1$ homology,
//!   open 2-horn discovery ($\Lambda_1^2$), Hopf twisted bundles, and Witt isotropic diagnostics
//! - [`network_evolution`]: Heterogeneous $v_1/v_2/v_3$ federated network co-evolution via natural transformations
//! - [`evolution`]: 20-generation closed-loop EvolutionBench with Kai gating & adversarial $E(x)$-coupling
//! - [`societies`]: Sekai Conformal CSG/SDF world-sim lexicons, stratified self-bootstrapping symbolic
//!   glyph packets, hot-loadable Epistemic LoRA adapters, and 4-breed Zoo/Zen 8 Artificial Society
//! - [`contribute`]: Open-network external contributor workflow (claim open horn -> attach partial
//!   witness -> verify federated sheaf descent -> emit sealed Science Ledger / ZIP-0903 receipt)
//! - [`fingerprint`]: Streaming zero-dependency `.safetensors` & `.gguf` weight fingerprint extractor
//!   emitting `<2 KB` `hanzo.satori.weight_fingerprint.v1` JSON for WebGL2 `SatoriWitnessExplorer`
//! - [`harness`]: 12 Mugen operators, 10-objective Pareto frontier, Witnessed HMEM, transition invariants,
//!   Kai acceptance boundary, 15 campaigns, and SHA-256 Science Ledger receipts
//! - [`biomed_witness`]: Higher Cayley–Dickson tower (32D Pathions & 64D Chingons),
//!   non-scalar ${}_2F_1$ hypergeometric witnesses (`ZIP-0905`), 4-state `HornOutcome`
//!   open obstruction probe, and synthetic biomedical/oncology witness engine
//! - [`cli`]: `gen satori` command-line interface

pub mod bench;
pub mod biomed_witness;
pub mod category;
pub mod cli;
pub mod contribute;
pub mod evolution;
pub mod fast_cga;
pub mod fingerprint;
pub mod geometry;
pub mod harness;
pub mod horns;
pub mod lexicon;
pub mod network_evolution;
pub mod societies;
pub mod topology;
pub mod witness;
pub mod world_sim;
pub mod zen8_runtime;

pub use bench::{
    compression_ceiling_probe, cross_instance_swap_probe, encoder_perturbation_probe,
    run_lexicon_bench, run_residual_bench, run_residual_coupling_probe,
    CompressionCeilingProbeResult, CouplingProbeVerdict, CrossInstanceSwapProbeResult,
    EncoderPerturbationProbeResult, IteratedTransferArmResult, LexiconBenchReport,
    ResidualArmMetrics, ResidualBenchReport, ResidualCouplingProbeReceipt,
    DEFAULT_PERTURBATION_DELTA_NORMS, RESIDUAL_COUPLING_PROBE_SCHEMA,
};
pub use category::{
    apply_horn_hypothesis, check_cga_null_vector_witt, compute_betti_numbers,
    compute_lexicon_pushout, diagnose_hopf_twisted_bundle, diagnose_witt_vector,
    discover_missing_links, factor_through_pushout, BettiNumbers, HornDiscoveryHypothesis,
    HornDiscoveryReport, HornTopologicalEffect, PushoutOutcome, PushoutResult, TwistedBundleCheck,
    WittIsotropicReport,
};
pub use evolution::{
    run_evolution_bench, verify_evolution_receipt_integrity, ArmGenerationMetric,
    CategoryDiagnosticsSummary, EvolutionArmSummary, EvolutionBenchReport, GenerationSnapshot,
    NetworkCoevolutionSummary, EVOLUTION_ARMS, SATORI_PHASE2_SPEC_VERSION,
};
pub use fast_cga::{
    generate_scaled_lexicon, inner_sparse, mul_sparse, outer_sparse, run_complexity_benchmark,
    verify_sparse_exact_agreement, ComplexityBenchmarkReport, ComplexityScalePoint,
    SparseAgreementReport, SparseCgaMultivector, CAYLEY_TABLE, GRADE_MASKS, INNER_COMPAT_MASK,
    OUTER_COMPAT_MASK,
};
pub use geometry::{
    diagnose_cayley_dickson_level, diagnose_cayley_dickson_tower, sedenion_zero_divisor_witness,
    AlgebraMetadata, CayleyDickson, CayleyDicksonLevelReport, CgaMultivector, CgaPointProjection,
    ZeroDivisorWitness, CGA_BLADES, E1_MASK, E2_MASK, E3_MASK, E_MINUS_MASK, E_PLUS_MASK,
};
pub use harness::{
    canonical_15_campaigns, check_transition_invariants, evaluate_kai_boundary,
    evaluate_pareto_frontier, invoke_mugen_operator, pareto_dominates, run_milestone1_experiment,
    verify_receipt_integrity, EvaluatedCandidate, InvariantCheckReport, KaiAcceptanceDecision,
    KaiEvidenceClass, MemoryDiffReport, MugenOperatorKind, ObjectiveVector, OperatorTrace,
    ResearchCampaign, SatoriCandidate, ScienceLedgerReceipt, TransitionAction, TransitionState,
    WitnessedMemory, WitnessedMemoryEntry, SATORI_SPEC_VERSION,
};
pub use horns::{
    assemble_collective_witness, build_canonical_3node_cover, build_local_node_witness,
    restrict_local_witness, run_horn_bench, DescentOutcome, GlobalFillerWitness, HornBenchCategory,
    HornBenchReport, HornProblem, HornStatus, LocalNodeWitness, ObstructionKind,
    ObstructionWitness, RestrictedWitnessSection,
};
pub use lexicon::{
    equiv, equiv_up_to_relabeling, ClaimKind, CompositionalRule, Concept, ConceptId,
    EquivalenceReport, Lexicon, MorphismVerification, Provenance, RelationKind, SemanticMorphism,
    TypedRelation,
};
pub use network_evolution::{
    assemble_heterogeneous_federated_witness, collaborative_cross_version_pushout,
    decode_versioned_envelope, encode_versioned_envelope, natural_transform,
    verify_natural_transformation, FederatedNode, HeterogeneousDescentReport, HeterogeneousNetwork,
    NaturalityVerificationReport, NegotiationReceipt, SubstrateVersion, TransformHop,
    VersionedEnvelope,
};
pub use contribute::{
    list_open_horns, run_contributor_workflow, verify_contribution_receipt_integrity,
    ContributionStepTrace, OpenHornDescriptor, Zip0903ContributionReceipt,
    ZIP0903_CONTRIBUTION_SPEC_VERSION,
};
pub use fingerprint::{
    bf16_to_f32, build_synthetic_gguf_bytes, build_synthetic_safetensors_bytes, f16_to_f32,
    fingerprint_gguf_reader, fingerprint_model_preset, fingerprint_safetensors_reader,
    fingerprint_weight_file, verify_fingerprint_sha256, LayerFingerprint, WeightFingerprintV1,
    WEIGHT_FINGERPRINT_SCHEMA,
};
pub use societies::{
    deductive_closure, inhabit_epistemic_adapter, run_satori_societies_suite,
    verify_societies_receipt_integrity, AgentBreed, ArtificialSociety, ArtificialSocietyReport,
    EpistemicAdapter, EpistemicFramework, EpistemicInhabitationResult, EpistemicLoraReport,
    EpistemicRule, FrozenBaseAgent, SatoriSocietiesReceipt, SATORI_SOCIETIES_SPEC_VERSION,
};
pub use world_sim::{
    blind_unpack_packet, concept_to_conformal_ball, csg_complement, csg_difference, csg_intersect,
    csg_smooth_union, csg_union, encode_bootstrap_packet, run_world_sim_suite,
    union_lexicons_geometric, verify_demorgan_duality, BootstrapGlyphPacket,
    BootstrapPacketReport, BootstrapTier, ConformalBall, CsgExpr, DeMorganVerificationReport,
    GeometricLexiconUnionReport, UnpackOutcome, WorldSimReceipt, SEKAI_WORLD_SIM_SPEC_VERSION,
};
pub use witness::{
    decode_lexicon, encode_concept_cga, encode_lexicon, ResidualArm, WitnessPayload,
    WitnessedEncoding,
};
pub use biomed_witness::{
    canonical_admet_candidate_library, canonical_resistance_escape_charts,
    canonical_sensitive_tumor_charts, canonical_synthetic_analog_series,
    check_oncology_sheaf_descent, construct_higher_zero_divisor, diagnose_higher_cd_tower,
    encode_analog_binding_cga, eval_hypergeometric_2f1_cd, eval_hypergeometric_2f1_cga,
    evaluate_admet_pareto_gate, probe_open_obstruction, run_binding_pocket_activity_cliff_detector,
    run_biomed_witness_demo, verify_biomed_receipt_integrity, verify_norm_multiplicativity,
    ActivityCliffFlag, AdmetCandidate, AdmetGateEvaluation, AdmetParetoReport, AnalogCompound,
    BiomarkerSectionValue, BiomedWitnessReceipt, BindingPocketEncoding, BindingPocketReport,
    CdHypergeometricWitness, CgaHypergeometricWitness, DiliRisk, HigherCayleyDickson,
    HigherZeroDivisorWitness, HornOutcome, ObstructionProbeInput, OncologyAssayChart,
    OncologyAssayKind, OncologyDescentOutcome, TowerLevelSummary, BIOMED_WITNESS_SPEC_VERSION,
    BIOMED_ZIP_STANDARD, SYNTHETIC_FIXTURE_DISCLAIMER,
};
pub use zen8_runtime::{
    run_zen8_runtime_demo, BreedVerdict, EpistemicBreed, ExecutionTrack, HmemHornRetriever,
    HmemPushoutGuard, HornBridgeQuery, HornRetrievalReport, MemoryWriteProposal,
    PairedTrackComparison, PushoutGuardStats, PushoutWriteOutcome, SocietyDebateOutcome,
    SocietyQuery, TrackTelemetry, Zen8RuntimeDemoReport, Zen8SocietyOrchestrator,
    DEFAULT_FROZEN_BACKBONE_ID, ZEN8_ENGINE_STANDARDS, ZEN8_MATH_STANDARDS,
    ZEN8_RUNTIME_SPEC_VERSION,
};
