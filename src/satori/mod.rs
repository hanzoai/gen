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
//! - [`harness`]: 12 Mugen operators, 10-objective Pareto frontier, Witnessed HMEM, transition invariants,
//!   Kai acceptance boundary, 15 campaigns, and SHA-256 Science Ledger receipts
//! - [`cli`]: `gen satori` command-line interface

pub mod bench;
pub mod category;
pub mod cli;
pub mod evolution;
pub mod fast_cga;
pub mod geometry;
pub mod harness;
pub mod horns;
pub mod lexicon;
pub mod network_evolution;
pub mod topology;
pub mod witness;

pub use bench::{
    run_lexicon_bench, run_residual_bench, IteratedTransferArmResult, LexiconBenchReport,
    ResidualArmMetrics, ResidualBenchReport,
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
pub use witness::{
    decode_lexicon, encode_concept_cga, encode_lexicon, ResidualArm, WitnessPayload,
    WitnessedEncoding,
};
