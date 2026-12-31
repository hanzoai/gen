//! Zen 8 / Satori Collective Recursive Intelligence Engine (Pure Native Rust).
//!
//! Implements the bounded Milestone-1 end-to-end scientific loop:
//! - [`lexicon`]: Semantic Universe ($\mathcal{L}$), morphisms, and exact equivalence `equiv(a, b)`
//! - [`geometry`]: Conformal Geometric Algebra $Cl(4,1)$ and Cayley–Dickson tower $\mathbb{R}..\mathbb{S}$
//! - [`witness`]: Witness-augmented encoding $\widetilde{E}(x)=(E(x), W(x))$, ResidualBench A–F, LexiconBench
//! - [`horns`]: Collective Horn Registry, 8-variant obstruction taxonomy, HornBench & federated sheaf descent
//! - [`harness`]: 12 Mugen operators, 10-objective Pareto frontier, Witnessed HMEM, transition invariants,
//!   Kai acceptance boundary, 15 campaigns, and SHA-256 Science Ledger receipts
//! - [`cli`]: `gen satori` command-line interface

pub mod bench;
pub mod cli;
pub mod geometry;
pub mod harness;
pub mod horns;
pub mod lexicon;
pub mod witness;

pub use bench::{
    run_lexicon_bench, run_residual_bench, IteratedTransferArmResult, LexiconBenchReport,
    ResidualArmMetrics, ResidualBenchReport,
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
pub use witness::{
    decode_lexicon, encode_concept_cga, encode_lexicon, ResidualArm, WitnessPayload,
    WitnessedEncoding,
};
