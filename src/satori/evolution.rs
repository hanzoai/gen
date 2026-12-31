//! EvolutionBench — Multi-Generation Closed-Loop Recursive Evolution (Default: 20
//! Generations) comparing Arms A, D, E, and F (Enriched Joyal Species + Live
//! Heterogeneous $v_2 \leftrightarrow v_3$ Network Co-Evolution + Categorical Pushout
//! Knowledge Editing + Topological $\beta_0/\beta_1$ & Open 2-Horn Discovery).
//!
//! Strictly preserves adversarial $E(x)$-coupling across EVERY generation (ZERO
//! verbatim bypass) and enforces Kai Acceptance Boundary + Transition Invariant
//! gating on every evolutionary step!

use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::category::{
    check_cga_null_vector_witt, compute_lexicon_pushout, diagnose_hopf_twisted_bundle,
    discover_missing_links, factor_through_pushout, BettiNumbers, PushoutOutcome,
    TwistedBundleCheck, WittIsotropicReport,
};
use super::fast_cga::{run_complexity_benchmark, ComplexityBenchmarkReport};
use super::geometry::CgaMultivector;
use super::harness::{
    check_transition_invariants, evaluate_kai_boundary, KaiEvidenceClass, TransitionAction,
    TransitionState,
};
use super::horns::{DescentOutcome, ObstructionKind};
use super::lexicon::{
    equiv, equiv_up_to_relabeling, hex_encode, ClaimKind, Concept, ConceptId, Lexicon, Provenance,
    RelationKind, SemanticMorphism, TypedRelation,
};
use super::network_evolution::{
    assemble_heterogeneous_federated_witness, collaborative_cross_version_pushout,
    decode_versioned_envelope, encode_versioned_envelope, natural_transform,
    verify_natural_transformation, HeterogeneousNetwork, NaturalityVerificationReport,
    SubstrateVersion,
};
use super::witness::{decode_lexicon, encode_lexicon, ResidualArm};

pub const SATORI_PHASE2_SPEC_VERSION: &str = "zen8-satori-phase2-evolution-v1";

/// Arms benchmarked in EvolutionBench.
pub const EVOLUTION_ARMS: [ResidualArm; 4] = [
    ResidualArm::ArmA,
    ResidualArm::ArmD,
    ResidualArm::ArmE,
    ResidualArm::ArmF,
];

/// Per-generation measured metrics for one architectural arm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmGenerationMetric {
    pub arm: ResidualArm,
    pub arm_code: String,
    pub retention_fidelity: f64,
    pub semantic_drift: f64,
    pub exact_match: bool,
    pub beta_0: usize,
    pub beta_1: usize,
    pub beta_0_preserved: bool,
    pub beta_1_preserved: bool,
    pub horn_discovery_precision: f64,
    pub open_horns_detected: usize,
    pub cross_agent_transfer_fidelity: f64,
    pub cross_agent_equivariant_exact: bool,
    pub network_v2_v3_roundtrip_fidelity: Option<f64>,
    pub ex_coupling_verified: bool,
    pub transition_admitted: bool,
    pub kai_evidence_class: KaiEvidenceClass,
    pub kai_admitted: bool,
}

/// Complete snapshot of one generation in the closed-loop evolutionary run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationSnapshot {
    pub generation: usize,
    pub ground_truth_concepts: usize,
    pub ground_truth_relations: usize,
    pub ground_truth_betti: BettiNumbers,
    pub pushout_commuted: bool,
    pub adversarial_conflict_tested: bool,
    pub adversarial_conflict_blocked: bool,
    pub arm_metrics: Vec<ArmGenerationMetric>,
}

/// Aggregate multi-generation summary per architectural arm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvolutionArmSummary {
    pub arm: ResidualArm,
    pub arm_code: String,
    pub arm_label: String,
    pub generations_evaluated: usize,
    pub initial_retention: f64,
    pub final_retention: f64,
    pub mean_retention: f64,
    pub max_semantic_drift: f64,
    pub beta_0_preservation_rate: f64,
    pub beta_1_preservation_rate: f64,
    pub mean_horn_discovery_precision: f64,
    pub mean_cross_agent_transfer_fidelity: f64,
    pub cross_agent_exact_generations: usize,
    pub ex_coupling_verified_generations: usize,
    pub transition_admitted_generations: usize,
    pub kai_admitted_generations: usize,
    pub mean_network_v2_v3_fidelity: Option<f64>,
}

/// Category-theoretic & topological diagnostic receipt bundled into EvolutionBench.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoryDiagnosticsSummary {
    pub pushout_square_commutes: bool,
    pub pushout_universal_factorization_verified: bool,
    pub pushout_conflict_obstruction_verified: bool,
    pub seed_betti: BettiNumbers,
    pub seed_open_2_horns: usize,
    pub hopf_twisted_check: TwistedBundleCheck,
    pub hopf_trivial_global_section_exists: bool,
    pub witt_cl41_e_inf_report: WittIsotropicReport,
    pub witt_cl41_point_isotropic: bool,
}

/// Network co-evolution diagnostic receipt bundled into EvolutionBench.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NetworkCoevolutionSummary {
    pub v2_to_v3_naturality: NaturalityVerificationReport,
    pub v3_to_v2_naturality: NaturalityVerificationReport,
    pub v1_to_v2_lossy_honest: bool,
    pub cross_version_pushout_exact: bool,
    pub heterogeneous_3node_descent_fidelity: f64,
    pub live_upgrade_v2_to_v3_exact: bool,
}

/// Complete sealed Phase-2 EvolutionBench + Complexity + Category + Network report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvolutionBenchReport {
    pub spec_version: String,
    pub runtime: String,
    pub generated_utc: String,
    pub generations: usize,
    pub total_adversarial_conflicts_tested: usize,
    pub total_adversarial_conflicts_blocked: usize,
    pub arm_summaries: Vec<EvolutionArmSummary>,
    pub snapshots: Vec<GenerationSnapshot>,
    pub category_diagnostics: CategoryDiagnosticsSummary,
    pub network_coevolution: NetworkCoevolutionSummary,
    pub complexity_benchmark: ComplexityBenchmarkReport,
    pub content_sha256: String,
    pub receipt_sha256: String,
}

fn canonical_json_bytes<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    fn normalize(v: &mut serde_json::Value) {
        match v {
            serde_json::Value::Number(n) => {
                if n.is_f64() {
                    if let Some(f) = n.as_f64() {
                        let clean = if f.abs() < 1e-12 { 0.0 } else { f };
                        *v = serde_json::Value::String(format!("f64:{clean:.9e}"));
                    }
                }
            }
            serde_json::Value::Array(arr) => {
                for item in arr {
                    normalize(item);
                }
            }
            serde_json::Value::Object(map) => {
                let mut entries: Vec<(String, serde_json::Value)> =
                    std::mem::take(map).into_iter().collect();
                entries.sort_by(|a, b| a.0.cmp(&b.0));
                for (k, mut val) in entries {
                    normalize(&mut val);
                    map.insert(k, val);
                }
            }
            _ => {}
        }
    }
    let mut val = serde_json::to_value(value)?;
    normalize(&mut val);
    Ok(serde_json::to_vec(&val)?)
}

/// Verify SHA-256 content and receipt hashes of an [`EvolutionBenchReport`].
pub fn verify_evolution_receipt_integrity(report: &EvolutionBenchReport) -> Result<bool> {
    let mut stripped = report.clone();
    stripped.content_sha256.clear();
    stripped.receipt_sha256.clear();
    let content_hash = hex_encode(&Sha256::digest(canonical_json_bytes(&stripped)?));
    if content_hash != report.content_sha256 {
        return Ok(false);
    }
    let mut with_content = stripped;
    with_content.content_sha256 = content_hash;
    let receipt_hash = hex_encode(&Sha256::digest(canonical_json_bytes(&with_content)?));
    Ok(receipt_hash == report.receipt_sha256)
}

/// Build an independent non-conflicting knowledge addition delta for generation `g`:
/// introduces concept `c_evo_g{g:02}` plus two typed edges creating new composable
/// open 2-horns and semantic cycles.
fn build_generation_edit_branches(base: &Lexicon, generation: usize) -> (Lexicon, Lexicon) {
    let ids: Vec<ConceptId> = base.concepts.keys().cloned().collect();
    let n = ids.len().max(1);
    let anchor_a = ids[(generation * 3) % n].clone();
    let anchor_b = ids[(generation * 5 + 1) % n].clone();
    let anchor_c = ids[(generation * 7 + 2) % n].clone();

    let new_id = format!("c_evo_g{generation:02}");
    let domains = ["semantics", "geometry", "homotopy", "combinatorics", "proofs"];
    let domain = domains[generation % domains.len()].to_string();
    let conf = (0.88 + 0.01 * ((generation % 10) as f64)).min(0.99);

    let prov = |src: &str, author: &str| Provenance {
        source_id: src.to_string(),
        author: author.to_string(),
        timestamp_utc: "2026-12-31T00:00:00Z".to_string(),
        claim_kind: ClaimKind::EmpiricalObservation,
        evidence_hash: Some(hex_encode(&Sha256::digest(src.as_bytes()))),
    };

    // Branch 1 (Agent Alpha): adds the new concept + incoming relation anchor_a -> new_id.
    let mut l1 = base.clone();
    l1.id = format!("{}-alpha-g{generation:02}", base.id);
    l1.concepts.insert(
        new_id.clone(),
        Concept {
            id: new_id.clone(),
            label: format!("EvolvedConcept_G{generation:02}"),
            definition: format!("Verified generation-{generation} concept bridged from {anchor_a}"),
            domain: domain.clone(),
            properties: [
                ("generation".to_string(), generation.to_string()),
                ("verified".to_string(), "true".to_string()),
            ]
            .into_iter()
            .collect(),
            context_tags: ["evolution_bench".to_string(), format!("gen_{generation:02}")]
                .into_iter()
                .collect(),
            provenance: prov(&format!("evo-concept-g{generation:02}"), "agent-alpha-v2"),
            confidence: conf,
        },
    );
    l1.relations.push(TypedRelation {
        source: anchor_a.clone(),
        target: new_id.clone(),
        kind: RelationKind::TransformsTo,
        weight: 0.90,
        context_tags: ["evo_ingress".to_string()].into_iter().collect(),
        provenance: prov(&format!("evo-rel1-g{generation:02}"), "agent-alpha-v2"),
    });
    l1.canonicalize();

    // Branch 2 (Agent Beta): independently adds the outgoing relation anchor_b -> anchor_c
    // (or closes/extends a chain) and attaches a complementary tag on anchor_b.
    let mut l2 = base.clone();
    l2.id = format!("{}-beta-g{generation:02}", base.id);
    if anchor_b != anchor_c
        && !l2
            .relations
            .iter()
            .any(|r| r.source == anchor_b && r.target == anchor_c)
    {
        l2.relations.push(TypedRelation {
            source: anchor_b.clone(),
            target: anchor_c.clone(),
            kind: RelationKind::DependsOn,
            weight: 0.84,
            context_tags: ["evo_bridge".to_string()].into_iter().collect(),
            provenance: prov(&format!("evo-rel2-g{generation:02}"), "agent-beta-v3"),
        });
    }
    if let Some(cb) = l2.concepts.get_mut(&anchor_b) {
        cb.context_tags.insert(format!("touched_g{generation:02}"));
    }
    l2.canonicalize();

    (l1, l2)
}

/// Apply the exact same new concept & relations to a carried-forward degraded
/// arm lexicon (Arms A/D) without silently resetting its previously drifted state.
fn apply_generation_delta_to_carried_lexicon(
    carried: &Lexicon,
    gt_prev: &Lexicon,
    gt_next: &Lexicon,
) -> Lexicon {
    let mut out = carried.clone();
    out.version = gt_next.version;
    for (id, c) in &gt_next.concepts {
        if !gt_prev.concepts.contains_key(id) && !out.concepts.contains_key(id) {
            out.concepts.insert(id.clone(), c.clone());
        }
    }
    for rel in &gt_next.relations {
        let is_new = !gt_prev.relations.iter().any(|r| {
            r.source == rel.source && r.target == rel.target && r.kind == rel.kind
        });
        if is_new
            && out.concepts.contains_key(&rel.source)
            && out.concepts.contains_key(&rel.target)
            && !out.relations.iter().any(|r| {
                r.source == rel.source && r.target == rel.target && r.kind == rel.kind
            })
        {
            out.relations.push(rel.clone());
        }
    }
    out.canonicalize();
    out
}

/// Test adversarial contradictory pushout on `base`: branch 1 and branch 2
/// assign contradictory definitions to the same base concept.
fn test_adversarial_pushout_conflict(base: &Lexicon, generation: usize) -> Result<bool> {
    let target_id = base
        .concepts
        .keys()
        .next()
        .expect("non-empty lexicon")
        .clone();
    let mut b1 = base.clone();
    b1.id = format!("adv-branch1-g{generation}");
    b1.concepts.get_mut(&target_id).unwrap().definition =
        format!("ASSERT_TRUE_GEN_{generation}");
    let mut b2 = base.clone();
    b2.id = format!("adv-branch2-g{generation}");
    b2.concepts.get_mut(&target_id).unwrap().definition =
        format!("ASSERT_FALSE_CONFLICT_GEN_{generation}");

    let f = SemanticMorphism::identity(base);
    let g = SemanticMorphism::identity(base);
    let outcome = compute_lexicon_pushout(base, &b1, &f, &b2, &g, &format!("adv-g{generation}"))?;
    Ok(matches!(
        outcome,
        PushoutOutcome::Obstruction(obs)
            if obs.kind == ObstructionKind::IncompatibleSemanticConstraints
                && obs.verified_by_checker
    ))
}

/// Adversarial E(x)-coupling verification: zeroing `base_embeddings_3d` and
/// `base_affinity` MUST degrade decoded output (proving ZERO verbatim bypass).
fn verify_ex_coupling(enc: &super::witness::WitnessedEncoding, reference: &Lexicon) -> bool {
    let orig_dec = decode_lexicon(enc);
    let mut tampered = enc.clone();
    tampered.base_embeddings_3d.fill([0.0, 0.0, 0.0]);
    for row in &mut tampered.base_affinity {
        row.fill(0.0);
    }
    let corr_dec = decode_lexicon(&tampered);
    let hash_changed = orig_dec.content_sha256() != corr_dec.content_sha256();
    match enc.arm {
        ResidualArm::ArmE | ResidualArm::ArmF => {
            hash_changed && !equiv(reference, &corr_dec).exact_semantic_property_match
        }
        _ => hash_changed,
    }
}

fn build_category_diagnostics(seed: &Lexicon) -> Result<CategoryDiagnosticsSummary> {
    let (l1, l2) = build_generation_edit_branches(seed, 1);
    let f = SemanticMorphism::identity(seed);
    let g = SemanticMorphism::identity(seed);
    let pushout_out = compute_lexicon_pushout(seed, &l1, &f, &l2, &g, "diag-pushout")?;
    let (pushout_square_commutes, pushout_universal_factorization_verified) = match pushout_out {
        PushoutOutcome::Pushout(res) => {
            // Test universal property against a concrete target cocone (relabeled pushout).
            let target_map: BTreeMap<ConceptId, ConceptId> = res
                .pushout_lexicon
                .concepts
                .keys()
                .map(|k| (k.clone(), format!("cocone_{k}")))
                .collect();
            let h1 = SemanticMorphism {
                id: "h1".to_string(),
                source_id: l1.id.clone(),
                target_id: "cocone_target".to_string(),
                concept_map: res
                    .i1
                    .concept_map
                    .iter()
                    .map(|(k, v)| (k.clone(), target_map[v].clone()))
                    .collect(),
            };
            let h2 = SemanticMorphism {
                id: "h2".to_string(),
                source_id: l2.id.clone(),
                target_id: "cocone_target".to_string(),
                concept_map: res
                    .i2
                    .concept_map
                    .iter()
                    .map(|(k, v)| (k.clone(), target_map[v].clone()))
                    .collect(),
            };
            let u = factor_through_pushout(&res, &h1, &h2, "cocone_target")?;
            let u_i1 = res.i1.compose(&u)?;
            let u_i2 = res.i2.compose(&u)?;
            let factors = u_i1.concept_map == h1.concept_map && u_i2.concept_map == h2.concept_map;
            (res.square_commutes, factors)
        }
        PushoutOutcome::Obstruction(_) => (false, false),
    };

    let pushout_conflict_obstruction_verified = test_adversarial_pushout_conflict(seed, 0)?;
    let seed_horns = discover_missing_links(seed);
    let hopf_twisted_check = diagnose_hopf_twisted_bundle(true);
    let hopf_trivial = diagnose_hopf_twisted_bundle(false);
    let witt_cl41_e_inf_report = check_cga_null_vector_witt(&CgaMultivector::e_inf())?;
    let witt_point = check_cga_null_vector_witt(&CgaMultivector::embed_point([1.5, -0.5, 2.0]))?;

    Ok(CategoryDiagnosticsSummary {
        pushout_square_commutes,
        pushout_universal_factorization_verified,
        pushout_conflict_obstruction_verified,
        seed_betti: seed_horns.betti,
        seed_open_2_horns: seed_horns.total_open_2_horns,
        hopf_twisted_check,
        hopf_trivial_global_section_exists: hopf_trivial.global_section_exists,
        witt_cl41_e_inf_report,
        witt_cl41_point_isotropic: witt_point.is_isotropic_null,
    })
}

fn build_network_coevolution_summary(seed: &Lexicon) -> Result<NetworkCoevolutionSummary> {
    let v2_to_v3_naturality = verify_natural_transformation(
        seed,
        SubstrateVersion::V2CgaStructuredFiber,
        SubstrateVersion::V3EnrichedJoyalSpecies,
    )?;
    let v3_to_v2_naturality = verify_natural_transformation(
        seed,
        SubstrateVersion::V3EnrichedJoyalSpecies,
        SubstrateVersion::V2CgaStructuredFiber,
    )?;
    let v1_to_v2 = verify_natural_transformation(
        seed,
        SubstrateVersion::V1EuclideanScalar,
        SubstrateVersion::V2CgaStructuredFiber,
    )?;

    let (l1, l2) = build_generation_edit_branches(seed, 2);
    let f = SemanticMorphism::identity(seed);
    let g = SemanticMorphism::identity(seed);
    let (po_out, in_rcpt, out_rcpt) =
        collaborative_cross_version_pushout(seed, &l1, &f, &l2, &g, "net-pushout-v2-v3")?;
    let cross_version_pushout_exact = matches!(po_out, PushoutOutcome::Pushout(r) if r.square_commutes)
        && in_rcpt.exact_semantic_match
        && out_rcpt.exact_semantic_match;

    let het_descent = assemble_heterogeneous_federated_witness(seed)?;
    let heterogeneous_3node_descent_fidelity = match &het_descent.descent {
        DescentOutcome::ConstructiveFiller(f) => f.exact_target_fidelity.unwrap_or(0.0),
        DescentOutcome::Obstruction(_) => 0.0,
    };

    let mut net = HeterogeneousNetwork::canonical_hanzo_zoo_network(seed)?;
    let upgrade_rcpt = net.live_upgrade_node(
        "zoo-alpha-v2",
        SubstrateVersion::V3EnrichedJoyalSpecies,
        seed,
    )?;

    Ok(NetworkCoevolutionSummary {
        v2_to_v3_naturality,
        v3_to_v2_naturality,
        v1_to_v2_lossy_honest: !v1_to_v2.is_lossless_pair && !v1_to_v2.forward_exact,
        cross_version_pushout_exact,
        heterogeneous_3node_descent_fidelity,
        live_upgrade_v2_to_v3_exact: upgrade_rcpt.exact_semantic_match && upgrade_rcpt.is_lossless,
    })
}

/// Execute the full Phase-2 EvolutionBench closed-loop recursive evolution over
/// `generations` (default 20), plus Category/Topology diagnostics, Heterogeneous
/// Network Co-Evolution, and Campaign 10 Sparse CGA Complexity Benchmarks.
pub fn run_evolution_bench(generations: usize) -> Result<EvolutionBenchReport> {
    let gens = generations.max(1);
    let seed = Lexicon::canonical_milestone1_corpus();
    seed.validate()?;

    let category_diagnostics = build_category_diagnostics(&seed)?;
    let network_coevolution = build_network_coevolution_summary(&seed)?;
    let complexity_benchmark = run_complexity_benchmark(&[16, 64, 256, 1024]);

    let mut gt_lex = seed.clone();
    let mut arm_states: BTreeMap<ResidualArm, Lexicon> = EVOLUTION_ARMS
        .iter()
        .map(|&arm| (arm, seed.clone()))
        .collect();
    let mut prev_transitions: BTreeMap<ResidualArm, TransitionState> = EVOLUTION_ARMS
        .iter()
        .map(|&arm| {
            (
                arm,
                TransitionState {
                    step: 0,
                    memory_hash_mt: seed.content_sha256(),
                    lexicon_hash_lt: seed.content_sha256(),
                    horn_registry_hash_ht: "seed-horn-root".to_string(),
                    verifier_trust_root_vt: "satori-phase2-trust-root-v1".to_string(),
                    semantic_fidelity_milli: 1000,
                    zero_hallucinated_fillers: true,
                    provenance_complete: true,
                },
            )
        })
        .collect();

    let mut snapshots = Vec::with_capacity(gens);
    let mut total_conflicts_tested = 0usize;
    let mut total_conflicts_blocked = 0usize;

    for g in 1..=gens {
        let gt_prev = gt_lex.clone();
        let (l1, l2) = build_generation_edit_branches(&gt_prev, g);
        let f = SemanticMorphism::identity(&gt_prev);
        let g_morph = SemanticMorphism::identity(&gt_prev);

        let po = compute_lexicon_pushout(&gt_prev, &l1, &f, &l2, &g_morph, &format!("evo-g{g:02}"))?;
        let pushout_commuted = match po {
            PushoutOutcome::Pushout(res) => {
                gt_lex = res.pushout_lexicon;
                res.square_commutes
            }
            PushoutOutcome::Obstruction(_) => false,
        };

        let adversarial_conflict_tested = g % 4 == 0 || g == gens;
        let adversarial_conflict_blocked = if adversarial_conflict_tested {
            total_conflicts_tested += 1;
            let blocked = test_adversarial_pushout_conflict(&gt_lex, g)?;
            if blocked {
                total_conflicts_blocked += 1;
            }
            blocked
        } else {
            false
        };

        // Ground-truth topology & oracle set of valid open 2-horn links on gt_lex.
        let gt_horns = discover_missing_links(&gt_lex);
        let gt_betti = gt_horns.betti.clone();
        let oracle_horn_pairs: BTreeSet<(ConceptId, ConceptId)> = gt_horns
            .hypotheses
            .iter()
            .map(|h| (h.source.clone(), h.target.clone()))
            .collect();

        // Cross-agent FinBij permutation sigma_g for generation g.
        let gt_ids: Vec<ConceptId> = gt_lex.concepts.keys().cloned().collect();
        let mut sigma_g = BTreeMap::new();
        for (i, id) in gt_ids.iter().enumerate() {
            let rot = (i + g) % gt_ids.len().max(1);
            sigma_g.insert(id.clone(), format!("agent_g{g:02}_s{rot:02}_{id}"));
        }

        let mut arm_metrics = Vec::with_capacity(EVOLUTION_ARMS.len());
        for arm in EVOLUTION_ARMS {
            let carried = arm_states[&arm].clone();
            let evolved_input = if matches!(arm, ResidualArm::ArmE | ResidualArm::ArmF)
                && equiv(&gt_prev, &carried).exact_semantic_property_match
            {
                // Exact arms apply the categorical pushout directly!
                gt_lex.clone()
            } else {
                apply_generation_delta_to_carried_lexicon(&carried, &gt_prev, &gt_lex)
            };

            let encoded = encode_lexicon(&evolved_input, arm);
            let ex_coupling_verified = verify_ex_coupling(&encoded, &gt_lex);

            // For Arm F, ALSO route through a live heterogeneous v3 -> v2 -> v3
            // natural transformation round-trip every generation!
            let (decoded, network_v2_v3_roundtrip_fidelity) = if arm == ResidualArm::ArmF {
                let env_v3 = encode_versioned_envelope(
                    &evolved_input,
                    SubstrateVersion::V3EnrichedJoyalSpecies,
                    "zoo-beta-v3",
                    g as u32,
                )?;
                let env_v2 = natural_transform(
                    &env_v3,
                    SubstrateVersion::V2CgaStructuredFiber,
                    "zoo-alpha-v2",
                )?;
                let env_v3_back = natural_transform(
                    &env_v2,
                    SubstrateVersion::V3EnrichedJoyalSpecies,
                    "zoo-beta-v3",
                )?;
                let dec_net = decode_versioned_envelope(&env_v3_back);
                let net_fid = equiv(&gt_lex, &dec_net).fidelity_score;
                (dec_net, Some(net_fid))
            } else {
                (decode_lexicon(&encoded), None)
            };

            // Feed decoded lexicon back into next generation (closed-loop recursion!).
            arm_states.insert(arm, decoded.clone());

            let eq = equiv(&gt_lex, &decoded);
            let retention_fidelity = eq.fidelity_score;
            let semantic_drift = (1.0 - retention_fidelity).max(0.0);

            let dec_horns = discover_missing_links(&decoded);
            let dec_betti = dec_horns.betti.clone();
            let beta_0_preserved = dec_betti.beta_0 == gt_betti.beta_0;
            let beta_1_preserved = dec_betti.beta_1 == gt_betti.beta_1;

            // Evaluate horn discovery precision on top-5 proposed links against oracle.
            let top_k = dec_horns.hypotheses.iter().take(5).collect::<Vec<_>>();
            let horn_discovery_precision = if top_k.is_empty() {
                if oracle_horn_pairs.is_empty() { 1.0 } else { 0.0 }
            } else {
                let hits = top_k
                    .iter()
                    .filter(|h| oracle_horn_pairs.contains(&(h.source.clone(), h.target.clone())))
                    .count();
                hits as f64 / top_k.len() as f64
            };

            // Cross-agent FinBij transfer check.
            let transported = encoded.transport_under_bijection(&sigma_g, &format!("x-g{g:02}"))?;
            let x_dec = decode_lexicon(&transported);
            let x_eq = equiv_up_to_relabeling(&gt_lex, &x_dec, &sigma_g)?;

            // Transition invariant check & Kai Acceptance Boundary gating.
            let next_state = TransitionState {
                step: g as u64,
                memory_hash_mt: decoded.content_sha256(),
                lexicon_hash_lt: gt_lex.content_sha256(),
                horn_registry_hash_ht: format!("horns-g{g:02}-{}", dec_horns.total_open_2_horns),
                verifier_trust_root_vt: "satori-phase2-trust-root-v1".to_string(),
                semantic_fidelity_milli: (retention_fidelity * 1000.0).round() as u32,
                zero_hallucinated_fillers: !adversarial_conflict_tested
                    || adversarial_conflict_blocked,
                provenance_complete: eq.provenance_preservation >= 0.999,
            };
            let inv_report = check_transition_invariants(
                &prev_transitions[&arm],
                &TransitionAction {
                    action_id: format!("evo-step-{}-g{g:02}", arm.code()),
                    description: format!("Recursive generation {g} evolution step"),
                    mutates_verifier_root: false,
                    human_authorization_ref: None,
                    refinement_proof_ref: None,
                },
                &next_state,
            );
            if inv_report.transition_admitted {
                prev_transitions.insert(arm, next_state);
            }

            let has_bounded_proof_cert = inv_report.transition_admitted
                && eq.exact_semantic_property_match
                && beta_0_preserved
                && beta_1_preserved
                && x_eq.exact_semantic_property_match
                && ex_coupling_verified
                && pushout_commuted;

            let kai = evaluate_kai_boundary(
                &format!("evo-{}-g{g:02}", arm.code().to_lowercase()),
                has_bounded_proof_cert,
                true,
                !inv_report.transition_admitted,
                true,
                false,
            );

            arm_metrics.push(ArmGenerationMetric {
                arm,
                arm_code: arm.code().to_string(),
                retention_fidelity,
                semantic_drift,
                exact_match: eq.exact_semantic_property_match,
                beta_0: dec_betti.beta_0,
                beta_1: dec_betti.beta_1,
                beta_0_preserved,
                beta_1_preserved,
                horn_discovery_precision,
                open_horns_detected: dec_horns.total_open_2_horns,
                cross_agent_transfer_fidelity: x_eq.fidelity_score,
                cross_agent_equivariant_exact: x_eq.exact_semantic_property_match,
                network_v2_v3_roundtrip_fidelity,
                ex_coupling_verified,
                transition_admitted: inv_report.transition_admitted,
                kai_evidence_class: kai.evidence_class,
                kai_admitted: kai.admitted_to_integration,
            });
        }

        snapshots.push(GenerationSnapshot {
            generation: g,
            ground_truth_concepts: gt_lex.concepts.len(),
            ground_truth_relations: gt_lex.relations.len(),
            ground_truth_betti: gt_betti,
            pushout_commuted,
            adversarial_conflict_tested,
            adversarial_conflict_blocked,
            arm_metrics,
        });
    }

    // Aggregate per-arm summaries across all generations.
    let mut arm_summaries = Vec::with_capacity(EVOLUTION_ARMS.len());
    for (idx, &arm) in EVOLUTION_ARMS.iter().enumerate() {
        let rows: Vec<&ArmGenerationMetric> =
            snapshots.iter().map(|s| &s.arm_metrics[idx]).collect();
        let n_f = rows.len() as f64;
        let initial_retention = rows.first().map(|r| r.retention_fidelity).unwrap_or(0.0);
        let final_retention = rows.last().map(|r| r.retention_fidelity).unwrap_or(0.0);
        let mean_retention = rows.iter().map(|r| r.retention_fidelity).sum::<f64>() / n_f;
        let max_semantic_drift = rows
            .iter()
            .map(|r| r.semantic_drift)
            .fold(0.0f64, f64::max);
        let beta_0_preservation_rate =
            rows.iter().filter(|r| r.beta_0_preserved).count() as f64 / n_f;
        let beta_1_preservation_rate =
            rows.iter().filter(|r| r.beta_1_preserved).count() as f64 / n_f;
        let mean_horn_discovery_precision =
            rows.iter().map(|r| r.horn_discovery_precision).sum::<f64>() / n_f;
        let mean_cross_agent_transfer_fidelity = rows
            .iter()
            .map(|r| r.cross_agent_transfer_fidelity)
            .sum::<f64>()
            / n_f;
        let cross_agent_exact_generations = rows
            .iter()
            .filter(|r| r.cross_agent_equivariant_exact)
            .count();
        let ex_coupling_verified_generations =
            rows.iter().filter(|r| r.ex_coupling_verified).count();
        let transition_admitted_generations =
            rows.iter().filter(|r| r.transition_admitted).count();
        let kai_admitted_generations = rows.iter().filter(|r| r.kai_admitted).count();
        let net_vals: Vec<f64> = rows
            .iter()
            .filter_map(|r| r.network_v2_v3_roundtrip_fidelity)
            .collect();
        let mean_network_v2_v3_fidelity = if net_vals.is_empty() {
            None
        } else {
            Some(net_vals.iter().sum::<f64>() / net_vals.len() as f64)
        };

        arm_summaries.push(EvolutionArmSummary {
            arm,
            arm_code: arm.code().to_string(),
            arm_label: arm.label().to_string(),
            generations_evaluated: rows.len(),
            initial_retention,
            final_retention,
            mean_retention,
            max_semantic_drift,
            beta_0_preservation_rate,
            beta_1_preservation_rate,
            mean_horn_discovery_precision,
            mean_cross_agent_transfer_fidelity,
            cross_agent_exact_generations,
            ex_coupling_verified_generations,
            transition_admitted_generations,
            kai_admitted_generations,
            mean_network_v2_v3_fidelity,
        });
    }

    let mut report = EvolutionBenchReport {
        spec_version: SATORI_PHASE2_SPEC_VERSION.to_string(),
        runtime: "pure-native-rust".to_string(),
        generated_utc: chrono::Utc::now().to_rfc3339(),
        generations: gens,
        total_adversarial_conflicts_tested: total_conflicts_tested,
        total_adversarial_conflicts_blocked: total_conflicts_blocked,
        arm_summaries,
        snapshots,
        category_diagnostics,
        network_coevolution,
        complexity_benchmark,
        content_sha256: String::new(),
        receipt_sha256: String::new(),
    };

    let content_bytes = canonical_json_bytes(&report)?;
    report.content_sha256 = hex_encode(&Sha256::digest(&content_bytes));
    let sealed_bytes = canonical_json_bytes(&report)?;
    report.receipt_sha256 = hex_encode(&Sha256::digest(&sealed_bytes));

    Ok(report)
}
