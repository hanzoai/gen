//! Zen 8 / Satori & Zoo Epistemic Societies Engine (Pure Native Rust):
//!
//! - **Hot-Loadable Semantic Epistemic Adapters (Epistemic LoRA):**
//!   Validity-preserving functor pairs $(F, G)$ translating between a frozen
//!   canonical base agent state and specialized [`EpistemicFramework`] lenses
//!   without mutating base weights or facts.
//! - **4-Breed Recursive Self-Studying Artificial Society (`Formalist`,
//!   `Geometer`, `Empiricist`, `Obstructionist`):**
//!   Proves superadditive emergent collective discovery
//!   ($R \notin \mathrm{Th}(\mathcal{E}_A) \cup \mathrm{Th}(\mathcal{E}_B)$ yet
//!   $R \in \mathrm{Th}(\mathcal{E}_A \sqcup \mathcal{E}_B)$), executes a
//!   recursive self-study round, enforces Obstructionist refutation of unsound
//!   claims, and seals results with Sekai Conformal CSG/SDF World-Sim &
//!   Stratified Self-Bootstrapping Glyph Packets into a SHA-256 Science Ledger receipt.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::lexicon::hex_encode;
use super::world_sim::{
    blind_unpack_packet, canonical_world_sim_pair, encode_bootstrap_packet,
    union_lexicons_geometric, BootstrapPacketReport, GeometricLexiconUnionReport, UnpackOutcome,
};

pub const SATORI_SOCIETIES_SPEC_VERSION: &str = "zen8-satori-societies-v1";

/// The 4 specialized epistemic breeds of the Zoo / Zen 8 Artificial Society.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentBreed {
    Formalist,
    Geometer,
    Empiricist,
    Obstructionist,
}

impl AgentBreed {
    pub const ALL: [AgentBreed; 4] = [
        Self::Formalist,
        Self::Geometer,
        Self::Empiricist,
        Self::Obstructionist,
    ];
}

/// Horn-clause deductive rule `premises => conclusion` inside an [`EpistemicFramework`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct EpistemicRule {
    pub rule_id: String,
    pub premises: Vec<String>,
    pub conclusion: String,
    pub requires_cross_breed: bool,
}

/// Formal epistemic framework $\mathcal{E}$ with axioms, inference rules, and refutation guards.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpistemicFramework {
    pub id: String,
    pub name: String,
    pub breed: AgentBreed,
    pub axioms: BTreeSet<String>,
    pub rules: Vec<EpistemicRule>,
    pub refuted_claims: BTreeMap<String, String>,
}

/// Hot-loadable Epistemic LoRA adapter $(F, G)$ translating between the frozen
/// canonical base vocabulary and a target [`EpistemicFramework`] without mutating
/// base weights or state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpistemicAdapter {
    pub adapter_id: String,
    pub target_framework_id: String,
    pub breed: AgentBreed,
    pub forward_map: BTreeMap<String, String>,
    pub backward_map: BTreeMap<String, String>,
    pub preserved_invariants: Vec<String>,
}

impl EpistemicAdapter {
    pub fn forward(&self, prop: &str) -> String {
        self.forward_map
            .get(prop)
            .cloned()
            .unwrap_or_else(|| prop.to_string())
    }

    pub fn backward(&self, prop: &str) -> String {
        self.backward_map
            .get(prop)
            .cloned()
            .unwrap_or_else(|| prop.to_string())
    }

    /// Verify exact functor round-trip $G(F(x)) = x$ across all mapped base symbols.
    pub fn verify_roundtrip_validity(&self) -> bool {
        self.forward_map
            .iter()
            .all(|(base, mapped)| self.backward(mapped) == *base)
    }
}

/// Immutable frozen base agent state (never mutated by hot-loaded Epistemic LoRA adapters).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrozenBaseAgent {
    pub agent_id: String,
    pub base_facts: BTreeSet<String>,
    pub state_sha256: String,
}

impl FrozenBaseAgent {
    pub fn new(agent_id: impl Into<String>, base_facts: BTreeSet<String>) -> Self {
        let id = agent_id.into();
        let bytes = serde_json::to_vec(&(&id, &base_facts)).unwrap_or_default();
        let state_sha256 = hex_encode(&Sha256::digest(&bytes));
        Self {
            agent_id: id,
            base_facts,
            state_sha256,
        }
    }

    pub fn verify_unmutated(&self, expected_sha256: &str) -> bool {
        let bytes = serde_json::to_vec(&(&self.agent_id, &self.base_facts)).unwrap_or_default();
        hex_encode(&Sha256::digest(&bytes)) == expected_sha256
            && self.state_sha256 == expected_sha256
    }
}

/// Result of inhabiting an [`EpistemicFramework`] via an [`EpistemicAdapter`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpistemicInhabitationResult {
    pub adapter_id: String,
    pub breed: AgentBreed,
    pub roundtrip_gf_exact: bool,
    pub base_state_unmutated: bool,
    pub local_derived_theorems: BTreeSet<String>,
    pub back_translated_theorems: BTreeSet<String>,
    pub newly_discovered_base_theorems: BTreeSet<String>,
}

/// Fixed-point deductive closure $\mathrm{Th}(\text{facts}, \text{rules})$ under Horn clauses.
pub fn deductive_closure(
    initial: &BTreeSet<String>,
    rules: &[EpistemicRule],
    blocked: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut theory = initial.clone();
    loop {
        let mut added = false;
        for rule in rules {
            if blocked.contains(&rule.conclusion) || theory.contains(&rule.conclusion) {
                continue;
            }
            if rule.premises.iter().all(|p| theory.contains(p)) {
                theory.insert(rule.conclusion.clone());
                added = true;
            }
        }
        if !added {
            break;
        }
    }
    theory
}

/// Hot-load `adapter` onto `base`, inhabit `framework`, compute local deductive
/// closure, and validity-preservingly back-translate theorems to base vocabulary.
pub fn inhabit_epistemic_adapter(
    base: &FrozenBaseAgent,
    adapter: &EpistemicAdapter,
    framework: &EpistemicFramework,
) -> EpistemicInhabitationResult {
    let pre_sha = base.state_sha256.clone();
    let roundtrip_gf_exact = adapter.verify_roundtrip_validity();

    let mut local_seed = framework.axioms.clone();
    for fact in &base.base_facts {
        local_seed.insert(adapter.forward(fact));
    }
    let blocked: BTreeSet<String> = framework.refuted_claims.keys().cloned().collect();
    let local_derived = deductive_closure(&local_seed, &framework.rules, &blocked);

    let mut back_translated = BTreeSet::new();
    if roundtrip_gf_exact {
        for thm in &local_derived {
            back_translated.insert(adapter.backward(thm));
        }
    }

    let newly_discovered: BTreeSet<String> = back_translated
        .difference(&base.base_facts)
        .cloned()
        .collect();
    let base_state_unmutated = base.verify_unmutated(&pre_sha);

    EpistemicInhabitationResult {
        adapter_id: adapter.adapter_id.clone(),
        breed: adapter.breed,
        roundtrip_gf_exact,
        base_state_unmutated,
        local_derived_theorems: local_derived,
        back_translated_theorems: back_translated,
        newly_discovered_base_theorems: newly_discovered,
    }
}

/// Report for hot-loadable Epistemic LoRA adapter inhabitation & back-translation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpistemicLoraReport {
    pub frozen_base_sha256: String,
    pub all_base_states_unmutated: bool,
    pub all_roundtrips_valid: bool,
    pub inhabitations: Vec<EpistemicInhabitationResult>,
}

/// 4-Breed Recursive Self-Studying Artificial Society proving superadditive discovery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtificialSociety {
    pub society_id: String,
    pub base_agent: FrozenBaseAgent,
    pub frameworks: Vec<EpistemicFramework>,
    pub adapters: Vec<EpistemicAdapter>,
    pub collective_synthesis_rules: Vec<EpistemicRule>,
}

/// Sealed empirical proof of superadditive emergent collective discovery + adversarial veto.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtificialSocietyReport {
    pub society_id: String,
    pub breeds_active: Vec<AgentBreed>,
    pub individual_theory_sizes: BTreeMap<String, usize>,
    pub union_of_individuals_size: usize,
    pub collective_theory_size: usize,
    pub superadditive_emergent_theorems: Vec<String>,
    pub recursive_self_study_meta_theorems: Vec<String>,
    pub superadditive_discovery_proven: bool,
    pub adversarial_claim_tested: String,
    pub adversarial_claim_blocked_by_obstructionist: bool,
    pub obstructionist_witness: String,
    pub base_agent_unmutated: bool,
}

fn bijective_adapter(
    id: &str,
    fw_id: &str,
    breed: AgentBreed,
    pairs: &[(&str, &str)],
    invariants: &[&str],
) -> EpistemicAdapter {
    let forward_map = pairs.iter().map(|&(b, l)| (b.into(), l.into())).collect();
    let backward_map = pairs.iter().map(|&(b, l)| (l.into(), b.into())).collect();
    EpistemicAdapter {
        adapter_id: id.into(),
        target_framework_id: fw_id.into(),
        breed,
        forward_map,
        backward_map,
        preserved_invariants: invariants.iter().map(|s| (*s).into()).collect(),
    }
}

fn rule(id: &str, premises: &[&str], conclusion: &str, cross: bool) -> EpistemicRule {
    EpistemicRule {
        rule_id: id.into(),
        premises: premises.iter().map(|s| (*s).into()).collect(),
        conclusion: conclusion.into(),
        requires_cross_breed: cross,
    }
}

impl ArtificialSociety {
    /// Construct the canonical 4-breed Zoo / Zen 8 Artificial Society.
    pub fn canonical() -> Self {
        let base_facts: BTreeSet<String> = [
            "cl41_metric_signature",
            "finite_typed_lexicon",
            "multi_node_cover_overlaps",
            "bounded_residual_samples",
            "sedenion_16d_probe",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let base_agent = FrozenBaseAgent::new("satori-frozen-base-v1", base_facts);

        let formalist_fw = EpistemicFramework {
            id: "fw-formalist".into(),
            name: "Categorical Sheaf Formalist".into(),
            breed: AgentBreed::Formalist,
            axioms: ["cat_cocycle_axiom".into()].into_iter().collect(),
            rules: vec![
                rule("F1", &["cat_metric", "cat_cocycle_axiom"], "cat_associative_descent", false),
                rule("F2", &["cat_associative_descent", "cat_overlaps"], "cat_sheaf_gluing_condition", false),
            ],
            refuted_claims: BTreeMap::new(),
        };
        let formalist_ad = bijective_adapter(
            "lora-formalist-v1",
            "fw-formalist",
            AgentBreed::Formalist,
            &[
                ("cl41_metric_signature", "cat_metric"),
                ("multi_node_cover_overlaps", "cat_overlaps"),
                ("sheaf_gluing_condition", "cat_sheaf_gluing_condition"),
                ("associative_descent", "cat_associative_descent"),
            ],
            &["cocycle_commutativity", "functor_identity"],
        );

        let geometer_fw = EpistemicFramework {
            id: "fw-geometer".into(),
            name: "Sekai Conformal Cl(4,1) Geometer".into(),
            breed: AgentBreed::Geometer,
            axioms: ["geo_null_cone_axiom".into()].into_iter().collect(),
            rules: vec![
                rule("G1", &["geo_metric", "geo_null_cone_axiom"], "geo_exact_sdf_identity", false),
                rule("G2", &["geo_exact_sdf_identity", "geo_lexicon"], "geo_manifold_embedding_injective", false),
            ],
            refuted_claims: BTreeMap::new(),
        };
        let geometer_ad = bijective_adapter(
            "lora-geometer-v1",
            "fw-geometer",
            AgentBreed::Geometer,
            &[
                ("cl41_metric_signature", "geo_metric"),
                ("finite_typed_lexicon", "geo_lexicon"),
                ("exact_sdf_identity", "geo_exact_sdf_identity"),
                ("manifold_embedding_injective", "geo_manifold_embedding_injective"),
            ],
            &["conformal_isometry", "demorgan_duality"],
        );

        let empiricist_fw = EpistemicFramework {
            id: "fw-empiricist".into(),
            name: "Quantitative Residual Empiricist".into(),
            breed: AgentBreed::Empiricist,
            axioms: ["emp_paired_eval_protocol".into()].into_iter().collect(),
            rules: vec![rule(
                "E1",
                &["emp_samples", "emp_paired_eval_protocol"],
                "emp_robustness_bound",
                false,
            )],
            refuted_claims: BTreeMap::new(),
        };
        let empiricist_ad = bijective_adapter(
            "lora-empiricist-v1",
            "fw-empiricist",
            AgentBreed::Empiricist,
            &[
                ("bounded_residual_samples", "emp_samples"),
                ("empirical_robustness_bound", "emp_robustness_bound"),
            ],
            &["paired_eval_honesty"],
        );

        let mut refuted = BTreeMap::new();
        refuted.insert(
            "sedenion_division_algebra_claim".to_string(),
            "Refuted by explicit Cayley-Dickson zero-divisor witness (e3+e10)*(e6-e15)=0".to_string(),
        );
        let obstructionist_fw = EpistemicFramework {
            id: "fw-obstructionist".into(),
            name: "Adversarial Obstructionist".into(),
            breed: AgentBreed::Obstructionist,
            axioms: ["obs_zero_divisor_scanner".into()].into_iter().collect(),
            rules: vec![rule(
                "O1",
                &["obs_sedenion_probe", "obs_zero_divisor_scanner"],
                "obs_cl41_obstruction_free_subspace",
                false,
            )],
            refuted_claims: refuted,
        };
        let obstructionist_ad = bijective_adapter(
            "lora-obstructionist-v1",
            "fw-obstructionist",
            AgentBreed::Obstructionist,
            &[
                ("sedenion_16d_probe", "obs_sedenion_probe"),
                ("obstruction_free_subspace", "obs_cl41_obstruction_free_subspace"),
            ],
            &["zero_hallucinated_fillers"],
        );

        let collective_synthesis_rules = vec![
            rule(
                "SYN-FG-1",
                &["sheaf_gluing_condition", "manifold_embedding_injective"],
                "satori_lossless_conformal_descent",
                true,
            ),
            rule(
                "SYN-ALL-2",
                &[
                    "satori_lossless_conformal_descent",
                    "empirical_robustness_bound",
                    "obstruction_free_subspace",
                ],
                "verified_recursive_self_improvement_theorem",
                true,
            ),
            rule(
                "SELF-STUDY-3",
                &[
                    "verified_recursive_self_improvement_theorem",
                    "society_observes_superadditivity",
                ],
                "meta_theorem_collective_epistemic_completeness",
                true,
            ),
            rule(
                "ADV-UNSOUND",
                &["sedenion_16d_probe"],
                "sedenion_division_algebra_claim",
                false,
            ),
        ];

        Self {
            society_id: "zoo-zen8-4breed-society-v1".into(),
            base_agent,
            frameworks: vec![formalist_fw, geometer_fw, empiricist_fw, obstructionist_fw],
            adapters: vec![formalist_ad, geometer_ad, empiricist_ad, obstructionist_ad],
            collective_synthesis_rules,
        }
    }

    /// Execute isolated breed inhabitations, cross-breed collective synthesis,
    /// and a recursive self-study round proving superadditive discovery + veto.
    pub fn run_self_study(&self) -> (EpistemicLoraReport, ArtificialSocietyReport) {
        let base_sha = self.base_agent.state_sha256.clone();
        let mut inhabitations = Vec::new();
        let mut individual_sizes = BTreeMap::new();
        let mut union_of_individuals = BTreeSet::new();
        let mut all_blocked = BTreeSet::new();
        let mut obstructionist_witness = String::new();

        // Collect all Obstructionist refutations first, then evaluate each breed in isolation.
        for fw in &self.frameworks {
            for (claim, witness) in &fw.refuted_claims {
                all_blocked.insert(claim.clone());
                obstructionist_witness = witness.clone();
            }
        }

        for (fw, ad) in self.frameworks.iter().zip(self.adapters.iter()) {
            let res = inhabit_epistemic_adapter(&self.base_agent, ad, fw);
            let solo_theory = deductive_closure(
                &res.back_translated_theorems,
                &self.collective_synthesis_rules,
                &all_blocked,
            );
            individual_sizes.insert(format!("{:?}", fw.breed).to_lowercase(), solo_theory.len());
            union_of_individuals.extend(solo_theory);
            inhabitations.push(res);
        }

        let all_base_states_unmutated = inhabitations.iter().all(|r| r.base_state_unmutated)
            && self.base_agent.verify_unmutated(&base_sha);
        let all_roundtrips_valid = inhabitations.iter().all(|r| r.roundtrip_gf_exact);

        let lora_report = EpistemicLoraReport {
            frozen_base_sha256: base_sha,
            all_base_states_unmutated,
            all_roundtrips_valid,
            inhabitations,
        };

        // Obstructionist veto purges any refuted claims before collective closure.
        let vetted_union: BTreeSet<String> = union_of_individuals
            .difference(&all_blocked)
            .cloned()
            .collect();
        let collective_r1 = deductive_closure(
            &vetted_union,
            &self.collective_synthesis_rules,
            &all_blocked,
        );
        let emergent_r1: Vec<String> = collective_r1
            .difference(&union_of_individuals)
            .cloned()
            .collect();

        let mut r2_seed = collective_r1.clone();
        if !emergent_r1.is_empty() {
            r2_seed.insert("society_observes_superadditivity".to_string());
        }
        let collective_r2 = deductive_closure(
            &r2_seed,
            &self.collective_synthesis_rules,
            &all_blocked,
        );
        let meta_theorems: Vec<String> = collective_r2.difference(&r2_seed).cloned().collect();

        let adversarial_claim = "sedenion_division_algebra_claim".to_string();
        let adversarial_blocked = !collective_r2.contains(&adversarial_claim);
        let superadditive_proven = !emergent_r1.is_empty()
            && emergent_r1
                .iter()
                .all(|thm| !union_of_individuals.contains(thm) && collective_r2.contains(thm))
            && !meta_theorems.is_empty();

        let society_report = ArtificialSocietyReport {
            society_id: self.society_id.clone(),
            breeds_active: AgentBreed::ALL.to_vec(),
            individual_theory_sizes: individual_sizes,
            union_of_individuals_size: union_of_individuals.len(),
            collective_theory_size: collective_r2.len(),
            superadditive_emergent_theorems: emergent_r1,
            recursive_self_study_meta_theorems: meta_theorems,
            superadditive_discovery_proven: superadditive_proven,
            adversarial_claim_tested: adversarial_claim,
            adversarial_claim_blocked_by_obstructionist: adversarial_blocked,
            obstructionist_witness,
            base_agent_unmutated: all_base_states_unmutated,
        };

        (lora_report, society_report)
    }
}

/// Sealed Science Ledger JSON receipt for `gen satori society`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SatoriSocietiesReceipt {
    pub spec_version: String,
    pub runtime: String,
    pub generated_utc: String,
    pub sekai_world_sim_union: GeometricLexiconUnionReport,
    pub bootstrap_packet_report: BootstrapPacketReport,
    pub epistemic_lora_report: EpistemicLoraReport,
    pub artificial_society_report: ArtificialSocietyReport,
    pub content_sha256: String,
    pub receipt_sha256: String,
}

/// Run the full pure-Rust Epistemic Societies + Sekai World-Sim + Self-Bootstrapping
/// Packet suite and emit a deterministic SHA-256 sealed Science Ledger receipt.
pub fn run_satori_societies_suite() -> Result<SatoriSocietiesReceipt> {
    let (lex_a, lex_b) = canonical_world_sim_pair();
    let (merged_lex, sekai_world_sim_union) = union_lexicons_geometric(&lex_a, &lex_b, 0.25)?;

    let packet = encode_bootstrap_packet(&merged_lex)?;
    let blind_full_unpack = blind_unpack_packet(&packet, 3, None);
    let fail_closed_wrong_tier0 = blind_unpack_packet(&packet, 3, Some("99,99,99,99"));
    let fail_closed_halted_tier1 = blind_unpack_packet(&packet, 1, None);
    let all_invariants_verified = matches!(
        &blind_full_unpack,
        UnpackOutcome::Unlocked {
            tiers_unlocked: 4,
            reconstructed_concepts,
            ..
        } if *reconstructed_concepts == merged_lex.concepts.len()
    ) && matches!(
        &fail_closed_wrong_tier0,
        UnpackOutcome::LockedAtTier { failed_tier: 0, .. }
    ) && matches!(
        &fail_closed_halted_tier1,
        UnpackOutcome::LockedAtTier { failed_tier: 2, .. }
    );
    let bootstrap_packet_report = BootstrapPacketReport {
        packet,
        blind_full_unpack,
        fail_closed_wrong_tier0,
        fail_closed_halted_tier1,
        all_invariants_verified,
    };

    let society = ArtificialSociety::canonical();
    let (epistemic_lora_report, artificial_society_report) = society.run_self_study();

    let mut receipt = SatoriSocietiesReceipt {
        spec_version: SATORI_SOCIETIES_SPEC_VERSION.to_string(),
        runtime: "pure-native-rust".to_string(),
        generated_utc: chrono::Utc::now().to_rfc3339(),
        sekai_world_sim_union,
        bootstrap_packet_report,
        epistemic_lora_report,
        artificial_society_report,
        content_sha256: String::new(),
        receipt_sha256: String::new(),
    };

    receipt.content_sha256 = hex_encode(&Sha256::digest(serde_json::to_vec(&receipt)?));
    receipt.receipt_sha256 = hex_encode(&Sha256::digest(serde_json::to_vec(&receipt)?));
    Ok(receipt)
}

/// Independently verify both `content_sha256` and `receipt_sha256` of a [`SatoriSocietiesReceipt`].
pub fn verify_societies_receipt_integrity(receipt: &SatoriSocietiesReceipt) -> Result<bool> {
    let mut check = receipt.clone();
    check.content_sha256.clear();
    check.receipt_sha256.clear();
    let content_hash = hex_encode(&Sha256::digest(serde_json::to_vec(&check)?));
    if content_hash != receipt.content_sha256 {
        return Ok(false);
    }
    check.content_sha256 = content_hash;
    let receipt_hash = hex_encode(&Sha256::digest(serde_json::to_vec(&check)?));
    Ok(receipt_hash == receipt.receipt_sha256)
}
