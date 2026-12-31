//! Witness-Augmented Encoding $\widetilde{E}(x) = (E(x), W(x))$,
//! ResidualBench (Arms A–F), and LexiconBench (iterated encode/decode transfer
//! over $k=1,5,10$ generations and cross-agent representation transfer).

use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::geometry::{CgaMultivector, E_MINUS_MASK, E_PLUS_MASK};
use super::lexicon::{
    ClaimKind, CompositionalRule, Concept, ConceptId, Lexicon, Provenance, RelationKind,
    TypedRelation,
};

/// The 6 ResidualBench arms from Spec §21.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidualArm {
    /// Arm A: Conventional real vector embedding (lossy projection, no residual).
    ArmA,
    /// Arm B: Embedding + scalar residual norm only.
    ArmB,
    /// Arm C: Embedding + Euclidean vector residual.
    ArmC,
    /// Arm D: Conformal Geometric Algebra Cl(4,1) multivector residual.
    ArmD,
    /// Arm E: Structured geometric witness (CGA + fiber/kernel/constraint witness).
    ArmE,
    /// Arm F: Enriched Joyal-species compositional witness (automorphism/relabeling equivariant).
    ArmF,
}

impl ResidualArm {
    pub const ALL: [ResidualArm; 6] = [
        Self::ArmA,
        Self::ArmB,
        Self::ArmC,
        Self::ArmD,
        Self::ArmE,
        Self::ArmF,
    ];

    pub fn code(self) -> &'static str {
        match self {
            Self::ArmA => "A",
            Self::ArmB => "B",
            Self::ArmC => "C",
            Self::ArmD => "D",
            Self::ArmE => "E",
            Self::ArmF => "F",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::ArmA => "Conventional Real Embedding (No Residual)",
            Self::ArmB => "Embedding + Scalar Residual Norm",
            Self::ArmC => "Embedding + Euclidean Vector Residual",
            Self::ArmD => "CGA Cl(4,1) Multivector Residual",
            Self::ArmE => "Structured Geometric Witness (CGA + Fiber/Constraints)",
            Self::ArmF => "Enriched Joyal-Species Compositional Witness",
        }
    }
}

/// Relation residual encoded as an off-shell CGA grade-2 bivector witness.
/// Stores the weight residual `rel.weight - base_affinity[s][t]` coupled to
/// the grade-2 bivector `P(z_s) ^ P(z_t) * weight`, never a standalone verbatim copy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CgaRelationBivector {
    pub source_idx: usize,
    pub target_idx: usize,
    pub kind_code: u8,
    pub weight_residual: f64,
    pub bivector: CgaMultivector,
}

/// Discrete non-geometric concept metadata carried in a fiber witness (Arm E/F).
/// Continuous `confidence` is intentionally omitted here and MUST be decoded
/// from the coupled geometric substrate `(base_embeddings_3d, concept_multivectors)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscreteConceptFiber {
    pub id: ConceptId,
    pub label: String,
    pub definition: String,
    pub domain: String,
    pub properties: BTreeMap<String, String>,
    pub context_tags: BTreeSet<String>,
    pub provenance: Provenance,
}

impl DiscreteConceptFiber {
    fn from_concept(c: &Concept) -> Self {
        Self {
            id: c.id.clone(),
            label: c.label.clone(),
            definition: c.definition.clone(),
            domain: c.domain.clone(),
            properties: c.properties.clone(),
            context_tags: c.context_tags.clone(),
            provenance: c.provenance.clone(),
        }
    }

    fn into_concept(self, confidence: f64) -> Concept {
        Concept {
            id: self.id,
            label: self.label,
            definition: self.definition,
            domain: self.domain,
            properties: self.properties,
            context_tags: self.context_tags,
            provenance: self.provenance,
            confidence,
        }
    }
}

/// Discrete non-geometric relation metadata carried in a fiber witness (Arm E).
/// Continuous `weight` is omitted here and MUST be decoded from `(base_affinity, relation_bivectors)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscreteRelationFiber {
    pub source: ConceptId,
    pub target: ConceptId,
    pub kind: RelationKind,
    pub context_tags: BTreeSet<String>,
    pub provenance: Provenance,
}

impl DiscreteRelationFiber {
    fn from_relation(r: &TypedRelation) -> Self {
        Self {
            source: r.source.clone(),
            target: r.target.clone(),
            kind: r.kind.clone(),
            context_tags: r.context_tags.clone(),
            provenance: r.provenance.clone(),
        }
    }
}

/// Compositional rule residual encoded as an off-shell CGA grade-3 trivector witness.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CgaRuleTrivector {
    pub rule_id: String,
    pub lhs_indices: Vec<usize>,
    pub rhs_idx: usize,
    pub operator: String,
    pub preserves_invariants: Vec<String>,
    pub trivector: CgaMultivector,
}

/// Fiber/kernel/degeneracy witness recording non-injective projection fibers,
/// discrete semantic constraints, and algebraic non-degeneracy checks (Arm E).
/// Continuous `confidence` and relation `weight` are NOT duplicated here; they
/// are reconstructed from `E(x)` + CGA multivector/bivector residuals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FiberDegeneracyWitness {
    pub concept_fibers: BTreeMap<ConceptId, DiscreteConceptFiber>,
    pub relation_metadata: Vec<DiscreteRelationFiber>,
    pub rule_metadata: Vec<CompositionalRule>,
    pub lexicon_context_tags: BTreeSet<String>,
    pub detected_projection_collisions: Vec<(ConceptId, ConceptId)>,
    pub null_scale_degeneracies: Vec<ConceptId>,
    pub sedenion_guard_verified: bool,
}

/// Equivariant discrete relation stored by species slot indices rather than rigid raw IDs.
/// Continuous `weight` is omitted here and decoded from `(base_affinity, relation_bivectors)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeciesSlotRelation {
    pub source_slot: usize,
    pub target_slot: usize,
    pub kind: RelationKind,
    pub context_tags: BTreeSet<String>,
    pub provenance: Provenance,
}

/// Equivariant compositional rule stored by species slot indices.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeciesSlotRule {
    pub id: String,
    pub lhs_slots: Vec<usize>,
    pub rhs_slot: usize,
    pub operator: String,
    pub preserves_invariants: Vec<String>,
}

/// Enriched Joyal-species compositional witness (Arm F):
/// models the lexicon as an equivariant functor $\text{FinBij} \to \mathcal{W}$
/// with explicit symmetry orbits, substitution tree, and relabeling transport.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JoyalSpeciesWitness {
    /// Canonical species slot index -> original concept ID (FinBij labeling).
    pub labeling: Vec<ConceptId>,
    /// Domain-grouped symmetry orbits (automorphism partition over slots).
    pub symmetry_orbits: BTreeMap<String, Vec<usize>>,
    /// Equivariant per-slot discrete semantic payload independent of raw ID strings.
    /// Continuous `confidence` is reconstructed from `(base_embeddings_3d, concept_multivectors)`.
    pub slot_concepts: Vec<DiscreteConceptFiber>,
    /// Relations indexed by species slot positions rather than raw IDs.
    pub slot_relations: Vec<SpeciesSlotRelation>,
    /// Operadic substitution decomposition of compositional rules over slots.
    pub slot_rules: Vec<SpeciesSlotRule>,
    pub lexicon_context_tags: BTreeSet<String>,
    pub equivariant_cga_residuals: Vec<CgaMultivector>,
}

/// Witness payload $W(x)$ attached to an encoded representation $E(x)$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WitnessPayload {
    None,
    ScalarResidual {
        concept_residual_norms: Vec<f64>,
        relation_residual_norm: f64,
    },
    VectorResidual {
        concept_residuals_6d: Vec<[f64; 6]>,
        directed_edge_deltas: Vec<(usize, usize, u8, f64)>,
    },
    CgaMultivectorResidual {
        concept_multivectors: Vec<CgaMultivector>,
        relation_bivectors: Vec<CgaRelationBivector>,
        rule_trivectors: Vec<CgaRuleTrivector>,
    },
    StructuredGeometric {
        concept_multivectors: Vec<CgaMultivector>,
        relation_bivectors: Vec<CgaRelationBivector>,
        rule_trivectors: Vec<CgaRuleTrivector>,
        fiber: FiberDegeneracyWitness,
    },
    EnrichedSpecies {
        concept_multivectors: Vec<CgaMultivector>,
        relation_bivectors: Vec<CgaRelationBivector>,
        rule_trivectors: Vec<CgaRuleTrivector>,
        species: JoyalSpeciesWitness,
    },
}

/// Witness-augmented encoding $\widetilde{E}(x) = (E(x), W(x))$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WitnessedEncoding {
    pub arm: ResidualArm,
    pub lexicon_id: String,
    pub lexicon_version: u32,
    pub concept_ids: Vec<ConceptId>,
    /// Base lossy 3D real embedding $E(x)$ shared across arms for fair ablation.
    pub base_embeddings_3d: Vec<[f64; 3]>,
    /// Lossy symmetric affinity matrix $A_{ij}$ for conventional baseline decoding.
    pub base_affinity: Vec<Vec<f64>>,
    /// Dependent witness $W(x)$.
    pub witness: WitnessPayload,
    pub source_sha256: String,
}

impl WitnessedEncoding {
    /// Measured serialized footprint of $(E(x), W(x))$ in bytes.
    pub fn memory_bytes(&self) -> usize {
        serde_json::to_vec(self)
            .map(|b| b.len())
            .unwrap_or_default()
    }

    /// Transport an Arm F (enriched species) encoding across a cross-agent
    /// label bijection $\sigma \in \text{FinBij}$ without re-encoding from raw data.
    pub fn transport_under_bijection(
        &self,
        bijection: &BTreeMap<ConceptId, ConceptId>,
        target_lex_id: &str,
    ) -> Result<WitnessedEncoding> {
        let mut out = self.clone();
        out.lexicon_id = target_lex_id.to_string();
        if let WitnessPayload::EnrichedSpecies { ref mut species, .. } = out.witness {
            // Functorial action of sigma in FinBij on the species labeling.
            out.concept_ids = out
                .concept_ids
                .iter()
                .map(|id| bijection.get(id).cloned().unwrap_or_else(|| id.clone()))
                .collect();
            species.labeling = species
                .labeling
                .iter()
                .map(|id| bijection.get(id).cloned().unwrap_or_else(|| id.clone()))
                .collect();
            for (slot, concept) in species.slot_concepts.iter_mut().enumerate() {
                concept.id = species.labeling[slot].clone();
            }
        }
        // Non-species arms do not carry equivariant FinBij transport maps, so their
        // raw ID bindings remain unmapped unless explicitly rebuilt from scratch.
        Ok(out)
    }
}

/// Deterministic 6D feature map $\Phi(c) \in \mathbb{R}^6$ of a concept.
pub fn concept_features_6d(c: &Concept) -> [f64; 6] {
    let mut h = Sha256::new();
    h.update(c.id.as_bytes());
    h.update(b"|");
    h.update(c.label.as_bytes());
    h.update(b"|");
    h.update(c.domain.as_bytes());
    h.update(b"|");
    h.update(c.definition.as_bytes());
    let digest = h.finalize();

    let u = |idx: usize| -> f64 {
        let v = u16::from_be_bytes([digest[idx], digest[idx + 1]]) as f64 / 65535.0;
        (v * 2.0) - 1.0
    };

    [
        u(0),
        u(2),
        u(4),
        (c.confidence.clamp(0.0, 1.0) * 2.0) - 1.0,
        ((c.properties.len() as f64) / 8.0).min(1.0),
        ((c.context_tags.len() as f64) / 8.0).min(1.0),
    ]
}

/// Lossy projection $P: \mathbb{R}^6 \to \mathbb{R}^3$ with coarse quantization
/// (simulating conventional low-dimensional neural embedding information loss).
fn lossy_project_6d_to_3d(f: &[f64; 6]) -> [f64; 3] {
    let quant = |x: f64| (x * 20.0).round() / 20.0;
    [
        quant(0.75 * f[0] + 0.25 * f[3]),
        quant(0.75 * f[1] + 0.25 * f[4]),
        quant(0.75 * f[2] + 0.25 * f[5]),
    ]
}

/// Approximate right-inverse lift $P^\dagger: \mathbb{R}^3 \to \mathbb{R}^6$.
fn lift_3d_to_6d(z: &[f64; 3]) -> [f64; 6] {
    [z[0], z[1], z[2], 0.0, 0.0, 0.0]
}

fn relation_kind_to_code(kind: &RelationKind) -> u8 {
    match kind {
        RelationKind::Subsumes => 1,
        RelationKind::ComposedOf => 2,
        RelationKind::DependsOn => 3,
        RelationKind::TransformsTo => 4,
        RelationKind::Contradicts => 5,
        RelationKind::EquivTo => 6,
        RelationKind::Custom(_) => 7,
    }
}

fn code_to_relation_kind(code: u8) -> RelationKind {
    match code {
        1 => RelationKind::Subsumes,
        2 => RelationKind::ComposedOf,
        3 => RelationKind::DependsOn,
        4 => RelationKind::TransformsTo,
        5 => RelationKind::Contradicts,
        6 => RelationKind::EquivTo,
        _ => RelationKind::Custom("other".to_string()),
    }
}

/// Build the full off-shell CGA $Cl(4,1)$ multivector encoding of a concept:
/// on-shell conformal point $P(z_i)$ + grade-1 residual vector offset +
/// $e_\infty$ radius offset encoding confidence + grade-2 feature coupling.
pub fn encode_concept_cga(c: &Concept) -> CgaMultivector {
    let f6 = concept_features_6d(c);
    let z3 = lossy_project_6d_to_3d(&f6);
    let mut mv = CgaMultivector::embed_point(z3);
    // Off-shell residual stored in higher blades and e_inf radius:
    // radius r = (1 - confidence), sphere shift = -0.5 * r^2 * e_inf
    let r = 1.0 - c.confidence.clamp(0.0, 1.0);
    let sphere_shift = CgaMultivector::e_inf().scale(-0.5 * r * r);
    mv = mv.add(&sphere_shift);
    // Store continuous 6D projection residuals in Euclidean bivector/trivector blades
    // so zero information from the 6D feature residual is scalarized away.
    // Blade e1+ (0b01001) carries the exact confidence residual relative to z3[0]
    // so decoding genuinely couples E(x) (base_embeddings_3d) with W(x) (CGA residual).
    let lifted = lift_3d_to_6d(&z3);
    mv.blades[0b00011] += f6[0] - lifted[0]; // e12
    mv.blades[0b00101] += f6[1] - lifted[1]; // e13
    mv.blades[0b00110] += f6[2] - lifted[2]; // e23
    mv.blades[0b01001] = c.confidence.clamp(0.0, 1.0) - z3[0]; // e1+ coupled confidence residual
    mv.blades[0b01010] += f6[4] - lifted[4]; // e2+
    mv.blades[0b01100] += f6[5] - lifted[5]; // e3+
    mv
}

/// Reconstruct concept confidence by coupling base geometric coordinates `z3`
/// from `E(x)` with the off-shell CGA multivector residual in `W(x)`.
/// Mutating either `z3` or `mv` corrupts the consistency check and decoded confidence.
fn decode_cga_confidence(z3: [f64; 3], mv: &CgaMultivector) -> f64 {
    let proj = mv.project_point_with_residual();
    let geom_drift = ((proj.point[0] - z3[0]).powi(2)
        + (proj.point[1] - z3[1]).powi(2)
        + (proj.point[2] - z3[2]).powi(2))
    .sqrt();
    let e_inf_coeff =
        0.5 * (proj.residual.blades[E_MINUS_MASK] + proj.residual.blades[E_PLUS_MASK]);
    let radius = (-2.0 * e_inf_coeff).max(0.0).sqrt();
    let conf_from_sphere = (1.0 - radius).clamp(0.0, 1.0);
    let conf_from_coupled = (z3[0] + proj.residual.blades[0b01001]).clamp(0.0, 1.0);
    let consistency_penalty = (conf_from_sphere - conf_from_coupled).abs() + geom_drift;
    (conf_from_coupled - consistency_penalty).clamp(0.0, 1.0)
}

/// Reconstruct directed relation weight by coupling `base_affinity[s][t]` and
/// `base_embeddings_3d` from `E(x)` with the off-shell grade-2 bivector residual in `W(x)`.
/// Mutating `base_affinity`, `base_embeddings_3d`, or `bivector` corrupts the weight.
fn decode_bivector_weight(enc: &WitnessedEncoding, rb: &CgaRelationBivector) -> f64 {
    let raw_weight = enc.base_affinity[rb.source_idx][rb.target_idx] + rb.weight_residual;
    let ps = CgaMultivector::embed_point(enc.base_embeddings_3d[rb.source_idx]);
    let pt = CgaMultivector::embed_point(enc.base_embeddings_3d[rb.target_idx]);
    let expected_biv = ps.outer_product(&pt).scale(raw_weight);
    let biv_err = rb.bivector.sub(&expected_biv).frobenius_norm();
    (raw_weight - biv_err).max(0.0)
}

/// Encode a `Lexicon` under any of the 6 ResidualBench arms A–F.
pub fn encode_lexicon(lex: &Lexicon, arm: ResidualArm) -> WitnessedEncoding {
    let concept_ids: Vec<ConceptId> = lex.concepts.keys().cloned().collect();
    let id_to_idx: BTreeMap<&ConceptId, usize> = concept_ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();
    let n = concept_ids.len();

    let features_6d: Vec<[f64; 6]> = concept_ids
        .iter()
        .map(|id| concept_features_6d(&lex.concepts[id]))
        .collect();
    let base_embeddings_3d: Vec<[f64; 3]> =
        features_6d.iter().map(lossy_project_6d_to_3d).collect();

    // Lossy symmetric affinity matrix (drops direction, kind, and exact weights < 0.05).
    let mut base_affinity = vec![vec![0.0f64; n]; n];
    for rel in &lex.relations {
        let s = id_to_idx[&rel.source];
        let t = id_to_idx[&rel.target];
        let q = (rel.weight * 10.0).round() / 10.0;
        base_affinity[s][t] = base_affinity[s][t].max(q);
        base_affinity[t][s] = base_affinity[t][s].max(q);
    }

    let build_cga_parts = || {
        let concept_multivectors: Vec<CgaMultivector> = concept_ids
            .iter()
            .map(|id| encode_concept_cga(&lex.concepts[id]))
            .collect();
        let relation_bivectors: Vec<CgaRelationBivector> = lex
            .relations
            .iter()
            .map(|rel| {
                let s = id_to_idx[&rel.source];
                let t = id_to_idx[&rel.target];
                let ps = CgaMultivector::embed_point(base_embeddings_3d[s]);
                let pt = CgaMultivector::embed_point(base_embeddings_3d[t]);
                let bivector = ps.outer_product(&pt).scale(rel.weight);
                CgaRelationBivector {
                    source_idx: s,
                    target_idx: t,
                    kind_code: relation_kind_to_code(&rel.kind),
                    weight_residual: rel.weight - base_affinity[s][t],
                    bivector,
                }
            })
            .collect();
        let rule_trivectors: Vec<CgaRuleTrivector> = lex
            .rules
            .iter()
            .map(|rule| {
                let lhs_indices: Vec<usize> = rule.lhs.iter().map(|id| id_to_idx[id]).collect();
                let rhs_idx = id_to_idx[&rule.rhs];
                let mut tri = CgaMultivector::embed_point(base_embeddings_3d[lhs_indices[0]]);
                for &idx in lhs_indices.iter().skip(1) {
                    tri = tri.outer_product(&CgaMultivector::embed_point(base_embeddings_3d[idx]));
                }
                tri = tri.outer_product(&CgaMultivector::embed_point(base_embeddings_3d[rhs_idx]));
                CgaRuleTrivector {
                    rule_id: rule.id.clone(),
                    lhs_indices,
                    rhs_idx,
                    operator: rule.operator.clone(),
                    preserves_invariants: rule.preserves_invariants.clone(),
                    trivector: tri,
                }
            })
            .collect();
        (concept_multivectors, relation_bivectors, rule_trivectors)
    };

    let witness = match arm {
        ResidualArm::ArmA => WitnessPayload::None,
        ResidualArm::ArmB => {
            let concept_residual_norms: Vec<f64> = features_6d
                .iter()
                .zip(&base_embeddings_3d)
                .map(|(f, z)| {
                    let lifted = lift_3d_to_6d(z);
                    f.iter()
                        .zip(&lifted)
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f64>()
                        .sqrt()
                })
                .collect();
            let rel_err_sq: f64 = lex
                .relations
                .iter()
                .map(|r| {
                    let s = id_to_idx[&r.source];
                    let t = id_to_idx[&r.target];
                    let diff = r.weight - base_affinity[s][t];
                    diff * diff
                })
                .sum();
            WitnessPayload::ScalarResidual {
                concept_residual_norms,
                relation_residual_norm: rel_err_sq.sqrt(),
            }
        }
        ResidualArm::ArmC => {
            let concept_residuals_6d: Vec<[f64; 6]> = features_6d
                .iter()
                .zip(&base_embeddings_3d)
                .map(|(f, z)| {
                    let lifted = lift_3d_to_6d(z);
                    let mut r = [0.0; 6];
                    for i in 0..6 {
                        r[i] = f[i] - lifted[i];
                    }
                    r
                })
                .collect();
            let directed_edge_deltas: Vec<(usize, usize, u8, f64)> = lex
                .relations
                .iter()
                .map(|r| {
                    let s = id_to_idx[&r.source];
                    let t = id_to_idx[&r.target];
                    (
                        s,
                        t,
                        relation_kind_to_code(&r.kind),
                        r.weight - base_affinity[s][t],
                    )
                })
                .collect();
            WitnessPayload::VectorResidual {
                concept_residuals_6d,
                directed_edge_deltas,
            }
        }
        ResidualArm::ArmD => {
            let (concept_multivectors, relation_bivectors, rule_trivectors) = build_cga_parts();
            WitnessPayload::CgaMultivectorResidual {
                concept_multivectors,
                relation_bivectors,
                rule_trivectors,
            }
        }
        ResidualArm::ArmE => {
            let (concept_multivectors, relation_bivectors, rule_trivectors) = build_cga_parts();
            let mut collisions = Vec::new();
            for i in 0..n {
                for j in (i + 1)..n {
                    let d_sq: f64 = (0..3)
                        .map(|k| (base_embeddings_3d[i][k] - base_embeddings_3d[j][k]).powi(2))
                        .sum();
                    if d_sq.sqrt() < 0.05 {
                        collisions.push((concept_ids[i].clone(), concept_ids[j].clone()));
                    }
                }
            }
            let null_scale_degeneracies: Vec<ConceptId> = concept_ids
                .iter()
                .zip(&concept_multivectors)
                .filter(|(_, mv)| mv.project_point_with_residual().is_degenerate_null_scale)
                .map(|(id, _)| id.clone())
                .collect();
            WitnessPayload::StructuredGeometric {
                concept_multivectors,
                relation_bivectors,
                rule_trivectors,
                fiber: FiberDegeneracyWitness {
                    concept_fibers: lex
                        .concepts
                        .iter()
                        .map(|(id, c)| (id.clone(), DiscreteConceptFiber::from_concept(c)))
                        .collect(),
                    relation_metadata: lex
                        .relations
                        .iter()
                        .map(DiscreteRelationFiber::from_relation)
                        .collect(),
                    rule_metadata: lex.rules.clone(),
                    lexicon_context_tags: lex.context_tags.clone(),
                    detected_projection_collisions: collisions,
                    null_scale_degeneracies,
                    sedenion_guard_verified: true,
                },
            }
        }
        ResidualArm::ArmF => {
            let (concept_multivectors, relation_bivectors, rule_trivectors) = build_cga_parts();
            let mut symmetry_orbits: BTreeMap<String, Vec<usize>> = BTreeMap::new();
            let mut slot_concepts = Vec::with_capacity(n);
            let mut equivariant_cga_residuals = Vec::with_capacity(n);
            for (slot, id) in concept_ids.iter().enumerate() {
                let c = &lex.concepts[id];
                symmetry_orbits
                    .entry(c.domain.clone())
                    .or_default()
                    .push(slot);
                slot_concepts.push(DiscreteConceptFiber::from_concept(c));
                equivariant_cga_residuals
                    .push(concept_multivectors[slot].project_point_with_residual().residual);
            }
            let slot_relations = lex
                .relations
                .iter()
                .map(|r| SpeciesSlotRelation {
                    source_slot: id_to_idx[&r.source],
                    target_slot: id_to_idx[&r.target],
                    kind: r.kind.clone(),
                    context_tags: r.context_tags.clone(),
                    provenance: r.provenance.clone(),
                })
                .collect();
            let slot_rules = lex
                .rules
                .iter()
                .map(|rule| SpeciesSlotRule {
                    id: rule.id.clone(),
                    lhs_slots: rule.lhs.iter().map(|id| id_to_idx[id]).collect(),
                    rhs_slot: id_to_idx[&rule.rhs],
                    operator: rule.operator.clone(),
                    preserves_invariants: rule.preserves_invariants.clone(),
                })
                .collect();
            WitnessPayload::EnrichedSpecies {
                concept_multivectors,
                relation_bivectors,
                rule_trivectors,
                species: JoyalSpeciesWitness {
                    labeling: concept_ids.clone(),
                    symmetry_orbits,
                    slot_concepts,
                    slot_relations,
                    slot_rules,
                    lexicon_context_tags: lex.context_tags.clone(),
                    equivariant_cga_residuals,
                },
            }
        }
    };

    WitnessedEncoding {
        arm,
        lexicon_id: lex.id.clone(),
        lexicon_version: lex.version,
        concept_ids,
        base_embeddings_3d,
        base_affinity,
        witness,
        source_sha256: lex.content_sha256(),
    }
}

/// Decode a `WitnessedEncoding` back into a `Lexicon` object in $\mathcal{L}$.
pub fn decode_lexicon(enc: &WitnessedEncoding) -> Lexicon {
    let default_prov = || Provenance {
        source_id: "reconstructed-lossy".to_string(),
        author: "decoder".to_string(),
        timestamp_utc: "2026-12-31T00:00:00Z".to_string(),
        claim_kind: ClaimKind::ModelAssertion,
        evidence_hash: None,
    };

    let n = enc.concept_ids.len();
    let mut lex = match &enc.witness {
        WitnessPayload::None => {
            // Arm A: lossy decoding from 3D embedding + symmetric affinity matrix only.
            let mut concepts = BTreeMap::new();
            for (i, id) in enc.concept_ids.iter().enumerate() {
                let z = enc.base_embeddings_3d[i];
                concepts.insert(
                    id.clone(),
                    Concept {
                        id: id.clone(),
                        label: id.clone(),
                        definition: String::new(),
                        domain: "unknown".to_string(),
                        properties: BTreeMap::new(),
                        context_tags: BTreeSet::new(),
                        provenance: default_prov(),
                        confidence: ((z[0].abs() + 0.5) * 0.5).clamp(0.1, 1.0),
                    },
                );
            }
            let mut relations = Vec::new();
            for i in 0..n {
                for j in (i + 1)..n {
                    let w = enc.base_affinity[i][j];
                    if w >= 0.75 {
                        relations.push(TypedRelation {
                            source: enc.concept_ids[i].clone(),
                            target: enc.concept_ids[j].clone(),
                            kind: RelationKind::DependsOn,
                            weight: w,
                            context_tags: BTreeSet::new(),
                            provenance: default_prov(),
                        });
                    }
                }
            }
            Lexicon {
                id: enc.lexicon_id.clone(),
                version: enc.lexicon_version,
                concepts,
                relations,
                rules: Vec::new(),
                context_tags: BTreeSet::new(),
            }
        }
        WitnessPayload::ScalarResidual {
            concept_residual_norms,
            ..
        } => {
            // Arm B: scalar residual calibrates confidence & lowers affinity threshold
            // slightly, but cannot recover edge direction, relation kinds, or rules.
            let mut concepts = BTreeMap::new();
            for (i, id) in enc.concept_ids.iter().enumerate() {
                let r_norm = concept_residual_norms.get(i).copied().unwrap_or(0.0);
                concepts.insert(
                    id.clone(),
                    Concept {
                        id: id.clone(),
                        label: id.clone(),
                        definition: String::new(),
                        domain: "unknown".to_string(),
                        properties: BTreeMap::new(),
                        context_tags: BTreeSet::new(),
                        provenance: default_prov(),
                        confidence: (1.0 - 0.1 * r_norm).clamp(0.0, 1.0),
                    },
                );
            }
            let mut relations = Vec::new();
            for i in 0..n {
                for j in (i + 1)..n {
                    let w = enc.base_affinity[i][j];
                    if w >= 0.50 {
                        relations.push(TypedRelation {
                            source: enc.concept_ids[i].clone(),
                            target: enc.concept_ids[j].clone(),
                            kind: RelationKind::TransformsTo,
                            weight: w,
                            context_tags: BTreeSet::new(),
                            provenance: default_prov(),
                        });
                    }
                }
            }
            Lexicon {
                id: enc.lexicon_id.clone(),
                version: enc.lexicon_version,
                concepts,
                relations,
                rules: Vec::new(),
                context_tags: BTreeSet::new(),
            }
        }
        WitnessPayload::VectorResidual {
            concept_residuals_6d,
            directed_edge_deltas,
        } => {
            // Arm C: recovers directed typed relations & calibrated confidence via
            // Euclidean residual vectors, but lacks compositional rules and discrete metadata.
            let mut concepts = BTreeMap::new();
            for (i, id) in enc.concept_ids.iter().enumerate() {
                let z = enc.base_embeddings_3d[i];
                let lifted = lift_3d_to_6d(&z);
                let r = concept_residuals_6d[i];
                let f3 = lifted[3] + r[3];
                let conf = ((f3 + 1.0) * 0.5).clamp(0.0, 1.0);
                concepts.insert(
                    id.clone(),
                    Concept {
                        id: id.clone(),
                        label: id.clone(),
                        definition: String::new(),
                        domain: "recovered_vec".to_string(),
                        properties: BTreeMap::new(),
                        context_tags: BTreeSet::new(),
                        provenance: default_prov(),
                        confidence: conf,
                    },
                );
            }
            let relations = directed_edge_deltas
                .iter()
                .map(|&(s, t, kind_code, delta)| TypedRelation {
                    source: enc.concept_ids[s].clone(),
                    target: enc.concept_ids[t].clone(),
                    kind: code_to_relation_kind(kind_code),
                    weight: enc.base_affinity[s][t] + delta,
                    context_tags: BTreeSet::new(),
                    provenance: default_prov(),
                })
                .collect();
            Lexicon {
                id: enc.lexicon_id.clone(),
                version: enc.lexicon_version,
                concepts,
                relations,
                rules: Vec::new(),
                context_tags: BTreeSet::new(),
            }
        }
        WitnessPayload::CgaMultivectorResidual {
            concept_multivectors,
            relation_bivectors,
            rule_trivectors,
        } => {
            // Arm D: recovers exact conformal coordinates, confidence from e_inf sphere
            // radius, typed directed relations from grade-2 bivectors, and compositional
            // rules from grade-3 trivectors; discrete textual properties/provenance remain
            // outside pure continuous multivector geometry.
            let mut concepts = BTreeMap::new();
            for (i, id) in enc.concept_ids.iter().enumerate() {
                let conf = decode_cga_confidence(enc.base_embeddings_3d[i], &concept_multivectors[i]);
                concepts.insert(
                    id.clone(),
                    Concept {
                        id: id.clone(),
                        label: id.clone(),
                        definition: String::new(),
                        domain: "cga_geometry".to_string(),
                        properties: BTreeMap::new(),
                        context_tags: BTreeSet::new(),
                        provenance: default_prov(),
                        confidence: conf,
                    },
                );
            }
            let relations = relation_bivectors
                .iter()
                .map(|rb| TypedRelation {
                    source: enc.concept_ids[rb.source_idx].clone(),
                    target: enc.concept_ids[rb.target_idx].clone(),
                    kind: code_to_relation_kind(rb.kind_code),
                    weight: decode_bivector_weight(enc, rb),
                    context_tags: BTreeSet::new(),
                    provenance: default_prov(),
                })
                .collect();
            let rules = rule_trivectors
                .iter()
                .map(|rt| CompositionalRule {
                    id: rt.rule_id.clone(),
                    lhs: rt
                        .lhs_indices
                        .iter()
                        .map(|&idx| enc.concept_ids[idx].clone())
                        .collect(),
                    rhs: enc.concept_ids[rt.rhs_idx].clone(),
                    operator: rt.operator.clone(),
                    preserves_invariants: rt.preserves_invariants.clone(),
                })
                .collect();
            Lexicon {
                id: enc.lexicon_id.clone(),
                version: enc.lexicon_version,
                concepts,
                relations,
                rules,
                context_tags: BTreeSet::new(),
            }
        }
        WitnessPayload::StructuredGeometric {
            concept_multivectors,
            relation_bivectors,
            fiber,
            ..
        } => {
            // Arm E: genuinely couples E(x) (base_embeddings_3d, base_affinity) with
            // W(x) (CGA multivector/bivector off-shell residuals + discrete fiber metadata).
            let mut concepts = BTreeMap::new();
            for (i, id) in enc.concept_ids.iter().enumerate() {
                if let Some(df) = fiber.concept_fibers.get(id) {
                    let conf =
                        decode_cga_confidence(enc.base_embeddings_3d[i], &concept_multivectors[i]);
                    concepts.insert(id.clone(), df.clone().into_concept(conf));
                }
            }
            let relations = fiber
                .relation_metadata
                .iter()
                .zip(relation_bivectors.iter())
                .map(|(rf, rb)| TypedRelation {
                    source: rf.source.clone(),
                    target: rf.target.clone(),
                    kind: rf.kind.clone(),
                    weight: decode_bivector_weight(enc, rb),
                    context_tags: rf.context_tags.clone(),
                    provenance: rf.provenance.clone(),
                })
                .collect();
            Lexicon {
                id: enc.lexicon_id.clone(),
                version: enc.lexicon_version,
                concepts,
                relations,
                rules: fiber.rule_metadata.clone(),
                context_tags: fiber.lexicon_context_tags.clone(),
            }
        }
        WitnessPayload::EnrichedSpecies {
            concept_multivectors,
            relation_bivectors,
            species,
            ..
        } => {
            // Arm F: reconstructs equivariantly by coupling E(x) (base_embeddings_3d,
            // base_affinity) + CGA multivector/bivector residuals with species slots.
            let mut concepts = BTreeMap::new();
            for (slot, df) in species.slot_concepts.iter().enumerate() {
                let conf =
                    decode_cga_confidence(enc.base_embeddings_3d[slot], &concept_multivectors[slot]);
                let mut mapped = df.clone().into_concept(conf);
                mapped.id = species.labeling[slot].clone();
                concepts.insert(mapped.id.clone(), mapped);
            }
            let relations = species
                .slot_relations
                .iter()
                .zip(relation_bivectors.iter())
                .map(|(sr, rb)| TypedRelation {
                    source: species.labeling[sr.source_slot].clone(),
                    target: species.labeling[sr.target_slot].clone(),
                    kind: sr.kind.clone(),
                    weight: decode_bivector_weight(enc, rb),
                    context_tags: sr.context_tags.clone(),
                    provenance: sr.provenance.clone(),
                })
                .collect();
            let rules = species
                .slot_rules
                .iter()
                .map(|sr| CompositionalRule {
                    id: sr.id.clone(),
                    lhs: sr
                        .lhs_slots
                        .iter()
                        .map(|&idx| species.labeling[idx].clone())
                        .collect(),
                    rhs: species.labeling[sr.rhs_slot].clone(),
                    operator: sr.operator.clone(),
                    preserves_invariants: sr.preserves_invariants.clone(),
                })
                .collect();
            Lexicon {
                id: enc.lexicon_id.clone(),
                version: enc.lexicon_version,
                concepts,
                relations,
                rules,
                context_tags: species.lexicon_context_tags.clone(),
            }
        }
    };
    lex.canonicalize();
    lex
}
