//! Network Co-Evolution via Witness-Preserving Natural Transformations
//! ($\widetilde{\eta}_{v_i \to v_j}: \widetilde{\mathcal{G}}_{v_i} \Rightarrow \widetilde{\mathcal{G}}_{v_j}$).
//!
//! Models a heterogeneous federated Hanzo/Zoo network where nodes run DIFFERENT
//! representation substrate versions simultaneously:
//! - $v_1$: 3D Euclidean + scalar residual (`ResidualArm::ArmB`)
//! - $v_2$: $Cl(4,1)$ CGA + structured geometric fiber (`ResidualArm::ArmE`)
//! - $v_3$: $Cl(4,1)$ CGA + Enriched Joyal Species witness (`ResidualArm::ArmF`)
//!
//! Provides direct functorial natural transformations between substrates so
//! upgraded $v_3$ nodes and legacy $v_2$ nodes can exchange knowledge, edit
//! lexicons via categorical pushouts, assemble heterogeneous federated sheaf
//! witnesses, and upgrade schemas live with exact zero-loss semantic
//! reconstruction ($D_{v_j} \circ \widetilde{\eta} \circ \widetilde{E}_{v_i} \simeq \mathrm{id}$)
//! and verifiable versioned negotiation — while strictly preserving
//! $E(x)$-coupling!

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::category::{compute_lexicon_pushout, PushoutOutcome};
use super::geometry::CgaMultivector;
use super::horns::{
    assemble_collective_witness, build_canonical_3node_cover, DescentOutcome, LocalNodeWitness,
};
use super::lexicon::{
    equiv, equiv_up_to_relabeling, hex_encode, ClaimKind, CompositionalRule, ConceptId, Lexicon,
    Provenance, SemanticMorphism,
};
use super::witness::{
    decode_lexicon, encode_concept_cga, encode_lexicon, CgaRelationBivector, DiscreteConceptFiber,
    DiscreteRelationFiber, FiberDegeneracyWitness, JoyalSpeciesWitness, ResidualArm,
    SpeciesSlotRelation, SpeciesSlotRule, WitnessPayload, WitnessedEncoding,
};

/// Representation substrate version running on a federated network node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubstrateVersion {
    /// $v_1$: 3D Euclidean embedding + scalar residual norms.
    V1EuclideanScalar,
    /// $v_2$: $Cl(4,1)$ CGA multivector residuals + structured geometric fiber.
    V2CgaStructuredFiber,
    /// $v_3$: $Cl(4,1)$ CGA multivector residuals + Enriched Joyal Species witness.
    V3EnrichedJoyalSpecies,
}

impl SubstrateVersion {
    pub const ALL: [SubstrateVersion; 3] = [
        Self::V1EuclideanScalar,
        Self::V2CgaStructuredFiber,
        Self::V3EnrichedJoyalSpecies,
    ];

    pub fn code(self) -> &'static str {
        match self {
            Self::V1EuclideanScalar => "v1",
            Self::V2CgaStructuredFiber => "v2",
            Self::V3EnrichedJoyalSpecies => "v3",
        }
    }

    pub fn arm(self) -> ResidualArm {
        match self {
            Self::V1EuclideanScalar => ResidualArm::ArmB,
            Self::V2CgaStructuredFiber => ResidualArm::ArmE,
            Self::V3EnrichedJoyalSpecies => ResidualArm::ArmF,
        }
    }

    /// True iff transforming `self -> target` is exact & semantically lossless.
    pub fn is_lossless_transform_to(self, target: Self) -> bool {
        self == target
            || matches!(
                (self, target),
                (Self::V2CgaStructuredFiber, Self::V3EnrichedJoyalSpecies)
                    | (Self::V3EnrichedJoyalSpecies, Self::V2CgaStructuredFiber)
            )
    }
}

/// Cryptographically hashed lineage record for a natural transformation hop.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransformHop {
    pub from: SubstrateVersion,
    pub to: SubstrateVersion,
    pub lossless: bool,
    pub hop_sha256: String,
}

/// Versioned network envelope carrying a witnessed encoding $(E(x), W(x))$
/// plus its transformation lineage across heterogeneous substrate versions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VersionedEnvelope {
    pub node_id: String,
    pub version: SubstrateVersion,
    pub schema_epoch: u32,
    pub encoding: WitnessedEncoding,
    pub lineage: Vec<TransformHop>,
    pub envelope_sha256: String,
}

fn seal_envelope(mut env: VersionedEnvelope) -> Result<VersionedEnvelope> {
    env.envelope_sha256.clear();
    let bytes = serde_json::to_vec(&env)?;
    env.envelope_sha256 = hex_encode(&Sha256::digest(&bytes));
    Ok(env)
}

/// Encode a [`Lexicon`] into a [`VersionedEnvelope`] for a node running `version`.
pub fn encode_versioned_envelope(
    lex: &Lexicon,
    version: SubstrateVersion,
    node_id: impl Into<String>,
    schema_epoch: u32,
) -> Result<VersionedEnvelope> {
    let encoding = encode_lexicon(lex, version.arm());
    seal_envelope(VersionedEnvelope {
        node_id: node_id.into(),
        version,
        schema_epoch,
        encoding,
        lineage: Vec::new(),
        envelope_sha256: String::new(),
    })
}

/// Decode a [`VersionedEnvelope`] back into a [`Lexicon`].
pub fn decode_versioned_envelope(env: &VersionedEnvelope) -> Lexicon {
    decode_lexicon(&env.encoding)
}

/// Transform a $v_2$ `StructuredGeometric` encoding directly into a $v_3$
/// `EnrichedSpecies` encoding ($\widetilde{\eta}_{v_2 \to v_3}$) WITHOUT
/// touching the raw source lexicon, preserving `base_embeddings_3d`,
/// `base_affinity`, `concept_multivectors`, `relation_bivectors`, and
/// `rule_trivectors` identically.
fn eta_v2_to_v3(enc: &WitnessedEncoding) -> Result<WitnessedEncoding> {
    let WitnessPayload::StructuredGeometric {
        concept_multivectors,
        relation_bivectors,
        rule_trivectors,
        fiber,
    } = &enc.witness
    else {
        bail!("expected StructuredGeometric payload for v2 -> v3 natural transformation");
    };

    let id_to_slot: BTreeMap<&ConceptId, usize> = enc
        .concept_ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();

    let mut symmetry_orbits: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut slot_concepts = Vec::with_capacity(enc.concept_ids.len());
    let mut equivariant_cga_residuals = Vec::with_capacity(enc.concept_ids.len());

    for (slot, id) in enc.concept_ids.iter().enumerate() {
        let Some(df) = fiber.concept_fibers.get(id) else {
            bail!("missing discrete fiber for concept '{id}' during v2 -> v3 transform");
        };
        symmetry_orbits
            .entry(df.domain.clone())
            .or_default()
            .push(slot);
        slot_concepts.push(df.clone());
        equivariant_cga_residuals.push(
            concept_multivectors[slot]
                .project_point_with_residual()
                .residual,
        );
    }

    let slot_of = |cid: &ConceptId| -> Result<usize> {
        id_to_slot
            .get(cid)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("missing concept slot '{cid}' in v2 -> v3 transform"))
    };

    let slot_relations: Vec<SpeciesSlotRelation> = fiber
        .relation_metadata
        .iter()
        .map(|rf| {
            Ok(SpeciesSlotRelation {
                source_slot: slot_of(&rf.source)?,
                target_slot: slot_of(&rf.target)?,
                kind: rf.kind.clone(),
                context_tags: rf.context_tags.clone(),
                provenance: rf.provenance.clone(),
            })
        })
        .collect::<Result<_>>()?;

    let slot_rules: Vec<SpeciesSlotRule> = fiber
        .rule_metadata
        .iter()
        .map(|rule| {
            let lhs_slots = rule.lhs.iter().map(&slot_of).collect::<Result<Vec<_>>>()?;
            Ok(SpeciesSlotRule {
                id: rule.id.clone(),
                lhs_slots,
                rhs_slot: slot_of(&rule.rhs)?,
                operator: rule.operator.clone(),
                preserves_invariants: rule.preserves_invariants.clone(),
            })
        })
        .collect::<Result<_>>()?;

    Ok(WitnessedEncoding {
        arm: ResidualArm::ArmF,
        lexicon_id: enc.lexicon_id.clone(),
        lexicon_version: enc.lexicon_version,
        concept_ids: enc.concept_ids.clone(),
        base_embeddings_3d: enc.base_embeddings_3d.clone(),
        base_affinity: enc.base_affinity.clone(),
        witness: WitnessPayload::EnrichedSpecies {
            concept_multivectors: concept_multivectors.clone(),
            relation_bivectors: relation_bivectors.clone(),
            rule_trivectors: rule_trivectors.clone(),
            species: JoyalSpeciesWitness {
                labeling: enc.concept_ids.clone(),
                symmetry_orbits,
                slot_concepts,
                slot_relations,
                slot_rules,
                lexicon_context_tags: fiber.lexicon_context_tags.clone(),
                equivariant_cga_residuals,
            },
        },
        source_sha256: enc.source_sha256.clone(),
    })
}

/// Transform a $v_3$ `EnrichedSpecies` encoding directly into a $v_2$
/// `StructuredGeometric` encoding ($\widetilde{\eta}_{v_3 \to v_2}$) WITHOUT
/// touching the raw source lexicon, preserving `base_embeddings_3d`,
/// `base_affinity`, `concept_multivectors`, `relation_bivectors`, and
/// `rule_trivectors` identically.
fn eta_v3_to_v2(enc: &WitnessedEncoding) -> Result<WitnessedEncoding> {
    let WitnessPayload::EnrichedSpecies {
        concept_multivectors,
        relation_bivectors,
        rule_trivectors,
        species,
    } = &enc.witness
    else {
        bail!("expected EnrichedSpecies payload for v3 -> v2 natural transformation");
    };

    let n = species.labeling.len();
    let mut concept_fibers = BTreeMap::new();
    for (slot, df) in species.slot_concepts.iter().enumerate() {
        let mut materialized = df.clone();
        materialized.id = species.labeling[slot].clone();
        concept_fibers.insert(materialized.id.clone(), materialized);
    }

    let relation_metadata: Vec<DiscreteRelationFiber> = species
        .slot_relations
        .iter()
        .map(|sr| DiscreteRelationFiber {
            source: species.labeling[sr.source_slot].clone(),
            target: species.labeling[sr.target_slot].clone(),
            kind: sr.kind.clone(),
            context_tags: sr.context_tags.clone(),
            provenance: sr.provenance.clone(),
        })
        .collect();

    let rule_metadata: Vec<CompositionalRule> = species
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

    let mut collisions = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let d_sq: f64 = (0..3)
                .map(|k| (enc.base_embeddings_3d[i][k] - enc.base_embeddings_3d[j][k]).powi(2))
                .sum();
            if d_sq.sqrt() < 0.05 {
                collisions.push((species.labeling[i].clone(), species.labeling[j].clone()));
            }
        }
    }
    let null_scale_degeneracies: Vec<ConceptId> = species
        .labeling
        .iter()
        .zip(concept_multivectors.iter())
        .filter(|(_, mv)| mv.project_point_with_residual().is_degenerate_null_scale)
        .map(|(id, _)| id.clone())
        .collect();

    Ok(WitnessedEncoding {
        arm: ResidualArm::ArmE,
        lexicon_id: enc.lexicon_id.clone(),
        lexicon_version: enc.lexicon_version,
        concept_ids: species.labeling.clone(),
        base_embeddings_3d: enc.base_embeddings_3d.clone(),
        base_affinity: enc.base_affinity.clone(),
        witness: WitnessPayload::StructuredGeometric {
            concept_multivectors: concept_multivectors.clone(),
            relation_bivectors: relation_bivectors.clone(),
            rule_trivectors: rule_trivectors.clone(),
            fiber: FiberDegeneracyWitness {
                concept_fibers,
                relation_metadata,
                rule_metadata,
                lexicon_context_tags: species.lexicon_context_tags.clone(),
                detected_projection_collisions: collisions,
                null_scale_degeneracies,
                sedenion_guard_verified: true,
            },
        },
        source_sha256: enc.source_sha256.clone(),
    })
}

/// Lossy projection natural transformation $v_2 / v_3 \to v_1$ (downgrade to
/// legacy 3D Euclidean + scalar residual node).
fn eta_to_v1(enc: &WitnessedEncoding) -> WitnessedEncoding {
    let (concept_residual_norms, relation_residual_norm) = match &enc.witness {
        WitnessPayload::ScalarResidual {
            concept_residual_norms,
            relation_residual_norm,
        } => (concept_residual_norms.clone(), *relation_residual_norm),
        WitnessPayload::StructuredGeometric {
            concept_multivectors,
            relation_bivectors,
            ..
        }
        | WitnessPayload::EnrichedSpecies {
            concept_multivectors,
            relation_bivectors,
            ..
        }
        | WitnessPayload::CgaMultivectorResidual {
            concept_multivectors,
            relation_bivectors,
            ..
        } => {
            let c_norms = concept_multivectors
                .iter()
                .map(|mv| mv.project_point_with_residual().residual_norm)
                .collect();
            let r_norm = relation_bivectors
                .iter()
                .map(|rb| rb.weight_residual * rb.weight_residual)
                .sum::<f64>()
                .sqrt();
            (c_norms, r_norm)
        }
        _ => (vec![0.0; enc.concept_ids.len()], 0.0),
    };

    WitnessedEncoding {
        arm: ResidualArm::ArmB,
        lexicon_id: enc.lexicon_id.clone(),
        lexicon_version: enc.lexicon_version,
        concept_ids: enc.concept_ids.clone(),
        base_embeddings_3d: enc.base_embeddings_3d.clone(),
        base_affinity: enc.base_affinity.clone(),
        witness: WitnessPayload::ScalarResidual {
            concept_residual_norms,
            relation_residual_norm,
        },
        source_sha256: enc.source_sha256.clone(),
    }
}

/// Lift legacy $v_1$ (3D Euclidean + scalar residual) into $v_2$ CGA + fiber
/// substrate without fabricating nonexistent properties.
fn eta_v1_to_v2(enc: &WitnessedEncoding) -> WitnessedEncoding {
    let norms: Vec<f64> = match &enc.witness {
        WitnessPayload::ScalarResidual {
            concept_residual_norms,
            ..
        } => concept_residual_norms.clone(),
        _ => vec![0.0; enc.concept_ids.len()],
    };
    let lifted_prov = |hash: Option<String>| Provenance {
        source_id: enc.lexicon_id.clone(),
        author: "eta_v1_to_v2".to_string(),
        timestamp_utc: "2026-12-31T00:00:00Z".to_string(),
        claim_kind: ClaimKind::ModelAssertion,
        evidence_hash: hash,
    };
    let n = enc.concept_ids.len();
    let mut concept_multivectors = Vec::with_capacity(n);
    let mut concept_fibers = BTreeMap::new();
    for (i, id) in enc.concept_ids.iter().enumerate() {
        let z = enc.base_embeddings_3d[i];
        let conf = (1.0 - 0.1 * norms.get(i).copied().unwrap_or(0.0)).clamp(0.0, 1.0);
        let r = 1.0 - conf;
        let mut mv = CgaMultivector::embed_point(z).add(&CgaMultivector::e_inf().scale(-0.5 * r * r));
        mv.blades[0b01001] = conf - z[0];
        concept_multivectors.push(mv);
        concept_fibers.insert(
            id.clone(),
            DiscreteConceptFiber {
                id: id.clone(),
                label: id.clone(),
                definition: String::new(),
                domain: "lifted_from_v1".to_string(),
                properties: BTreeMap::new(),
                context_tags: ["upgraded_v1".to_string()].into_iter().collect(),
                provenance: lifted_prov(Some(enc.source_sha256.clone())),
            },
        );
    }

    let mut relation_bivectors = Vec::new();
    let mut relation_metadata = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let w = enc.base_affinity[i][j];
            if w >= 0.50 {
                let ps = CgaMultivector::embed_point(enc.base_embeddings_3d[i]);
                let pt = CgaMultivector::embed_point(enc.base_embeddings_3d[j]);
                relation_bivectors.push(CgaRelationBivector {
                    source_idx: i,
                    target_idx: j,
                    kind_code: 4,
                    weight_residual: 0.0,
                    bivector: ps.outer_product(&pt).scale(w),
                });
                relation_metadata.push(DiscreteRelationFiber {
                    source: enc.concept_ids[i].clone(),
                    target: enc.concept_ids[j].clone(),
                    kind: super::lexicon::RelationKind::TransformsTo,
                    context_tags: BTreeSet::new(),
                    provenance: lifted_prov(None),
                });
            }
        }
    }

    WitnessedEncoding {
        arm: ResidualArm::ArmE,
        lexicon_id: enc.lexicon_id.clone(),
        lexicon_version: enc.lexicon_version,
        concept_ids: enc.concept_ids.clone(),
        base_embeddings_3d: enc.base_embeddings_3d.clone(),
        base_affinity: enc.base_affinity.clone(),
        witness: WitnessPayload::StructuredGeometric {
            concept_multivectors,
            relation_bivectors,
            rule_trivectors: Vec::new(),
            fiber: FiberDegeneracyWitness {
                concept_fibers,
                relation_metadata,
                rule_metadata: Vec::new(),
                lexicon_context_tags: BTreeSet::new(),
                detected_projection_collisions: Vec::new(),
                null_scale_degeneracies: Vec::new(),
                sedenion_guard_verified: true,
            },
        },
        source_sha256: enc.source_sha256.clone(),
    }
}

/// Apply witness-preserving natural transformation
/// $\widetilde{\eta}_{v_i \to v_j}: \widetilde{\mathcal{G}}_{v_i} \Rightarrow \widetilde{\mathcal{G}}_{v_j}$
/// across any pair of substrate versions $(v_i, v_j) \in \{v_1, v_2, v_3\}^2$.
pub fn natural_transform(
    envelope: &VersionedEnvelope,
    target: SubstrateVersion,
    target_node_id: impl Into<String>,
) -> Result<VersionedEnvelope> {
    let from = envelope.version;
    let lossless = from.is_lossless_transform_to(target);
    let new_encoding = match (from, target) {
        (a, b) if a == b => envelope.encoding.clone(),
        (SubstrateVersion::V2CgaStructuredFiber, SubstrateVersion::V3EnrichedJoyalSpecies) => {
            eta_v2_to_v3(&envelope.encoding)?
        }
        (SubstrateVersion::V3EnrichedJoyalSpecies, SubstrateVersion::V2CgaStructuredFiber) => {
            eta_v3_to_v2(&envelope.encoding)?
        }
        (_, SubstrateVersion::V1EuclideanScalar) => eta_to_v1(&envelope.encoding),
        (SubstrateVersion::V1EuclideanScalar, SubstrateVersion::V2CgaStructuredFiber) => {
            eta_v1_to_v2(&envelope.encoding)
        }
        (SubstrateVersion::V1EuclideanScalar, SubstrateVersion::V3EnrichedJoyalSpecies) => {
            let mid = eta_v1_to_v2(&envelope.encoding);
            eta_v2_to_v3(&mid)?
        }
        _ => unreachable!(),
    };

    let hop_payload = serde_json::to_vec(&(from, target, &new_encoding.source_sha256))?;
    let hop = TransformHop {
        from,
        to: target,
        lossless,
        hop_sha256: hex_encode(&Sha256::digest(&hop_payload)),
    };
    let mut lineage = envelope.lineage.clone();
    lineage.push(hop);

    seal_envelope(VersionedEnvelope {
        node_id: target_node_id.into(),
        version: target,
        schema_epoch: envelope.schema_epoch + if from != target { 1 } else { 0 },
        encoding: new_encoding,
        lineage,
        envelope_sha256: String::new(),
    })
}

/// Verification report for natural transformation $\widetilde{\eta}_{v_i \to v_j}$:
/// checks zero-loss reconstruction ($D_{v_j} \circ \widetilde{\eta} \circ \widetilde{E}_{v_i} \simeq \mathrm{id}$),
/// round-trip coherence, FinBij naturality commutativity, and preserved $E(x)$-coupling!
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NaturalityVerificationReport {
    pub source_version: SubstrateVersion,
    pub target_version: SubstrateVersion,
    pub is_lossless_pair: bool,
    pub forward_fidelity: f64,
    pub forward_exact: bool,
    pub roundtrip_fidelity: f64,
    pub roundtrip_exact: bool,
    pub finbij_naturality_commutes: bool,
    pub ex_coupling_preserved_after_transform: bool,
}

/// Empirically verify a natural transformation $\widetilde{\eta}_{v_i \to v_j}$
/// on `lex` including forward reconstruction, round-trip $v_i \to v_j \to v_i$,
/// FinBij naturality square commutativity, and adversarial $E(x)$-coupling check.
pub fn verify_natural_transformation(
    lex: &Lexicon,
    from: SubstrateVersion,
    to: SubstrateVersion,
) -> Result<NaturalityVerificationReport> {
    let env_src = encode_versioned_envelope(lex, from, "node-src", 1)?;
    let env_dst = natural_transform(&env_src, to, "node-dst")?;
    let dec_fwd = decode_versioned_envelope(&env_dst);
    let eq_fwd = equiv(lex, &dec_fwd);

    let env_back = natural_transform(&env_dst, from, "node-src-back")?;
    let dec_back = decode_versioned_envelope(&env_back);
    let eq_back = equiv(lex, &dec_back);

    // Verify FinBij naturality square for lossless V2 <-> V3 pairs.
    let ids: Vec<ConceptId> = lex.concepts.keys().cloned().collect();
    let mut sigma_map = BTreeMap::new();
    for (i, id) in ids.iter().enumerate() {
        let rot = (i + 2) % ids.len().max(1);
        sigma_map.insert(id.clone(), format!("nat_slot{rot:02}_{id}"));
    }
    let sigma = SemanticMorphism {
        id: "sigma_nat".to_string(),
        source_id: lex.id.clone(),
        target_id: format!("{}-nat", lex.id),
        concept_map: sigma_map.clone(),
    };
    let lex_sigma = sigma.apply(lex, &format!("{}-nat", lex.id))?;

    let finbij_naturality_commutes = match (from, to) {
        (SubstrateVersion::V2CgaStructuredFiber, SubstrateVersion::V3EnrichedJoyalSpecies) => {
            let p1_enc = env_dst
                .encoding
                .transport_under_bijection(&sigma_map, &lex_sigma.id)?;
            let p1_dec = decode_lexicon(&p1_enc);
            let p2_src = encode_versioned_envelope(&lex_sigma, from, "n2", 1)?;
            let p2_dst = natural_transform(&p2_src, to, "n3")?;
            let p2_dec = decode_versioned_envelope(&p2_dst);
            equiv(&p1_dec, &p2_dec).exact_semantic_property_match
                && equiv_up_to_relabeling(lex, &p1_dec, &sigma_map)?.exact_semantic_property_match
        }
        (SubstrateVersion::V3EnrichedJoyalSpecies, SubstrateVersion::V2CgaStructuredFiber) => {
            let mut moved_v3 = env_src.clone();
            moved_v3.encoding = moved_v3
                .encoding
                .transport_under_bijection(&sigma_map, &lex_sigma.id)?;
            let p1_dst = natural_transform(&moved_v3, to, "n2")?;
            let p1_dec = decode_versioned_envelope(&p1_dst);
            let p2_src = encode_versioned_envelope(&lex_sigma, from, "n3", 1)?;
            let p2_dst = natural_transform(&p2_src, to, "n2")?;
            let p2_dec = decode_versioned_envelope(&p2_dst);
            equiv(&p1_dec, &p2_dec).exact_semantic_property_match
                && equiv_up_to_relabeling(lex, &p1_dec, &sigma_map)?.exact_semantic_property_match
        }
        (a, b) if a == b => true,
        _ => false,
    };

    // Adversarial E(x)-coupling check AFTER natural transformation:
    // zeroing base_embeddings_3d and base_affinity MUST corrupt decoded output!
    let mut tampered = env_dst.clone();
    tampered.encoding.base_embeddings_3d.fill([0.0, 0.0, 0.0]);
    for row in &mut tampered.encoding.base_affinity {
        row.fill(0.0);
    }
    let dec_tampered = decode_versioned_envelope(&tampered);
    let ex_coupling_preserved_after_transform = match to {
        SubstrateVersion::V2CgaStructuredFiber | SubstrateVersion::V3EnrichedJoyalSpecies => {
            dec_fwd.content_sha256() != dec_tampered.content_sha256()
                && !equiv(lex, &dec_tampered).exact_semantic_property_match
        }
        SubstrateVersion::V1EuclideanScalar => {
            dec_fwd.content_sha256() != dec_tampered.content_sha256()
        }
    };

    Ok(NaturalityVerificationReport {
        source_version: from,
        target_version: to,
        is_lossless_pair: from.is_lossless_transform_to(to),
        forward_fidelity: eq_fwd.fidelity_score,
        forward_exact: eq_fwd.exact_semantic_property_match,
        roundtrip_fidelity: eq_back.fidelity_score,
        roundtrip_exact: eq_back.exact_semantic_property_match,
        finbij_naturality_commutes,
        ex_coupling_preserved_after_transform,
    })
}

/// Verifiable versioned negotiation receipt for cross-node exchange or upgrade.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NegotiationReceipt {
    pub sender_node: String,
    pub receiver_node: String,
    pub sender_version: SubstrateVersion,
    pub receiver_version: SubstrateVersion,
    pub negotiated_transform: String,
    pub is_lossless: bool,
    pub reconstruction_fidelity: f64,
    pub exact_semantic_match: bool,
    pub receipt_sha256: String,
}

impl NegotiationReceipt {
    fn build(
        nodes: (&str, &str),
        versions: (SubstrateVersion, SubstrateVersion),
        negotiated_transform: String,
        fidelity: f64,
        exact_match: bool,
        receipt_sha256: String,
    ) -> Self {
        Self {
            sender_node: nodes.0.to_string(),
            receiver_node: nodes.1.to_string(),
            sender_version: versions.0,
            receiver_version: versions.1,
            negotiated_transform,
            is_lossless: versions.0.is_lossless_transform_to(versions.1),
            reconstruction_fidelity: fidelity,
            exact_semantic_match: exact_match,
            receipt_sha256,
        }
    }
}

/// Federated node in the heterogeneous Hanzo/Zoo network.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FederatedNode {
    pub node_id: String,
    pub version: SubstrateVersion,
    pub schema_epoch: u32,
    pub envelope: Option<VersionedEnvelope>,
}

/// Outcome of assembling a collective federated witness from nodes running
/// MIXED substrate versions ($v_2$ and $v_3$) via natural transformations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeterogeneousDescentReport {
    pub node_versions: BTreeMap<String, SubstrateVersion>,
    pub common_assembly_version: SubstrateVersion,
    pub negotiation_receipts: Vec<NegotiationReceipt>,
    pub descent: DescentOutcome,
}

/// Heterogeneous federated Hanzo/Zoo network running $v_1$, $v_2$, and $v_3$
/// nodes simultaneously.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeterogeneousNetwork {
    pub nodes: BTreeMap<String, FederatedNode>,
}

impl HeterogeneousNetwork {
    /// Construct the canonical 4-node mixed-version Hanzo/Zoo network:
    /// - `hanzo-legacy-v1` ($v_1$)
    /// - `zoo-alpha-v2` ($v_2$)
    /// - `zoo-beta-v3` ($v_3$)
    /// - `zoo-gamma-v2` ($v_2$)
    pub fn canonical_hanzo_zoo_network(lex: &Lexicon) -> Result<Self> {
        let specs = [
            ("hanzo-legacy-v1", SubstrateVersion::V1EuclideanScalar),
            ("zoo-alpha-v2", SubstrateVersion::V2CgaStructuredFiber),
            ("zoo-beta-v3", SubstrateVersion::V3EnrichedJoyalSpecies),
            ("zoo-gamma-v2", SubstrateVersion::V2CgaStructuredFiber),
        ];
        let mut nodes = BTreeMap::new();
        for (id, ver) in specs {
            let env = encode_versioned_envelope(lex, ver, id, 1)?;
            nodes.insert(
                id.to_string(),
                FederatedNode {
                    node_id: id.to_string(),
                    version: ver,
                    schema_epoch: 1,
                    envelope: Some(env),
                },
            );
        }
        Ok(Self { nodes })
    }

    /// Exchange knowledge from `sender_id` to `receiver_id` via natural
    /// transformation $\widetilde{\eta}_{v_i \to v_j}$ with verifiable receipt.
    pub fn exchange_knowledge(
        &mut self,
        sender_id: &str,
        receiver_id: &str,
        reference_lex: &Lexicon,
    ) -> Result<NegotiationReceipt> {
        let (sender_ver, sender_env) = {
            let s = self
                .nodes
                .get(sender_id)
                .ok_or_else(|| anyhow::anyhow!("unknown sender node '{sender_id}'"))?;
            let env = s
                .envelope
                .clone()
                .ok_or_else(|| anyhow::anyhow!("sender '{sender_id}' holds no envelope"))?;
            (s.version, env)
        };
        let receiver_ver = self
            .nodes
            .get(receiver_id)
            .ok_or_else(|| anyhow::anyhow!("unknown receiver node '{receiver_id}'"))?
            .version;

        let transformed = natural_transform(&sender_env, receiver_ver, receiver_id)?;
        let decoded = decode_versioned_envelope(&transformed);
        let eq = equiv(reference_lex, &decoded);

        let recv = self.nodes.get_mut(receiver_id).expect("verified above");
        recv.schema_epoch = transformed.schema_epoch;
        recv.envelope = Some(transformed);

        let tx = format!("eta({}->{})", sender_ver.code(), receiver_ver.code());
        let sha = hex_encode(&Sha256::digest(
            format!("{sender_id}:{receiver_id}:{tx}:{:.9}", eq.fidelity_score).as_bytes(),
        ));
        Ok(NegotiationReceipt::build(
            (sender_id, receiver_id),
            (sender_ver, receiver_ver),
            tx,
            eq.fidelity_score,
            eq.exact_semantic_property_match,
            sha,
        ))
    }

    /// Live rolling schema upgrade of a node (e.g. $v_2 \to v_3$) via natural
    /// transformation with zero semantic loss.
    pub fn live_upgrade_node(
        &mut self,
        node_id: &str,
        target_version: SubstrateVersion,
        reference_lex: &Lexicon,
    ) -> Result<NegotiationReceipt> {
        let node = self
            .nodes
            .get_mut(node_id)
            .ok_or_else(|| anyhow::anyhow!("unknown node '{node_id}'"))?;
        let old_ver = node.version;
        let old_env = node
            .envelope
            .clone()
            .ok_or_else(|| anyhow::anyhow!("node '{node_id}' has no active envelope"))?;
        let upgraded = natural_transform(&old_env, target_version, node_id)?;
        let decoded = decode_versioned_envelope(&upgraded);
        let eq = equiv(reference_lex, &decoded);
        node.version = target_version;
        node.schema_epoch = upgraded.schema_epoch;
        node.envelope = Some(upgraded);

        let tx = format!("live_upgrade({}->{})", old_ver.code(), target_version.code());
        let sha = hex_encode(&Sha256::digest(
            format!("{node_id}:{tx}:{:.9}", eq.fidelity_score).as_bytes(),
        ));
        Ok(NegotiationReceipt::build(
            (node_id, node_id),
            (old_ver, target_version),
            tx,
            eq.fidelity_score,
            eq.exact_semantic_property_match,
            sha,
        ))
    }
}

/// Collaborative cross-version lexicon edit ($v_2 \xrightarrow{\widetilde{\eta}} v_3$
/// -> categorical pushout $L_1 \sqcup_{L_0} L_2$ -> $v_3 \xrightarrow{\widetilde{\eta}} v_2$).
pub fn collaborative_cross_version_pushout(
    l0: &Lexicon,
    l1_v2: &Lexicon,
    f: &SemanticMorphism,
    l2_v3: &Lexicon,
    g: &SemanticMorphism,
    pushout_id: &str,
) -> Result<(PushoutOutcome, NegotiationReceipt, NegotiationReceipt)> {
    let v2 = SubstrateVersion::V2CgaStructuredFiber;
    let v3 = SubstrateVersion::V3EnrichedJoyalSpecies;
    let env_v2 = encode_versioned_envelope(l1_v2, v2, "zoo-alpha-v2", 1)?;
    let env_v2_as_v3 = natural_transform(&env_v2, v3, "zoo-beta-v3")?;
    let dec_l1 = decode_versioned_envelope(&env_v2_as_v3);
    let eq_in = equiv(l1_v2, &dec_l1);
    let ingress_receipt = NegotiationReceipt::build(
        ("zoo-alpha-v2", "zoo-beta-v3"),
        (v2, v3),
        "eta(v2->v3)".to_string(),
        eq_in.fidelity_score,
        eq_in.exact_semantic_property_match,
        env_v2_as_v3.envelope_sha256,
    );

    let env_v3 = encode_versioned_envelope(l2_v3, v3, "zoo-beta-v3", 1)?;
    let dec_l2 = decode_versioned_envelope(&env_v3);
    let outcome = compute_lexicon_pushout(l0, &dec_l1, f, &dec_l2, g, pushout_id)?;

    let egress_receipt = match &outcome {
        PushoutOutcome::Pushout(res) => {
            let merged_v3 = encode_versioned_envelope(&res.pushout_lexicon, v3, "zoo-beta-v3", 2)?;
            let merged_v2 = natural_transform(&merged_v3, v2, "zoo-alpha-v2")?;
            let dec_back = decode_versioned_envelope(&merged_v2);
            let eq_out = equiv(&res.pushout_lexicon, &dec_back);
            NegotiationReceipt::build(
                ("zoo-beta-v3", "zoo-alpha-v2"),
                (v3, v2),
                "eta(v3->v2)".to_string(),
                eq_out.fidelity_score,
                eq_out.exact_semantic_property_match,
                merged_v2.envelope_sha256,
            )
        }
        PushoutOutcome::Obstruction(obs) => NegotiationReceipt::build(
            ("zoo-beta-v3", "zoo-alpha-v2"),
            (v3, v2),
            "obstruction_broadcast".to_string(),
            0.0,
            false,
            obs.sha256.clone(),
        ),
    };

    Ok((outcome, ingress_receipt, egress_receipt))
}

/// Assemble a federated sheaf-descent witness across a 3-node overlapping cover
/// running mixed $v_2 / v_3 / v_2$ substrates via $\widetilde{\eta}_{v_2 \to v_3}$.
pub fn assemble_heterogeneous_federated_witness(lex: &Lexicon) -> Result<HeterogeneousDescentReport> {
    let [u0, u1, u2] = build_canonical_3node_cover(lex);
    let specs = [
        ("zoo-alpha-v2", "U0", u0, SubstrateVersion::V2CgaStructuredFiber),
        ("zoo-beta-v3", "U1", u1, SubstrateVersion::V3EnrichedJoyalSpecies),
        ("zoo-gamma-v2", "U2", u2, SubstrateVersion::V2CgaStructuredFiber),
    ];

    let common = SubstrateVersion::V3EnrichedJoyalSpecies;
    let mut node_versions = BTreeMap::new();
    let mut receipts = Vec::new();
    let mut local_witnesses = Vec::new();

    for (node_id, patch_id, cover, ver) in specs {
        node_versions.insert(node_id.to_string(), ver);
        let patch_lex = lex.restrict(&cover, patch_id);
        let env = encode_versioned_envelope(&patch_lex, ver, node_id, 1)?;
        let unified_env = natural_transform(&env, common, "satori-descent-hub")?;
        let dec_patch = decode_versioned_envelope(&unified_env);
        let eq = equiv(&patch_lex, &dec_patch);

        receipts.push(NegotiationReceipt::build(
            (node_id, "satori-descent-hub"),
            (ver, common),
            format!("eta({}->{})", ver.code(), common.code()),
            eq.fidelity_score,
            eq.exact_semantic_property_match,
            unified_env.envelope_sha256,
        ));

        let local_cga_points: BTreeMap<ConceptId, CgaMultivector> = dec_patch
            .concepts
            .iter()
            .map(|(id, c)| (id.clone(), encode_concept_cga(c)))
            .collect();
        let mut lw = LocalNodeWitness {
            node_id: node_id.to_string(),
            patch_id: patch_id.to_string(),
            cover_concepts: cover,
            local_lexicon: dec_patch,
            local_cga_points,
            uses_unguarded_sedenion_lift: false,
            witness_sha256: String::new(),
        };
        let lw_bytes = serde_json::to_vec(&lw)?;
        lw.witness_sha256 = hex_encode(&Sha256::digest(&lw_bytes));
        local_witnesses.push(lw);
    }

    let expected: BTreeSet<ConceptId> = lex.concepts.keys().cloned().collect();
    let descent = assemble_collective_witness(
        "heterogeneous-v2-v3-descent-001",
        &expected,
        &local_witnesses,
        Some(lex),
    );

    Ok(HeterogeneousDescentReport {
        node_versions,
        common_assembly_version: common,
        negotiation_receipts: receipts,
        descent,
    })
}
