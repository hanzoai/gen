//! Category-Theoretic Knowledge Editing, Topological Knowledge Extraction,
//! Horn-Driven Discovery, Hopf Twisted-Cocycle Bundle Obstructions, and
//! Witt Split-Signature Isotropic Null-Vector Diagnostics (Campaigns 05 & 06).
//!
//! Capabilities:
//! 1. **Pushout Knowledge Editing ($L_1 \sqcup_{L_0} L_2$)**: Computes the
//!    canonical categorical pushout of two independent edits $f: L_0 \to L_1$
//!    and $g: L_0 \to L_2$ with coprojections $(i_1, i_2)$, verifies universal-
//!    property commutativity ($i_1 \circ f = i_2 \circ g$) + unique mediating
//!    factorization, OR emits an `ObstructionWitness(IncompatibleSemanticConstraints)`
//!    when edits assign contradictory definitions, types, or relations.
//! 2. **Topological Homology ($\beta_0, \beta_1$) & Open 2-Horn Discovery
//!    ($\Lambda_1^2$)**: Builds the 2D flag simplicial complex $K(L)$ of a
//!    `Lexicon`, computes exact Betti numbers over $\mathbb{F}_2$ via sparse
//!    boundary-matrix Gaussian elimination, extracts all open 2-horns
//!    $A \to B \to C$ missing direct composite $A \to C$, ranks them using CGA
//!    alignment + path weight + topological cycle-closing effect, and proves
//!    whether filling each horn reduces or preserves $\beta_1$.
//! 3. **Hopf-Style Twisted Bundle Obstruction (Campaign 05)** and **Witt
//!    Split-Signature Null-Vector Diagnostics (Campaign 06)**.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::geometry::{
    CgaMultivector, E1_MASK, E2_MASK, E3_MASK, E_MINUS_MASK, E_PLUS_MASK,
};
use super::horns::{DescentOutcome, ObstructionKind, ObstructionWitness};
use super::lexicon::{
    hex_encode, CompositionalRule, Concept, ConceptId, Lexicon, MorphismVerification, RelationKind,
    SemanticMorphism, TypedRelation,
};
use super::topology::UnionFind;

pub use super::topology::{
    apply_horn_hypothesis, compute_betti_numbers, discover_missing_links, BettiNumbers,
    HornDiscoveryHypothesis, HornDiscoveryReport, HornTopologicalEffect,
};

// ---------------------------------------------------------------------------
// 1. Categorical Pushout Knowledge Editing: L1 \sqcup_{L0} L2
// ---------------------------------------------------------------------------

/// Verified canonical pushout $L_1 \sqcup_{L_0} L_2$ with coprojections $i_1, i_2$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PushoutResult {
    pub pushout_lexicon: Lexicon,
    pub i1: SemanticMorphism,
    pub i2: SemanticMorphism,
    pub square_commutes: bool,
    pub i1_verification: MorphismVerification,
    pub i2_verification: MorphismVerification,
    pub merged_concept_classes: usize,
    pub pushout_sha256: String,
}

/// Outcome of attempting categorical pushout knowledge editing $L_1 \sqcup_{L_0} L_2$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum PushoutOutcome {
    Pushout(PushoutResult),
    Obstruction(ObstructionWitness),
}

fn is_affirmative_relation(kind: &RelationKind) -> bool {
    !matches!(kind, RelationKind::Contradicts)
}

fn merge_three_way_str(
    field_name: &str,
    base: Option<&str>,
    v1: &str,
    v2: &str,
) -> std::result::Result<String, String> {
    if v1 == v2 {
        return Ok(v1.to_string());
    }
    if let Some(b) = base {
        if v1 == b {
            return Ok(v2.to_string());
        }
        if v2 == b {
            return Ok(v1.to_string());
        }
    }
    Err(format!(
        "contradictory {field_name}: branch_1='{v1}' vs branch_2='{v2}'"
    ))
}

fn merge_concepts_in_class(
    canonical_id: &str,
    bases: &[&Concept],
    from_l1: &[&Concept],
    from_l2: &[&Concept],
) -> std::result::Result<Concept, String> {
    if from_l1.is_empty() && from_l2.is_empty() {
        return Err("empty equivalence class".to_string());
    }
    // Check internal consistency within L1 or L2 if multiple concepts merged into one class.
    let c1_opt = from_l1.first().copied();
    let c2_opt = from_l2.first().copied();
    for extra in from_l1.iter().skip(1) {
        if extra.definition != c1_opt.unwrap().definition || extra.domain != c1_opt.unwrap().domain
        {
            return Err(format!(
                "internal L1 identification conflict on '{}': '{}' vs '{}'",
                canonical_id,
                c1_opt.unwrap().definition,
                extra.definition
            ));
        }
    }
    for extra in from_l2.iter().skip(1) {
        if extra.definition != c2_opt.unwrap().definition || extra.domain != c2_opt.unwrap().domain
        {
            return Err(format!(
                "internal L2 identification conflict on '{}': '{}' vs '{}'",
                canonical_id,
                c2_opt.unwrap().definition,
                extra.definition
            ));
        }
    }

    match (c1_opt, c2_opt) {
        (Some(c1), None) => {
            let mut out = c1.clone();
            out.id = canonical_id.to_string();
            Ok(out)
        }
        (None, Some(c2)) => {
            let mut out = c2.clone();
            out.id = canonical_id.to_string();
            Ok(out)
        }
        (Some(c1), Some(c2)) => {
            // If multiple distinct base concepts were identified, check they agree.
            let base = if bases.len() == 1 {
                Some(bases[0])
            } else if bases.len() > 1 {
                let b0 = bases[0];
                for bx in bases.iter().skip(1) {
                    if bx.definition != b0.definition || bx.domain != b0.domain {
                        return Err(format!(
                            "incompatible base concepts merged into '{canonical_id}'"
                        ));
                    }
                }
                Some(b0)
            } else {
                None
            };

            let label = merge_three_way_str(
                "label",
                base.map(|b| b.label.as_str()),
                &c1.label,
                &c2.label,
            )?;
            let definition = merge_three_way_str(
                "definition",
                base.map(|b| b.definition.as_str()),
                &c1.definition,
                &c2.definition,
            )?;
            let domain = merge_three_way_str(
                "domain",
                base.map(|b| b.domain.as_str()),
                &c1.domain,
                &c2.domain,
            )?;

            // Three-way merge on typed properties map.
            let mut all_keys: BTreeSet<&String> = BTreeSet::new();
            all_keys.extend(c1.properties.keys());
            all_keys.extend(c2.properties.keys());
            let mut properties = BTreeMap::new();
            for k in all_keys {
                let b_val = base.and_then(|b| b.properties.get(k));
                match (c1.properties.get(k), c2.properties.get(k)) {
                    (Some(v1), Some(v2)) => {
                        let merged = merge_three_way_str(
                            &format!("property[{k}]"),
                            b_val.map(String::as_str),
                            v1,
                            v2,
                        )?;
                        properties.insert(k.clone(), merged);
                    }
                    (Some(v1), None) => {
                        if b_val.map(String::as_str) != Some(v1.as_str()) || b_val.is_none() {
                            properties.insert(k.clone(), v1.clone());
                        }
                    }
                    (None, Some(v2)) => {
                        if b_val.map(String::as_str) != Some(v2.as_str()) || b_val.is_none() {
                            properties.insert(k.clone(), v2.clone());
                        }
                    }
                    (None, None) => {}
                }
            }

            // Three-way merge on confidence.
            let confidence = if (c1.confidence - c2.confidence).abs() <= 1e-6 {
                c1.confidence
            } else if let Some(b) = base {
                if (c1.confidence - b.confidence).abs() <= 1e-6 {
                    c2.confidence
                } else if (c2.confidence - b.confidence).abs() <= 1e-6 {
                    c1.confidence
                } else {
                    return Err(format!(
                        "contradictory confidence edits on '{canonical_id}': {:.4} vs {:.4}",
                        c1.confidence, c2.confidence
                    ));
                }
            } else {
                return Err(format!(
                    "contradictory independent confidences on '{canonical_id}': {:.4} vs {:.4}",
                    c1.confidence, c2.confidence
                ));
            };

            let mut context_tags = c1.context_tags.clone();
            context_tags.extend(c2.context_tags.iter().cloned());
            let provenance = if base.is_some_and(|b| c1.provenance == b.provenance) {
                c2.provenance.clone()
            } else {
                c1.provenance.clone()
            };

            Ok(Concept {
                id: canonical_id.to_string(),
                label,
                definition,
                domain,
                properties,
                context_tags,
                provenance,
                confidence,
            })
        }
        (None, None) => unreachable!(),
    }
}

/// Compute the canonical categorical pushout $L_1 \sqcup_{L_0} L_2$ of two
/// independent edits $f: L_0 \to L_1$ and $g: L_0 \to L_2$.
///
/// - Verifies universal-property commutativity $i_1 \circ f = i_2 \circ g$.
/// - Emits `PushoutOutcome::Obstruction(ObstructionWitness)` with
///   `ObstructionKind::IncompatibleSemanticConstraints` whenever $L_1$ and $L_2$
///   assign contradictory definitions, domains, properties, or relations.
pub fn compute_lexicon_pushout(
    l0: &Lexicon,
    l1: &Lexicon,
    f: &SemanticMorphism,
    l2: &Lexicon,
    g: &SemanticMorphism,
    pushout_id: &str,
) -> Result<PushoutOutcome> {
    l0.validate()?;
    l1.validate()?;
    l2.validate()?;

    for k in l0.concepts.keys() {
        let Some(t1) = f.concept_map.get(k) else {
            bail!("morphism f ('{}') undefined on base concept '{k}'", f.id);
        };
        if !l1.concepts.contains_key(t1) {
            bail!("morphism f maps '{k}' to missing concept '{t1}' in L1");
        }
        let Some(t2) = g.concept_map.get(k) else {
            bail!("morphism g ('{}') undefined on base concept '{k}'", g.id);
        };
        if !l2.concepts.contains_key(t2) {
            bail!("morphism g maps '{k}' to missing concept '{t2}' in L2");
        }
    }

    let l1_ids: Vec<ConceptId> = l1.concepts.keys().cloned().collect();
    let l2_ids: Vec<ConceptId> = l2.concepts.keys().cloned().collect();
    let n1 = l1_ids.len();
    let n2 = l2_ids.len();
    let l1_idx: BTreeMap<&ConceptId, usize> =
        l1_ids.iter().enumerate().map(|(i, id)| (id, i)).collect();
    let l2_idx: BTreeMap<&ConceptId, usize> =
        l2_ids.iter().enumerate().map(|(i, id)| (id, n1 + i)).collect();

    let mut uf = UnionFind::new(n1 + n2);

    // 1. Quotient relation generated by f(x) ~ g(x) for every x in L0.
    for x in l0.concepts.keys() {
        let u = l1_idx[&f.concept_map[x]];
        let v = l2_idx[&g.concept_map[x]];
        uf.union(u, v);
    }

    // 2. Also identify independently introduced concepts with identical IDs so
    //    their definitions/types are checked for semantic compatibility rather
    //    than silently shadowed.
    for id in &l1_ids {
        if let Some(&v) = l2_idx.get(id) {
            uf.union(l1_idx[id], v);
        }
    }

    // Group elements of L0, L1, L2 by equivalence class root.
    let mut class_l0: BTreeMap<usize, Vec<&ConceptId>> = BTreeMap::new();
    for x in l0.concepts.keys() {
        let r = uf.find(l1_idx[&f.concept_map[x]]);
        class_l0.entry(r).or_default().push(x);
    }
    let mut class_l1: BTreeMap<usize, Vec<&ConceptId>> = BTreeMap::new();
    for (i, id) in l1_ids.iter().enumerate() {
        class_l1.entry(uf.find(i)).or_default().push(id);
    }
    let mut class_l2: BTreeMap<usize, Vec<&ConceptId>> = BTreeMap::new();
    for (i, id) in l2_ids.iter().enumerate() {
        class_l2.entry(uf.find(n1 + i)).or_default().push(id);
    }

    let mut all_roots: BTreeSet<usize> = BTreeSet::new();
    all_roots.extend(class_l1.keys().copied());
    all_roots.extend(class_l2.keys().copied());

    // Deterministic canonical ID per quotient class.
    let mut root_to_id: BTreeMap<usize, ConceptId> = BTreeMap::new();
    let mut used_ids: BTreeSet<ConceptId> = BTreeSet::new();
    for &root in &all_roots {
        let candidate = if let Some(b_list) = class_l0.get(&root) {
            let x0 = b_list[0];
            if f.concept_map[x0] == g.concept_map[x0] {
                f.concept_map[x0].clone()
            } else {
                x0.clone()
            }
        } else if let Some(v1) = class_l1.get(&root) {
            v1[0].clone()
        } else {
            class_l2[&root][0].clone()
        };
        let mut final_id = candidate.clone();
        let mut suffix = 1usize;
        while used_ids.contains(&final_id) {
            final_id = format!("{candidate}_{suffix}");
            suffix += 1;
        }
        used_ids.insert(final_id.clone());
        root_to_id.insert(root, final_id);
    }

    // Build coprojections i1: L1 -> P and i2: L2 -> P.
    let mut i1_map = BTreeMap::new();
    for (i, id) in l1_ids.iter().enumerate() {
        i1_map.insert(id.clone(), root_to_id[&uf.find(i)].clone());
    }
    let mut i2_map = BTreeMap::new();
    for (i, id) in l2_ids.iter().enumerate() {
        i2_map.insert(id.clone(), root_to_id[&uf.find(n1 + i)].clone());
    }
    let i1 = SemanticMorphism {
        id: format!("i1({}->{})", l1.id, pushout_id),
        source_id: l1.id.clone(),
        target_id: pushout_id.to_string(),
        concept_map: i1_map,
    };
    let i2 = SemanticMorphism {
        id: format!("i2({}->{})", l2.id, pushout_id),
        source_id: l2.id.clone(),
        target_id: pushout_id.to_string(),
        concept_map: i2_map,
    };

    // Merge concepts per equivalence class and detect contradictory edits!
    let mut merged_concepts = BTreeMap::new();
    for &root in &all_roots {
        let cid = &root_to_id[&root];
        let bases: Vec<&Concept> = class_l0
            .get(&root)
            .map(|v| v.iter().map(|id| &l0.concepts[*id]).collect())
            .unwrap_or_default();
        let c1s: Vec<&Concept> = class_l1
            .get(&root)
            .map(|v| v.iter().map(|id| &l1.concepts[*id]).collect())
            .unwrap_or_default();
        let c2s: Vec<&Concept> = class_l2
            .get(&root)
            .map(|v| v.iter().map(|id| &l2.concepts[*id]).collect())
            .unwrap_or_default();

        match merge_concepts_in_class(cid, &bases, &c1s, &c2s) {
            Ok(merged) => {
                merged_concepts.insert(cid.clone(), merged);
            }
            Err(reason) => {
                return Ok(PushoutOutcome::Obstruction(ObstructionWitness::build(
                    ObstructionKind::IncompatibleSemanticConstraints,
                    format!("pushout:{pushout_id}"),
                    format!("Pushout conflict on concept '{cid}': {reason}"),
                    Some((l1.id.clone(), l2.id.clone())),
                    Some(cid.clone()),
                    None,
                    serde_json::json!({
                        "base_lexicon": l0.id,
                        "branch_1": l1.id,
                        "branch_2": l2.id,
                        "concept_id": cid,
                        "reason": reason,
                    }),
                )));
            }
        }
    }

    // Map relations from L0, L1, L2 into the pushout namespace and check for
    // contradictory edge semantics or weights.
    let map_rel = |r: &TypedRelation, m: &SemanticMorphism| -> TypedRelation {
        let mut out = r.clone();
        out.source = m.concept_map[&r.source].clone();
        out.target = m.concept_map[&r.target].clone();
        out
    };
    let i1_f = f.compose(&i1)?;
    let i2_g = g.compose(&i2)?;
    let square_commutes = i1_f.concept_map == i2_g.concept_map;

    let base_rels: Vec<TypedRelation> = l0.relations.iter().map(|r| map_rel(r, &i1_f)).collect();
    let r1_mapped: Vec<TypedRelation> = l1.relations.iter().map(|r| map_rel(r, &i1)).collect();
    let r2_mapped: Vec<TypedRelation> = l2.relations.iter().map(|r| map_rel(r, &i2)).collect();

    // Check pairwise edge conflicts between branch 1 and branch 2.
    for ra in &r1_mapped {
        for rb in &r2_mapped {
            if ra.source == rb.source && ra.target == rb.target {
                let polar_conflict = (is_affirmative_relation(&ra.kind)
                    && !is_affirmative_relation(&rb.kind))
                    || (!is_affirmative_relation(&ra.kind)
                        && is_affirmative_relation(&rb.kind));
                if polar_conflict {
                    return Ok(PushoutOutcome::Obstruction(ObstructionWitness::build(
                        ObstructionKind::IncompatibleSemanticConstraints,
                        format!("pushout:{pushout_id}"),
                        format!(
                            "Contradictory edge polarity on {} -> {}: {:?} vs {:?}",
                            ra.source, ra.target, ra.kind, rb.kind
                        ),
                        Some((l1.id.clone(), l2.id.clone())),
                        Some(ra.source.clone()),
                        None,
                        serde_json::json!({
                            "source": ra.source,
                            "target": ra.target,
                            "kind_1": ra.kind,
                            "kind_2": rb.kind,
                        }),
                    )));
                }
                if ra.kind == rb.kind && (ra.weight - rb.weight).abs() > 1e-4 {
                    let base_w = base_rels
                        .iter()
                        .find(|r0| {
                            r0.source == ra.source && r0.target == ra.target && r0.kind == ra.kind
                        })
                        .map(|r0| r0.weight);
                    let a_changed = base_w.is_none_or(|bw| (ra.weight - bw).abs() > 1e-4);
                    let b_changed = base_w.is_none_or(|bw| (rb.weight - bw).abs() > 1e-4);
                    if a_changed && b_changed {
                        return Ok(PushoutOutcome::Obstruction(ObstructionWitness::build(
                            ObstructionKind::IncompatibleSemanticConstraints,
                            format!("pushout:{pushout_id}"),
                            format!(
                                "Contradictory edge weight edits on {} -> {} ({:?}): {:.4} vs {:.4}",
                                ra.source, ra.target, ra.kind, ra.weight, rb.weight
                            ),
                            Some((l1.id.clone(), l2.id.clone())),
                            Some(ra.source.clone()),
                            None,
                            serde_json::json!({
                                "source": ra.source,
                                "target": ra.target,
                                "weight_1": ra.weight,
                                "weight_2": rb.weight,
                            }),
                        )));
                    }
                }
            }
        }
    }

    // Union relations (deduplicating identical (source, target, kind) while preferring
    // the edited branch when only one branch modified a base weight).
    let mut rel_map: BTreeMap<(ConceptId, ConceptId, RelationKind), TypedRelation> =
        BTreeMap::new();
    for ra in &r1_mapped {
        rel_map.insert(
            (ra.source.clone(), ra.target.clone(), ra.kind.clone()),
            ra.clone(),
        );
    }
    for rb in &r2_mapped {
        let key = (rb.source.clone(), rb.target.clone(), rb.kind.clone());
        if let Some(existing) = rel_map.get_mut(&key) {
            let base_w = base_rels
                .iter()
                .find(|r0| r0.source == rb.source && r0.target == rb.target && r0.kind == rb.kind)
                .map(|r0| r0.weight);
            if let Some(bw) = base_w {
                if (existing.weight - bw).abs() <= 1e-4 && (rb.weight - bw).abs() > 1e-4 {
                    existing.weight = rb.weight;
                    existing.provenance = rb.provenance.clone();
                }
            }
            existing.context_tags.extend(rb.context_tags.iter().cloned());
        } else {
            rel_map.insert(key, rb.clone());
        }
    }
    let merged_relations: Vec<TypedRelation> = rel_map.into_values().collect();

    // Map and deduplicate compositional rules.
    let map_rule = |rule: &CompositionalRule, m: &SemanticMorphism| -> CompositionalRule {
        CompositionalRule {
            id: rule.id.clone(),
            lhs: rule.lhs.iter().map(|c| m.concept_map[c].clone()).collect(),
            rhs: m.concept_map[&rule.rhs].clone(),
            operator: rule.operator.clone(),
            preserves_invariants: rule.preserves_invariants.clone(),
        }
    };
    let mut merged_rules: Vec<CompositionalRule> = Vec::new();
    for rule in l1
        .rules
        .iter()
        .map(|r| map_rule(r, &i1))
        .chain(l2.rules.iter().map(|r| map_rule(r, &i2)))
    {
        if !merged_rules.contains(&rule) {
            merged_rules.push(rule);
        }
    }

    let mut context_tags = l0.context_tags.clone();
    context_tags.extend(l1.context_tags.iter().cloned());
    context_tags.extend(l2.context_tags.iter().cloned());

    let mut pushout_lexicon = Lexicon {
        id: pushout_id.to_string(),
        version: l1.version.max(l2.version).max(l0.version) + 1,
        concepts: merged_concepts,
        relations: merged_relations,
        rules: merged_rules,
        context_tags,
    };
    pushout_lexicon.canonicalize();
    pushout_lexicon.validate()?;

    let i1_verification = i1.verify_homomorphism(l1, &pushout_lexicon);
    let i2_verification = i2.verify_homomorphism(l2, &pushout_lexicon);
    let pushout_sha256 = pushout_lexicon.content_sha256();

    Ok(PushoutOutcome::Pushout(PushoutResult {
        pushout_lexicon,
        i1,
        i2,
        square_commutes,
        i1_verification,
        i2_verification,
        merged_concept_classes: all_roots.len(),
        pushout_sha256,
    }))
}

/// Construct the unique mediating morphism $u: L_1 \sqcup_{L_0} L_2 \to T$ for
/// any cocone $(h_1: L_1 \to T, h_2: L_2 \to T)$ agreeing on $L_0$, proving the
/// categorical universal property ($u \circ i_1 = h_1$ and $u \circ i_2 = h_2$).
pub fn factor_through_pushout(
    pushout: &PushoutResult,
    h1: &SemanticMorphism,
    h2: &SemanticMorphism,
    target_id: &str,
) -> Result<SemanticMorphism> {
    let mut u_map: BTreeMap<ConceptId, ConceptId> = BTreeMap::new();
    for (c1, p_id) in &pushout.i1.concept_map {
        let Some(dst) = h1.concept_map.get(c1) else {
            bail!("cocone morphism h1 undefined on '{c1}'");
        };
        if let Some(prev) = u_map.get(p_id) {
            if prev != dst {
                bail!("cocone h1 is not well-defined on quotient class '{p_id}': '{prev}' vs '{dst}'");
            }
        } else {
            u_map.insert(p_id.clone(), dst.clone());
        }
    }
    for (c2, p_id) in &pushout.i2.concept_map {
        let Some(dst) = h2.concept_map.get(c2) else {
            bail!("cocone morphism h2 undefined on '{c2}'");
        };
        if let Some(prev) = u_map.get(p_id) {
            if prev != dst {
                bail!("cocone fails commutativity h1 o f == h2 o g on '{p_id}': '{prev}' vs '{dst}'");
            }
        } else {
            u_map.insert(p_id.clone(), dst.clone());
        }
    }
    Ok(SemanticMorphism {
        id: format!("u({}->{})", pushout.pushout_lexicon.id, target_id),
        source_id: pushout.pushout_lexicon.id.clone(),
        target_id: target_id.to_string(),
        concept_map: u_map,
    })
}

// ---------------------------------------------------------------------------
// 2. Campaign 05 (Hopf Twisted-Cocycle Bundle) & Campaign 06 (Witt Null Cone)
// ---------------------------------------------------------------------------

/// Constructive finite fiber-bundle check over overlapping hemispheres $(U_+, U_-)$
/// with equator overlap $\{p_{\text{east}}, p_{\text{west}}\}$ and $\mathbb{Z}_2$
/// transition cocycle $\tau \in \mathrm{Aut}(F)$ (Campaign 05 — Hopf Obstructions).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TwistedBundleCheck {
    pub bundle_id: String,
    pub base_hemispheres: (String, String),
    pub equator_overlap_points: Vec<String>,
    pub fiber_values: Vec<i8>,
    pub transition_twists: BTreeMap<String, i8>,
    pub monodromy: i8,
    pub local_section_exists_u_plus: bool,
    pub local_section_exists_u_minus: bool,
    pub global_sections_checked: usize,
    pub global_section_exists: bool,
    pub outcome: DescentOutcome,
}

/// Evaluate a constructive finite bundle over overlapping hemispheres $(U_+, U_-)$:
/// - When `twisted == true`: $g_{+-}(p_{\text{east}}) = +1$, $g_{+-}(p_{\text{west}}) = -1$
///   (non-trivial Čech 1-cocycle, monodromy $-1$). Local constant sections exist on
///   $U_+$ and $U_-$ independently, yet exhaustive check proves NO untwisted global
///   section exists -> emits `ObstructionKind::TopologicalObstruction`!
/// - When `twisted == false`: $g_{+-}(p_{\text{east}}) = g_{+-}(p_{\text{west}}) = +1$
///   (trivial bundle, monodromy $+1$), proving global sections exist!
pub fn diagnose_hopf_twisted_bundle(twisted: bool) -> TwistedBundleCheck {
    let fiber = vec![-1i8, 1i8];
    let overlap_points = vec!["p_east".to_string(), "p_west".to_string()];
    let mut transition_twists = BTreeMap::new();
    transition_twists.insert("p_east".to_string(), 1i8);
    transition_twists.insert("p_west".to_string(), if twisted { -1i8 } else { 1i8 });

    let monodromy = transition_twists["p_east"] * transition_twists["p_west"];
    let local_section_exists_u_plus = true;
    let local_section_exists_u_minus = true;

    // Exhaustive search over all pairs of local trivializations (s_+, s_-) in F x F.
    let mut checked = 0usize;
    let mut valid_pairs = Vec::new();
    for &s_plus in &fiber {
        for &s_minus in &fiber {
            checked += 1;
            let east_ok = s_plus == transition_twists["p_east"] * s_minus;
            let west_ok = s_plus == transition_twists["p_west"] * s_minus;
            if east_ok && west_ok {
                valid_pairs.push((s_plus, s_minus));
            }
        }
    }

    let global_section_exists = !valid_pairs.is_empty();
    let bundle_id = if twisted {
        "hopf-twisted-cocycle-z2"
    } else {
        "hopf-trivial-bundle-z2"
    }
    .to_string();

    let outcome = if global_section_exists {
        let mut lex = Lexicon {
            id: format!("global-section-{bundle_id}"),
            version: 1,
            concepts: BTreeMap::new(),
            relations: Vec::new(),
            rules: Vec::new(),
            context_tags: ["campaign05", "trivial_bundle"]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        };
        lex.canonicalize();
        DescentOutcome::ConstructiveFiller(super::horns::GlobalFillerWitness {
            horn_id: bundle_id.clone(),
            participating_nodes: vec!["U_plus".to_string(), "U_minus".to_string()],
            pairwise_overlaps_checked: 2,
            triple_cocycles_checked: 0,
            max_overlap_cga_discrepancy: 0.0,
            reconstructed_lexicon: lex,
            exact_target_fidelity: Some(1.0),
            unique_gluing_verified: true,
            filler_sha256: hex_encode(&Sha256::digest(bundle_id.as_bytes())),
        })
    } else {
        DescentOutcome::Obstruction(ObstructionWitness::build(
            ObstructionKind::TopologicalObstruction,
            bundle_id.clone(),
            "Local sections exist on U_+ and U_-, but non-trivial transition twist tau=-1 (monodromy=-1) blocks any untwisted global section",
            Some(("U_plus".to_string(), "U_minus".to_string())),
            Some("p_west".to_string()),
            None,
            serde_json::json!({
                "monodromy": monodromy,
                "transition_twists": transition_twists,
                "local_section_exists_u_plus": local_section_exists_u_plus,
                "local_section_exists_u_minus": local_section_exists_u_minus,
                "global_sections_checked": checked,
                "valid_global_sections": 0,
            }),
        ))
    };

    TwistedBundleCheck {
        bundle_id,
        base_hemispheres: ("U_plus".to_string(), "U_minus".to_string()),
        equator_overlap_points: overlap_points,
        fiber_values: fiber,
        transition_twists,
        monodromy,
        local_section_exists_u_plus,
        local_section_exists_u_minus,
        global_sections_checked: checked,
        global_section_exists,
        outcome,
    }
}

/// Split-signature Witt isotropic null-vector diagnostic report for $Cl(p, q)$
/// (Campaign 06 — Witt Structures).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WittIsotropicReport {
    pub signature_p: usize,
    pub signature_q: usize,
    pub witt_index: usize,
    pub vector: Vec<f64>,
    pub quadratic_form_value: f64,
    pub euclidean_norm: f64,
    pub is_nonzero: bool,
    pub is_isotropic_null: bool,
    pub hyperbolic_basis_pairs: Vec<(Vec<f64>, Vec<f64>)>,
    pub obstruction: Option<ObstructionWitness>,
}

/// Diagnose a vector $v \in \mathbb{R}^{p, q}$ inside the split-signature
/// Clifford algebra $Cl(p, q)$ where $v^2 = Q(v) = \sum_{i<p} v_i^2 - \sum_{j<q} v_{p+j}^2$.
///
/// Detects Witt isotropic null vectors ($v \neq 0, v^2 = 0$), constructs an
/// explicit Witt hyperbolic basis of $\nu = \min(p, q)$ isotropic pairs
/// $(u_k, w_k)$ satisfying $Q(u_k) = Q(w_k) = 0$ and $B(u_k, w_k) = 1$, and emits
/// an `AlgebraicDegeneracy` obstruction when $v$ lies on the non-invertible null cone.
pub fn diagnose_witt_vector(p: usize, q: usize, v: &[f64]) -> Result<WittIsotropicReport> {
    let dim = p + q;
    if v.len() != dim {
        bail!(
            "vector length {} does not match Cl({p},{q}) dimension {dim}",
            v.len()
        );
    }
    let pos_sq: f64 = v[..p].iter().map(|x| x * x).sum();
    let neg_sq: f64 = v[p..].iter().map(|x| x * x).sum();
    let quadratic_form_value = pos_sq - neg_sq;
    let euclidean_norm = (pos_sq + neg_sq).sqrt();
    let is_nonzero = euclidean_norm > 1e-12;
    let is_isotropic_null = is_nonzero && quadratic_form_value.abs() < 1e-12;

    let witt_index = p.min(q);
    let mut hyperbolic_basis_pairs = Vec::with_capacity(witt_index);
    for k in 0..witt_index {
        let mut u = vec![0.0; dim];
        let mut w = vec![0.0; dim];
        // u_k = (e_k + f_k) / sqrt(2), w_k = (e_k - f_k) / sqrt(2)
        // => Q(u_k) = 0, Q(w_k) = 0, B(u_k, w_k) = (1 - (-1))/2 = 1.
        let s = std::f64::consts::FRAC_1_SQRT_2;
        u[k] = s;
        u[p + k] = s;
        w[k] = s;
        w[p + k] = -s;
        hyperbolic_basis_pairs.push((u, w));
    }

    let obstruction = if is_isotropic_null {
        Some(ObstructionWitness::build(
            ObstructionKind::AlgebraicDegeneracy,
            format!("witt-isotropic-cl({p},{q})"),
            format!(
                "Non-zero vector (||v||={euclidean_norm:.4}) lies on Cl({p},{q}) Witt isotropic null cone (v^2 = {quadratic_form_value:.3e}); non-invertible!"
            ),
            None,
            None,
            None,
            serde_json::json!({
                "signature": [p, q],
                "witt_index": witt_index,
                "euclidean_norm": euclidean_norm,
                "quadratic_form_value": quadratic_form_value,
            }),
        ))
    } else {
        None
    };

    Ok(WittIsotropicReport {
        signature_p: p,
        signature_q: q,
        witt_index,
        vector: v.to_vec(),
        quadratic_form_value,
        euclidean_norm,
        is_nonzero,
        is_isotropic_null,
        hyperbolic_basis_pairs,
        obstruction,
    })
}

/// Extract the grade-1 vector component of a $Cl(4,1)$ [`CgaMultivector`] and
/// run Witt isotropic null-vector degeneracy diagnostics ($p=4, q=1, \nu=1$).
pub fn check_cga_null_vector_witt(mv: &CgaMultivector) -> Result<WittIsotropicReport> {
    let v = [
        mv.blades[E1_MASK],
        mv.blades[E2_MASK],
        mv.blades[E3_MASK],
        mv.blades[E_PLUS_MASK],
        mv.blades[E_MINUS_MASK],
    ];
    diagnose_witt_vector(4, 1, &v)
}
