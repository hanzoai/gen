//! Semantic Universe ($\mathcal{L}$): finite typed lexicons, semantic morphisms,
//! compositional rules, provenance, context tags, and exact structural &
//! semantic-property equivalence checking.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Canonical concept identifier inside a [`Lexicon`].
pub type ConceptId = String;

/// Epistemic classification of a claim or provenance record (Spec §26).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimKind {
    VerifiedTheorem,
    EmpiricalObservation,
    UnverifiedConjecture,
    Counterexample,
    ModelAssertion,
}

/// Machine-readable provenance attached to concepts, relations, and lexicons.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Provenance {
    pub source_id: String,
    pub author: String,
    pub timestamp_utc: String,
    pub claim_kind: ClaimKind,
    pub evidence_hash: Option<String>,
}

/// Typed semantic concept in $\mathcal{L}$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Concept {
    pub id: ConceptId,
    pub label: String,
    pub definition: String,
    pub domain: String,
    pub properties: BTreeMap<String, String>,
    pub context_tags: BTreeSet<String>,
    pub provenance: Provenance,
    pub confidence: f64,
}

/// Typed directed relation vocabulary between concepts.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelationKind {
    Subsumes,
    ComposedOf,
    DependsOn,
    TransformsTo,
    Contradicts,
    EquivTo,
    Custom(String),
}

/// Directed typed relation edge in $\mathcal{L}$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TypedRelation {
    pub source: ConceptId,
    pub target: ConceptId,
    pub kind: RelationKind,
    pub weight: f64,
    pub context_tags: BTreeSet<String>,
    pub provenance: Provenance,
}

/// Compositional rule $c_1 \circ \dots \circ c_k \to c_{\text{out}}$ in $\mathcal{L}$.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CompositionalRule {
    pub id: String,
    pub lhs: Vec<ConceptId>,
    pub rhs: ConceptId,
    pub operator: String,
    pub preserves_invariants: Vec<String>,
}

/// Finite typed lexicon object in the semantic category $\mathcal{L}$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Lexicon {
    pub id: String,
    pub version: u32,
    pub concepts: BTreeMap<ConceptId, Concept>,
    pub relations: Vec<TypedRelation>,
    pub rules: Vec<CompositionalRule>,
    pub context_tags: BTreeSet<String>,
}

impl Lexicon {
    /// Validate internal referential integrity (all relation endpoints and rule
    /// participants exist in `concepts`, confidence in `[0, 1]`).
    pub fn validate(&self) -> Result<()> {
        for (id, concept) in &self.concepts {
            if &concept.id != id {
                bail!("concept key '{id}' mismatches embedded id '{}'", concept.id);
            }
            if !(0.0..=1.0).contains(&concept.confidence) || !concept.confidence.is_finite() {
                bail!("concept '{id}' has invalid confidence {}", concept.confidence);
            }
        }
        for rel in &self.relations {
            if !self.concepts.contains_key(&rel.source) {
                bail!("relation references missing source concept '{}'", rel.source);
            }
            if !self.concepts.contains_key(&rel.target) {
                bail!("relation references missing target concept '{}'", rel.target);
            }
            if !rel.weight.is_finite() {
                bail!("relation {}->{} has non-finite weight", rel.source, rel.target);
            }
        }
        for rule in &self.rules {
            if rule.lhs.is_empty() {
                bail!("rule '{}' must have non-empty lhs", rule.id);
            }
            for id in &rule.lhs {
                if !self.concepts.contains_key(id) {
                    bail!("rule '{}' lhs references missing concept '{id}'", rule.id);
                }
            }
            if !self.concepts.contains_key(&rule.rhs) {
                bail!("rule '{}' rhs references missing concept '{}'", rule.id, rule.rhs);
            }
        }
        Ok(())
    }

    /// Deterministic SHA-256 hash over canonical JSON representation.
    pub fn content_sha256(&self) -> String {
        let mut normalized = self.clone();
        normalized.canonicalize();
        let bytes = serde_json::to_vec(&normalized).expect("Lexicon serialization is infallible");
        let digest = Sha256::digest(&bytes);
        hex_encode(&digest)
    }

    /// Sort relation and rule vectors into canonical deterministic order.
    pub fn canonicalize(&mut self) {
        self.relations.sort_by(|a, b| {
            (&a.source, &a.target, &a.kind, a.weight.to_bits(), &a.context_tags, &a.provenance)
                .cmp(&(
                    &b.source,
                    &b.target,
                    &b.kind,
                    b.weight.to_bits(),
                    &b.context_tags,
                    &b.provenance,
                ))
        });
        self.rules.sort();
    }

    /// Restrict this lexicon to a subset of concept IDs (induced sub-lexicon
    /// on an open set $U_i$ for sheaf-like descent).
    pub fn restrict(&self, subset: &BTreeSet<ConceptId>, sub_id: &str) -> Lexicon {
        let concepts: BTreeMap<ConceptId, Concept> = self
            .concepts
            .iter()
            .filter(|(k, _)| subset.contains(*k))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let relations: Vec<TypedRelation> = self
            .relations
            .iter()
            .filter(|r| subset.contains(&r.source) && subset.contains(&r.target))
            .cloned()
            .collect();
        let rules: Vec<CompositionalRule> = self
            .rules
            .iter()
            .filter(|rule| {
                subset.contains(&rule.rhs) && rule.lhs.iter().all(|c| subset.contains(c))
            })
            .cloned()
            .collect();
        let mut out = Lexicon {
            id: sub_id.to_string(),
            version: self.version,
            concepts,
            relations,
            rules,
            context_tags: self.context_tags.clone(),
        };
        out.canonicalize();
        out
    }

    /// Canonical bounded Milestone-1 finite mathematical/ontological lexicon
    /// (8 typed concepts, 10 typed directed relations, 4 compositional rules,
    /// full provenance and context tags).
    pub fn canonical_milestone1_corpus() -> Lexicon {
        let prov_formal = |src: &str| Provenance {
            source_id: src.to_string(),
            author: "satori-foundation".to_string(),
            timestamp_utc: "2026-12-31T00:00:00Z".to_string(),
            claim_kind: ClaimKind::VerifiedTheorem,
            evidence_hash: Some(format!("sha256:{src}")),
        };
        let prov_emp = |src: &str| Provenance {
            source_id: src.to_string(),
            author: "satori-bench".to_string(),
            timestamp_utc: "2026-12-31T00:00:00Z".to_string(),
            claim_kind: ClaimKind::EmpiricalObservation,
            evidence_hash: Some(format!("sha256:{src}")),
        };

        let make_concept = |id: &str,
                            label: &str,
                            def: &str,
                            domain: &str,
                            props: &[(&str, &str)],
                            tags: &[&str],
                            prov: Provenance,
                            conf: f64|
         -> (ConceptId, Concept) {
            (
                id.to_string(),
                Concept {
                    id: id.to_string(),
                    label: label.to_string(),
                    definition: def.to_string(),
                    domain: domain.to_string(),
                    properties: props
                        .iter()
                        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                        .collect(),
                    context_tags: tags.iter().map(|t| (*t).to_string()).collect(),
                    provenance: prov,
                    confidence: conf,
                },
            )
        };

        let concepts: BTreeMap<ConceptId, Concept> = [
            make_concept(
                "c_lexicon",
                "SemanticLexicon",
                "Finite typed semantic object in category L",
                "semantics",
                &[("category", "L"), ("finite", "true")],
                &["phase1", "core"],
                prov_formal("def-L-001"),
                1.0,
            ),
            make_concept(
                "c_cga",
                "ConformalGA_Cl41",
                "Conformal geometric algebra Cl(4,1) of dimension 32",
                "geometry",
                &[("signature", "(4,1)"), ("dim", "32"), ("associative", "true")],
                &["phase1", "geometry"],
                prov_formal("def-G-cl41"),
                1.0,
            ),
            make_concept(
                "c_cd_tower",
                "CayleyDicksonTower",
                "Recursive doubling algebras R->C->H->O->S",
                "algebra",
                &[("zero_divisors_start", "16"), ("non_assoc_start", "8")],
                &["phase1", "algebra"],
                prov_formal("def-G-cd"),
                1.0,
            ),
            make_concept(
                "c_residual",
                "OffShellResidual",
                "Non-scalarized multivector and fiber residual witness",
                "geometry",
                &[("scalarized", "false"), ("preserves_grades", "0..5")],
                &["phase1", "residual"],
                prov_emp("exp-res-001"),
                0.96,
            ),
            make_concept(
                "c_witness",
                "ConstructiveWitness",
                "Dependent witness W(x) enabling D(E(x), W(x)) ~= x",
                "proofs",
                &[("constructive", "true"), ("dependent", "true")],
                &["phase1", "witness"],
                prov_formal("def-W-001"),
                0.99,
            ),
            make_concept(
                "c_horn",
                "SimplicialHorn",
                "Partial coherent boundary map Lambda^n_k -> X",
                "homotopy",
                &[("dimension", "2"), ("missing_face", "1")],
                &["phase1", "horn"],
                prov_formal("def-H-001"),
                1.0,
            ),
            make_concept(
                "c_species",
                "EnrichedJoyalSpecies",
                "Equivariant functor FinBij -> EnrichedWitnessSpace",
                "combinatorics",
                &[("equivariant", "true"), ("operadic", "true")],
                &["phase1", "species"],
                prov_formal("def-S-001"),
                0.95,
            ),
            make_concept(
                "c_obstruction",
                "ObstructionCertificate",
                "First-class machine-checkable proof that no filler exists",
                "proofs",
                &[("first_class", "true"), ("taxonomy_size", "8")],
                &["phase1", "safety"],
                prov_formal("def-O-001"),
                1.0,
            ),
        ]
        .into_iter()
        .collect();

        let make_rel = |s: &str, t: &str, kind: RelationKind, w: f64, tags: &[&str], p: Provenance| {
            TypedRelation {
                source: s.to_string(),
                target: t.to_string(),
                kind,
                weight: w,
                context_tags: tags.iter().map(|x| (*x).to_string()).collect(),
                provenance: p,
            }
        };

        let relations = vec![
            make_rel("c_lexicon", "c_cga", RelationKind::TransformsTo, 0.92, &["encode"], prov_emp("rel-01")),
            make_rel("c_cga", "c_residual", RelationKind::ComposedOf, 0.95, &["off_shell"], prov_formal("rel-02")),
            make_rel("c_residual", "c_witness", RelationKind::Subsumes, 0.88, &["witness"], prov_formal("rel-03")),
            make_rel("c_witness", "c_horn", RelationKind::TransformsTo, 0.91, &["lifting"], prov_formal("rel-04")),
            make_rel("c_horn", "c_obstruction", RelationKind::TransformsTo, 0.85, &["refutation"], prov_formal("rel-05")),
            make_rel("c_cd_tower", "c_obstruction", RelationKind::DependsOn, 0.97, &["degeneracy"], prov_formal("rel-06")),
            make_rel("c_species", "c_witness", RelationKind::Subsumes, 0.89, &["equivariance"], prov_formal("rel-07")),
            make_rel("c_lexicon", "c_species", RelationKind::TransformsTo, 0.87, &["relabeling"], prov_emp("rel-08")),
            make_rel("c_cga", "c_cd_tower", RelationKind::EquivTo, 0.50, &["comparison"], prov_emp("rel-09")),
            make_rel("c_obstruction", "c_witness", RelationKind::Contradicts, 0.80, &["duality"], prov_formal("rel-10")),
        ];

        let rules = vec![
            CompositionalRule {
                id: "rule_witnessed_encode".to_string(),
                lhs: vec!["c_lexicon".to_string(), "c_cga".to_string()],
                rhs: "c_residual".to_string(),
                operator: "encode_with_residual".to_string(),
                preserves_invariants: vec!["semantic_fidelity".to_string(), "non_scalarized".to_string()],
            },
            CompositionalRule {
                id: "rule_horn_lift".to_string(),
                lhs: vec!["c_residual".to_string(), "c_witness".to_string()],
                rhs: "c_horn".to_string(),
                operator: "relative_lift".to_string(),
                preserves_invariants: vec!["coherence".to_string()],
            },
            CompositionalRule {
                id: "rule_species_transport".to_string(),
                lhs: vec!["c_lexicon".to_string(), "c_species".to_string()],
                rhs: "c_witness".to_string(),
                operator: "equivariant_transport".to_string(),
                preserves_invariants: vec!["automorphism_equivariance".to_string()],
            },
            CompositionalRule {
                id: "rule_degeneracy_guard".to_string(),
                lhs: vec!["c_cd_tower".to_string(), "c_horn".to_string()],
                rhs: "c_obstruction".to_string(),
                operator: "detect_zero_divisor".to_string(),
                preserves_invariants: vec!["no_hallucinated_filler".to_string()],
            },
        ];

        let mut lex = Lexicon {
            id: "satori-milestone1-lexicon-v1".to_string(),
            version: 1,
            concepts,
            relations,
            rules,
            context_tags: ["zen8", "satori", "milestone1"]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        };
        lex.canonicalize();
        lex
    }
}

/// Morphism $f: L_1 \to L_2$ in the semantic category $\mathcal{L}$.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticMorphism {
    pub id: String,
    pub source_id: String,
    pub target_id: String,
    pub concept_map: BTreeMap<ConceptId, ConceptId>,
}

/// Verification report for whether a [`SemanticMorphism`] preserves typed
/// relations and compositional rules.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorphismVerification {
    pub total_defined: bool,
    pub injective: bool,
    pub surjective: bool,
    pub preserves_relations: bool,
    pub preserves_rules: bool,
    pub is_isomorphism: bool,
}

impl SemanticMorphism {
    /// Identity morphism on a lexicon.
    pub fn identity(lex: &Lexicon) -> Self {
        let concept_map = lex
            .concepts
            .keys()
            .map(|k| (k.clone(), k.clone()))
            .collect();
        Self {
            id: format!("id({})", lex.id),
            source_id: lex.id.clone(),
            target_id: lex.id.clone(),
            concept_map,
        }
    }

    /// Apply a bijective or relabeling morphism to construct the image lexicon.
    pub fn apply(&self, source: &Lexicon, target_lex_id: &str) -> Result<Lexicon> {
        let mut concepts = BTreeMap::new();
        for (old_id, concept) in &source.concepts {
            let Some(new_id) = self.concept_map.get(old_id) else {
                bail!("morphism '{}' is undefined on concept '{old_id}'", self.id);
            };
            if concepts.contains_key(new_id) {
                bail!(
                    "non-injective collision at target concept '{new_id}' in morphism '{}'",
                    self.id
                );
            }
            let mut mapped = concept.clone();
            mapped.id = new_id.clone();
            concepts.insert(new_id.clone(), mapped);
        }

        let mut relations = Vec::with_capacity(source.relations.len());
        for rel in &source.relations {
            let mut mapped = rel.clone();
            mapped.source = self.concept_map[&rel.source].clone();
            mapped.target = self.concept_map[&rel.target].clone();
            relations.push(mapped);
        }

        let mut rules = Vec::with_capacity(source.rules.len());
        for rule in &source.rules {
            let mut mapped = rule.clone();
            mapped.lhs = rule
                .lhs
                .iter()
                .map(|c| self.concept_map[c].clone())
                .collect();
            mapped.rhs = self.concept_map[&rule.rhs].clone();
            rules.push(mapped);
        }

        let mut out = Lexicon {
            id: target_lex_id.to_string(),
            version: source.version,
            concepts,
            relations,
            rules,
            context_tags: source.context_tags.clone(),
        };
        out.canonicalize();
        Ok(out)
    }

    /// Category composition $(g \circ f)(x) = g(f(x))$.
    pub fn compose(&self, next: &SemanticMorphism) -> Result<SemanticMorphism> {
        let mut composed = BTreeMap::new();
        for (k, mid) in &self.concept_map {
            let Some(dst) = next.concept_map.get(mid) else {
                bail!(
                    "cannot compose {} -> {}: missing image for '{}'",
                    self.id,
                    next.id,
                    mid
                );
            };
            composed.insert(k.clone(), dst.clone());
        }
        Ok(SemanticMorphism {
            id: format!("{} o {}", next.id, self.id),
            source_id: self.source_id.clone(),
            target_id: next.target_id.clone(),
            concept_map: composed,
        })
    }

    /// Verify homomorphism/isomorphism properties between `source` and `target`.
    pub fn verify_homomorphism(&self, source: &Lexicon, target: &Lexicon) -> MorphismVerification {
        let total_defined = source
            .concepts
            .keys()
            .all(|k| self.concept_map.get(k).is_some_and(|v| target.concepts.contains_key(v)));
        let images: BTreeSet<&ConceptId> = self.concept_map.values().collect();
        let injective = images.len() == self.concept_map.len();
        let surjective = target.concepts.keys().all(|k| images.contains(k));

        let preserves_relations = total_defined
            && source.relations.iter().all(|r| {
                let ms = &self.concept_map[&r.source];
                let mt = &self.concept_map[&r.target];
                target.relations.iter().any(|tr| {
                    &tr.source == ms
                        && &tr.target == mt
                        && tr.kind == r.kind
                        && (tr.weight - r.weight).abs() < 1e-9
                })
            });

        let preserves_rules = total_defined
            && source.rules.iter().all(|rule| {
                let mlhs: Vec<ConceptId> =
                    rule.lhs.iter().map(|c| self.concept_map[c].clone()).collect();
                let mrhs = &self.concept_map[&rule.rhs];
                target.rules.iter().any(|tr| {
                    tr.lhs == mlhs
                        && &tr.rhs == mrhs
                        && tr.operator == rule.operator
                        && tr.preserves_invariants == rule.preserves_invariants
                })
            });

        let is_isomorphism = total_defined
            && injective
            && surjective
            && preserves_relations
            && preserves_rules
            && source.relations.len() == target.relations.len()
            && source.rules.len() == target.rules.len();

        MorphismVerification {
            total_defined,
            injective,
            surjective,
            preserves_relations,
            preserves_rules,
            is_isomorphism,
        }
    }
}

/// Quantitative structural and semantic-property equivalence report between two
/// lexicons $a, b \in \mathcal{L}$ (Spec §4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EquivalenceReport {
    pub exact_structural_match: bool,
    pub exact_semantic_property_match: bool,
    pub fidelity_score: f64,
    pub concept_recall: f64,
    pub concept_precision: f64,
    pub relation_f1: f64,
    pub rule_preservation: f64,
    pub property_preservation: f64,
    pub context_preservation: f64,
    pub provenance_preservation: f64,
    pub missing_concepts: Vec<ConceptId>,
    pub extra_concepts: Vec<ConceptId>,
    pub missing_relations: usize,
    pub extra_relations: usize,
    pub broken_rules: Vec<String>,
    pub property_mismatches: usize,
}

/// Exact structural & semantic-property equivalence checker `equiv(a, b)`.
///
/// Compares ground truth `a` against reconstructed/candidate lexicon `b`,
/// returning both strict boolean equivalence and a bounded quantitative
/// fidelity score in `[0.0, 1.0]`.
pub fn equiv(a: &Lexicon, b: &Lexicon) -> EquivalenceReport {
    let a_ids: BTreeSet<&ConceptId> = a.concepts.keys().collect();
    let b_ids: BTreeSet<&ConceptId> = b.concepts.keys().collect();

    let missing_concepts: Vec<ConceptId> = a_ids.difference(&b_ids).map(|s| (*s).clone()).collect();
    let extra_concepts: Vec<ConceptId> = b_ids.difference(&a_ids).map(|s| (*s).clone()).collect();
    let common_concepts: Vec<&ConceptId> = a_ids.intersection(&b_ids).copied().collect();

    let concept_recall = if a.concepts.is_empty() {
        1.0
    } else {
        common_concepts.len() as f64 / a.concepts.len() as f64
    };
    let concept_precision = if b.concepts.is_empty() {
        if a.concepts.is_empty() { 1.0 } else { 0.0 }
    } else {
        common_concepts.len() as f64 / b.concepts.len() as f64
    };

    // Concept-level semantic property, context tag, and provenance checks.
    let mut total_props = 0usize;
    let mut matched_props = 0usize;
    let mut property_mismatches = 0usize;
    let mut total_ctx = 0usize;
    let mut matched_ctx = 0usize;
    let mut matched_prov = 0usize;

    for (cid, ca) in &a.concepts {
        total_props += ca.properties.len() + 3; // label, definition, domain + properties
        total_ctx += ca.context_tags.len();
        if let Some(cb) = b.concepts.get(cid) {
            if ca.label == cb.label {
                matched_props += 1;
            } else {
                property_mismatches += 1;
            }
            if ca.definition == cb.definition {
                matched_props += 1;
            } else {
                property_mismatches += 1;
            }
            if ca.domain == cb.domain {
                matched_props += 1;
            } else {
                property_mismatches += 1;
            }
            for (pk, pv) in &ca.properties {
                if cb.properties.get(pk) == Some(pv) {
                    matched_props += 1;
                } else {
                    property_mismatches += 1;
                }
            }
            property_mismatches += cb
                .properties
                .keys()
                .filter(|k| !ca.properties.contains_key(*k))
                .count();
            matched_ctx += ca.context_tags.intersection(&cb.context_tags).count();
            if ca.provenance == cb.provenance && (ca.confidence - cb.confidence).abs() < 1e-6 {
                matched_prov += 1;
            }
        } else {
            property_mismatches += ca.properties.len() + 3;
        }
    }

    let property_preservation = if total_props == 0 {
        1.0
    } else {
        matched_props as f64 / total_props as f64
    };
    let context_preservation = if total_ctx == 0 {
        1.0
    } else {
        matched_ctx as f64 / total_ctx as f64
    };
    let provenance_preservation = if a.concepts.is_empty() {
        1.0
    } else {
        matched_prov as f64 / a.concepts.len() as f64
    };

    // Relation matching (source, target, kind, weight within 1e-4).
    let mut matched_rels = 0usize;
    for ra in &a.relations {
        if b.relations.iter().any(|rb| {
            rb.source == ra.source
                && rb.target == ra.target
                && rb.kind == ra.kind
                && (rb.weight - ra.weight).abs() < 1e-4
        }) {
            matched_rels += 1;
        }
    }
    let missing_relations = a.relations.len().saturating_sub(matched_rels);
    let extra_relations = b.relations.len().saturating_sub(matched_rels);
    let relation_f1 = if a.relations.is_empty() && b.relations.is_empty() {
        1.0
    } else if a.relations.len() + b.relations.len() == 0 {
        0.0
    } else {
        (2.0 * matched_rels as f64) / (a.relations.len() + b.relations.len()) as f64
    };

    // Compositional rule preservation.
    let mut matched_rules = 0usize;
    let mut broken_rules = Vec::new();
    for rule_a in &a.rules {
        if b.rules.iter().any(|rule_b| rule_b == rule_a) {
            matched_rules += 1;
        } else {
            broken_rules.push(rule_a.id.clone());
        }
    }
    let rule_preservation = if a.rules.is_empty() {
        1.0
    } else {
        matched_rules as f64 / a.rules.len() as f64
    };

    let concept_f1 = if concept_recall + concept_precision > 0.0 {
        2.0 * concept_recall * concept_precision / (concept_recall + concept_precision)
    } else {
        0.0
    };

    // Weighted composite fidelity strictly in [0.0, 1.0]. Using integer weights
    // divided by 1000.0 avoids binary-float 0.9999999999999999 drift at exact 1.0.
    let raw_fidelity = ((250.0 * concept_f1
        + 250.0 * relation_f1
        + 200.0 * rule_preservation
        + 150.0 * property_preservation
        + 75.0 * context_preservation
        + 75.0 * provenance_preservation)
        / 1000.0)
        .clamp(0.0, 1.0);

    let exact_structural_match = missing_concepts.is_empty()
        && extra_concepts.is_empty()
        && missing_relations == 0
        && extra_relations == 0
        && broken_rules.is_empty()
        && a.rules.len() == b.rules.len();

    let exact_semantic_property_match = exact_structural_match
        && property_mismatches == 0
        && (context_preservation - 1.0).abs() < 1e-12
        && (provenance_preservation - 1.0).abs() < 1e-12
        && a.context_tags == b.context_tags;

    let fidelity_score = if exact_semantic_property_match {
        1.0
    } else {
        raw_fidelity
    };

    EquivalenceReport {
        exact_structural_match,
        exact_semantic_property_match,
        fidelity_score,
        concept_recall,
        concept_precision,
        relation_f1,
        rule_preservation,
        property_preservation,
        context_preservation,
        provenance_preservation,
        missing_concepts,
        extra_concepts,
        missing_relations,
        extra_relations,
        broken_rules,
        property_mismatches,
    }
}

/// Compare two lexicons up to an explicit concept relabeling bijection
/// $\sigma: V(a) \to V(b)$ (Joyal-species / cross-agent isomorphism check).
pub fn equiv_up_to_relabeling(
    a: &Lexicon,
    b: &Lexicon,
    relabeling: &BTreeMap<ConceptId, ConceptId>,
) -> Result<EquivalenceReport> {
    let morph = SemanticMorphism {
        id: "equiv-relabeling".to_string(),
        source_id: a.id.clone(),
        target_id: b.id.clone(),
        concept_map: relabeling.clone(),
    };
    let relabeled = morph.apply(a, &b.id)?;
    Ok(equiv(&relabeled, b))
}

pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}
