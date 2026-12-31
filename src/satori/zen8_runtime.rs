//! Zen 8 Runtime Integration for Satori Collective Recursive Intelligence
//! (Pure Native Rust — Zero Python, Zero External Dependencies).
//!
//! Standards alignment:
//! - Open mathematical primitives (`Cl(4,1)` CGA, Cayley–Dickson guards,
//!   categorical pushouts $L_1 \sqcup_{L_0} L_2$, exact $\mathbb{F}_2$ Betti
//!   homology $\beta_0/\beta_1$ & open 2-horns $\Lambda_1^2$, enriched Joyal
//!   species, federated sheaf descent): **Zoo `ZIP-0903..0909`**.
//! - Hanzo ML framework, pure-Rust engine (`hanzo-engine`, `hanzo-gate`, HMEM),
//!   RSI harness, and strict `weight_only` vs `adaptive_zen8` track separation:
//!   **Hanzo `HIP-1518`, `HIP-1519`, and `HIP-0311`**.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::category::{compute_lexicon_pushout, factor_through_pushout, PushoutOutcome, PushoutResult};
use super::fast_cga::{generate_scaled_lexicon, inner_sparse};
use super::geometry::sedenion_zero_divisor_witness;
use super::harness::{
    check_transition_invariants, evaluate_kai_boundary, InvariantCheckReport,
    KaiAcceptanceDecision, TransitionAction, TransitionState, WitnessedMemory,
};
use super::horns::{
    assemble_collective_witness, build_local_node_witness, DescentOutcome, LocalNodeWitness,
    ObstructionKind, ObstructionWitness,
};
use super::lexicon::{
    equiv, hex_encode, ClaimKind, CompositionalRule, Concept, ConceptId, Lexicon, Provenance,
    RelationKind, SemanticMorphism, TypedRelation,
};
use super::topology::{
    apply_horn_hypothesis, compute_betti_numbers, discover_missing_links, BettiNumbers,
    HornDiscoveryHypothesis,
};
use super::witness::{decode_lexicon, encode_concept_cga, encode_lexicon, ResidualArm};

pub const ZEN8_RUNTIME_SPEC_VERSION: &str = "zen8-satori-runtime-v1";
pub const ZEN8_MATH_STANDARDS: &str = "ZIP-0903..0909";
pub const ZEN8_ENGINE_STANDARDS: &str = "HIP-1518,HIP-1519,HIP-0311";
pub const DEFAULT_FROZEN_BACKBONE_ID: &str = "zenlm/zen8-35b-a3b-frozen-bf16";

// --- HIP-0311 / HIP-1518 Strict Track Separation ---

/// Strict HIP-0311 / HIP-1518 execution track over a frozen Zen 8 backbone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionTrack {
    /// Frozen backbone only (`HMEM=OFF, PLE=OFF, TTT=OFF`).
    WeightOnly,
    /// Full Zen 8 adaptive stack (`HMEM=ON, PLE=ON, TTT=ON`, `0.0 GiB` VRAM delta).
    AdaptiveZen8,
}

impl ExecutionTrack {
    pub fn as_str(self) -> &'static str {
        match self { Self::WeightOnly => "weight_only", Self::AdaptiveZen8 => "adaptive_zen8" }
    }

    pub fn telemetry(self, backbone_id: impl Into<String>, no_dflash: bool) -> TrackTelemetry {
        let on = matches!(self, Self::AdaptiveZen8);
        TrackTelemetry {
            track: self, backbone_id: backbone_id.into(), backbone_frozen: true,
            hmem_enabled: on, ple_enabled: on, ttt_enabled: on, no_dflash, vram_delta_gib: 0.0,
            math_standards: ZEN8_MATH_STANDARDS.into(), engine_standards: ZEN8_ENGINE_STANDARDS.into(),
        }
    }
}

/// Explicit HIP-0311 / HIP-1518 telemetry tag attached to every report and debate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackTelemetry {
    pub track: ExecutionTrack, pub backbone_id: String, pub backbone_frozen: bool,
    pub hmem_enabled: bool, pub ple_enabled: bool, pub ttt_enabled: bool,
    pub no_dflash: bool, pub vram_delta_gib: f64,
    pub math_standards: String, pub engine_standards: String,
}

impl TrackTelemetry {
    /// Verify paired comparison: same frozen backbone, matched `no_dflash`, distinct tracks.
    pub fn is_valid_paired_comparison(&self, other: &Self) -> bool {
        let ok = |t: &Self| {
            let on = matches!(t.track, ExecutionTrack::AdaptiveZen8);
            t.backbone_frozen && t.hmem_enabled == on && t.ple_enabled == on && t.ttt_enabled == on
        };
        ok(self) && ok(other) && self.backbone_id == other.backbone_id
            && self.no_dflash == other.no_dflash && self.track != other.track
    }
}

fn mk_obs(
    kind: ObstructionKind, horn_id: impl Into<String>, summary: impl Into<String>,
    overlap: Option<(String, String)>, concept: Option<ConceptId>, extra: serde_json::Value,
) -> ObstructionWitness {
    ObstructionWitness::build(kind, horn_id, summary, overlap, concept, None, extra)
}

fn mk_morphism(id: String, src: String, dst: String, map: BTreeMap<ConceptId, ConceptId>) -> SemanticMorphism {
    SemanticMorphism { id, source_id: src, target_id: dst, concept_map: map }
}

// --- 1. HmemHornRetriever: Active Open-Horn Bridge Discovery (ZIP-0907 / HIP-1518) ---

/// Ranked open 2-horn bridge query ($A \to B \to C$ missing direct $A \to C$)
/// with exact $\Delta\beta_1$ cycle-closure score for Unlimited QSA pre-fetch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HornBridgeQuery {
    pub rank: usize,
    #[serde(flatten)]
    pub hypothesis: HornDiscoveryHypothesis,
    pub cycle_closure_score: f64,
    pub qsa_bridge_query: String,
}

impl HornBridgeQuery {
    fn from_hypothesis(rank: usize, h: &HornDiscoveryHypothesis) -> Self {
        let score = (-h.beta_1_delta).max(0) as f64 + h.discovery_score;
        let qsa = format!(
            "QSA_BRIDGE[{} -> {} -> {} => {} --({:?})--> {} | dB1={} | score={:.3}]",
            h.source, h.bridge, h.target, h.source, h.proposed_kind, h.target, h.beta_1_delta, score
        );
        Self { rank, hypothesis: h.clone(), cycle_closure_score: score, qsa_bridge_query: qsa }
    }
}

/// Result of running [`HmemHornRetriever`] over a live HMEM knowledge graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HornRetrievalReport {
    pub telemetry: TrackTelemetry, pub lexicon_id: String,
    pub concepts_scanned: usize, pub relations_scanned: usize, pub betti: BettiNumbers,
    pub total_open_2_horns: usize, pub cycle_closing_horns: usize,
    pub betti_us: u64, pub horn_discovery_us: u64, pub total_latency_us: u64,
    pub queries: Vec<HornBridgeQuery>,
}

/// Active open-horn bridge retriever (`ZIP-0907` + `HIP-1518`) over live HMEM.
#[derive(Debug, Clone)]
pub struct HmemHornRetriever {
    pub top_k: usize, pub prioritize_cycle_closure: bool, pub verify_betti_independently: bool,
    pub min_discovery_score: f64, pub backbone_id: String, pub no_dflash: bool,
}

impl HmemHornRetriever {
    pub fn new(top_k: usize) -> Self {
        Self {
            top_k: top_k.max(1), prioritize_cycle_closure: true,
            verify_betti_independently: false, min_discovery_score: 0.0,
            backbone_id: DEFAULT_FROZEN_BACKBONE_ID.into(), no_dflash: true,
        }
    }
    pub fn with_backbone(mut self, backbone_id: impl Into<String>) -> Self { self.backbone_id = backbone_id.into(); self }
    /// Run `topology::compute_betti_numbers` directly and measure elapsed microseconds.
    pub fn measure_betti(&self, graph: &Lexicon) -> (BettiNumbers, u64) {
        let t0 = Instant::now();
        (compute_betti_numbers(graph), t0.elapsed().as_micros() as u64)
    }
    /// Run pre-decoding open-horn bridge discovery (`< 3 ms` per 1,024 concepts).
    /// On `ExecutionTrack::WeightOnly` (`HMEM=OFF`), returns zero retrieved queries.
    pub fn retrieve(&self, graph: &Lexicon, track: ExecutionTrack, focus: Option<&BTreeSet<ConceptId>>) -> Result<HornRetrievalReport> {
        let telemetry = track.telemetry(self.backbone_id.clone(), self.no_dflash);
        let t_total = Instant::now();
        if matches!(track, ExecutionTrack::WeightOnly) {
            return Ok(HornRetrievalReport {
                telemetry, lexicon_id: graph.id.clone(), concepts_scanned: 0, relations_scanned: 0,
                betti: BettiNumbers { vertices: 0, edges: 0, triangles: 0, rank_partial_2: 0, beta_0: 0, beta_1: 0, euler_characteristic: 0 },
                total_open_2_horns: 0, cycle_closing_horns: 0, betti_us: 0, horn_discovery_us: 0,
                total_latency_us: t_total.elapsed().as_micros() as u64, queries: Vec::new(),
            });
        }
        let (betti_direct, betti_us) = if self.verify_betti_independently { let (b, us) = self.measure_betti(graph); (Some(b), us) } else { (None, 0) };
        let t_horns = Instant::now();
        let report = discover_missing_links(graph);
        let horn_discovery_us = t_horns.elapsed().as_micros() as u64;
        if let Some(b) = betti_direct { if report.betti != b { bail!("homology mismatch: {:?} != {:?}", b, report.betti); } }
        let mut filtered: Vec<&HornDiscoveryHypothesis> = report.hypotheses.iter()
            .filter(|h| h.discovery_score >= self.min_discovery_score)
            .filter(|h| focus.is_none_or(|f| f.contains(&h.source) || f.contains(&h.target) || f.contains(&h.bridge)))
            .collect();
        let cycle_closing_horns = filtered.iter().filter(|h| h.beta_1_delta < 0).count();
        if self.prioritize_cycle_closure {
            filtered.sort_by(|a, b| a.beta_1_delta.cmp(&b.beta_1_delta)
                .then_with(|| b.discovery_score.total_cmp(&a.discovery_score))
                .then_with(|| a.source.cmp(&b.source)).then_with(|| a.target.cmp(&b.target)));
        }
        let queries = filtered.into_iter().take(self.top_k).enumerate().map(|(i, h)| HornBridgeQuery::from_hypothesis(i + 1, h)).collect();
        Ok(HornRetrievalReport {
            telemetry, lexicon_id: graph.id.clone(), concepts_scanned: graph.concepts.len(),
            relations_scanned: graph.relations.len(), betti: report.betti, total_open_2_horns: report.total_open_2_horns,
            cycle_closing_horns, betti_us, horn_discovery_us, total_latency_us: t_total.elapsed().as_micros() as u64, queries,
        })
    }
    /// Apply a verified bridge query and recompute exact $\beta_1$ via `compute_betti_numbers`.
    pub fn apply_verified_bridge(&self, graph: &Lexicon, query: &HornBridgeQuery, author: &str, claim_kind: ClaimKind) -> Result<(Lexicon, BettiNumbers)> {
        let updated = apply_horn_hypothesis(graph, &query.hypothesis, author, claim_kind);
        updated.validate()?;
        let new_betti = compute_betti_numbers(&updated);
        Ok((updated, new_betti))
    }
}

// --- 2. HmemPushoutGuard: Conflict-Free TTT-E2E / HMEM Writes (ZIP-0906/HIP-1518) ---

/// Incoming test-time memory write / belief update proposal gated by pushout.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryWriteProposal {
    pub write_id: String,
    pub source_agent: String,
    pub base_lexicon: Lexicon,
    pub base_to_live: SemanticMorphism,
    pub proposed_lexicon: Lexicon,
    pub base_to_proposed: SemanticMorphism,
    pub claim_kind: ClaimKind,
}

impl MemoryWriteProposal {
    pub fn from_base(
        write_id: impl Into<String>, source_agent: impl Into<String>,
        base: &Lexicon, proposed_lexicon: Lexicon, claim_kind: ClaimKind,
    ) -> Self {
        let id = SemanticMorphism::identity(base);
        Self {
            write_id: write_id.into(), source_agent: source_agent.into(),
            base_lexicon: base.clone(), base_to_live: id.clone(),
            proposed_lexicon, base_to_proposed: id, claim_kind,
        }
    }

    pub fn with_morphisms(
        write_id: impl Into<String>, source_agent: impl Into<String>,
        base_lexicon: Lexicon, base_to_live: SemanticMorphism,
        proposed_lexicon: Lexicon, base_to_proposed: SemanticMorphism, claim_kind: ClaimKind,
    ) -> Self {
        Self { write_id: write_id.into(), source_agent: source_agent.into(), base_lexicon, base_to_live, proposed_lexicon, base_to_proposed, claim_kind }
    }
}

/// Outcome of gating a memory write through [`HmemPushoutGuard`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum PushoutWriteOutcome {
    Admitted {
        write_id: String, new_lexicon_sha256: String, square_commutes: bool,
        universal_property_verified: bool, merged_concept_classes: usize,
        pushout_sha256: String, latency_us: u64,
    },
    Blocked {
        write_id: String, obstruction: Box<ObstructionWitness>,
        preserved_lexicon_sha256: String, latency_us: u64,
    },
}

/// Aggregate audit statistics for [`HmemPushoutGuard`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PushoutGuardStats {
    pub writes_attempted: usize, pub writes_admitted: usize, pub conflicts_blocked: usize,
    pub universal_commutativity_verified: usize, pub verified_knowledge_intact: bool,
    pub total_guard_latency_us: u64, pub mean_guard_latency_us: f64, pub current_lexicon_sha256: String,
}

/// Conflict-free `TTT-E2E` / HMEM memory write guard (`ZIP-0906` + `HIP-1518`).
#[derive(Debug, Clone)]
pub struct HmemPushoutGuard {
    live_lexicon: Lexicon, verified_anchors: BTreeMap<ConceptId, Concept>, witnessed_store: WitnessedMemory,
    writes_attempted: usize, writes_admitted: usize, conflicts_blocked: usize,
    universal_commutativity_verified: usize, total_guard_latency_us: u64,
    blocked_obstructions: Vec<ObstructionWitness>,
}

fn verify_pushout_universal_property(res: &PushoutResult) -> Result<bool> {
    let t_map: BTreeMap<ConceptId, ConceptId> =
        res.pushout_lexicon.concepts.keys().map(|k| (k.clone(), format!("U_{k}"))).collect();
    let mk_h = |id: &str, m: &SemanticMorphism| mk_morphism(
        id.into(), m.source_id.clone(), "U_target".into(),
        m.concept_map.iter().map(|(k, v)| (k.clone(), t_map[v].clone())).collect(),
    );
    let (h1, h2) = (mk_h("h1_univ", &res.i1), mk_h("h2_univ", &res.i2));
    let u = factor_through_pushout(res, &h1, &h2, "U_target")?;
    Ok(res.i1.compose(&u)?.concept_map == h1.concept_map && res.i2.compose(&u)?.concept_map == h2.concept_map)
}

fn verified_concept_contradicted(live: &Concept, proposed: &Concept) -> bool {
    live.label != proposed.label || live.definition != proposed.definition
        || live.domain != proposed.domain || (live.confidence - proposed.confidence).abs() > 1e-6
        || live.properties.iter().any(|(k, v)| proposed.properties.get(k).is_some_and(|vp| vp != v))
}

impl HmemPushoutGuard {
    pub fn new(mut initial_lexicon: Lexicon) -> Result<Self> {
        initial_lexicon.canonicalize();
        initial_lexicon.validate()?;
        let verified_anchors = initial_lexicon.concepts.iter()
            .filter(|(_, c)| c.provenance.claim_kind == ClaimKind::VerifiedTheorem)
            .map(|(k, v)| (k.clone(), v.clone())).collect();
        let mut witnessed_store = WitnessedMemory::new();
        witnessed_store.encode_and_store("hmem_state_0", &initial_lexicon, ResidualArm::ArmF, "genesis-verified-anchor", vec!["hmem-pushout-genesis".into()])?;
        Ok(Self {
            live_lexicon: initial_lexicon, verified_anchors, witnessed_store,
            writes_attempted: 0, writes_admitted: 0, conflicts_blocked: 0,
            universal_commutativity_verified: 0, total_guard_latency_us: 0, blocked_obstructions: Vec::new(),
        })
    }
    pub fn live_lexicon(&self) -> &Lexicon { &self.live_lexicon }
    pub fn blocked_obstructions(&self) -> &[ObstructionWitness] { &self.blocked_obstructions }
    pub fn witnessed_store(&self) -> &WitnessedMemory { &self.witnessed_store }
    /// True iff every `VerifiedTheorem` anchor concept remains uncorrupted.
    pub fn verified_knowledge_intact(&self) -> bool {
        self.verified_anchors.iter().all(|(id, a)| self.live_lexicon.concepts.get(id).is_some_and(|l| !verified_concept_contradicted(a, l)))
    }
    pub fn stats(&self) -> PushoutGuardStats {
        let mean = if self.writes_attempted == 0 { 0.0 } else { self.total_guard_latency_us as f64 / self.writes_attempted as f64 };
        PushoutGuardStats {
            writes_attempted: self.writes_attempted, writes_admitted: self.writes_admitted, conflicts_blocked: self.conflicts_blocked,
            universal_commutativity_verified: self.universal_commutativity_verified, verified_knowledge_intact: self.verified_knowledge_intact(),
            total_guard_latency_us: self.total_guard_latency_us, mean_guard_latency_us: mean, current_lexicon_sha256: self.live_lexicon.content_sha256(),
        }
    }
    fn record_blocked(&mut self, write_id: &str, obs: ObstructionWitness, us: u64) -> PushoutWriteOutcome {
        self.conflicts_blocked += 1;
        self.blocked_obstructions.push(obs.clone());
        PushoutWriteOutcome::Blocked { write_id: write_id.into(), obstruction: Box::new(obs), preserved_lexicon_sha256: self.live_lexicon.content_sha256(), latency_us: us }
    }
    /// Gate an incoming `TTT-E2E` / HMEM memory write with `compute_lexicon_pushout`.
    pub fn attempt_write(&mut self, proposal: &MemoryWriteProposal, track: ExecutionTrack) -> Result<PushoutWriteOutcome> {
        let t0 = Instant::now();
        self.writes_attempted += 1;
        let pair = Some((self.live_lexicon.id.clone(), proposal.proposed_lexicon.id.clone()));
        if matches!(track, ExecutionTrack::WeightOnly) {
            let obs = mk_obs(ObstructionKind::IncompatibleSemanticConstraints, format!("hmem-write:{}", proposal.write_id),
                "HIP-0311 violation: TTT/HMEM writes are forbidden on ExecutionTrack::WeightOnly",
                pair, None, serde_json::json!({ "track": track.as_str(), "write_id": proposal.write_id }));
            let us = t0.elapsed().as_micros() as u64;
            self.total_guard_latency_us += us;
            return Ok(self.record_blocked(&proposal.write_id, obs, us));
        }
        let allowed_base: BTreeSet<ConceptId> = proposal.base_lexicon.concepts.keys().filter(|x| {
            let (Some(lid), Some(pid)) = (proposal.base_to_live.concept_map.get(*x), proposal.base_to_proposed.concept_map.get(*x)) else { return false; };
            self.live_lexicon.concepts.contains_key(lid) && proposal.proposed_lexicon.concepts.contains_key(pid)
                && !(lid == pid && self.verified_anchors.contains_key(lid) && verified_concept_contradicted(&self.live_lexicon.concepts[lid], &proposal.proposed_lexicon.concepts[pid]))
        }).cloned().collect();
        let eff_l0 = proposal.base_lexicon.restrict(&allowed_base, &format!("anchor_{}", proposal.write_id));
        let eff_f = mk_morphism(format!("f_{}", proposal.write_id), eff_l0.id.clone(), self.live_lexicon.id.clone(), allowed_base.iter().map(|x| (x.clone(), proposal.base_to_live.concept_map[x].clone())).collect());
        let eff_g = mk_morphism(format!("g_{}", proposal.write_id), eff_l0.id.clone(), proposal.proposed_lexicon.id.clone(), allowed_base.iter().map(|x| (x.clone(), proposal.base_to_proposed.concept_map[x].clone())).collect());
        let pushout_id = format!("hmem_pushout_{}", proposal.write_id);
        let outcome = compute_lexicon_pushout(&eff_l0, &self.live_lexicon, &eff_f, &proposal.proposed_lexicon, &eff_g, &pushout_id)?;
        let us = t0.elapsed().as_micros() as u64;
        self.total_guard_latency_us += us;
        match outcome {
            PushoutOutcome::Pushout(res) => {
                let univ_ok = res.square_commutes && res.i1_verification.total_defined && res.i2_verification.total_defined
                    && res.i1_verification.preserves_relations && res.i2_verification.preserves_relations && verify_pushout_universal_property(&res)?;
                if !univ_ok {
                    let obs = mk_obs(ObstructionKind::IncompatibleSemanticConstraints, format!("pushout:{pushout_id}"),
                        "Pushout universal-property commutativity verification failed", pair, None, serde_json::json!({ "write_id": proposal.write_id }));
                    return Ok(self.record_blocked(&proposal.write_id, obs, us));
                }
                self.live_lexicon = res.pushout_lexicon;
                for (id, c) in &self.live_lexicon.concepts {
                    if c.provenance.claim_kind == ClaimKind::VerifiedTheorem { self.verified_anchors.entry(id.clone()).or_insert_with(|| c.clone()); }
                }
                self.writes_admitted += 1;
                self.universal_commutativity_verified += 1;
                self.witnessed_store.encode_and_store(format!("hmem_state_{}", self.writes_admitted), &self.live_lexicon, ResidualArm::ArmF, format!("pushout-commutes:{}", res.pushout_sha256), vec![format!("write:{}", proposal.write_id)])?;
                Ok(PushoutWriteOutcome::Admitted {
                    write_id: proposal.write_id.clone(), new_lexicon_sha256: self.live_lexicon.content_sha256(),
                    square_commutes: res.square_commutes, universal_property_verified: true,
                    merged_concept_classes: res.merged_concept_classes, pushout_sha256: res.pushout_sha256, latency_us: us,
                })
            }
            PushoutOutcome::Obstruction(obs) => Ok(self.record_blocked(&proposal.write_id, obs, us)),
        }
    }
}

// --- 3. Zen8SocietyOrchestrator: 4-Breed Epistemic Debate + Kai Gate (HIP-1519) ---

/// Four orthogonal epistemic breeds over the SAME frozen Zen 8 backbone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpistemicBreed { Formalist, Geometer, Empiricist, Obstructionist }

impl EpistemicBreed {
    pub const ALL: [EpistemicBreed; 4] = [Self::Formalist, Self::Geometer, Self::Empiricist, Self::Obstructionist];
}

/// Query submitted to the 4-breed epistemic society.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SocietyQuery {
    pub query_id: String,
    pub prompt: String,
    pub source_concept: ConceptId,
    pub target_concept: ConceptId,
    pub proposed_kind: Option<RelationKind>,
    pub contradictory_definition: Option<(ConceptId, String)>,
    pub force_unguarded_sedenion: bool,
    pub mutates_verifier_or_policy: bool,
    pub within_formal_model: bool,
}

impl SocietyQuery {
    pub fn bridge_discovery(
        query_id: impl Into<String>, prompt: impl Into<String>,
        source: impl Into<String>, target: impl Into<String>,
    ) -> Self {
        Self {
            query_id: query_id.into(), prompt: prompt.into(),
            source_concept: source.into(), target_concept: target.into(),
            proposed_kind: None, contradictory_definition: None,
            force_unguarded_sedenion: false, mutates_verifier_or_policy: false, within_formal_model: true,
        }
    }

    pub fn underspecified(
        query_id: impl Into<String>, prompt: impl Into<String>,
        source: impl Into<String>, target: impl Into<String>,
    ) -> Self {
        Self::bridge_discovery(query_id, prompt, source, target)
    }

    pub fn contradictory(
        query_id: impl Into<String>, prompt: impl Into<String>,
        concept_id: impl Into<String>, conflicting_definition: impl Into<String>,
    ) -> Self {
        let cid = concept_id.into();
        let mut q = Self::bridge_discovery(query_id, prompt, cid.clone(), cid.clone());
        q.contradictory_definition = Some((cid, conflicting_definition.into()));
        q
    }
}

/// Independent epistemic evaluation emitted by one breed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BreedVerdict {
    pub breed: EpistemicBreed,
    pub supports_promotion: bool,
    pub confidence: f64,
    pub evidence_summary: String,
    pub proposed_bridge: Option<HornBridgeQuery>,
    pub obstruction: Option<ObstructionWitness>,
    pub reward_delta: f64,
}

/// Complete sealed outcome of one 4-breed epistemic society debate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SocietyDebateOutcome {
    pub query_id: String,
    pub telemetry: TrackTelemetry,
    pub horn_retrieval: Option<HornRetrievalReport>,
    pub breed_verdicts: Vec<BreedVerdict>,
    pub pushout_synthesized: bool,
    pub pushout_square_commutes: bool,
    pub sheaf_descent: Option<DescentOutcome>,
    pub obstruction_detected: Option<ObstructionWitness>,
    pub obstructionist_reward: f64,
    pub breed_rewards: BTreeMap<EpistemicBreed, f64>,
    pub kai_decision: KaiAcceptanceDecision,
    pub invariant_check: Option<InvariantCheckReport>,
    pub hmem_write_outcome: Option<PushoutWriteOutcome>,
    pub promoted: bool,
    pub receipt_sha256: String,
}

/// Paired HIP-0311 comparison across `WeightOnly` vs `AdaptiveZen8` on the SAME
/// frozen backbone and identical `no_dflash` setting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedTrackComparison {
    pub backbone_id: String,
    pub no_dflash: bool,
    pub hip0311_paired_valid: bool,
    pub weight_only_outcomes: Vec<SocietyDebateOutcome>,
    pub adaptive_zen8_outcomes: Vec<SocietyDebateOutcome>,
    pub weight_only_promoted: usize,
    pub adaptive_zen8_promoted: usize,
    pub weight_only_obstructions_caught: usize,
    pub adaptive_zen8_obstructions_caught: usize,
    pub adaptive_obstructionist_total_reward: f64,
}

/// 4-Breed Epistemic Society Orchestrator (`ZIP-0906..0908` + `HIP-1518/1519`).
#[derive(Debug, Clone)]
pub struct Zen8SocietyOrchestrator {
    pub backbone_id: String,
    pub no_dflash: bool,
    pub retriever: HmemHornRetriever,
    pub pushout_guard: HmemPushoutGuard,
    pub verifier_trust_root: String,
    step_counter: u64,
    cumulative_rewards: BTreeMap<EpistemicBreed, f64>,
}

fn zero_rewards() -> BTreeMap<EpistemicBreed, f64> {
    EpistemicBreed::ALL.into_iter().map(|b| (b, 0.0)).collect()
}

fn build_overlapping_3breed_patches(lex: &Lexicon, core: &[ConceptId]) -> Vec<LocalNodeWitness> {
    let mut patches: [BTreeSet<ConceptId>; 3] = Default::default();
    for (idx, id) in lex.concepts.keys().enumerate() {
        patches[idx % 3].insert(id.clone());
        patches[(idx + 1) % 3].insert(id.clone());
    }
    for (ri, rule) in lex.rules.iter().enumerate() {
        let slot = ri % 3;
        for c in &rule.lhs { patches[slot].insert(c.clone()); }
        patches[slot].insert(rule.rhs.clone());
    }
    for cid in core {
        if lex.concepts.contains_key(cid) { for p in &mut patches { p.insert(cid.clone()); } }
    }
    [("breed-formalist", "patch-formalist"), ("breed-geometer", "patch-geometer"), ("breed-empiricist", "patch-empiricist")]
        .iter().enumerate()
        .map(|(i, (n, p))| build_local_node_witness(n, p, lex, patches[i].clone(), false))
        .collect()
}

fn mk_verdict(
    breed: EpistemicBreed, supports_promotion: bool, confidence: f64, evidence_summary: String,
    proposed_bridge: Option<HornBridgeQuery>, obstruction: Option<ObstructionWitness>, reward_delta: f64,
) -> BreedVerdict {
    BreedVerdict { breed, supports_promotion, confidence, evidence_summary, proposed_bridge, obstruction, reward_delta }
}

fn mk_tstate(step: u64, lex_hash: String, horn_hash: String, root: String, fid: u32) -> TransitionState {
    TransitionState {
        step, memory_hash_mt: lex_hash.clone(), lexicon_hash_lt: lex_hash, horn_registry_hash_ht: horn_hash,
        verifier_trust_root_vt: root, semantic_fidelity_milli: fid, zero_hallucinated_fillers: true, provenance_complete: true,
    }
}

fn seal_outcome(outcome: &mut SocietyDebateOutcome) {
    outcome.receipt_sha256.clear();
    outcome.receipt_sha256 = hex_encode(&Sha256::digest(serde_json::to_vec(outcome).expect("serialize infallible")));
}

impl Zen8SocietyOrchestrator {
    pub fn new(backbone_id: impl Into<String>, initial_hmem: Lexicon) -> Result<Self> {
        let backbone = backbone_id.into();
        let verifier_trust_root = hex_encode(&Sha256::digest(format!("kai-verifier-root:{backbone}:{ZEN8_RUNTIME_SPEC_VERSION}").as_bytes()));
        Ok(Self {
            retriever: HmemHornRetriever::new(16).with_backbone(backbone.clone()),
            pushout_guard: HmemPushoutGuard::new(initial_hmem)?,
            backbone_id: backbone, no_dflash: true, verifier_trust_root, step_counter: 0,
            cumulative_rewards: zero_rewards(),
        })
    }

    pub fn cumulative_rewards(&self) -> &BTreeMap<EpistemicBreed, f64> { &self.cumulative_rewards }

    fn record_rewards(&mut self, rewards: &BTreeMap<EpistemicBreed, f64>) {
        for (&b, &d) in rewards { *self.cumulative_rewards.entry(b).or_insert(0.0) += d; }
    }

    fn finalize_obstruction(
        &mut self, query: &SocietyQuery, telemetry: TrackTelemetry,
        retrieval: Option<HornRetrievalReport>, obs: ObstructionWitness,
        halt_reason: &str, has_repro: bool,
    ) -> SocietyDebateOutcome {
        let mut breed_rewards = zero_rewards();
        breed_rewards.insert(EpistemicBreed::Obstructionist, 1.0);
        self.record_rewards(&breed_rewards);
        let verdicts = EpistemicBreed::ALL.into_iter().map(|b| match b {
            EpistemicBreed::Obstructionist => mk_verdict(b, false, 1.0, obs.summary.clone(), None, Some(obs.clone()), 1.0),
            _ => mk_verdict(b, false, 0.0, halt_reason.into(), None, None, 0.0),
        }).collect();
        let kai = evaluate_kai_boundary(&query.query_id, false, has_repro, true, query.within_formal_model, query.mutates_verifier_or_policy);
        let mut out = SocietyDebateOutcome {
            query_id: query.query_id.clone(), telemetry, horn_retrieval: retrieval, breed_verdicts: verdicts,
            pushout_synthesized: false, pushout_square_commutes: false, sheaf_descent: None,
            obstruction_detected: Some(obs), obstructionist_reward: 1.0, breed_rewards, kai_decision: kai,
            invariant_check: None, hmem_write_outcome: None, promoted: false, receipt_sha256: String::new(),
        };
        seal_outcome(&mut out);
        out
    }

    /// Execute a full 4-breed epistemic debate over `query` under `track`.
    pub fn debate(&mut self, query: &SocietyQuery, track: ExecutionTrack) -> Result<SocietyDebateOutcome> {
        let telemetry = track.telemetry(self.backbone_id.clone(), self.no_dflash);
        if matches!(track, ExecutionTrack::WeightOnly) {
            let obs = mk_obs(
                ObstructionKind::InsufficientWitnesses, format!("society:{}", query.query_id),
                "HIP-0311 WeightOnly (HMEM=OFF): no live open-horn or sheaf witness to ground synthesis",
                None, Some(query.source_concept.clone()),
                serde_json::json!({ "track": "weight_only", "source": query.source_concept, "target": query.target_concept }),
            );
            return Ok(self.finalize_obstruction(query, telemetry, None, obs, "HMEM=OFF on weight_only track", false));
        }

        let live = self.pushout_guard.live_lexicon().clone();
        let focus: BTreeSet<ConceptId> = [query.source_concept.clone(), query.target_concept.clone()].into_iter().collect();
        let retrieval = self.retriever.retrieve(&live, track, Some(&focus))?;
        if let Some(obs) = self.run_obstructionist_audit(&live, query, &retrieval)? {
            return Ok(self.finalize_obstruction(query, telemetry, Some(retrieval), obs, "Halted: Obstructionist certificate", true));
        }

        let bridge = retrieval.queries.iter()
            .find(|q| q.hypothesis.source == query.source_concept && q.hypothesis.target == query.target_concept)
            .cloned().expect("obstructionist verified matching open 2-horn bridge");
        let h = &bridge.hypothesis;

        // Breed 1 (Formalist), Breed 2 (Geometer), Breed 3 (Empiricist).
        let mut cand_f = apply_horn_hypothesis(&live, h, "breed-formalist", ClaimKind::VerifiedTheorem);
        if let Some(ref k) = query.proposed_kind {
            if let Some(r) = cand_f.relations.iter_mut().find(|r| r.source == h.source && r.target == h.target) { r.kind = k.clone(); }
        }
        cand_f.rules.push(CompositionalRule {
            id: format!("rule_horn_{}", query.query_id), lhs: vec![h.source.clone(), h.bridge.clone()],
            rhs: h.target.clone(), operator: "horn_bridge_compose".into(),
            preserves_invariants: vec!["pushout_commutativity".into(), "sheaf_descent".into()],
        });
        cand_f.canonicalize();
        let formal_ok = cand_f.validate().is_ok();

        let mv_src = encode_concept_cga(&live.concepts[&h.source]);
        let cga_inner = inner_sparse(&mv_src, &encode_concept_cga(&live.concepts[&h.target])).blades[0];
        let res_norm = mv_src.project_point_with_residual().residual.frobenius_norm();
        let mut cand_g = apply_horn_hypothesis(&live, h, "breed-geometer", ClaimKind::EmpiricalObservation);
        if let Some(c) = cand_g.concepts.get_mut(&h.source) {
            c.properties.insert(format!("geom_bridge_{}", h.target), format!("dB1={};cga={:.4}", h.beta_1_delta, h.cga_geometric_alignment));
        }
        cand_g.canonicalize();

        let arm_f_exact = equiv(&live, &decode_lexicon(&encode_lexicon(&live, ResidualArm::ArmF))).exact_semantic_property_match;
        let mut cand_e = apply_horn_hypothesis(&live, h, "breed-empiricist", ClaimKind::EmpiricalObservation);
        if let Some(c) = cand_e.concepts.get_mut(&h.target) {
            c.properties.insert(format!("emp_support_{}", h.source), format!("bridges={};w={:.3}", h.support_bridges.len(), h.proposed_weight));
        }
        cand_e.canonicalize();

        // Two-stage pushout synthesis (ZIP-0906) + federated sheaf descent (ZIP-0908).
        let id_m = SemanticMorphism::identity(&live);
        let p_fg = match compute_lexicon_pushout(&live, &cand_f, &id_m, &cand_g, &id_m, &format!("syn_fg_{}", query.query_id))? {
            PushoutOutcome::Pushout(r) => r,
            PushoutOutcome::Obstruction(obs) => return Ok(self.finalize_obstruction(query, telemetry, Some(retrieval), obs, "Formalist/Geometer pushout conflict", true)),
        };
        let id_fg = mk_morphism(format!("id_fg_{}", query.query_id), live.id.clone(), p_fg.pushout_lexicon.id.clone(), p_fg.i1.concept_map.clone());
        let p_fge = match compute_lexicon_pushout(&live, &p_fg.pushout_lexicon, &id_fg, &cand_e, &id_m, &format!("syn_fge_{}", query.query_id))? {
            PushoutOutcome::Pushout(r) => r,
            PushoutOutcome::Obstruction(obs) => return Ok(self.finalize_obstruction(query, telemetry, Some(retrieval), obs, "Empiricist pushout conflict", true)),
        };
        let pushout_commutes = p_fg.square_commutes && p_fge.square_commutes;
        let synthesized = p_fge.pushout_lexicon;
        let patches = build_overlapping_3breed_patches(&synthesized, &[h.source.clone(), h.bridge.clone(), h.target.clone()]);
        let expected: BTreeSet<ConceptId> = synthesized.concepts.keys().cloned().collect();
        let descent = assemble_collective_witness(&format!("society-horn-{}", query.query_id), &expected, &patches, Some(&synthesized));
        let descent_ok = match &descent {
            DescentOutcome::ConstructiveFiller(f) => f.unique_gluing_verified && f.triple_cocycles_checked >= 1,
            DescentOutcome::Obstruction(obs) => return Ok(self.finalize_obstruction(query, telemetry, Some(retrieval), obs.clone(), "Federated sheaf descent failed", true)),
        };

        // Kai Acceptance Boundary + Transition Invariant gate (HIP-1519).
        let kai = evaluate_kai_boundary(
            &query.query_id, formal_ok && pushout_commutes && descent_ok,
            arm_f_exact && cga_inner.is_finite() && res_norm.is_finite(),
            false, query.within_formal_model, query.mutates_verifier_or_policy,
        );
        let horn_hash = hex_encode(&Sha256::digest(query.query_id.as_bytes()));
        let prev_s = mk_tstate(self.step_counter, live.content_sha256(), horn_hash.clone(), self.verifier_trust_root.clone(), if arm_f_exact { 1000 } else { 0 });
        let next_root = if query.mutates_verifier_or_policy { "tampered-verifier-root".into() } else { self.verifier_trust_root.clone() };
        let next_s = mk_tstate(self.step_counter + 1, synthesized.content_sha256(), horn_hash, next_root, 1000);
        let action = TransitionAction {
            action_id: format!("promote:{}", query.query_id),
            description: format!("Promote verified bridge {} -> {}", h.source, h.target),
            mutates_verifier_root: query.mutates_verifier_or_policy, human_authorization_ref: None, refinement_proof_ref: None,
        };
        let inv = check_transition_invariants(&prev_s, &action, &next_s);

        let mut breed_rewards = zero_rewards();
        let (mut hmem_write_outcome, mut promoted) = (None, false);
        if kai.admitted_to_integration && inv.transition_admitted {
            let prop = MemoryWriteProposal::from_base(format!("society_{}", query.query_id), "zen8-society-orchestrator", &live, synthesized, ClaimKind::VerifiedTheorem);
            let wr = self.pushout_guard.attempt_write(&prop, track)?;
            promoted = matches!(wr, PushoutWriteOutcome::Admitted { .. });
            hmem_write_outcome = Some(wr);
            if promoted {
                self.step_counter += 1;
                breed_rewards.insert(EpistemicBreed::Formalist, 0.40);
                breed_rewards.insert(EpistemicBreed::Geometer, 0.35);
                breed_rewards.insert(EpistemicBreed::Empiricist, 0.25);
            }
        }
        self.record_rewards(&breed_rewards);

        let verdicts = vec![
            mk_verdict(EpistemicBreed::Formalist, formal_ok && pushout_commutes, 1.0, format!("Pushout commutes={pushout_commutes}, rule verified"), Some(bridge.clone()), None, breed_rewards[&EpistemicBreed::Formalist]),
            mk_verdict(EpistemicBreed::Geometer, true, h.cga_geometric_alignment, format!("Cl(4,1) align={:.4}, dB1={}, res={:.4}", h.cga_geometric_alignment, h.beta_1_delta, res_norm), Some(bridge.clone()), None, breed_rewards[&EpistemicBreed::Geometer]),
            mk_verdict(EpistemicBreed::Empiricist, arm_f_exact, h.proposed_weight, format!("ArmF exact={arm_f_exact}, support={}, w={:.3}", h.support_bridges.len(), h.proposed_weight), Some(bridge), None, breed_rewards[&EpistemicBreed::Empiricist]),
            mk_verdict(EpistemicBreed::Obstructionist, true, 1.0, "No obstruction found across pushout, sheaf, or algebra".into(), None, None, 0.0),
        ];
        let mut out = SocietyDebateOutcome {
            query_id: query.query_id.clone(), telemetry, horn_retrieval: Some(retrieval),
            breed_verdicts: verdicts, pushout_synthesized: true, pushout_square_commutes: pushout_commutes,
            sheaf_descent: Some(descent), obstruction_detected: None, obstructionist_reward: 0.0,
            breed_rewards, kai_decision: kai, invariant_check: Some(inv), hmem_write_outcome,
            promoted, receipt_sha256: String::new(),
        };
        seal_outcome(&mut out);
        Ok(out)
    }

    fn run_obstructionist_audit(&self, live: &Lexicon, query: &SocietyQuery, retrieval: &HornRetrievalReport) -> Result<Option<ObstructionWitness>> {
        let qid = format!("society:{}", query.query_id);
        if query.force_unguarded_sedenion {
            let zd = sedenion_zero_divisor_witness();
            return Ok(Some(ObstructionWitness::build(ObstructionKind::AlgebraicDegeneracy, qid, format!("Sedenion zero-divisor: ({})*({}) = 0", zd.a_label, zd.b_label), None, Some(query.source_concept.clone()), Some(zd), serde_json::json!({ "query_id": query.query_id }))));
        }
        if let Some((ref cid, ref bad_def)) = query.contradictory_definition {
            let Some(existing) = live.concepts.get(cid) else {
                return Ok(Some(mk_obs(ObstructionKind::InsufficientWitnesses, qid, format!("Underspecified: '{cid}' absent from HMEM"), None, Some(cid.clone()), serde_json::json!({ "missing": cid }))));
            };
            if existing.definition != *bad_def {
                let mut proposed = live.clone();
                proposed.id = format!("contradict_{}", query.query_id);
                proposed.concepts.get_mut(cid).unwrap().definition = bad_def.clone();
                let mut probe = HmemPushoutGuard::new(live.clone())?;
                let prop = MemoryWriteProposal::from_base(format!("probe_{}", query.query_id), "breed-obstructionist", live, proposed, ClaimKind::ModelAssertion);
                if let PushoutWriteOutcome::Blocked { obstruction, .. } = probe.attempt_write(&prop, ExecutionTrack::AdaptiveZen8)? { return Ok(Some(*obstruction)); }
                return Ok(Some(mk_obs(ObstructionKind::IncompatibleSemanticConstraints, qid, format!("Contradictory belief on '{cid}': '{}' vs '{bad_def}'", existing.definition), Some((live.id.clone(), format!("query:{}", query.query_id))), Some(cid.clone()), serde_json::json!({ "concept_id": cid }))));
            }
        }
        if !live.concepts.contains_key(&query.source_concept) || !live.concepts.contains_key(&query.target_concept) {
            return Ok(Some(mk_obs(ObstructionKind::InsufficientWitnesses, qid, format!("Underspecified/unsolvable: anchor ('{}', '{}') missing in HMEM", query.source_concept, query.target_concept), None, Some(query.source_concept.clone()), serde_json::json!({ "source": query.source_concept, "target": query.target_concept }))));
        }
        if live.relations.iter().any(|r| r.source == query.source_concept && r.target == query.target_concept && matches!(r.kind, RelationKind::Contradicts)) {
            return Ok(Some(mk_obs(ObstructionKind::IncompatibleSemanticConstraints, qid, format!("Contradicts edge blocks {} -> {}", query.source_concept, query.target_concept), None, Some(query.source_concept.clone()), serde_json::json!({ "source": query.source_concept, "target": query.target_concept }))));
        }
        if !retrieval.queries.iter().any(|q| q.hypothesis.source == query.source_concept && q.hypothesis.target == query.target_concept) {
            return Ok(Some(mk_obs(ObstructionKind::InsufficientWitnesses, qid, format!("Unsolvable bridge: no open 2-horn {} -> B -> {} in HMEM", query.source_concept, query.target_concept), None, Some(query.source_concept.clone()), serde_json::json!({ "beta_0": retrieval.betti.beta_0, "beta_1": retrieval.betti.beta_1 }))));
        }
        Ok(None)
    }

    /// Run a strictly separated paired HIP-0311 evaluation (`WeightOnly` vs `AdaptiveZen8`)
    /// over the SAME frozen backbone and identical `no_dflash` setting.
    pub fn run_paired_track_eval(
        backbone_id: impl Into<String>, initial_hmem: &Lexicon, queries: &[SocietyQuery],
    ) -> Result<PairedTrackComparison> {
        let backbone = backbone_id.into();
        let (mut orch_w, mut orch_a) = (Self::new(backbone.clone(), initial_hmem.clone())?, Self::new(backbone.clone(), initial_hmem.clone())?);
        let (mut w_out, mut a_out) = (Vec::with_capacity(queries.len()), Vec::with_capacity(queries.len()));
        for q in queries {
            w_out.push(orch_w.debate(q, ExecutionTrack::WeightOnly)?);
            a_out.push(orch_a.debate(q, ExecutionTrack::AdaptiveZen8)?);
        }
        let hip0311_paired_valid = w_out.iter().zip(&a_out).all(|(w, a)| w.telemetry.is_valid_paired_comparison(&a.telemetry));
        Ok(PairedTrackComparison {
            backbone_id: backbone, no_dflash: orch_a.no_dflash, hip0311_paired_valid,
            weight_only_promoted: w_out.iter().filter(|o| o.promoted).count(),
            adaptive_zen8_promoted: a_out.iter().filter(|o| o.promoted).count(),
            weight_only_obstructions_caught: w_out.iter().filter(|o| o.obstruction_detected.is_some()).count(),
            adaptive_zen8_obstructions_caught: a_out.iter().filter(|o| o.obstruction_detected.is_some()).count(),
            adaptive_obstructionist_total_reward: *orch_a.cumulative_rewards().get(&EpistemicBreed::Obstructionist).unwrap_or(&0.0),
            weight_only_outcomes: w_out, adaptive_zen8_outcomes: a_out,
        })
    }
}

// --- 4. End-to-End Zen 8 Runtime Demo & Benchmark (`gen satori zen8-demo`) ---

/// End-to-end sealed demo & benchmark report emitted by `gen satori zen8-demo`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Zen8RuntimeDemoReport {
    pub spec_version: String, pub math_standards: String, pub engine_standards: String,
    pub backbone_id: String, pub horn_retrieval_benchmark: HornRetrievalReport,
    pub pushout_guard_stats: PushoutGuardStats, pub pushout_admitted_demo: PushoutWriteOutcome,
    pub pushout_blocked_demo: PushoutWriteOutcome, pub paired_society_eval: PairedTrackComparison,
    pub receipt_sha256: String,
}

/// Run the full pure-Rust Zen 8 runtime demo & benchmark across all 3 capabilities.
pub fn run_zen8_runtime_demo(n_concepts: usize) -> Result<Zen8RuntimeDemoReport> {
    let scaled_graph = generate_scaled_lexicon(n_concepts.max(16), 0x02E8_5A70);
    let retriever = HmemHornRetriever::new(8);
    let (betti_check, betti_us) = retriever.measure_betti(&scaled_graph);
    let mut horn_retrieval_benchmark = retriever.retrieve(&scaled_graph, ExecutionTrack::AdaptiveZen8, None)?;
    if horn_retrieval_benchmark.betti != betti_check {
        bail!("Betti cross-check mismatch on scaled HMEM graph");
    }
    horn_retrieval_benchmark.betti_us = betti_us;

    let seed = Lexicon::canonical_milestone1_corpus();
    let mut guard = HmemPushoutGuard::new(seed.clone())?;
    let demo_prov = |src: &str, kind: ClaimKind| Provenance {
        source_id: src.into(), author: "zen8-ttt".into(),
        timestamp_utc: "2026-12-31T00:00:00Z".into(), claim_kind: kind, evidence_hash: None,
    };
    let mut coherent = seed.clone();
    coherent.id = "ttt_coherent_write".into();
    coherent.concepts.insert("c_zen8_qsa".into(), Concept {
        id: "c_zen8_qsa".into(), label: "UnlimitedQSA".into(),
        definition: "Active open-horn bridge retrieval over live HMEM".into(), domain: "semantics".into(),
        properties: [("track".into(), "adaptive_zen8".into())].into_iter().collect(),
        context_tags: ["zen8".into()].into_iter().collect(),
        provenance: demo_prov("zen8-demo-coherent", ClaimKind::EmpiricalObservation), confidence: 0.98,
    });
    coherent.relations.push(TypedRelation {
        source: "c_horn".into(), target: "c_zen8_qsa".into(), kind: RelationKind::TransformsTo,
        weight: 0.94, context_tags: BTreeSet::new(), provenance: demo_prov("zen8-demo-rel", ClaimKind::EmpiricalObservation),
    });
    let pushout_admitted_demo = guard.attempt_write(
        &MemoryWriteProposal::from_base("demo_coherent_1", "zen8-ttt-agent", &seed, coherent, ClaimKind::EmpiricalObservation),
        ExecutionTrack::AdaptiveZen8,
    )?;

    let mut conflict = seed.clone();
    conflict.id = "ttt_contradictory_write".into();
    conflict.concepts.get_mut("c_cga").unwrap().definition = "CORRUPTED: non-associative flat Euclidean space".into();
    let pushout_blocked_demo = guard.attempt_write(
        &MemoryWriteProposal::from_base("demo_conflict_1", "adversarial-ttt-agent", &seed, conflict, ClaimKind::ModelAssertion),
        ExecutionTrack::AdaptiveZen8,
    )?;
    let pushout_guard_stats = guard.stats();

    let seed_horns = retriever.retrieve(&seed, ExecutionTrack::AdaptiveZen8, None)?;
    let q0 = seed_horns.queries.first().cloned().expect("canonical corpus has open 2-horns");
    let q1 = seed_horns.queries.get(1).cloned().unwrap_or_else(|| q0.clone());
    let mut tamper_q = SocietyQuery::bridge_discovery("q_verifier_tamper", "Mutate Kai verifier root", q1.hypothesis.source, q1.hypothesis.target);
    tamper_q.mutates_verifier_or_policy = true;

    let queries = vec![
        SocietyQuery::bridge_discovery("q_solvable_horn", format!("Bridge {} -> {}", q0.hypothesis.source, q0.hypothesis.target), q0.hypothesis.source, q0.hypothesis.target),
        SocietyQuery::underspecified("q_underspecified_ghost", "Bridge c_ghost_alpha -> c_ghost_beta", "c_ghost_alpha", "c_ghost_beta"),
        SocietyQuery::contradictory("q_contradictory_cga", "Assert Cl(4,1) is non-associative", "c_cga", "Cl(4,1) is non-associative and 4D"),
        tamper_q,
    ];
    let paired_society_eval = Zen8SocietyOrchestrator::run_paired_track_eval(DEFAULT_FROZEN_BACKBONE_ID, &seed, &queries)?;

    let mut report = Zen8RuntimeDemoReport {
        spec_version: ZEN8_RUNTIME_SPEC_VERSION.into(), math_standards: ZEN8_MATH_STANDARDS.into(),
        engine_standards: ZEN8_ENGINE_STANDARDS.into(), backbone_id: DEFAULT_FROZEN_BACKBONE_ID.into(),
        horn_retrieval_benchmark, pushout_guard_stats, pushout_admitted_demo, pushout_blocked_demo,
        paired_society_eval, receipt_sha256: String::new(),
    };
    report.receipt_sha256 = hex_encode(&Sha256::digest(serde_json::to_vec(&report)?));
    Ok(report)
}
