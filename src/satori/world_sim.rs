//! Sekai Conformal CSG/SDF World-Sim Lexicons & Stratified Self-Bootstrapping
//! Symbolic Glyph Packets (Pure Native Rust).
//!
//! 1. **Sekai Hypergeometric Conformal CSG/SDF World-Sim Lexicon Unioning:**
//!    Represents semantic/world concepts as $Cl(4,1)$ conformal spheres
//!    $S = P(c) - \frac{1}{2} r^2 e_\infty$, verifying the exact inner-product
//!    signed distance $-2 (P(x) \cdot S) = \|x - c\|^2 - r^2$, exact/smooth CSG
//!    lattice operations (`csg_union`, `csg_smooth_union`, `csg_intersect`,
//!    `csg_difference`), De Morgan duality verification, and geometric unioning
//!    of typed [`Lexicon`] scenes and semantic universes.
//! 2. **Stratified Self-Bootstrapping Symbolic Glyph Packets:**
//!    4-tier cryptographically chained packets (`encode_bootstrap_packet`,
//!    `blind_unpack_packet`) where Tier 0 contains a universal symbolic axiom
//!    puzzle; solving Tier $k$ derives the SHA-256 keystream & MAC verifying
//!    Tier $k+1$ grammar/decoder. Fails closed on any unsolved or corrupted tier
//!    and measures real concepts/token & byte compression ratios.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::geometry::CgaMultivector;
use super::lexicon::{
    hex_encode, ClaimKind, CompositionalRule, Concept, Lexicon, Provenance, RelationKind,
    TypedRelation,
};

pub const SEKAI_WORLD_SIM_SPEC_VERSION: &str = "sekai-conformal-world-sim-v1";
const BOOTSTRAP_SPEC_VERSION: &str = "zen8-satori-societies-v1";
const TIER0_AXIOM_PROMPT: &str =
    "SOLVE_VECTOR[dim(Cl(4,1)), dim(Sedenions), euler(S^2), e0.einf] -> '32,16,2,-1'";

// ============================================================================
// 1. SEKAI HYPERGEOMETRIC CONFORMAL CSG / SDF WORLD-SIM LEXICON UNIONING
// ============================================================================

/// Conformal sphere $S = P(c) - \frac{1}{2} r^2 e_\infty \in Cl(4,1)$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConformalBall {
    pub id: String,
    pub center: [f64; 3],
    pub radius: f64,
    pub multivector: CgaMultivector,
}

impl ConformalBall {
    /// Construct the $Cl(4,1)$ conformal sphere $S = P(c) - \frac{1}{2} r^2 e_\infty$.
    pub fn new(id: impl Into<String>, center: [f64; 3], radius: f64) -> Self {
        let r = radius.abs();
        let multivector =
            CgaMultivector::embed_point(center).sub(&CgaMultivector::e_inf().scale(0.5 * r * r));
        Self {
            id: id.into(),
            center,
            radius: r,
            multivector,
        }
    }

    /// Exact conformal inner-product quadratic signed distance:
    /// $-2 (P(x) \cdot S) = \|x - c\|^2 - r^2$ (`< 0` inside, `= 0` surface, `> 0` outside).
    pub fn cga_signed_sq_distance(&self, x: [f64; 3]) -> f64 {
        let dot = CgaMultivector::embed_point(x)
            .inner_product(&self.multivector)
            .blades[0];
        -2.0 * dot
    }

    /// Exact Euclidean signed distance $\phi_S(x) = \|x - c\| - r$, derived directly
    /// from the $Cl(4,1)$ inner product $-2 (P(x) \cdot S) + r^2 = \|x - c\|^2$.
    pub fn signed_distance(&self, x: [f64; 3]) -> f64 {
        let d_sq = (self.cga_signed_sq_distance(x) + self.radius * self.radius).max(0.0);
        d_sq.sqrt() - self.radius
    }
}

/// Exact CSG union of two SDF values: $\min(a, b)$.
#[inline]
pub fn csg_union(a: f64, b: f64) -> f64 {
    a.min(b)
}

/// $C^1$-smooth polynomial CSG union of two SDF values with blend radius $k > 0$.
#[inline]
pub fn csg_smooth_union(a: f64, b: f64, k: f64) -> f64 {
    if k <= 0.0 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

/// Exact CSG intersection of two SDF values: $\max(a, b)$.
#[inline]
pub fn csg_intersect(a: f64, b: f64) -> f64 {
    a.max(b)
}

/// Exact CSG difference $A \setminus B$: $\max(a, -b)$.
#[inline]
pub fn csg_difference(a: f64, b: f64) -> f64 {
    a.max(-b)
}

/// Exact CSG complement $\neg A$: $-a$.
#[inline]
pub fn csg_complement(a: f64) -> f64 {
    -a
}

/// Compositional Conformal CSG tree over $Cl(4,1)$ [`ConformalBall`] primitives.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CsgExpr {
    Ball(Box<ConformalBall>),
    Union(Box<CsgExpr>, Box<CsgExpr>),
    SmoothUnion {
        lhs: Box<CsgExpr>,
        rhs: Box<CsgExpr>,
        k: f64,
    },
    Intersect(Box<CsgExpr>, Box<CsgExpr>),
    Difference(Box<CsgExpr>, Box<CsgExpr>),
    Complement(Box<CsgExpr>),
}

impl CsgExpr {
    pub fn eval_sdf(&self, x: [f64; 3]) -> f64 {
        match self {
            Self::Ball(b) => b.signed_distance(x),
            Self::Union(a, b) => csg_union(a.eval_sdf(x), b.eval_sdf(x)),
            Self::SmoothUnion { lhs, rhs, k } => {
                csg_smooth_union(lhs.eval_sdf(x), rhs.eval_sdf(x), *k)
            }
            Self::Intersect(a, b) => csg_intersect(a.eval_sdf(x), b.eval_sdf(x)),
            Self::Difference(a, b) => csg_difference(a.eval_sdf(x), b.eval_sdf(x)),
            Self::Complement(a) => csg_complement(a.eval_sdf(x)),
        }
    }
}

/// Verification report for Conformal CSG De Morgan duality and $Cl(4,1)$ SDF identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeMorganVerificationReport {
    pub samples_checked: usize,
    pub max_cga_quadratic_identity_err: f64,
    pub max_demorgan_union_err: f64,
    pub max_demorgan_intersect_err: f64,
    pub max_difference_identity_err: f64,
    pub smooth_union_bounds_hold: bool,
    pub all_verified: bool,
}

/// Verify $Cl(4,1)$ quadratic SDF identity, De Morgan duality, difference identity,
/// and smooth-union bounds over a deterministic 75-point 3D lattice.
pub fn verify_demorgan_duality(
    a: &ConformalBall,
    b: &ConformalBall,
    smooth_k: f64,
) -> DeMorganVerificationReport {
    let (mut max_cga_err, mut max_dm_u, mut max_dm_i, mut max_diff_err) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut smooth_ok = true;
    let mut count = 0usize;

    for ix in -2..=2 {
        for iy in -2..=2 {
            for iz in -1..=1 {
                let p = [ix as f64 * 0.65, iy as f64 * 0.65, iz as f64 * 0.65];
                count += 1;
                for ball in [a, b] {
                    let dx = p[0] - ball.center[0];
                    let dy = p[1] - ball.center[1];
                    let dz = p[2] - ball.center[2];
                    let expected = dx * dx + dy * dy + dz * dz - ball.radius * ball.radius;
                    max_cga_err = max_cga_err.max((ball.cga_signed_sq_distance(p) - expected).abs());
                }
                let (da, db) = (a.signed_distance(p), b.signed_distance(p));
                max_dm_u = max_dm_u.max(
                    (csg_complement(csg_union(da, db))
                        - csg_intersect(csg_complement(da), csg_complement(db)))
                    .abs(),
                );
                max_dm_i = max_dm_i.max(
                    (csg_complement(csg_intersect(da, db))
                        - csg_union(csg_complement(da), csg_complement(db)))
                    .abs(),
                );
                max_diff_err = max_diff_err
                    .max((csg_difference(da, db) - csg_intersect(da, csg_complement(db))).abs());
                let (u, su) = (csg_union(da, db), csg_smooth_union(da, db, smooth_k));
                if su > u + 1e-12 || su < u - smooth_k * 0.25 - 1e-12 {
                    smooth_ok = false;
                }
            }
        }
    }

    let all_verified = max_cga_err < 1e-12
        && max_dm_u < 1e-12
        && max_dm_i < 1e-12
        && max_diff_err < 1e-12
        && smooth_ok;
    DeMorganVerificationReport {
        samples_checked: count,
        max_cga_quadratic_identity_err: max_cga_err,
        max_demorgan_union_err: max_dm_u,
        max_demorgan_intersect_err: max_dm_i,
        max_difference_identity_err: max_diff_err,
        smooth_union_bounds_hold: smooth_ok,
        all_verified,
    }
}

/// Deterministic embedding of a typed [`Concept`] into a $Cl(4,1)$ [`ConformalBall`].
pub fn concept_to_conformal_ball(concept: &Concept) -> ConformalBall {
    let mut h = Sha256::new();
    h.update(concept.id.as_bytes());
    h.update(b"|");
    h.update(concept.domain.as_bytes());
    let d = h.finalize();
    let coord = |o: usize| -> f64 {
        (u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]) as f64 / u32::MAX as f64) * 2.0
            - 1.0
    };
    ConformalBall::new(
        &concept.id,
        [coord(0), coord(4), coord(8)],
        0.25 + 0.55 * concept.confidence.clamp(0.0, 1.0),
    )
}

/// Result of geometric Conformal CSG/SDF unioning of two Sekai / Satori lexicons.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeometricLexiconUnionReport {
    pub lexicon_a_id: String,
    pub lexicon_b_id: String,
    pub union_lexicon_id: String,
    pub balls_a: usize,
    pub balls_b: usize,
    pub union_concept_count: usize,
    pub overlapping_cross_pairs: usize,
    pub smooth_k: f64,
    pub mean_union_sdf_at_centers: f64,
    pub mean_smooth_union_sdf_at_centers: f64,
    pub demorgan_check: DeMorganVerificationReport,
    pub union_lexicon_sha256: String,
}

/// Union two lexicons geometrically in $Cl(4,1)$ via Conformal CSG/SDF balls.
pub fn union_lexicons_geometric(
    lex_a: &Lexicon,
    lex_b: &Lexicon,
    smooth_k: f64,
) -> Result<(Lexicon, GeometricLexiconUnionReport)> {
    let balls_a: Vec<ConformalBall> = lex_a.concepts.values().map(concept_to_conformal_ball).collect();
    let balls_b: Vec<ConformalBall> = lex_b.concepts.values().map(concept_to_conformal_ball).collect();
    if balls_a.is_empty() || balls_b.is_empty() {
        bail!("cannot geometrically union empty lexicons");
    }
    let demorgan_check = verify_demorgan_duality(&balls_a[0], &balls_b[0], smooth_k);

    let set_u = |bs: &[ConformalBall], p: [f64; 3]| {
        bs.iter().map(|b| b.signed_distance(p)).fold(f64::INFINITY, csg_union)
    };
    let set_su = |bs: &[ConformalBall], p: [f64; 3]| {
        bs.iter().map(|b| b.signed_distance(p)).fold(f64::INFINITY, |acc, d| {
            if acc.is_infinite() { d } else { csg_smooth_union(acc, d, smooth_k) }
        })
    };

    let mut overlapping_cross_pairs = 0usize;
    for ba in &balls_a {
        for bb in &balls_b {
            let d = ((ba.center[0] - bb.center[0]).powi(2)
                + (ba.center[1] - bb.center[1]).powi(2)
                + (ba.center[2] - bb.center[2]).powi(2))
            .sqrt();
            if d <= ba.radius + bb.radius {
                overlapping_cross_pairs += 1;
            }
        }
    }

    let all: Vec<&ConformalBall> = balls_a.iter().chain(balls_b.iter()).collect();
    let (mut sum_u, mut sum_su) = (0.0f64, 0.0f64);
    for b in &all {
        sum_u += csg_union(set_u(&balls_a, b.center), set_u(&balls_b, b.center));
        sum_su += csg_smooth_union(set_su(&balls_a, b.center), set_su(&balls_b, b.center), smooth_k);
    }

    let mut concepts = lex_a.concepts.clone();
    for (id, c) in &lex_b.concepts {
        concepts.entry(id.clone()).or_insert_with(|| c.clone());
    }
    let mut relations = lex_a.relations.clone();
    relations.extend(lex_b.relations.clone());
    let mut rules = lex_a.rules.clone();
    rules.extend(lex_b.rules.clone());
    let mut context_tags = lex_a.context_tags.clone();
    context_tags.extend(lex_b.context_tags.iter().cloned());

    let mut merged = Lexicon {
        id: format!("{}_csg_union_{}", lex_a.id, lex_b.id),
        version: lex_a.version.max(lex_b.version) + 1,
        concepts,
        relations,
        rules,
        context_tags,
    };
    merged.canonicalize();
    merged.validate()?;

    let denom = all.len() as f64;
    let report = GeometricLexiconUnionReport {
        lexicon_a_id: lex_a.id.clone(),
        lexicon_b_id: lex_b.id.clone(),
        union_lexicon_id: merged.id.clone(),
        balls_a: balls_a.len(),
        balls_b: balls_b.len(),
        union_concept_count: merged.concepts.len(),
        overlapping_cross_pairs,
        smooth_k,
        mean_union_sdf_at_centers: sum_u / denom,
        mean_smooth_union_sdf_at_centers: sum_su / denom,
        demorgan_check,
        union_lexicon_sha256: merged.content_sha256(),
    };
    Ok((merged, report))
}

/// Standalone sealed Sekai Conformal CSG/SDF World-Sim receipt (`gen satori world-sim`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldSimReceipt {
    pub spec_version: String,
    pub runtime: String,
    pub generated_utc: String,
    pub csg_lexicon_union: GeometricLexiconUnionReport,
    pub content_sha256: String,
    pub receipt_sha256: String,
}

fn build_demo_lexicon(id: &str, domain: &str, spec: &[(&str, &str, f64)]) -> Lexicon {
    let prov = |src: &str| Provenance {
        source_id: src.to_string(),
        author: "satori-world-sim".to_string(),
        timestamp_utc: "2026-12-31T00:00:00Z".to_string(),
        claim_kind: ClaimKind::VerifiedTheorem,
        evidence_hash: None,
    };
    let concepts = spec
        .iter()
        .map(|&(cid, def, conf)| {
            (
                cid.to_string(),
                Concept {
                    id: cid.to_string(),
                    label: cid.to_string(),
                    definition: def.to_string(),
                    domain: domain.to_string(),
                    properties: [("algebra".into(), "cl41".into())].into_iter().collect(),
                    context_tags: [domain.to_string()].into_iter().collect(),
                    provenance: prov(cid),
                    confidence: conf,
                },
            )
        })
        .collect();
    let relations = spec
        .windows(2)
        .map(|w| TypedRelation {
            source: w[0].0.to_string(),
            target: w[1].0.to_string(),
            kind: RelationKind::TransformsTo,
            weight: 1.0,
            context_tags: BTreeSet::new(),
            provenance: prov("edge"),
        })
        .collect();
    let rules = if spec.len() >= 3 {
        vec![CompositionalRule {
            id: format!("rule-{id}-01"),
            lhs: vec![spec[0].0.to_string(), spec[1].0.to_string()],
            rhs: spec[2].0.to_string(),
            operator: "conformal_compose".to_string(),
            preserves_invariants: vec!["null_cone".to_string()],
        }]
    } else {
        Vec::new()
    };
    let mut lex = Lexicon {
        id: id.to_string(),
        version: 1,
        concepts,
        relations,
        rules,
        context_tags: [domain.to_string()].into_iter().collect(),
    };
    lex.canonicalize();
    lex
}

pub(crate) fn canonical_world_sim_pair() -> (Lexicon, Lexicon) {
    let lex_a = build_demo_lexicon(
        "sekai_conformal_world",
        "sekai_geometry",
        &[
            ("null_origin", "Conformal origin e_0 in Cl(4,1)", 0.99),
            ("null_infinity", "Conformal infinity e_inf in Cl(4,1)", 0.99),
            ("conformal_sphere", "S = P(c) - 0.5 r^2 e_inf", 0.98),
            ("csg_union_op", "Exact SDF min(a,b) union operator", 0.97),
            ("demorgan_law", "Duality -(A U B) = (-A) n (-B)", 0.99),
        ],
    );
    let lex_b = build_demo_lexicon(
        "zoo_epistemic_sheaf",
        "epistemics",
        &[
            ("sheaf_cover", "Open cover {U_i} with restriction maps", 0.98),
            ("cocycle_gluing", "Triple overlap coherence witness", 0.97),
            ("epistemic_lora", "Hot-loadable (F,G) semantic adapter", 0.96),
            ("superadditive_discovery", "Collective closure exceeds union", 0.99),
            ("obstruction_veto", "Sedenion zero-divisor refutation gate", 0.98),
        ],
    );
    (lex_a, lex_b)
}

/// Run the standalone Sekai Conformal CSG/SDF World-Sim verification suite (`gen satori world-sim`).
pub fn run_world_sim_suite() -> Result<WorldSimReceipt> {
    let (lex_a, lex_b) = canonical_world_sim_pair();
    let (_, csg_lexicon_union) = union_lexicons_geometric(&lex_a, &lex_b, 0.25)?;
    let mut receipt = WorldSimReceipt {
        spec_version: SEKAI_WORLD_SIM_SPEC_VERSION.to_string(),
        runtime: "pure-native-rust".to_string(),
        generated_utc: chrono::Utc::now().to_rfc3339(),
        csg_lexicon_union,
        content_sha256: String::new(),
        receipt_sha256: String::new(),
    };
    receipt.content_sha256 = hex_encode(&Sha256::digest(serde_json::to_vec(&receipt)?));
    receipt.receipt_sha256 = hex_encode(&Sha256::digest(serde_json::to_vec(&receipt)?));
    Ok(receipt)
}

// ============================================================================
// 2. STRATIFIED SELF-BOOTSTRAPPING SYMBOLIC GLYPH PACKETS
// ============================================================================

/// One tier inside a stratified self-bootstrapping symbolic glyph packet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BootstrapTier {
    pub tier: usize,
    pub label: String,
    pub puzzle_prompt: String,
    pub ciphertext_hex: String,
    pub auth_mac_hex: String,
    pub plaintext_len: usize,
}

/// Self-bootstrapping stratified symbolic glyph packet whose Tier $k+1$ decoder
/// and payload are cryptographically locked behind solving Tier $k$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BootstrapGlyphPacket {
    pub packet_id: String,
    pub spec_version: String,
    pub raw_lexicon_bytes: usize,
    pub raw_lexicon_tokens_est: usize,
    pub packet_payload_bytes: usize,
    pub packet_tokens_est: usize,
    pub concept_count: usize,
    pub relation_count: usize,
    pub rule_count: usize,
    pub concepts_per_token: f64,
    pub compression_ratio: f64,
    pub tiers: Vec<BootstrapTier>,
    pub packet_sha256: String,
}

/// Outcome of blindly unpacking a [`BootstrapGlyphPacket`] without out-of-band keys.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum UnpackOutcome {
    Unlocked {
        tiers_unlocked: usize,
        reconstructed_concepts: usize,
        reconstructed_relations: usize,
        reconstructed_rules: usize,
        exact_concept_ids_recovered: Vec<String>,
        concepts_per_token: f64,
        compression_ratio: f64,
        final_chain_sha256: String,
    },
    LockedAtTier {
        failed_tier: usize,
        tiers_unlocked: usize,
        reason: String,
    },
}

/// Summary report for the stratified self-bootstrapping glyph packet benchmark.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BootstrapPacketReport {
    pub packet: BootstrapGlyphPacket,
    pub blind_full_unpack: UnpackOutcome,
    pub fail_closed_wrong_tier0: UnpackOutcome,
    pub fail_closed_halted_tier1: UnpackOutcome,
    pub all_invariants_verified: bool,
}

fn sha256_bytes(parts: &[&[u8]]) -> [u8; 32] {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
    }
    let out = h.finalize();
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&out);
    arr
}

fn xor_stream(key: &[u8; 32], domain: &[u8], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let (mut block_idx, mut offset) = (0u32, 0usize);
    while offset < data.len() {
        let block = sha256_bytes(&[key, domain, &block_idx.to_le_bytes()]);
        let take = (data.len() - offset).min(32);
        for i in 0..take {
            out.push(data[offset + i] ^ block[i]);
        }
        offset += take;
        block_idx += 1;
    }
    out
}

fn compute_tier_mac(key: &[u8; 32], tier: usize, plaintext: &[u8]) -> String {
    let mac = sha256_bytes(&[key, b"|mac|", &(tier as u64).to_le_bytes(), plaintext]);
    hex_encode(&mac[..12])
}

fn hex_decode(s: &str) -> Result<Vec<u8>> {
    if !s.len().is_multiple_of(2) {
        bail!("odd-length hex string");
    }
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    for i in (0..b.len()).step_by(2) {
        let hi = (b[i] as char).to_digit(16).ok_or_else(|| anyhow::anyhow!("bad hex"))?;
        let lo = (b[i + 1] as char).to_digit(16).ok_or_else(|| anyhow::anyhow!("bad hex"))?;
        out.push(((hi << 4) | lo) as u8);
    }
    Ok(out)
}

fn relation_code(kind: &RelationKind) -> &'static str {
    match kind {
        RelationKind::Subsumes => ">",
        RelationKind::ComposedOf => "*",
        RelationKind::DependsOn => "<",
        RelationKind::TransformsTo => "~",
        RelationKind::Contradicts => "!",
        RelationKind::EquivTo => "=",
        RelationKind::Custom(_) => "?",
    }
}

/// Encode a typed [`Lexicon`] into a 4-tier self-bootstrapping symbolic glyph packet.
pub fn encode_bootstrap_packet(lexicon: &Lexicon) -> Result<BootstrapGlyphPacket> {
    let mut norm = lexicon.clone();
    norm.canonicalize();
    norm.validate()?;

    let raw_lexicon_bytes = serde_json::to_vec(&norm)?.len();
    let raw_lexicon_tokens_est = (raw_lexicon_bytes / 4).max(1);

    let k0 = sha256_bytes(&[b"satori-tier0|", b"32,16,2,-1"]);
    let tier0_plain = TIER0_AXIOM_PROMPT.as_bytes();
    let tier0 = BootstrapTier {
        tier: 0,
        label: "axiom_primer".into(),
        puzzle_prompt: TIER0_AXIOM_PROMPT.into(),
        ciphertext_hex: hex_encode(tier0_plain),
        auth_mac_hex: compute_tier_mac(&k0, 0, tier0_plain),
        plaintext_len: tier0_plain.len(),
    };

    let domains: Vec<String> = norm
        .concepts
        .values()
        .map(|c| c.domain.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let dom_idx: BTreeMap<&str, usize> = domains.iter().enumerate().map(|(i, d)| (d.as_str(), i)).collect();
    let cids: Vec<String> = norm.concepts.keys().cloned().collect();
    let cid_idx: BTreeMap<&str, usize> = cids.iter().enumerate().map(|(i, id)| (id.as_str(), i)).collect();

    let t1_pt = format!("G|D={}|OPS=>*<~!=?|CHECK={}:{}", domains.join(","), domains.len(), cids.len());
    let tier1 = BootstrapTier {
        tier: 1,
        label: "glyph_grammar".into(),
        puzzle_prompt: "EVAL_GRAMMAR_CHECK(D_count:C_count)".into(),
        ciphertext_hex: hex_encode(&xor_stream(&k0, b"tier1", t1_pt.as_bytes())),
        auth_mac_hex: compute_tier_mac(&k0, 1, t1_pt.as_bytes()),
        plaintext_len: t1_pt.len(),
    };
    let k1 = sha256_bytes(&[&k0, b"|tier1|", format!("{}:{}", domains.len(), cids.len()).as_bytes()]);

    let c_glyphs: Vec<String> = norm
        .concepts
        .values()
        .map(|c| format!("{}@{}#{}", c.id, dom_idx[c.domain.as_str()], (c.confidence * 100.0).round() as u32))
        .collect();
    let r_glyphs: Vec<String> = norm
        .relations
        .iter()
        .map(|r| format!("{}{}{}", cid_idx[r.source.as_str()], relation_code(&r.kind), cid_idx[r.target.as_str()]))
        .collect();
    let t2_pt = format!("C={}|R={}|DEG={}", c_glyphs.join(";"), r_glyphs.join(";"), norm.relations.len());
    let tier2 = BootstrapTier {
        tier: 2,
        label: "concept_relation_lattice".into(),
        puzzle_prompt: "EVAL_LATTICE_DEGREE(R_count)".into(),
        ciphertext_hex: hex_encode(&xor_stream(&k1, b"tier2", t2_pt.as_bytes())),
        auth_mac_hex: compute_tier_mac(&k1, 2, t2_pt.as_bytes()),
        plaintext_len: t2_pt.len(),
    };
    let k2 = sha256_bytes(&[&k1, b"|tier2|", format!("DEG={}", norm.relations.len()).as_bytes()]);

    let u_glyphs: Vec<String> = norm
        .rules
        .iter()
        .map(|ru| {
            let lhs: Vec<String> = ru.lhs.iter().map(|id| cid_idx[id.as_str()].to_string()).collect();
            format!("{}:{}->{}:{}", ru.id, lhs.join("+"), cid_idx[ru.rhs.as_str()], ru.operator)
        })
        .collect();
    let t3_pt = format!("U={}|LEX={}", u_glyphs.join(";"), norm.content_sha256());
    let tier3 = BootstrapTier {
        tier: 3,
        label: "compositional_rules_seal".into(),
        puzzle_prompt: "VERIFY_LEX_SEAL".into(),
        ciphertext_hex: hex_encode(&xor_stream(&k2, b"tier3", t3_pt.as_bytes())),
        auth_mac_hex: compute_tier_mac(&k2, 3, t3_pt.as_bytes()),
        plaintext_len: t3_pt.len(),
    };

    let packet_payload_bytes =
        tier0.plaintext_len + tier1.plaintext_len + tier2.plaintext_len + tier3.plaintext_len;
    let packet_tokens_est = (packet_payload_bytes / 4).max(1);
    let mut packet = BootstrapGlyphPacket {
        packet_id: format!("glyph-pkt-{}", norm.id),
        spec_version: BOOTSTRAP_SPEC_VERSION.to_string(),
        raw_lexicon_bytes,
        raw_lexicon_tokens_est,
        packet_payload_bytes,
        packet_tokens_est,
        concept_count: norm.concepts.len(),
        relation_count: norm.relations.len(),
        rule_count: norm.rules.len(),
        concepts_per_token: norm.concepts.len() as f64 / packet_tokens_est as f64,
        compression_ratio: raw_lexicon_bytes as f64 / packet_payload_bytes.max(1) as f64,
        tiers: vec![tier0, tier1, tier2, tier3],
        packet_sha256: String::new(),
    };
    packet.packet_sha256 = hex_encode(&Sha256::digest(serde_json::to_vec(&packet)?));
    Ok(packet)
}

fn unlock_encrypted_tier(
    tier: &BootstrapTier,
    key: &[u8; 32],
    domain: &[u8],
) -> std::result::Result<String, UnpackOutcome> {
    let ct = hex_decode(&tier.ciphertext_hex).map_err(|_| UnpackOutcome::LockedAtTier {
        failed_tier: tier.tier,
        tiers_unlocked: tier.tier,
        reason: format!("corrupted tier-{} ciphertext", tier.tier),
    })?;
    let pt = xor_stream(key, domain, &ct);
    if compute_tier_mac(key, tier.tier, &pt) != tier.auth_mac_hex {
        return Err(UnpackOutcome::LockedAtTier {
            failed_tier: tier.tier,
            tiers_unlocked: tier.tier,
            reason: format!("tier-{} MAC verification failed (fail-closed)", tier.tier),
        });
    }
    String::from_utf8(pt).map_err(|_| UnpackOutcome::LockedAtTier {
        failed_tier: tier.tier,
        tiers_unlocked: tier.tier,
        reason: format!("tier-{} plaintext invalid UTF-8", tier.tier),
    })
}

/// Blindly unpack a [`BootstrapGlyphPacket`] using ONLY the packet itself.
/// Fails closed if any tier solution or MAC verification fails.
pub fn blind_unpack_packet(
    packet: &BootstrapGlyphPacket,
    max_solvable_tier: usize,
    override_tier0_answer: Option<&str>,
) -> UnpackOutcome {
    if packet.tiers.len() < 4 {
        return UnpackOutcome::LockedAtTier {
            failed_tier: 0,
            tiers_unlocked: 0,
            reason: "packet missing required 4 stratified tiers".into(),
        };
    }
    let solved_t0 = match override_tier0_answer {
        Some(ans) => ans.to_string(),
        None => {
            let e0_dot_einf = CgaMultivector::e_origin()
                .inner_product(&CgaMultivector::e_inf())
                .blades[0]
                .round() as i32;
            format!("{},16,2,{e0_dot_einf}", super::geometry::CGA_BLADES)
        }
    };
    let k0 = sha256_bytes(&[b"satori-tier0|", solved_t0.as_bytes()]);
    let Ok(t0_bytes) = hex_decode(&packet.tiers[0].ciphertext_hex) else {
        return UnpackOutcome::LockedAtTier { failed_tier: 0, tiers_unlocked: 0, reason: "corrupted tier-0 hex".into() };
    };
    if compute_tier_mac(&k0, 0, &t0_bytes) != packet.tiers[0].auth_mac_hex {
        return UnpackOutcome::LockedAtTier {
            failed_tier: 0,
            tiers_unlocked: 0,
            reason: format!("tier-0 axiom solution '{solved_t0}' failed MAC gate; tiers 1..3 remain locked"),
        };
    }
    if max_solvable_tier < 1 {
        return UnpackOutcome::LockedAtTier { failed_tier: 1, tiers_unlocked: 1, reason: "halted before tier-1 (fail-closed)".into() };
    }
    let t1_str = match unlock_encrypted_tier(&packet.tiers[1], &k0, b"tier1") {
        Ok(s) => s,
        Err(lock) => return lock,
    };
    let Some(t1_check) = t1_str.split("CHECK=").nth(1) else {
        return UnpackOutcome::LockedAtTier { failed_tier: 1, tiers_unlocked: 1, reason: "tier-1 missing CHECK".into() };
    };
    if max_solvable_tier < 2 {
        return UnpackOutcome::LockedAtTier { failed_tier: 2, tiers_unlocked: 2, reason: "halted before tier-2 (fail-closed)".into() };
    }
    let k1 = sha256_bytes(&[&k0, b"|tier1|", t1_check.as_bytes()]);
    let t2_str = match unlock_encrypted_tier(&packet.tiers[2], &k1, b"tier2") {
        Ok(s) => s,
        Err(lock) => return lock,
    };
    let (mut concept_ids, mut rel_count, mut deg_token) = (Vec::new(), 0usize, String::new());
    for part in t2_str.split('|') {
        if let Some(cs) = part.strip_prefix("C=").filter(|s| !s.is_empty()) {
            for item in cs.split(';') {
                if let Some((cid, _)) = item.split_once('@') {
                    concept_ids.push(cid.to_string());
                }
            }
        } else if let Some(rs) = part.strip_prefix("R=").filter(|s| !s.is_empty()) {
            rel_count = rs.split(';').count();
        } else if part.starts_with("DEG=") {
            deg_token = part.to_string();
        }
    }
    if max_solvable_tier < 3 {
        return UnpackOutcome::LockedAtTier { failed_tier: 3, tiers_unlocked: 3, reason: "halted before tier-3 (fail-closed)".into() };
    }
    let k2 = sha256_bytes(&[&k1, b"|tier2|", deg_token.as_bytes()]);
    let t3_str = match unlock_encrypted_tier(&packet.tiers[3], &k2, b"tier3") {
        Ok(s) => s,
        Err(lock) => return lock,
    };
    let rule_count = t3_str
        .split('|')
        .find_map(|p| p.strip_prefix("U="))
        .map(|u| if u.is_empty() { 0 } else { u.split(';').count() })
        .unwrap_or(0);
    let final_chain = sha256_bytes(&[&k2, b"|tier3|", t3_str.as_bytes()]);
    UnpackOutcome::Unlocked {
        tiers_unlocked: 4,
        reconstructed_concepts: concept_ids.len(),
        reconstructed_relations: rel_count,
        reconstructed_rules: rule_count,
        exact_concept_ids_recovered: concept_ids,
        concepts_per_token: packet.concepts_per_token,
        compression_ratio: packet.compression_ratio,
        final_chain_sha256: hex_encode(&final_chain),
    }
}
