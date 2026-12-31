//! Topological Knowledge Extraction ($\beta_0, \beta_1$) and Horn-Driven
//! Discovery ($\Lambda_1^2$) over the 2D flag simplicial complex $K(L)$ of a
//! [`Lexicon`].
//!
//! Uses sparse $\mathbb{F}_2$ boundary-matrix Gaussian elimination to compute
//! exact Betti numbers $\beta_0$ and $\beta_1 = |E| - |V| + \beta_0 - \mathrm{rank}(\partial_2)$
//! and exact incremental $\Delta\beta_1$ homology effects for every open 2-horn
//! hypothesis $A \to B \to C$ missing direct composite $A \to C$.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::fast_cga::{inner_sparse, SparseCgaMultivector};
use super::lexicon::{
    hex_encode, ClaimKind, ConceptId, Lexicon, Provenance, RelationKind, TypedRelation,
};
use super::witness::encode_concept_cga;

pub(crate) struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    pub(crate) fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    pub(crate) fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

/// Exact homology invariants of the 2D flag simplicial complex $K(L)$.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BettiNumbers {
    pub vertices: usize,
    pub edges: usize,
    pub triangles: usize,
    pub rank_partial_2: usize,
    pub beta_0: usize,
    pub beta_1: usize,
    pub euler_characteristic: isize,
}

/// Sparse $\mathbb{F}_2$ echelon basis for exact boundary-matrix rank
/// $\text{rank}(\partial_2)$ without bit-width limits or floating-point drift.
#[derive(Debug, Clone, Default)]
struct F2EchelonBasis {
    pivots: BTreeMap<usize, Vec<usize>>,
}

impl F2EchelonBasis {
    fn xor_sorted(a: &[usize], b: &[usize]) -> Vec<usize> {
        let mut out = Vec::with_capacity(a.len() + b.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < a.len() && j < b.len() {
            match a[i].cmp(&b[j]) {
                std::cmp::Ordering::Less => {
                    out.push(a[i]);
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    out.push(b[j]);
                    j += 1;
                }
                std::cmp::Ordering::Equal => {
                    i += 1;
                    j += 1;
                }
            }
        }
        out.extend_from_slice(&a[i..]);
        out.extend_from_slice(&b[j..]);
        out
    }

    fn reduce(&self, mut v: Vec<usize>) -> Vec<usize> {
        while let Some(&p) = v.first() {
            if let Some(basis) = self.pivots.get(&p) {
                v = Self::xor_sorted(&v, basis);
            } else {
                break;
            }
        }
        v
    }

    fn insert(&mut self, v: Vec<usize>) -> bool {
        let r = self.reduce(v);
        if let Some(&p) = r.first() {
            self.pivots.insert(p, r);
            true
        } else {
            false
        }
    }

    fn rank(&self) -> usize {
        self.pivots.len()
    }
}

struct FlagComplex {
    ids: Vec<ConceptId>,
    id_to_idx: BTreeMap<ConceptId, usize>,
    adj: Vec<BTreeSet<usize>>,
    edge_to_idx: BTreeMap<(usize, usize), usize>,
    basis_partial_2: F2EchelonBasis,
    betti: BettiNumbers,
}

fn build_flag_complex(lex: &Lexicon) -> FlagComplex {
    let ids: Vec<ConceptId> = lex.concepts.keys().cloned().collect();
    let n = ids.len();
    let id_to_idx: BTreeMap<ConceptId, usize> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.clone(), i))
        .collect();

    let mut adj = vec![BTreeSet::new(); n];
    let mut edge_set: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut uf = UnionFind::new(n);

    for rel in &lex.relations {
        if let (Some(&u), Some(&v)) = (id_to_idx.get(&rel.source), id_to_idx.get(&rel.target)) {
            if u == v {
                continue;
            }
            let e = if u < v { (u, v) } else { (v, u) };
            edge_set.insert(e);
            adj[u].insert(v);
            adj[v].insert(u);
            uf.union(u, v);
        }
    }

    let edge_to_idx: BTreeMap<(usize, usize), usize> = edge_set
        .iter()
        .enumerate()
        .map(|(idx, &e)| (e, idx))
        .collect();

    let mut comp_roots = BTreeSet::new();
    for i in 0..n {
        comp_roots.insert(uf.find(i));
    }
    let beta_0 = comp_roots.len();

    let mut triangles = 0usize;
    let mut basis_partial_2 = F2EchelonBasis::default();
    for u in 0..n {
        let nbrs: Vec<usize> = adj[u].range((u + 1)..).copied().collect();
        for (idx_a, &v) in nbrs.iter().enumerate() {
            for &w in nbrs.iter().skip(idx_a + 1) {
                if adj[v].contains(&w) {
                    triangles += 1;
                    let mut col = vec![
                        edge_to_idx[&(u, v)],
                        edge_to_idx[&(u, w)],
                        edge_to_idx[&(v, w)],
                    ];
                    col.sort_unstable();
                    basis_partial_2.insert(col);
                }
            }
        }
    }

    let vertices = n;
    let edges = edge_set.len();
    let rank_partial_2 = basis_partial_2.rank();
    let cycle_space_dim = edges + beta_0 - vertices;
    let beta_1 = cycle_space_dim.saturating_sub(rank_partial_2);
    let euler_characteristic = vertices as isize - edges as isize + triangles as isize;

    FlagComplex {
        ids,
        id_to_idx,
        adj,
        edge_to_idx,
        basis_partial_2,
        betti: BettiNumbers {
            vertices,
            edges,
            triangles,
            rank_partial_2,
            beta_0,
            beta_1,
            euler_characteristic,
        },
    }
}

/// Compute exact Betti numbers $\beta_0, \beta_1$ of the flag simplicial
/// complex $K(L)$ via exact $\mathbb{F}_2$ boundary-matrix Gaussian elimination.
pub fn compute_betti_numbers(lex: &Lexicon) -> BettiNumbers {
    build_flag_complex(lex).betti
}

/// Topological effect of filling an open 2-horn $A \to B \to C$ with $A \to C$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HornTopologicalEffect {
    ReducesCycle,
    PreservesBetti1,
    CreatesCycle,
}

/// Ranked knowledge discovery hypothesis extracted from an open 2-horn $\Lambda_1^2$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HornDiscoveryHypothesis {
    pub source: ConceptId,
    pub bridge: ConceptId,
    pub target: ConceptId,
    pub first_kind: RelationKind,
    pub second_kind: RelationKind,
    pub proposed_kind: RelationKind,
    pub proposed_weight: f64,
    pub cga_geometric_alignment: f64,
    pub discovery_score: f64,
    pub support_bridges: Vec<ConceptId>,
    pub beta_1_before: usize,
    pub beta_1_after: usize,
    pub beta_1_delta: isize,
    pub topological_effect: HornTopologicalEffect,
}

/// Complete topological knowledge extraction & horn discovery report for a [`Lexicon`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HornDiscoveryReport {
    pub lexicon_id: String,
    pub betti: BettiNumbers,
    pub total_open_2_horns: usize,
    pub hypotheses: Vec<HornDiscoveryHypothesis>,
}

fn infer_composed_relation_kind(k1: &RelationKind, k2: &RelationKind) -> RelationKind {
    if k1 == k2 {
        return k1.clone();
    }
    match (k1, k2) {
        (RelationKind::EquivTo, other) | (other, RelationKind::EquivTo) => other.clone(),
        (RelationKind::Subsumes, RelationKind::ComposedOf)
        | (RelationKind::ComposedOf, RelationKind::Subsumes) => RelationKind::ComposedOf,
        (RelationKind::DependsOn, _) | (_, RelationKind::DependsOn) => RelationKind::DependsOn,
        _ => RelationKind::TransformsTo,
    }
}

/// Compute exact $\beta_1$ change when adding edge `(u, v)` to `complex`,
/// using exact homology over $\mathbb{F}_2$ against `complex.basis_partial_2`.
fn exact_beta1_after_adding_edge(complex: &FlagComplex, u: usize, v: usize) -> usize {
    let e = if u < v { (u, v) } else { (v, u) };
    if complex.edge_to_idx.contains_key(&e) {
        return complex.betti.beta_1;
    }
    let common: Vec<usize> = complex.adj[u]
        .intersection(&complex.adj[v])
        .copied()
        .collect();
    if common.is_empty() {
        return complex.betti.beta_1 + 1;
    }
    if common.len() == 1 {
        return complex.betti.beta_1;
    }
    let b0 = common[0];
    let edge_id = |a: usize, b: usize| -> usize {
        let key = if a < b { (a, b) } else { (b, a) };
        complex.edge_to_idx[&key]
    };
    let e_ub = edge_id(u, b0);
    let e_vb = edge_id(v, b0);

    let mut local_extra = F2EchelonBasis::default();
    let mut extra_rank = 0usize;
    for &wk in common.iter().skip(1) {
        let mut four_cycle = vec![e_ub, e_vb, edge_id(u, wk), edge_id(v, wk)];
        four_cycle.sort_unstable();
        let reduced = complex.basis_partial_2.reduce(four_cycle);
        if !reduced.is_empty() && local_extra.insert(reduced) {
            extra_rank += 1;
        }
    }
    complex.betti.beta_1.saturating_sub(extra_rank)
}

/// Extract all open 2-horns $\Lambda_1^2$ ($A \to B \to C$ missing direct
/// composite $A \to C$) from `lex`, compute exact $\beta_0/\beta_1$ and each
/// hypothesis's exact $\Delta\beta_1$ topological effect, and rank hypotheses
/// by CGA geometric alignment + path weight + support + cycle closure.
pub fn discover_missing_links(lex: &Lexicon) -> HornDiscoveryReport {
    let complex = build_flag_complex(lex);
    let n = complex.ids.len();

    let mut has_direct: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut out_edges: Vec<Vec<(usize, &TypedRelation)>> = vec![Vec::new(); n];
    for rel in &lex.relations {
        if let (Some(&u), Some(&v)) = (
            complex.id_to_idx.get(&rel.source),
            complex.id_to_idx.get(&rel.target),
        ) {
            has_direct.insert((u, v));
            if !matches!(rel.kind, RelationKind::Contradicts) && u != v {
                out_edges[u].push((v, rel));
            }
        }
    }

    let sparse_cga: Vec<SparseCgaMultivector> = complex
        .ids
        .iter()
        .map(|id| SparseCgaMultivector::from_dense(&encode_concept_cga(&lex.concepts[id])))
        .collect();

    #[allow(clippy::type_complexity)]
    let mut grouped: BTreeMap<(usize, usize), Vec<(usize, &TypedRelation, &TypedRelation)>> =
        BTreeMap::new();
    let mut total_open_2_horns = 0usize;

    for (u, edges_u) in out_edges.iter().enumerate() {
        for &(b, r1) in edges_u {
            for &(w, r2) in &out_edges[b] {
                if w == u || w == b || has_direct.contains(&(u, w)) {
                    continue;
                }
                total_open_2_horns += 1;
                grouped.entry((u, w)).or_default().push((b, r1, r2));
            }
        }
    }

    let mut hypotheses = Vec::with_capacity(grouped.len());
    for ((u, w), witnesses) in grouped {
        let mut best_idx = 0usize;
        let mut best_prod = -1.0f64;
        for (i, &(_, r1, r2)) in witnesses.iter().enumerate() {
            let p = r1.weight * r2.weight;
            if p > best_prod {
                best_prod = p;
                best_idx = i;
            }
        }
        let (bridge_idx, r1, r2) = witnesses[best_idx];
        let mut support_bridges: Vec<ConceptId> = witnesses
            .iter()
            .map(|&(b, _, _)| complex.ids[b].clone())
            .collect();
        support_bridges.sort();
        support_bridges.dedup();

        let inner_scalar =
            inner_sparse(&sparse_cga[u].to_dense(), &sparse_cga[w].to_dense()).blades[0];
        let dist_sq = (-2.0 * inner_scalar).max(0.0);
        let cga_alignment = 1.0 / (1.0 + dist_sq);

        let beta_1_before = complex.betti.beta_1;
        let beta_1_after = exact_beta1_after_adding_edge(&complex, u, w);
        let beta_1_delta = beta_1_after as isize - beta_1_before as isize;
        let topological_effect = if beta_1_delta < 0 {
            HornTopologicalEffect::ReducesCycle
        } else if beta_1_delta == 0 {
            HornTopologicalEffect::PreservesBetti1
        } else {
            HornTopologicalEffect::CreatesCycle
        };

        let topo_bonus = if beta_1_delta < 0 { 0.15 } else { 0.0 };
        let support_bonus = ((support_bridges.len().saturating_sub(1)) as f64 * 0.08).min(0.20);
        let proposed_weight = (best_prod * 1000.0).round() / 1000.0;
        let discovery_score =
            (0.50 * proposed_weight + 0.35 * cga_alignment + topo_bonus + support_bonus)
                .clamp(0.0, 1.0);

        hypotheses.push(HornDiscoveryHypothesis {
            source: complex.ids[u].clone(),
            bridge: complex.ids[bridge_idx].clone(),
            target: complex.ids[w].clone(),
            first_kind: r1.kind.clone(),
            second_kind: r2.kind.clone(),
            proposed_kind: infer_composed_relation_kind(&r1.kind, &r2.kind),
            proposed_weight,
            cga_geometric_alignment: cga_alignment,
            discovery_score,
            support_bridges,
            beta_1_before,
            beta_1_after,
            beta_1_delta,
            topological_effect,
        });
    }

    hypotheses.sort_by(|a, b| {
        b.discovery_score
            .total_cmp(&a.discovery_score)
            .then_with(|| a.source.cmp(&b.source))
            .then_with(|| a.target.cmp(&b.target))
            .then_with(|| a.bridge.cmp(&b.bridge))
    });

    HornDiscoveryReport {
        lexicon_id: lex.id.clone(),
        betti: complex.betti,
        total_open_2_horns,
        hypotheses,
    }
}

/// Concretely fill a discovered open 2-horn hypothesis into a new [`Lexicon`].
pub fn apply_horn_hypothesis(
    lex: &Lexicon,
    hyp: &HornDiscoveryHypothesis,
    author: &str,
    claim_kind: ClaimKind,
) -> Lexicon {
    let mut out = lex.clone();
    out.version += 1;
    out.relations.push(TypedRelation {
        source: hyp.source.clone(),
        target: hyp.target.clone(),
        kind: hyp.proposed_kind.clone(),
        weight: hyp.proposed_weight,
        context_tags: ["horn_discovery".to_string()].into_iter().collect(),
        provenance: Provenance {
            source_id: format!("horn:{}-via-{}-to-{}", hyp.source, hyp.bridge, hyp.target),
            author: author.to_string(),
            timestamp_utc: "2026-12-31T00:00:00Z".to_string(),
            claim_kind,
            evidence_hash: Some(hex_encode(&Sha256::digest(
                format!("{}:{}:{}", hyp.source, hyp.bridge, hyp.target).as_bytes(),
            ))),
        },
    });
    out.canonicalize();
    out
}
