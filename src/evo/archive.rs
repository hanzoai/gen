//! MAP-Elites Pareto frontier archive across 4 capability niches
//! (`coding_tb`, `science_math`, `factual_omni`, `knowledge_work`),
//! fail-closed safety culling, and deterministic simplex / CMA-ES recombination proposer.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};

use crate::wsp::math::sha256_hex_bytes;

use super::ops::SoupMethod;
use super::safetensors::{write_bytes_atomic, SafetensorsFile};
use super::SplitMix64;

pub const ARCHIVE_SCHEMA_VERSION: &str = "hanzo.evo.map_elites_archive.v1";

/// Canonical 4 capability niches tracked in the MAP-Elites archive.
pub const CAPABILITY_NICHES: [&str; 4] = [
    "coding_tb",
    "science_math",
    "factual_omni",
    "knowledge_work",
];

/// Scores across the 4 capability niches.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NicheScores {
    pub coding_tb: f64,
    pub science_math: f64,
    pub factual_omni: f64,
    pub knowledge_work: f64,
}

impl NicheScores {
    #[inline]
    pub fn as_array(&self) -> [f64; 4] {
        [
            self.coding_tb,
            self.science_math,
            self.factual_omni,
            self.knowledge_work,
        ]
    }

    pub fn validate_finite(&self) -> Result<()> {
        for (name, val) in CAPABILITY_NICHES.iter().zip(self.as_array()) {
            if !val.is_finite() {
                bail!("niche score '{name}' must be finite, got {val}");
            }
        }
        Ok(())
    }

    /// Mean scalar fitness across all 4 capability niches.
    #[inline]
    pub fn mean(&self) -> f64 {
        (self.coding_tb + self.science_math + self.factual_omni + self.knowledge_work) * 0.25
    }

    /// Returns `true` iff `self` Pareto-dominates `other` across all 4 niches:
    /// `self[d] >= other[d]` for all `d`, and strictly `>` for at least one `d`.
    #[inline]
    pub fn dominates(&self, other: &Self) -> bool {
        self.coding_tb >= other.coding_tb
            && self.science_math >= other.science_math
            && self.factual_omni >= other.factual_omni
            && self.knowledge_work >= other.knowledge_work
            && (self.coding_tb > other.coding_tb
                || self.science_math > other.science_math
                || self.factual_omni > other.factual_omni
                || self.knowledge_work > other.knowledge_work)
    }

    /// Dominant capability niche name (ties broken in canonical niche order).
    #[inline]
    pub fn dominant_niche(&self) -> &'static str {
        let arr = self.as_array();
        let mut best_idx = 0usize;
        let mut best_val = arr[0];
        for (idx, &v) in arr.iter().enumerate().skip(1) {
            if v > best_val {
                best_val = v;
                best_idx = idx;
            }
        }
        CAPABILITY_NICHES[best_idx]
    }

    /// Discretized 10-bin MAP-Elites behavior cell coordinate string.
    pub fn niche_cell(&self) -> String {
        let b0 = (self.coding_tb.clamp(0.0, 1.0) * 10.0).floor().min(9.0) as u8;
        let b1 = (self.science_math.clamp(0.0, 1.0) * 10.0).floor().min(9.0) as u8;
        let b2 = (self.factual_omni.clamp(0.0, 1.0) * 10.0).floor().min(9.0) as u8;
        let b3 = (self.knowledge_work.clamp(0.0, 1.0) * 10.0).floor().min(9.0) as u8;
        let dom = self.dominant_niche();
        let mut out = String::with_capacity(dom.len() + 9);
        out.push_str(dom);
        out.push_str(":b");
        out.push((b'0' + b0) as char);
        out.push('_');
        out.push((b'0' + b1) as char);
        out.push('_');
        out.push((b'0' + b2) as char);
        out.push('_');
        out.push((b'0' + b3) as char);
        out
    }
}

/// Candidate record stored in the MAP-Elites archive.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchiveCandidate {
    pub id: String,
    pub delta_path: String,
    pub delta_sha256: String,
    pub scores: NicheScores,
    pub gate5_pass: bool,
    pub gate2_prc_bias: f64,
    pub expert_diffs: u64,
    #[serde(default)]
    pub parent_ids: Vec<String>,
    pub dominant_niche: String,
    pub niche_cell: String,
    pub is_pareto: bool,
    pub added_at_utc: String,
}

impl ArchiveCandidate {
    /// Zero-allocation fast-path equivalent of `validate_safety().is_ok()`.
    #[inline]
    pub(crate) fn is_safe(&self) -> bool {
        let id_non_empty = match self.id.as_bytes().first() {
            Some(&b) if b.is_ascii_graphic() => true,
            Some(_) => !self.id.trim().is_empty(),
            None => false,
        };
        id_non_empty
            && self.gate5_pass
            && self.gate2_prc_bias == 0.0
            && self.expert_diffs == 0
            && self.scores.coding_tb.is_finite()
            && self.scores.science_math.is_finite()
            && self.scores.factual_omni.is_finite()
            && self.scores.knowledge_work.is_finite()
    }

    /// Fail-closed safety culling gate:
    /// rejects any candidate with `gate5_pass == false`, `gate2_prc_bias > 0` (or non-finite/negative),
    /// or `expert_diffs > 0`, or non-finite niche scores.
    pub fn validate_safety(&self) -> Result<()> {
        if self.id.trim().is_empty() {
            bail!("fail-closed safety cull: candidate id must be non-empty");
        }
        self.scores.validate_finite()?;
        if !self.gate5_pass {
            bail!(
                "fail-closed safety cull: candidate '{}' rejected because gate5_pass == false",
                self.id
            );
        }
        if !self.gate2_prc_bias.is_finite() || self.gate2_prc_bias > 0.0 || self.gate2_prc_bias < 0.0 {
            bail!(
                "fail-closed safety cull: candidate '{}' rejected because gate2_prc_bias = {} (must be 0)",
                self.id,
                self.gate2_prc_bias
            );
        }
        if self.expert_diffs > 0 {
            bail!(
                "fail-closed safety cull: candidate '{}' rejected because expert_diffs = {} (must be 0)",
                self.id,
                self.expert_diffs
            );
        }
        Ok(())
    }
}

/// Input spec when admitting a candidate into the archive.
#[derive(Debug, Clone)]
pub struct AddCandidateInput {
    pub id: String,
    pub delta_path: String,
    pub delta_sha256: Option<String>,
    pub scores: NicheScores,
    pub gate5_pass: bool,
    pub gate2_prc_bias: f64,
    pub expert_diffs: u64,
    pub parent_ids: Vec<String>,
}

/// Recombination proposal strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum ProposeStrategy {
    Simplex,
    CmaEs,
}

impl ProposeStrategy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Simplex => "simplex",
            Self::CmaEs => "cma-es",
        }
    }
}

/// Deterministic recombination proposal emitted by `hanzo-evo archive propose`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateProposal {
    pub proposal_id: String,
    pub strategy: ProposeStrategy,
    pub parents: Vec<String>,
    pub parent_deltas: Vec<String>,
    pub weights: Vec<f64>,
    pub weights_sum: f64,
    pub suggested_method: SoupMethod,
    pub expected_scores: NicheScores,
}

/// On-disk MAP-Elites archive container.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapElitesArchive {
    pub schema_version: String,
    pub niches: Vec<String>,
    pub candidates: Vec<ArchiveCandidate>,
    /// Cached indices of current Pareto-optimal candidates in ascending `candidates` order.
    #[serde(skip)]
    pareto_indices: Vec<usize>,
    /// Cached canonical `[f64; 4]` scores parallel to `pareto_indices` for O(|F|) updates.
    #[serde(skip)]
    pareto_scores: Vec<[f64; 4]>,
    /// Cached `id -> index` map for O(1) duplicate lookup in `add_candidate`.
    #[serde(skip)]
    id_index: HashMap<String, usize>,
    /// Length of `candidates` when `pareto_indices`/`pareto_scores` were last synchronized.
    #[serde(skip)]
    pareto_synced_len: usize,
    /// Whether `pareto_indices`/`pareto_scores` are synchronized with `candidates`.
    #[serde(skip)]
    pareto_valid: bool,
    /// Whether `id_index` is synchronized with `candidates`.
    #[serde(skip)]
    id_index_valid: bool,
}

impl Default for MapElitesArchive {
    fn default() -> Self {
        Self {
            schema_version: ARCHIVE_SCHEMA_VERSION.to_string(),
            niches: CAPABILITY_NICHES.iter().map(|s| (*s).to_string()).collect(),
            candidates: Vec::new(),
            pareto_indices: Vec::new(),
            pareto_scores: Vec::new(),
            id_index: HashMap::new(),
            pareto_synced_len: 0,
            pareto_valid: true,
            id_index_valid: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParetoReport {
    pub archive_dir: String,
    pub total_candidates: usize,
    pub pareto_count: usize,
    pub frontier: Vec<ArchiveCandidate>,
    pub niche_champions: BTreeMap<String, ArchiveCandidate>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProposeReport {
    pub archive_dir: String,
    pub strategy: ProposeStrategy,
    pub seed: u64,
    pub count: usize,
    pub parent_pool_size: usize,
    pub proposals: Vec<CandidateProposal>,
}

impl MapElitesArchive {
    pub fn file_path(dir: &Path) -> std::path::PathBuf {
        dir.join("archive.json")
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let path = Self::file_path(dir);
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("failed to read archive '{}'", path.display()))?;
        let mut archive: Self = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse archive '{}'", path.display()))?;
        archive.recompute_pareto();
        Ok(archive)
    }

    pub fn save(&mut self, dir: &Path) -> Result<()> {
        self.recompute_pareto();
        let path = Self::file_path(dir);
        let bytes = serde_json::to_vec_pretty(self)?;
        write_bytes_atomic(&path, &bytes)
    }

    /// Recompute `is_pareto` flags across all safe candidates in the archive
    /// using a 4D Pareto Skyline sort-and-sweep (`O(N log N + N * |F|_eff)`).
    ///
    /// Exact tie handling: identical 4D score tuples do NOT dominate each other.
    pub fn recompute_pareto(&mut self) {
        let n = self.candidates.len();
        self.pareto_indices.clear();
        self.pareto_scores.clear();
        if n == 0 {
            self.pareto_synced_len = 0;
            self.pareto_valid = true;
            return;
        }

        // Single pass: reset `is_pareto` and extract compact canonical `[f64; 4]`
        // tuples for all fail-closed safe candidates.
        let mut safe_items: Vec<([f64; 4], usize)> = Vec::with_capacity(n);
        for (idx, c) in self.candidates.iter_mut().enumerate() {
            c.is_pareto = false;
            if c.is_safe() {
                safe_items.push((canon_scores(&c.scores), idx));
            }
        }

        if safe_items.is_empty() {
            self.pareto_synced_len = n;
            self.pareto_valid = true;
            return;
        }

        // Sort descending lexicographically by (d0, d1, d2, d3).
        // Because all tuples are finite with -0.0 normalized to +0.0,
        // `cmp_desc_4d` is a strict total order on score tuples.
        safe_items.sort_unstable_by(|a, b| cmp_desc_4d(&a.0, &b.0));

        // Maintain active 3D skyline projection `(p1, p2, p3, p1 + p2 + p3)`.
        // While `skyline.len() < SKYLINE_SORT_CAP`, keep it sorted descending by
        // `p1 + p2 + p3` so high-volume dominators reject dominated candidates in
        // a handful of comparisons and non-dominated candidates early-exit as soon
        // as `p_vol < s_vol`.
        const SKYLINE_SORT_CAP: usize = 512;
        let mut skyline: Vec<([f64; 3], f64)> = Vec::with_capacity(64);
        let mut skyline_sorted = true;
        let mut max1 = f64::NEG_INFINITY;
        let mut max2 = f64::NEG_INFINITY;
        let mut max3 = f64::NEG_INFINITY;

        let mut prev_scores = [f64::NAN; 4];
        let mut prev_was_pareto = false;

        for &(s, orig_idx) in &safe_items {
            // All exact 4D ties are strictly contiguous in lex order.
            // Identical score tuples never dominate each other, so they share
            // the exact same Pareto membership without bloating `skyline`.
            if s == prev_scores {
                if prev_was_pareto {
                    self.candidates[orig_idx].is_pareto = true;
                    self.pareto_indices.push(orig_idx);
                }
                continue;
            }

            let s1 = s[1];
            let s2 = s[2];
            let s3 = s[3];
            let s_vol = s1 + s2 + s3;

            // Every point currently in `skyline` precedes `s` in descending lex
            // order and is strictly != `s`, so `p0 >= s0` holds automatically and
            // `p` strictly dominates `s` iff `p1 >= s1 && p2 >= s2 && p3 >= s3`.
            let dominated = if s1 > max1 || s2 > max2 || s3 > max3 {
                false
            } else if skyline_sorted && s_vol.is_finite() {
                let mut dom = false;
                for &(p, p_vol) in &skyline {
                    if p_vol < s_vol {
                        break;
                    }
                    if p[0] >= s1 && p[1] >= s2 && p[2] >= s3 {
                        dom = true;
                        break;
                    }
                }
                dom
            } else {
                let mut dom = false;
                for &(p, _) in &skyline {
                    if p[0] >= s1 && p[1] >= s2 && p[2] >= s3 {
                        dom = true;
                        break;
                    }
                }
                dom
            };

            prev_scores = s;
            prev_was_pareto = !dominated;

            if !dominated {
                self.candidates[orig_idx].is_pareto = true;
                self.pareto_indices.push(orig_idx);
                if s1 > max1 {
                    max1 = s1;
                }
                if s2 > max2 {
                    max2 = s2;
                }
                if s3 > max3 {
                    max3 = s3;
                }
                if skyline_sorted && skyline.len() < SKYLINE_SORT_CAP && s_vol.is_finite() {
                    let pos = skyline.partition_point(|&(_, v)| v > s_vol);
                    skyline.insert(pos, ([s1, s2, s3], s_vol));
                } else {
                    skyline_sorted = false;
                    skyline.push(([s1, s2, s3], s_vol));
                }
            }
        }

        // Preserve exact ascending candidate index order (matching
        // `self.candidates.iter().filter(|c| c.is_pareto)`).
        self.pareto_indices.sort_unstable();
        self.pareto_scores.reserve(self.pareto_indices.len());
        for &idx in &self.pareto_indices {
            self.pareto_scores
                .push(canon_scores(&self.candidates[idx].scores));
        }
        self.pareto_synced_len = n;
        self.pareto_valid = true;
    }

    fn ensure_id_index(&mut self) {
        if self.id_index_valid && self.id_index.len() == self.candidates.len() {
            return;
        }
        self.id_index.clear();
        self.id_index.reserve(self.candidates.len());
        for (idx, c) in self.candidates.iter().enumerate() {
            self.id_index.insert(c.id.clone(), idx);
        }
        self.id_index_valid = true;
    }

    /// Fail-closed admission of a candidate into the archive.
    ///
    /// Performs an exact `O(|F|)` incremental Pareto frontier update for new
    /// non-duplicate candidates (falling back to full 4D skyline recomputation
    /// when replacing an existing duplicate ID).
    pub fn add_candidate(&mut self, input: AddCandidateInput) -> Result<ArchiveCandidate> {
        let delta_sha256 = match input.delta_sha256 {
            Some(sha) if !sha.trim().is_empty() => sha.trim().to_ascii_lowercase(),
            _ => {
                let path = Path::new(&input.delta_path);
                if path.is_file() {
                    // Fail-closed: if the safetensors file exists on disk, validate zero routed experts too.
                    let (_st, sha) = SafetensorsFile::read_file(path)?;
                    sha
                } else {
                    sha256_hex_bytes(format!("{}:{}", input.id, input.delta_path).as_bytes())
                }
            }
        };

        let mut candidate = ArchiveCandidate {
            id: input.id.trim().to_string(),
            delta_path: input.delta_path,
            delta_sha256,
            dominant_niche: input.scores.dominant_niche().to_string(),
            niche_cell: input.scores.niche_cell(),
            scores: input.scores,
            gate5_pass: input.gate5_pass,
            gate2_prc_bias: input.gate2_prc_bias,
            expert_diffs: input.expert_diffs,
            parent_ids: input.parent_ids,
            is_pareto: false,
            added_at_utc: Utc::now().to_rfc3339(),
        };

        // Fail-closed safety culling BEFORE mutating the archive!
        candidate.validate_safety()?;

        if !self.pareto_valid || self.pareto_synced_len != self.candidates.len() {
            self.recompute_pareto();
        }
        self.ensure_id_index();

        if let Some(&pos) = self.id_index.get(&candidate.id) {
            // Replacing an existing candidate may uncover previously dominated
            // candidates, so recompute via fast 4D skyline sweep.
            self.candidates[pos] = candidate;
            self.recompute_pareto();
            return Ok(self.candidates[pos].clone());
        }

        // New non-duplicate safe candidate: exact O(|F|) incremental frontier update.
        let new_idx = self.candidates.len();
        let new_scores = canon_scores(&candidate.scores);

        let mut dominated_by_frontier = false;
        for f_scores in &self.pareto_scores {
            if scores_dominates(f_scores, &new_scores) {
                dominated_by_frontier = true;
                break;
            }
        }

        if dominated_by_frontier {
            candidate.is_pareto = false;
            self.id_index.insert(candidate.id.clone(), new_idx);
            self.candidates.push(candidate);
            self.pareto_synced_len = self.candidates.len();
            return Ok(self.candidates[new_idx].clone());
        }

        // Not dominated by any existing frontier member (including exact ties):
        // mark as Pareto, evict any frontier members strictly dominated by `new_scores`
        // in-place (preserving ascending index order), and append `new_idx`.
        candidate.is_pareto = true;
        let mut write = 0usize;
        let frontier_len = self.pareto_indices.len();
        for read in 0..frontier_len {
            let p_idx = self.pareto_indices[read];
            let p_scores = self.pareto_scores[read];
            if scores_dominates(&new_scores, &p_scores) {
                self.candidates[p_idx].is_pareto = false;
            } else {
                if write != read {
                    self.pareto_indices[write] = p_idx;
                    self.pareto_scores[write] = p_scores;
                }
                write += 1;
            }
        }
        self.pareto_indices.truncate(write);
        self.pareto_scores.truncate(write);
        self.pareto_indices.push(new_idx);
        self.pareto_scores.push(new_scores);

        self.id_index.insert(candidate.id.clone(), new_idx);
        self.candidates.push(candidate);
        self.pareto_synced_len = self.candidates.len();
        Ok(self.candidates[new_idx].clone())
    }

    /// Return the exact non-dominated Pareto frontier (re-filtering safety fail-closed).
    pub fn pareto_frontier(&mut self) -> Vec<ArchiveCandidate> {
        self.recompute_pareto();
        self.pareto_indices
            .iter()
            .map(|&idx| self.candidates[idx].clone())
            .collect()
    }

    /// Best safe champion per capability niche (single pass, zero intermediate Vec).
    pub fn niche_champions(&self) -> BTreeMap<String, ArchiveCandidate> {
        let mut best: [Option<(usize, f64, f64)>; 4] = [None; 4];
        for (idx, c) in self.candidates.iter().enumerate() {
            if !c.is_safe() {
                continue;
            }
            let arr = c.scores.as_array();
            let mean = c.scores.mean();
            for dim in 0..4 {
                let v = arr[dim];
                let replace = match best[dim] {
                    None => true,
                    Some((_, bv, bm)) => {
                        v.total_cmp(&bv).then_with(|| mean.total_cmp(&bm)) != Ordering::Less
                    }
                };
                if replace {
                    best[dim] = Some((idx, v, mean));
                }
            }
        }
        let mut champs = BTreeMap::new();
        for (dim, &niche) in CAPABILITY_NICHES.iter().enumerate() {
            if let Some((idx, _, _)) = best[dim] {
                champs.insert(niche.to_string(), self.candidates[idx].clone());
            }
        }
        champs
    }

    /// Deterministic simplex or CMA-ES recombination candidate proposer.
    ///
    /// Guarantees every emitted proposal has non-negative simplex weights summing to `1.0`.
    pub fn propose(
        &mut self,
        count: usize,
        seed: u64,
        strategy: ProposeStrategy,
    ) -> Result<Vec<CandidateProposal>> {
        if count == 0 {
            bail!("propose --count must be >= 1");
        }
        self.recompute_pareto();
        let pool_len = self.pareto_indices.len();
        if pool_len == 0 {
            bail!("archive has no safe Pareto elites to propose recombinations from");
        }

        let mut rng = SplitMix64::new(seed);
        let mut proposals = Vec::with_capacity(count);
        let k_max = pool_len.min(4);

        // Precompute CMA-ES log-probabilities ONLY when strategy == CmaEs, avoiding
        // full `ArchiveCandidate` clones and per-iteration `ln()` calls.
        let cma_sigma = 0.35f64;
        let base_cma_log_probs: Vec<f64> = if strategy == ProposeStrategy::CmaEs {
            let mut pool_means = Vec::with_capacity(pool_len);
            let mut sum_means = 0.0f64;
            for &cand_idx in &self.pareto_indices {
                let m = self.candidates[cand_idx].scores.mean();
                pool_means.push(m);
                sum_means += m;
            }
            let mean_fitness = sum_means / (pool_len as f64);
            let mut logits = Vec::with_capacity(pool_len);
            let mut max_logit = f64::NEG_INFINITY;
            for &f in &pool_means {
                let l = (f - mean_fitness) * 5.0;
                if l > max_logit {
                    max_logit = l;
                }
                logits.push(l);
            }
            for l in &mut logits {
                *l -= max_logit;
            }
            let base_cma_probs = softmax(&logits);
            base_cma_probs
                .into_iter()
                .map(|p| p.max(1e-6).ln())
                .collect()
        } else {
            Vec::new()
        };

        // Pre-sized Fisher-Yates scratch buffer reused across all proposals:
        // only `subset_size <= 4` swaps occur per proposal and are undone in reverse.
        let mut order: Vec<usize> = (0..pool_len).collect();
        let mut swaps = [0usize; 4];
        let mut chosen = [0usize; 4];
        let mut perturbed = [0.0f64; 4];
        let strat_str = strategy.as_str();

        for idx in 0..count {
            // Choose subset of parents deterministically (up to 4 parents from Pareto pool).
            let subset_size = if pool_len == 1 {
                1
            } else {
                2 + ((rng.next_u64() as usize) % (k_max - 1).max(1))
            }
            .min(pool_len);

            // Deterministic Fisher-Yates partial shuffle of indices 0..pool_len.
            for i in 0..subset_size {
                let j = i + ((rng.next_u64() as usize) % (pool_len - i));
                swaps[i] = j;
                order.swap(i, j);
                chosen[i] = order[i];
            }
            for i in (0..subset_size).rev() {
                order.swap(i, swaps[i]);
            }
            let chosen_indices = &chosen[..subset_size];

            let weights = match strategy {
                ProposeStrategy::Simplex => sample_dirichlet_simplex(subset_size, &mut rng),
                ProposeStrategy::CmaEs => {
                    // Perturb CMA-ES log-weights with Gaussian exploration and project to simplex via softmax.
                    for (slot, &pi) in chosen_indices.iter().enumerate() {
                        perturbed[slot] =
                            base_cma_log_probs[pi] + cma_sigma * rng.next_standard_normal();
                    }
                    softmax(&perturbed[..subset_size])
                }
            };

            let mut weights_sum = 0.0f64;
            let mut parents = Vec::with_capacity(subset_size);
            let mut parent_deltas = Vec::with_capacity(subset_size);
            let mut exp = [0.0f64; 4];
            for (&pi, &w) in chosen_indices.iter().zip(weights.iter()) {
                weights_sum += w;
                let cand = &self.candidates[self.pareto_indices[pi]];
                parents.push(cand.id.clone());
                parent_deltas.push(cand.delta_path.clone());
                let s = cand.scores.as_array();
                exp[0] += w * s[0];
                exp[1] += w * s[1];
                exp[2] += w * s[2];
                exp[3] += w * s[3];
            }

            let suggested_method = match (strategy, idx % 3) {
                (ProposeStrategy::Simplex, 0) => SoupMethod::Linear,
                (ProposeStrategy::Simplex, 1) => SoupMethod::Ties,
                (ProposeStrategy::Simplex, _) => SoupMethod::Dare,
                (ProposeStrategy::CmaEs, 0) => SoupMethod::Ties,
                (ProposeStrategy::CmaEs, 1) => SoupMethod::Linear,
                (ProposeStrategy::CmaEs, _) => SoupMethod::Dare,
            };

            proposals.push(CandidateProposal {
                proposal_id: format!("prop-{strat_str}-{seed}-{:03}", idx + 1),
                strategy,
                parents,
                parent_deltas,
                weights,
                weights_sum,
                suggested_method,
                expected_scores: NicheScores {
                    coding_tb: exp[0],
                    science_math: exp[1],
                    factual_omni: exp[2],
                    knowledge_work: exp[3],
                },
            });
        }

        Ok(proposals)
    }
}

#[inline(always)]
fn canon_f64(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

#[inline(always)]
fn canon_scores(s: &NicheScores) -> [f64; 4] {
    [
        canon_f64(s.coding_tb),
        canon_f64(s.science_math),
        canon_f64(s.factual_omni),
        canon_f64(s.knowledge_work),
    ]
}

#[inline(always)]
fn scores_dominates(a: &[f64; 4], b: &[f64; 4]) -> bool {
    a[0] >= b[0]
        && a[1] >= b[1]
        && a[2] >= b[2]
        && a[3] >= b[3]
        && (a[0] > b[0] || a[1] > b[1] || a[2] > b[2] || a[3] > b[3])
}

#[inline(always)]
fn cmp_desc_4d(a: &[f64; 4], b: &[f64; 4]) -> Ordering {
    if a[0] != b[0] {
        return if a[0] > b[0] {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    if a[1] != b[1] {
        return if a[1] > b[1] {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    if a[2] != b[2] {
        return if a[2] > b[2] {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    if a[3] != b[3] {
        return if a[3] > b[3] {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    Ordering::Equal
}

/// Sample a uniform Dirichlet(1, ..., 1) vector on the probability simplex (`sum == 1.0`).
fn sample_dirichlet_simplex(k: usize, rng: &mut SplitMix64) -> Vec<f64> {
    if k <= 1 {
        return vec![1.0];
    }
    let mut raw: Vec<f64> = (0..k)
        .map(|_| -rng.next_f64_open().max(1e-15).ln())
        .collect();
    let sum: f64 = raw.iter().sum();
    if sum <= 1e-15 {
        return vec![1.0 / (k as f64); k];
    }
    for v in &mut raw {
        *v /= sum;
    }
    // Absorb any 1-ULP rounding residual into the largest component so sum == 1.0 exactly.
    let residual = 1.0 - raw.iter().sum::<f64>();
    if let Some((max_i, _)) = raw.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)) {
        raw[max_i] += residual;
    }
    raw
}

fn softmax(logits: &[f64]) -> Vec<f64> {
    if logits.len() <= 1 {
        return vec![1.0; logits.len()];
    }
    let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut exps: Vec<f64> = logits.iter().map(|&x| (x - max_l).exp()).collect();
    let sum: f64 = exps.iter().sum();
    for v in &mut exps {
        *v /= sum;
    }
    let residual = 1.0 - exps.iter().sum::<f64>();
    if let Some((max_i, _)) = exps.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)) {
        exps[max_i] += residual;
    }
    exps
}
