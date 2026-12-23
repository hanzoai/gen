//! MAP-Elites Pareto frontier archive across 4 capability niches
//! (`coding_tb`, `science_math`, `factual_omni`, `knowledge_work`),
//! fail-closed safety culling, and deterministic simplex / CMA-ES recombination proposer.

use std::collections::BTreeMap;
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
    pub fn mean(&self) -> f64 {
        let a = self.as_array();
        (a[0] + a[1] + a[2] + a[3]) * 0.25
    }

    /// Returns `true` iff `self` Pareto-dominates `other` across all 4 niches:
    /// `self[d] >= other[d]` for all `d`, and strictly `>` for at least one `d`.
    pub fn dominates(&self, other: &Self) -> bool {
        let a = self.as_array();
        let b = other.as_array();
        let mut strictly_better = false;
        for i in 0..4 {
            if a[i] < b[i] {
                return false;
            }
            if a[i] > b[i] {
                strictly_better = true;
            }
        }
        strictly_better
    }

    /// Dominant capability niche name (ties broken in canonical niche order).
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
        let bins: Vec<u8> = self
            .as_array()
            .iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 10.0).floor().min(9.0) as u8)
            .collect();
        format!(
            "{}:b{}_{}_{}_{}",
            self.dominant_niche(),
            bins[0],
            bins[1],
            bins[2],
            bins[3]
        )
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
}

impl Default for MapElitesArchive {
    fn default() -> Self {
        Self {
            schema_version: ARCHIVE_SCHEMA_VERSION.to_string(),
            niches: CAPABILITY_NICHES.iter().map(|s| (*s).to_string()).collect(),
            candidates: Vec::new(),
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

    /// Recompute `is_pareto` flags across all safe candidates in the archive.
    pub fn recompute_pareto(&mut self) {
        let n = self.candidates.len();
        let mut dominated = vec![false; n];
        for (i, is_dom) in dominated.iter_mut().enumerate() {
            if self.candidates[i].validate_safety().is_err() {
                *is_dom = true;
                continue;
            }
            for j in 0..n {
                if i == j || self.candidates[j].validate_safety().is_err() {
                    continue;
                }
                if self.candidates[j].scores.dominates(&self.candidates[i].scores) {
                    *is_dom = true;
                    break;
                }
            }
        }
        for (c, &is_dom) in self.candidates.iter_mut().zip(dominated.iter()) {
            c.is_pareto = !is_dom;
        }
    }

    /// Fail-closed admission of a candidate into the archive.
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

        let candidate = ArchiveCandidate {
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

        if let Some(pos) = self.candidates.iter().position(|c| c.id == candidate.id) {
            self.candidates[pos] = candidate;
        } else {
            self.candidates.push(candidate);
        }
        self.recompute_pareto();

        Ok(self
            .candidates
            .iter()
            .find(|c| c.id == input.id.trim())
            .expect("inserted candidate present")
            .clone())
    }

    /// Return the exact non-dominated Pareto frontier (re-filtering safety fail-closed).
    pub fn pareto_frontier(&mut self) -> Vec<ArchiveCandidate> {
        self.recompute_pareto();
        self.candidates
            .iter()
            .filter(|c| c.is_pareto && c.validate_safety().is_ok())
            .cloned()
            .collect()
    }

    /// Best safe champion per capability niche.
    pub fn niche_champions(&self) -> BTreeMap<String, ArchiveCandidate> {
        let mut champs = BTreeMap::new();
        let safe: Vec<&ArchiveCandidate> = self
            .candidates
            .iter()
            .filter(|c| c.validate_safety().is_ok())
            .collect();
        for (dim, &niche) in CAPABILITY_NICHES.iter().enumerate() {
            if let Some(best) = safe.iter().max_by(|a, b| {
                a.scores.as_array()[dim]
                    .total_cmp(&b.scores.as_array()[dim])
                    .then_with(|| a.scores.mean().total_cmp(&b.scores.mean()))
            }) {
                champs.insert(niche.to_string(), (*best).clone());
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
        let pool = self.pareto_frontier();
        if pool.is_empty() {
            bail!("archive has no safe Pareto elites to propose recombinations from");
        }

        let mut rng = SplitMix64::new(seed);
        let mut proposals = Vec::with_capacity(count);
        let k_max = pool.len().min(4);

        // Precompute CMA-ES fitness-weighted mean and diagonal std across the pool.
        let pool_means: Vec<f64> = pool.iter().map(|c| c.scores.mean()).collect();
        let mean_fitness = pool_means.iter().sum::<f64>() / (pool_means.len() as f64);
        let mut logits: Vec<f64> = pool_means
            .iter()
            .map(|&f| (f - mean_fitness) * 5.0)
            .collect();
        let max_logit = logits
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        for l in &mut logits {
            *l -= max_logit;
        }
        let base_cma_probs = softmax(&logits);
        let cma_sigma = 0.35f64;

        for idx in 0..count {
            // Choose subset of parents deterministically (up to 4 parents from Pareto pool).
            let subset_size = if pool.len() == 1 {
                1
            } else {
                2 + ((rng.next_u64() as usize) % (k_max - 1).max(1))
            }
            .min(pool.len());

            // Deterministic Fisher-Yates partial shuffle of indices 0..pool.len().
            let mut order: Vec<usize> = (0..pool.len()).collect();
            for i in 0..subset_size {
                let j = i + ((rng.next_u64() as usize) % (pool.len() - i));
                order.swap(i, j);
            }
            let chosen_indices = &order[..subset_size];

            let weights = match strategy {
                ProposeStrategy::Simplex => sample_dirichlet_simplex(subset_size, &mut rng),
                ProposeStrategy::CmaEs => {
                    // Perturb CMA-ES log-weights with Gaussian exploration and project to simplex via softmax.
                    let perturbed: Vec<f64> = chosen_indices
                        .iter()
                        .map(|&pi| {
                            base_cma_probs[pi].max(1e-6).ln()
                                + cma_sigma * rng.next_standard_normal()
                        })
                        .collect();
                    softmax(&perturbed)
                }
            };

            let weights_sum: f64 = weights.iter().sum();
            let parents: Vec<String> = chosen_indices.iter().map(|&i| pool[i].id.clone()).collect();
            let parent_deltas: Vec<String> = chosen_indices
                .iter()
                .map(|&i| pool[i].delta_path.clone())
                .collect();

            let mut exp = [0.0f64; 4];
            for (&pi, &w) in chosen_indices.iter().zip(weights.iter()) {
                let s = pool[pi].scores.as_array();
                for d in 0..4 {
                    exp[d] += w * s[d];
                }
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
                proposal_id: format!("prop-{}-{seed}-{:03}", strategy.as_str(), idx + 1),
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
