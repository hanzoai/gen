//! Quality-Diversity (`QdArchive`) evolutionary lineage archive & cost-aware
//! Bayesian UCB experiment selector.
//!
//! Tracks:
//! - Separate per-domain Pareto frontiers and domain champions
//! - Full parent ancestry lineage (`root -> ... -> candidate`)
//! - Falsified hypotheses keyed by canonical fingerprint so failed ideas are
//!   never repeated unless distinct new evidence is provided

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::wsp::math::hex_encode;

use super::boundary::{hash_str, normalize_surface};
use super::gate::{GateCandidate, GateReceipt, GateVerdict};

/// Compute a deterministic SHA-256 fingerprint for a hypothesis within a domain.
pub fn hypothesis_fingerprint(
    domain: &str,
    hypothesis_id: Option<&str>,
    hypothesis_summary: Option<&str>,
    touched_surfaces: &[String],
) -> String {
    let mut h = Sha256::new();
    hash_str(&mut h, "hanzo.gen.mugen.hypothesis.v1");
    hash_str(&mut h, &normalize_surface(domain));
    if let Some(id) = hypothesis_id.map(str::trim).filter(|s| !s.is_empty()) {
        hash_str(&mut h, "id");
        hash_str(&mut h, &id.to_ascii_lowercase());
    } else if let Some(summary) = hypothesis_summary.map(str::trim).filter(|s| !s.is_empty()) {
        hash_str(&mut h, "summary");
        let collapsed: String = summary
            .split_whitespace()
            .map(str::to_ascii_lowercase)
            .collect::<Vec<_>>()
            .join(" ");
        hash_str(&mut h, &collapsed);
    } else {
        hash_str(&mut h, "surfaces");
        let mut sorted: Vec<String> = touched_surfaces
            .iter()
            .map(|s| normalize_surface(s))
            .filter(|s| !s.is_empty())
            .collect();
        sorted.sort();
        sorted.dedup();
        h.update((sorted.len() as u64).to_le_bytes());
        for s in &sorted {
            hash_str(&mut h, s);
        }
    }
    hex_encode(&h.finalize())
}

/// A promoted non-dominated elite stored in a domain's Quality-Diversity frontier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainChampion {
    pub candidate_id: String,
    pub domain: String,
    pub parent_id: Option<String>,
    pub heldout_dev_score: f64,
    pub foundational_retention: f64,
    pub inverse_cost: f64,
    pub inverse_latency: f64,
    pub receipt_sha256: String,
}

impl DomainChampion {
    /// Build a champion entry from a promoted candidate and its verified receipt.
    pub fn from_promoted(candidate: &GateCandidate, receipt: &GateReceipt) -> Self {
        let cost = if candidate.cost_usd.is_finite() && candidate.cost_usd >= 0.0 {
            candidate.cost_usd
        } else {
            f64::INFINITY
        };
        let latency = if candidate.warm_latency_overhead_pct.is_finite()
            && candidate.warm_latency_overhead_pct >= 0.0
        {
            candidate.warm_latency_overhead_pct
        } else {
            f64::INFINITY
        };
        Self {
            candidate_id: candidate.candidate_id.trim().to_string(),
            domain: normalize_surface(&candidate.domain),
            parent_id: candidate
                .parent_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned),
            heldout_dev_score: candidate.heldout_dev_score,
            foundational_retention: candidate.foundational_retention,
            inverse_cost: 1.0 / (1.0 + cost),
            inverse_latency: 1.0 / (1.0 + latency),
            receipt_sha256: receipt.receipt_sha256.clone(),
        }
    }

    /// Returns `true` if `self` Pareto-dominates `other` (>= on all 4 axes, strictly > on >= 1).
    pub fn dominates(&self, other: &Self) -> bool {
        let ge_all = self.heldout_dev_score >= other.heldout_dev_score
            && self.foundational_retention >= other.foundational_retention
            && self.inverse_cost >= other.inverse_cost
            && self.inverse_latency >= other.inverse_latency;
        let gt_any = self.heldout_dev_score > other.heldout_dev_score
            || self.foundational_retention > other.foundational_retention
            || self.inverse_cost > other.inverse_cost
            || self.inverse_latency > other.inverse_latency;
        ge_all && gt_any
    }
}

/// Evolutionary lineage node recording parent ancestry and verdict receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineageRecord {
    pub candidate_id: String,
    pub parent_id: Option<String>,
    pub domain: String,
    pub verdict: GateVerdict,
    pub receipt_sha256: String,
    pub run_seq: u64,
}

/// Record of a falsified hypothesis so failed ideas are not repeated without new evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FalsifiedHypothesis {
    pub hypothesis_fingerprint: String,
    pub domain: String,
    pub hypothesis_id: Option<String>,
    pub hypothesis_summary: Option<String>,
    pub last_candidate_id: String,
    pub last_evidence_digest: Option<String>,
    pub reason_codes: Vec<String>,
    pub attempts: u32,
}

/// Decision returned when checking whether a hypothesis is eligible for execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum HypothesisCheck {
    Novel,
    AllowedWithNewEvidence {
        prior_evidence_digest: Option<String>,
        new_evidence_digest: String,
    },
    BlockedAlreadyFalsified {
        prior_candidate_id: String,
        prior_reason_codes: Vec<String>,
    },
}

impl HypothesisCheck {
    pub fn is_allowed(&self) -> bool {
        !matches!(self, Self::BlockedAlreadyFalsified { .. })
    }
}

/// Summary of how a recorded evaluation updated the [`QdArchive`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchiveUpdate {
    pub domain: String,
    pub candidate_id: String,
    pub verdict: GateVerdict,
    pub inserted_into_frontier: bool,
    pub pruned_dominated_count: usize,
    pub recorded_falsified: bool,
    pub domain_frontier_size: usize,
    pub ancestry_depth: usize,
}

/// Quality-Diversity archive tracking per-domain Pareto champions, parent ancestry,
/// and falsified hypotheses.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct QdArchive {
    pub domains: BTreeMap<String, Vec<DomainChampion>>,
    pub lineage: BTreeMap<String, LineageRecord>,
    pub falsified_hypotheses: BTreeMap<String, FalsifiedHypothesis>,
}

impl QdArchive {
    pub fn new() -> Self {
        Self::default()
    }

    /// Load a persisted archive from disk, or initialize an empty one if the file does not exist.
    pub fn load_or_default(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::new());
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading QD archive {}", path.display()))?;
        serde_json::from_str(&raw)
            .with_context(|| format!("parsing QD archive {}", path.display()))
    }

    /// Persist this archive as pretty-printed JSON.
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(path, serde_json::to_string_pretty(self)?)
            .with_context(|| format!("writing QD archive {}", path.display()))
    }

    /// Check whether a candidate's hypothesis is novel, blocked (already falsified without new evidence),
    /// or allowed because a distinct new `evidence_digest` was provided.
    pub fn check_hypothesis(
        &self,
        fingerprint: &str,
        new_evidence_digest: Option<&str>,
    ) -> HypothesisCheck {
        let Some(prior) = self.falsified_hypotheses.get(fingerprint) else {
            return HypothesisCheck::Novel;
        };
        let normalized_new = new_evidence_digest.map(str::trim).filter(|s| !s.is_empty());
        match normalized_new {
            Some(new_ev)
                if prior
                    .last_evidence_digest
                    .as_deref()
                    .map(|old| old != new_ev)
                    .unwrap_or(true) =>
            {
                HypothesisCheck::AllowedWithNewEvidence {
                    prior_evidence_digest: prior.last_evidence_digest.clone(),
                    new_evidence_digest: new_ev.to_string(),
                }
            }
            _ => HypothesisCheck::BlockedAlreadyFalsified {
                prior_candidate_id: prior.last_candidate_id.clone(),
                prior_reason_codes: prior.reason_codes.clone(),
            },
        }
    }

    /// Convenience helper checking eligibility directly from a [`GateCandidate`].
    pub fn check_candidate_hypothesis(&self, candidate: &GateCandidate) -> HypothesisCheck {
        let fp = candidate.canonical_hypothesis_fingerprint();
        self.check_hypothesis(&fp, candidate.evidence_digest.as_deref())
    }

    /// Insert a promoted [`DomainChampion`] into its domain frontier with Pareto dominance pruning.
    /// Returns `(inserted, pruned_count)`.
    pub fn insert_champion(&mut self, champion: DomainChampion) -> (bool, usize) {
        let frontier = self.domains.entry(champion.domain.clone()).or_default();
        if frontier
            .iter()
            .any(|existing| existing.dominates(&champion) || existing == &champion)
        {
            return (false, 0);
        }
        let before = frontier.len();
        frontier.retain(|existing| {
            !champion.dominates(existing) && existing.candidate_id != champion.candidate_id
        });
        let pruned = before.saturating_sub(frontier.len());
        frontier.push(champion);
        frontier.sort_by(|a, b| {
            b.heldout_dev_score
                .total_cmp(&a.heldout_dev_score)
                .then_with(|| b.foundational_retention.total_cmp(&a.foundational_retention))
                .then_with(|| b.inverse_cost.total_cmp(&a.inverse_cost))
                .then_with(|| a.candidate_id.cmp(&b.candidate_id))
        });
        (true, pruned)
    }

    /// Record a completed stage-gate evaluation: updates lineage, domain Pareto champions on `Promote`,
    /// or falsified hypotheses on `Rollback`.
    pub fn record_evaluation(
        &mut self,
        candidate: &GateCandidate,
        receipt: &GateReceipt,
    ) -> ArchiveUpdate {
        let domain = normalize_surface(&candidate.domain);
        let candidate_id = candidate.candidate_id.trim().to_string();
        let parent_id = candidate
            .parent_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);

        self.lineage.insert(
            candidate_id.clone(),
            LineageRecord {
                candidate_id: candidate_id.clone(),
                parent_id,
                domain: domain.clone(),
                verdict: receipt.verdict,
                receipt_sha256: receipt.receipt_sha256.clone(),
                run_seq: candidate.run_seq,
            },
        );

        let mut inserted_into_frontier = false;
        let mut pruned_dominated_count = 0;
        let mut recorded_falsified = false;

        match receipt.verdict {
            GateVerdict::Promote => {
                let champ = DomainChampion::from_promoted(candidate, receipt);
                let (ins, pruned) = self.insert_champion(champ);
                inserted_into_frontier = ins;
                pruned_dominated_count = pruned;
                // A hypothesis that passes with new evidence is no longer falsified.
                self.falsified_hypotheses
                    .remove(&receipt.hypothesis_fingerprint);
            }
            GateVerdict::Rollback => {
                recorded_falsified = true;
                let fp = receipt.hypothesis_fingerprint.clone();
                let entry = self
                    .falsified_hypotheses
                    .entry(fp.clone())
                    .or_insert_with(|| FalsifiedHypothesis {
                        hypothesis_fingerprint: fp,
                        domain: domain.clone(),
                        hypothesis_id: candidate.hypothesis_id.clone(),
                        hypothesis_summary: candidate.hypothesis_summary.clone(),
                        last_candidate_id: candidate_id.clone(),
                        last_evidence_digest: None,
                        reason_codes: Vec::new(),
                        attempts: 0,
                    });
                entry.last_candidate_id = candidate_id.clone();
                entry.last_evidence_digest = candidate
                    .evidence_digest
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned);
                entry.reason_codes = receipt.reason_codes.clone();
                entry.attempts = entry.attempts.saturating_add(1);
            }
        }

        let domain_frontier_size = self.domain_frontier(&domain).len();
        let ancestry_depth = self.ancestry(&candidate_id).len();
        ArchiveUpdate {
            domain,
            candidate_id,
            verdict: receipt.verdict,
            inserted_into_frontier,
            pruned_dominated_count,
            recorded_falsified,
            domain_frontier_size,
            ancestry_depth,
        }
    }

    /// Return the Pareto frontier for a domain.
    pub fn domain_frontier(&self, domain: &str) -> &[DomainChampion] {
        let key = normalize_surface(domain);
        self.domains.get(&key).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Return the top-scoring champion for a domain.
    pub fn domain_champion(&self, domain: &str) -> Option<&DomainChampion> {
        self.domain_frontier(domain).first()
    }

    /// Trace full lineage ancestry from earliest known ancestor to `candidate_id` (cycle-safe).
    pub fn ancestry(&self, candidate_id: &str) -> Vec<String> {
        let mut chain = Vec::new();
        let mut visited = BTreeSet::new();
        let mut current = Some(candidate_id.trim().to_string());
        while let Some(id) = current {
            if id.is_empty() || !visited.insert(id.clone()) {
                break;
            }
            chain.push(id.clone());
            current = self
                .lineage
                .get(&id)
                .and_then(|rec| rec.parent_id.clone());
        }
        chain.reverse();
        chain
    }
}

/// Candidate experiment scored by the cost-aware Bayesian UCB selector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BayesianCandidate {
    pub id: String,
    pub domain: String,
    pub expected_hypervolume_gain: f64,
    pub posterior_std: f64,
    pub estimated_cost_usd: f64,
}

/// Select the candidate maximizing cost-adjusted UCB: `(gain + beta * std) / cost`.
pub fn select_next_experiment(
    candidates: &[BayesianCandidate],
    exploration_beta: f64,
) -> Option<&BayesianCandidate> {
    if !exploration_beta.is_finite() || exploration_beta < 0.0 {
        return None;
    }
    candidates
        .iter()
        .filter(|c| {
            c.estimated_cost_usd > 0.0
                && c.estimated_cost_usd.is_finite()
                && c.expected_hypervolume_gain.is_finite()
                && c.posterior_std.is_finite()
                && c.posterior_std >= 0.0
        })
        .max_by(|a, b| {
            let sa = (a.expected_hypervolume_gain + exploration_beta * a.posterior_std)
                / a.estimated_cost_usd;
            let sb = (b.expected_hypervolume_gain + exploration_beta * b.posterior_std)
                / b.estimated_cost_usd;
            sa.total_cmp(&sb).then_with(|| b.id.cmp(&a.id))
        })
}
