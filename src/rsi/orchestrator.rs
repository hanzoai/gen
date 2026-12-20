//! Compare independent engine checkpoints on one immutable panel of tasks.
//! The frontier is exploratory. A local seal is not independent attestation.
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

use super::engine::{harness_sha256, EngineExecutor};
use super::runner::MAX_INFRA_PER_MILLE;
use super::split::{ensure_disjoint, Entry};
use super::{
    compare, run_recursive_si, wilson_ci_95, AblationArm, McNemarResult, Pair, RecursiveSiReport,
    RsiRunConfig, RsiTask, Split, WilsonCi95,
};
use crate::embedded::minimal::budget::{self, RunCaps};

mod radar;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub run_id: String,
    pub baseline: Engine,
    pub candidates: Vec<Engine>,
    pub dimensions: Vec<Dimension>,
    pub max_steps: u32,
    pub max_tokens: u64,
    pub max_wall_secs: u64,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Engine {
    pub name: String,
    pub engine_url: String,
    pub checkpoint_sha256: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Dimension {
    pub name: String,
    pub target_pct: f64,
    #[serde(default)]
    pub protected: bool,
    pub tasks: Vec<RsiTask>,
}

#[derive(Serialize)]
struct Measurement {
    baseline: WilsonCi95,
    candidate: WilsonCi95,
    paired: Option<McNemarResult>,
    refusal: Option<&'static str>,
    inconclusive: bool,
    dropped: usize,
    target_pct: f64,
    gap_pp: f64,
}

#[derive(Serialize)]
struct Candidate {
    name: String,
    selection: BTreeMap<String, Measurement>,
    held_out: BTreeMap<String, Measurement>,
    protected_regressions: Vec<String>,
}

#[derive(Serialize)]
struct Archive {
    run_id: String,
    plan_sha256: String,
    qualification_status: &'static str,
    trainable: bool,
    publishable: bool,
    frontier: Vec<String>,
    candidates: Vec<Candidate>,
    reports: Vec<RecursiveSiReport>,
}

fn valid_name(s: &str) -> bool {
    s.len() <= 64
        && s.split('.').all(|part| {
            part.len() <= 32
                && part.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
                && part.bytes().all(|c| {
                    c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, b'-' | b'_')
                })
        })
}

impl Plan {
    fn engines(&self) -> impl Iterator<Item = &Engine> {
        std::iter::once(&self.baseline).chain(&self.candidates)
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            !self.run_id.trim().is_empty()
                && !self.candidates.is_empty()
                && !self.dimensions.is_empty(),
            "expected a run id, candidates and dimensions"
        );
        budget::steps(self.max_steps, "max_steps")?;
        budget::tokens(self.max_tokens, "max_tokens")?;
        budget::seconds(self.max_wall_secs, "max_wall_secs")?;
        let mut names = BTreeSet::new();
        let mut checkpoints = BTreeSet::new();
        for e in self.engines() {
            ensure!(
                valid_name(&e.name) && names.insert(&e.name),
                "invalid or duplicate engine name"
            );
            let sha = &e.checkpoint_sha256;
            ensure!(
                crate::learning::format::is_valid_sha256_hex(sha)
                    && checkpoints.insert(sha.to_ascii_lowercase()),
                "invalid or repeated checkpoint"
            );
        }
        let mut axes = BTreeSet::new();
        let mut ids = BTreeSet::new();
        let (mut select, mut report) = (Vec::new(), Vec::new());
        for axis in &self.dimensions {
            ensure!(
                valid_name(&axis.name)
                    && axes.insert(&axis.name)
                    && (0.0..=100.0).contains(&axis.target_pct),
                "invalid or duplicate dimension or target"
            );
            let before = (select.len(), report.len());
            for t in &axis.tasks {
                ensure!(
                    !t.item_id.trim().is_empty()
                        && ids.insert(&t.item_id)
                        && !t.family.trim().is_empty()
                        && !t.prompt.trim().is_empty()
                        && !t.verifier_cmd.trim().is_empty(),
                    "duplicate item or empty task field"
                );
                let entry = Entry::new(&t.item_id, &t.family, &t.prompt);
                match t.split {
                    Split::Select => select.push(entry),
                    Split::Report => report.push(entry),
                }
            }
            ensure!(
                select.len() > before.0 && report.len() > before.1,
                "dimension {} needs both select and report tasks",
                axis.name
            );
        }
        ensure_disjoint(&select, &report).map_err(|e| anyhow::anyhow!("{e}"))
    }
}

fn measure(
    axis: &Dimension,
    split: Split,
    items: &[(&super::ItemOutcome, &super::ItemOutcome)],
) -> Result<Measurement> {
    let mut pairs = Vec::new();
    let mut dropped = 0;
    for (base, candidate) in items.iter().filter(|(b, _)| b.split == split) {
        if !base.scored() || !candidate.scored() {
            dropped += 1;
            continue;
        }
        pairs.push(Pair {
            baseline: base.passed,
            candidate: candidate.passed,
            same_run: base
                .request_ids
                .iter()
                .any(|id| candidate.request_ids.contains(id)),
        });
    }
    let n = pairs.len();
    ensure!(
        n > 0 && dropped * 1000 <= (n + dropped) * MAX_INFRA_PER_MILLE,
        "too many missing pairs for {} / {split:?}",
        axis.name
    );
    let baseline = wilson_ci_95(pairs.iter().filter(|p| p.baseline).count(), n);
    let candidate = wilson_ci_95(pairs.iter().filter(|p| p.candidate).count(), n);
    let (paired, refusal, inconclusive) = match compare(&pairs) {
        Ok(c) => (Some(c.mcnemar), None, c.inconclusive),
        Err(e) => (None, Some(e.code()), true),
    };
    let gap_pp = (axis.target_pct - candidate.rate * 100.0).max(0.0);
    Ok(Measurement {
        baseline,
        candidate,
        paired,
        refusal,
        inconclusive,
        dropped,
        target_pct: axis.target_pct,
        gap_pp,
    })
}

fn archive(plan: &Plan, reports: Vec<RecursiveSiReport>) -> Result<Archive> {
    ensure!(
        reports.len() == plan.candidates.len() + 1,
        "incomplete checkpoint panel"
    );
    let mut requests = BTreeSet::new();
    let mut build = None;
    let mut index = Vec::new();
    for (engine, report) in plan.engines().zip(&reports) {
        report.verify_seal()?;
        ensure!(
            report
                .seal
                .checkpoint_sha256
                .eq_ignore_ascii_case(&engine.checkpoint_sha256)
                && report.seal.harness_sha256 == reports[0].seal.harness_sha256,
            "checkpoint or harness mismatch"
        );
        let mut by_id = BTreeMap::new();
        for o in &report.outcomes {
            o.check_evidence()?;
            if o.scored() {
                ensure!(
                    !o.engine_build.trim().is_empty()
                        && *build.get_or_insert(o.engine_build.as_str()) == o.engine_build.as_str(),
                    "missing or inconsistent engine build"
                );
            }
            ensure!(
                o.arm == AblationArm::FrozenBaseline && by_id.insert(&o.item_id, o).is_none(),
                "unexpected arm or duplicate outcome"
            );
            for id in &o.request_ids {
                ensure!(
                    !id.trim().is_empty() && requests.insert(id),
                    "missing or reused request id"
                );
            }
        }
        ensure!(
            by_id.len() == plan.dimensions.iter().map(|a| a.tasks.len()).sum::<usize>(),
            "unexpected item count"
        );
        index.push(by_id);
    }
    let mut candidates = Vec::new();
    for (engine, outcomes) in plan.candidates.iter().zip(&index[1..]) {
        let mut selection = BTreeMap::new();
        let mut held_out = BTreeMap::new();
        let mut protected_regressions = Vec::new();
        for axis in &plan.dimensions {
            let mut items = Vec::new();
            for t in &axis.tasks {
                let b = index[0].get(&t.item_id).context("missing baseline")?;
                let c = outcomes.get(&t.item_id).context("missing candidate")?;
                ensure!(
                    b.track == t.track
                        && c.track == t.track
                        && b.split == t.split
                        && c.split == t.split,
                    "item protocol mismatch"
                );
                items.push((*b, *c));
            }
            let s = measure(axis, Split::Select, &items)?;
            if axis.protected && (s.dropped != 0 || s.candidate.passes < s.baseline.passes) {
                protected_regressions.push(axis.name.clone());
            }
            selection.insert(axis.name.clone(), s);
            held_out.insert(axis.name.clone(), measure(axis, Split::Report, &items)?);
        }
        candidates.push(Candidate {
            name: engine.name.clone(),
            selection,
            held_out,
            protected_regressions,
        });
    }
    let eligible = || {
        candidates.iter().filter(|c| {
            c.protected_regressions.is_empty() && c.selection.values().all(|s| s.dropped == 0)
        })
    };
    let frontier = eligible()
        .filter(|c| {
            let scores = || {
                c.selection
                    .iter()
                    .map(|(name, s)| (name, s.candidate.passes))
            };
            scores().any(|(name, score)| score > c.selection[name].baseline.passes)
                && !eligible().any(|other| {
                    scores().all(|(name, score)| other.selection[name].candidate.passes >= score)
                        && scores()
                            .any(|(name, score)| other.selection[name].candidate.passes > score)
                })
        })
        .map(|c| c.name.clone())
        .collect();
    Ok(Archive {
        run_id: plan.run_id.clone(),
        plan_sha256: crate::wsp::math::sha256_hex_bytes(&serde_json::to_vec(plan)?),
        qualification_status: "unverified_exploratory",
        trainable: false,
        publishable: false,
        frontier,
        candidates,
        reports,
    })
}

fn output(out: &Path) -> Result<tempfile::NamedTempFile> {
    ensure!(!out.try_exists()?, "archive already exists");
    Ok(tempfile::NamedTempFile::new_in(
        out.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?)
}

/// Run one sealed panel per pinned checkpoint under identical resource limits.
pub async fn run(
    plan: Plan,
    token: Option<String>,
    out: &Path,
    radar: Option<&Path>,
) -> Result<()> {
    plan.validate()?;
    ensure!(
        radar != Some(out),
        "archive and radar require separate paths"
    );
    let mut file = output(out)?;
    let svg = radar.map(output).transpose()?;
    let tasks: Vec<_> = plan
        .dimensions
        .iter()
        .flat_map(|a| a.tasks.iter().cloned())
        .map(|mut task| {
            task.sealed = true;
            task
        })
        .collect();
    let harness = harness_sha256()?;
    let mut executors: Vec<EngineExecutor> = Vec::new();
    for e in plan.engines() {
        let executor =
            EngineExecutor::connect(&e.engine_url, &e.checkpoint_sha256, None, token.clone())
                .await?;
        if let Some(base) = executors.first() {
            ensure!(
                base.engine().build == executor.engine().build
                    && base.engine().tokenizer_sha256 == executor.engine().tokenizer_sha256,
                "engine build or tokenizer mismatch"
            );
        }
        executors.push(executor);
    }
    let mut reports = Vec::new();
    for (e, executor) in plan.engines().zip(executors) {
        let mut cfg = RsiRunConfig::full_matrix(
            format!("{}.{}", plan.run_id, e.name),
            executor.engine().model_id.clone(),
            &executor.engine().base_model_sha256,
            &harness,
        );
        cfg.arms = vec![AblationArm::FrozenBaseline];
        cfg.max_steps = Some(plan.max_steps);
        cfg.caps = RunCaps {
            max_tokens: Some(plan.max_tokens),
            max_wall_secs: Some(plan.max_wall_secs),
            max_cost_usd: None,
        };
        let report = tokio::task::block_in_place(|| run_recursive_si(&cfg, &tasks, &executor))?;
        executor.finish().await?;
        reports.push(report);
    }
    let result = archive(&plan, reports)?;
    serde_json::to_writer_pretty(&mut file, &result)?;
    file.flush()?;
    file.persist_noclobber(out)?;
    if let (Some(mut svg), Some(path)) = (svg, radar) {
        radar::write(&result, &mut svg)?;
        svg.persist_noclobber(path)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
