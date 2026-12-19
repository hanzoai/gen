//! Select evaluation probes and check generated answers for expected or forbidden text.

use anyhow::{bail, Context, Result};

use crate::learning::format::{EvalProbe, EVAL_PROBES_REL};
use crate::learning::policy::WeightScope;
use crate::learning::weights::WeightsManager;

impl WeightsManager {
    pub(super) fn resolve_eval_probes(
        &self,
        scope: &WeightScope,
        explicit: &[EvalProbe],
    ) -> Result<(Vec<EvalProbe>, bool)> {
        if !explicit.is_empty() {
            return Ok((explicit.to_vec(), false));
        }
        let probes_path = self.project_root.join(EVAL_PROBES_REL);
        if probes_path.is_file() {
            let raw = std::fs::read_to_string(&probes_path)
                .with_context(|| format!("reading {}", probes_path.display()))?;
            let loaded: Vec<EvalProbe> = serde_json::from_str(&raw)
                .with_context(|| format!("parsing {}", probes_path.display()))?;
            if !loaded.is_empty() {
                return Ok((loaded, false));
            }
        }
        let (facts, _) = self.collect_scoped_evidence(scope)?;
        if facts.is_empty() {
            bail!(
                "no eval probes found (pass probes, create `{EVAL_PROBES_REL}`, or record a verified fact)"
            );
        }
        let derived = facts
            .iter()
            .enumerate()
            .map(|(i, f)| EvalProbe {
                id: format!("fact_{}", i + 1),
                prompt: format!(
                    "State the verified project rule for scope {} (ref {}).",
                    scope.as_canonical(),
                    f.id
                ),
                expected_contains: vec![f.text.clone()],
                forbidden_in_other_projects: vec![f.text.clone()],
            })
            .collect();
        Ok((derived, true))
    }
}

pub(super) fn answer_matches_expected(answer: &str, expected: &[String]) -> bool {
    if expected.is_empty() {
        return false;
    }
    let lower = answer.to_ascii_lowercase();
    expected
        .iter()
        .all(|needle| lower.contains(&needle.to_ascii_lowercase()))
}

pub(super) fn answer_contains_any(answer: &str, needles: &[String]) -> bool {
    let lower = answer.to_ascii_lowercase();
    needles
        .iter()
        .any(|needle| !needle.is_empty() && lower.contains(&needle.to_ascii_lowercase()))
}
