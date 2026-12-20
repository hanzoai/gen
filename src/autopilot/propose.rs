//! `hanzo autopilot propose`: file a change as an EvolutionCandidate and pre-register the runs that
//! will judge it.
//!
//! The change's bytes go to the ledger first (`/v1/research/artifacts`); the candidate names them by
//! the hashes the server gave (`diff_ref`, `artifact_digest`) under one of the server's five mutation
//! surfaces, with its parent: the candidate promoted on that surface, or `root`. The server hashes
//! the candidate into its `candidate_id` and stamps the caller as its filer. Each `--expect
//! <run_id>=<benchmark>` is registered for `--study` before the run (`/v1/research/expected-runs`),
//! so a run that is never filed shows as missing rather than going unseen.

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

use super::client::ResearchPlaneClient;

pub struct Args {
    pub surface: String,
    pub parent: String,
    pub gate_ref: String,
    pub diff: String,
    pub artifact: String,
    pub study: Option<String>,
    pub expect: Vec<String>,
    pub api: Option<String>,
}

/// The expected runs as the server takes them: `run_id=benchmark` each.
pub fn expected(study: &str, candidate: &str, expect: &[String]) -> Result<Value> {
    let runs = expect
        .iter()
        .map(|e| match e.split_once('=') {
            Some((run, bench)) if !run.trim().is_empty() && !bench.trim().is_empty() => Ok(json!({"run_id": run.trim(), "study": study, "benchmark": bench.trim(), "candidate": candidate})),
            _ => bail!("--expect takes <run_id>=<benchmark>, not `{e}`"),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({"expected_runs": runs}))
}

pub async fn run(a: Args) -> Result<()> {
    if !a.expect.is_empty() && a.study.is_none() {
        bail!("--expect needs --study: an expected run belongs to a study");
    }
    let client = ResearchPlaneClient::signed_in(a.api.as_deref()).await?;
    let read = |p: &str| std::fs::read(p).with_context(|| format!("reading {p}"));
    let diff = client.upload_artifact("", "candidate-diff", "artifact", "text/x-diff", &read(&a.diff)?).await?;
    let artifact = client.upload_artifact("", "candidate-artifact", "artifact", "application/octet-stream", &read(&a.artifact)?).await?;
    let body = json!({
        "mutation_surface": a.surface, "parent_ids": [a.parent], "gate_ref": a.gate_ref,
        "diff_ref": diff.artifact_id, "artifact_digest": artifact.artifact_id,
    });
    let candidate = client.post_json("/v1/research/candidates", &body).await?;
    let Some(id) = candidate["candidate_id"].as_str() else { bail!("the ledger answered no candidate_id: {candidate}") };
    println!("{}", serde_json::to_string_pretty(&candidate)?);
    if let Some(study) = &a.study {
        if !a.expect.is_empty() {
            let answer = client.post_json("/v1/research/expected-runs", &expected(study, id, &a.expect)?).await?;
            println!("{}", serde_json::to_string_pretty(&answer)?);
        }
    }
    println!("candidate {id}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_expected_run_names_its_run_its_benchmark_its_study_and_the_candidate() {
        let v = expected("s1", "sha256:ab", &["r1=b1".to_string()]).unwrap();
        assert_eq!(v, json!({"expected_runs": [{"run_id": "r1", "study": "s1", "benchmark": "b1", "candidate": "sha256:ab"}]}));
        assert!(expected("s1", "c", &["r1".to_string()]).is_err());
        assert!(expected("s1", "c", &["=b1".to_string()]).is_err());
    }
}
