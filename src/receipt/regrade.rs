//! What a verifier may ask of the grader: run it again, and what the benchmark is. A grader that is a
//! program is a pure function of the item input and the completion, so its verdict on a sample can be
//! reproduced from the two digests the sample binds; a judge or a rubric cannot, and its samples stay the
//! harness's word. A benchmark is a repo at a commit: its item list and its grader, held by the registry
//! that owns the benchmark, are what the run is held to, whatever the run says its items and grader are.
//!
//! The answer is found, missing from a regrader that answered, or unreachable; unreachable is never a
//! pass. [`RegradeSnapshot`] answers from a file (`--regrade <file>`, which the caller wrote and so
//! caps the verdict below VERIFIED); nothing here executes a grader.

use serde_json::Value;

use super::ledger::{Lookup, Origin};

/// What running the pinned grader again gave on one item input and one completion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Graded {
    pub score_micros: u64,
    /// The sha256 of what the grader wrote: the sample's `grader_out_sha256`.
    pub out_sha256: String,
}

/// The benchmark at one commit as its registry holds it: every item as `(id, input_sha256)` and the digest
/// and kind of its grader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Benchmark {
    pub items: Vec<(String, String)>,
    pub grader_digest: String,
    pub grader_kind: String,
}

pub trait Regrader {
    /// The benchmark `repo` holds at `commit`.
    fn benchmark(&self, repo: &str, commit: &str) -> Lookup<Benchmark>;
    /// The grader named by its digest, run on the item whose input hashes to `item_input_sha256` and the
    /// completion that hashes to `completion_sha256`.
    fn grade(&self, grader_digest: &str, item_input_sha256: &str, completion_sha256: &str) -> Lookup<Graded>;
    /// Where this regrader got its answers from.
    fn origin(&self) -> &Origin;
}

/// `{graders: {<grader digest>: {<item input sha256>: {<completion sha256>: {score_micros, out_sha256}}}}, benchmarks: [{repo, commit, items: [{id, input_sha256}], grader: {digest, kind}}]}`.
/// An absent section is unreachable; an absent key, or no entry for the repo at the commit, is missing; two entries for it are unreachable.
#[derive(Debug, Clone)]
pub struct RegradeSnapshot {
    pub data: Value,
    pub origin: Origin,
}

impl Regrader for RegradeSnapshot {
    fn benchmark(&self, repo: &str, commit: &str) -> Lookup<Benchmark> {
        let Some(all) = self.data.get("benchmarks").and_then(Value::as_array) else { return Lookup::Unreachable };
        let held: Vec<&Value> = all.iter().filter(|b| b["repo"].as_str() == Some(repo) && b["commit"].as_str() == Some(commit)).collect();
        let b = match held.as_slice() {
            [] => return Lookup::Missing,
            [one] => *one,
            _ => return Lookup::Unreachable,
        };
        let rows: Option<Vec<(String, String)>> = b["items"].as_array().and_then(|a| a.iter().map(|r| Some((r["id"].as_str()?.to_string(), r["input_sha256"].as_str()?.to_string()))).collect());
        match (rows, b["grader"]["digest"].as_str(), b["grader"]["kind"].as_str()) {
            (Some(items), Some(digest), Some(kind)) => Lookup::Found(Benchmark { items, grader_digest: digest.to_string(), grader_kind: kind.to_string() }),
            _ => Lookup::Unreachable,
        }
    }

    fn grade(&self, grader_digest: &str, item_input_sha256: &str, completion_sha256: &str) -> Lookup<Graded> {
        let Some(graders) = self.data.get("graders").filter(|g| !g.is_null()) else { return Lookup::Unreachable };
        let Some(g) = graders.get(grader_digest).and_then(|g| g.get(item_input_sha256)).and_then(|i| i.get(completion_sha256)) else { return Lookup::Missing };
        match (g["score_micros"].as_u64(), g["out_sha256"].as_str()) {
            (Some(score_micros), Some(out)) => Lookup::Found(Graded { score_micros, out_sha256: out.to_string() }),
            _ => Lookup::Unreachable,
        }
    }

    fn origin(&self) -> &Origin {
        &self.origin
    }
}
