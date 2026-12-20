//! What a verifier may ask of the grader: run it again. A grader that is a program is a pure function
//! of the item input and the completion, so its verdict on a sample can be reproduced from the two
//! digests the sample binds; a judge or a rubric cannot, and its samples stay the harness's word.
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

pub trait Regrader {
    /// The grader named by its digest, run on the item whose input hashes to `item_input_sha256` and the
    /// completion that hashes to `completion_sha256`.
    fn grade(&self, grader_digest: &str, item_input_sha256: &str, completion_sha256: &str) -> Lookup<Graded>;
    /// Where this regrader got its answers from.
    fn origin(&self) -> &Origin;
}

/// `{graders: {<grader digest>: {<item input sha256>: {<completion sha256>: {score_micros, out_sha256}}}}}`.
/// An absent `graders` is unreachable; an absent key is missing.
#[derive(Debug, Clone)]
pub struct RegradeSnapshot {
    pub data: Value,
    pub origin: Origin,
}

impl Regrader for RegradeSnapshot {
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
