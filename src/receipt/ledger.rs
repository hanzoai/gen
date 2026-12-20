//! What a verifier may ask the ledger. A lookup is found, missing from a ledger that answered, or
//! unreachable; unreachable is `unknown` in the verdict, never a pass and never a fail.
//!
//! Every snapshot says where it came from. Only what the verifier fetched itself over the network
//! from the cloud's own record is outside the run; a file anyone can write is not.

use serde_json::{json, Value};

#[derive(Debug, Clone, PartialEq)]
pub enum Lookup<T> {
    Found(T),
    Missing,
    Unreachable,
}

/// Where a fact the verifier relies on was read from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Origin {
    /// Fetched by the verifier over https from this url, as the caller's own authenticated principal.
    Network(String),
    /// A file or an unsecured address the caller supplied: it caps the verdict below VERIFIED.
    Local(String),
}

impl Origin {
    pub fn outside(&self) -> bool {
        matches!(self, Origin::Network(_))
    }

    pub fn at(&self) -> &str {
        match self {
            Origin::Network(at) | Origin::Local(at) => at,
        }
    }

    pub fn to_json(&self) -> Value {
        json!({"kind": if self.outside() { "network" } else { "local" }, "at": self.at()})
    }
}

/// The record the cloud holds of a registered hypothesis (`GET /v1/research/hypotheses`).
#[derive(Debug, Clone)]
pub struct Hypothesis {
    /// The content-addressed digests fixed with it: the design's hash is one (`sha256:<hex>`).
    pub dataset_refs: Vec<String>,
    /// The server's clock when it registered the hypothesis.
    pub registered_at: String,
    /// The principal the server stamped from the authenticated caller.
    pub proposer: String,
}

pub trait Ledger {
    fn origin(&self) -> &Origin;
    fn hypothesis(&self, id: &str) -> Lookup<Hypothesis>;
    /// Every hypothesis the org holds, by id: the registrations a run's looks are counted from.
    fn hypotheses(&self) -> Lookup<Vec<(String, Hypothesis)>>;
    /// A receipt the ledger holds (a select receipt of a lineage).
    fn receipt(&self, sha256: &str) -> Lookup<Value>;
}

/// A ledger read once and held: the snapshot `hanzo eval verify` fetches, and what the fixtures hold.
/// A section absent from the snapshot was not reachable; a key absent from a section is not in the ledger.
#[derive(Debug, Clone)]
pub struct Snapshot {
    pub data: Value,
    pub origin: Origin,
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default()
}

fn hypothesis_of(h: &Value) -> Hypothesis {
    Hypothesis {
        dataset_refs: strings(&h["dataset_refs"]),
        registered_at: h["registered_at"].as_str().unwrap_or_default().to_string(),
        proposer: h["proposer"].as_str().unwrap_or_default().to_string(),
    }
}

impl Snapshot {
    fn get(&self, section: &str, key: &str) -> Lookup<&Value> {
        match self.data.get(section) {
            None | Some(Value::Null) => Lookup::Unreachable,
            Some(s) => s.get(key).map_or(Lookup::Missing, Lookup::Found),
        }
    }
}

impl Ledger for Snapshot {
    fn origin(&self) -> &Origin {
        &self.origin
    }

    fn hypothesis(&self, id: &str) -> Lookup<Hypothesis> {
        match self.get("hypotheses", id) {
            Lookup::Found(h) => Lookup::Found(hypothesis_of(h)),
            Lookup::Missing => Lookup::Missing,
            Lookup::Unreachable => Lookup::Unreachable,
        }
    }

    fn hypotheses(&self) -> Lookup<Vec<(String, Hypothesis)>> {
        match self.data.get("hypotheses") {
            Some(Value::Object(all)) => Lookup::Found(all.iter().map(|(id, h)| (id.clone(), hypothesis_of(h))).collect()),
            _ => Lookup::Unreachable,
        }
    }

    fn receipt(&self, sha256: &str) -> Lookup<Value> {
        match self.get("receipts", sha256) {
            Lookup::Found(r) => Lookup::Found(r.clone()),
            Lookup::Missing => Lookup::Missing,
            Lookup::Unreachable => Lookup::Unreachable,
        }
    }
}
