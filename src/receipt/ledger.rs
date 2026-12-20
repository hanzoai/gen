//! What a verifier may ask the ledger. A lookup is found, missing from a ledger that answered, or
//! unreachable; unreachable is `unknown` in the verdict, never a pass and never a fail.

use serde_json::Value;

#[derive(Debug, Clone, PartialEq)]
pub enum Lookup<T> {
    Found(T),
    Missing,
    Unreachable,
}

#[derive(Debug, Clone)]
pub struct Hypothesis {
    pub design_hash: String,
    /// The server's clock when it registered the hypothesis.
    pub registered_at: String,
}

/// Another design's report run on the same benchmark: the `item_input_sha256` of its report items.
#[derive(Debug, Clone)]
pub struct Touch {
    pub design_hash: String,
    pub items: Vec<String>,
}

pub trait Ledger {
    fn hypothesis(&self, id: &str) -> Lookup<Hypothesis>;
    fn reports(&self, benchmark: &str) -> Lookup<Vec<Touch>>;
    /// A receipt the ledger holds (a select receipt of a lineage).
    fn receipt(&self, sha256: &str) -> Lookup<Value>;
}

/// A ledger read once and held: the snapshot `hanzo eval verify` fetches, and what the fixtures hold.
/// A section absent from the snapshot was not reachable; a key absent from a section is not in the ledger.
#[derive(Debug, Clone, Default)]
pub struct Snapshot(pub Value);

impl Snapshot {
    fn get(&self, section: &str, key: &str) -> Lookup<&Value> {
        match self.0.get(section) {
            None | Some(Value::Null) => Lookup::Unreachable,
            Some(s) => s.get(key).map_or(Lookup::Missing, Lookup::Found),
        }
    }
}

impl Ledger for Snapshot {
    fn hypothesis(&self, id: &str) -> Lookup<Hypothesis> {
        match self.get("hypotheses", id) {
            Lookup::Found(h) => Lookup::Found(Hypothesis {
                design_hash: h["design_hash"].as_str().unwrap_or_default().to_string(),
                registered_at: h["registered_at"].as_str().unwrap_or_default().to_string(),
            }),
            Lookup::Missing => Lookup::Missing,
            Lookup::Unreachable => Lookup::Unreachable,
        }
    }

    fn reports(&self, benchmark: &str) -> Lookup<Vec<Touch>> {
        match self.get("reports", benchmark) {
            Lookup::Found(rows) => Lookup::Found(
                rows.as_array()
                    .map(|a| {
                        a.iter()
                            .map(|r| Touch {
                                design_hash: r["design_hash"].as_str().unwrap_or_default().to_string(),
                                items: r["items"].as_array().map(|i| i.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default(),
                            })
                            .collect()
                    })
                    .unwrap_or_default(),
            ),
            // A benchmark nobody has reported on is an empty list, not an absent ledger.
            Lookup::Missing => Lookup::Found(Vec::new()),
            Lookup::Unreachable => Lookup::Unreachable,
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
