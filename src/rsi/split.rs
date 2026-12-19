//! The selection / report split: what a loop may choose on, and what it may report.
//!
//! Anything that picks, accepts, ranks or rolls back a candidate (an edit, an
//! arm, a harness variant) looks only at the `Select` side. Every number put in
//! a report comes from the `Report` side. The two sides share no item id and no
//! prompt, so a score that is reported was never chosen on.
//!
//! `spec/fixtures/split.json` is the contract the Python mirror also meets.

use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::wsp::math::hex_encode;

/// Which side of the split an item is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    /// Chosen on: candidates are picked, accepted and rolled back by these items.
    Select,
    /// Reported on: scores and statistics come from these items alone.
    #[default]
    Report,
}

impl Split {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Select => "select",
            Self::Report => "report",
        }
    }
}

/// The side `item_id` falls on for `seed`: `report_per_mille` of a thousand
/// buckets go to `Report`. The bucket is the first eight bytes (little endian)
/// of SHA-256 over `seed` (u64 LE), the id's byte length (u64 LE) and the id,
/// taken modulo 1000, so the same item lands on the same side in every language.
pub fn assign(item_id: &str, seed: u64, report_per_mille: u32) -> Split {
    let mut h = Sha256::new();
    h.update(seed.to_le_bytes());
    h.update((item_id.len() as u64).to_le_bytes());
    h.update(item_id.as_bytes());
    let digest = h.finalize();
    let bucket = u64::from_le_bytes(digest[..8].try_into().expect("8 bytes")) % 1000;
    if bucket < u64::from(report_per_mille) {
        Split::Report
    } else {
        Split::Select
    }
}

/// An item as the split sees it: its id, its family and the SHA-256 of its prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub id: String,
    pub family: String,
    pub digest: String,
}

impl Entry {
    pub fn new(id: impl Into<String>, family: impl Into<String>, prompt: &str) -> Self {
        Self {
            id: id.into(),
            family: family.into(),
            digest: hex_encode(&Sha256::digest(prompt.as_bytes())),
        }
    }
}

/// Why a split is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refused {
    EmptyReport,
    MissingFamily(String),
    SharedId(String),
    SharedFamily(String),
    SharedDigest(String),
}

impl Refused {
    /// The stable code the fixtures name.
    pub fn code(&self) -> &'static str {
        match self {
            Self::EmptyReport => "empty_report",
            Self::MissingFamily(_) => "missing_family",
            Self::SharedId(_) => "shared_id",
            Self::SharedFamily(_) => "shared_family",
            Self::SharedDigest(_) => "shared_digest",
        }
    }
}

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyReport => f.write_str("split refused: the report side is empty"),
            Self::MissingFamily(id) => write!(f, "split refused: item `{id}` names no family, so twins cannot be told apart"),
            Self::SharedFamily(id) => write!(f, "split refused: item `{id}` is in a family that has items on the select side"),
            Self::SharedId(id) => write!(f, "split refused: item `{id}` is on both the select and the report side"),
            Self::SharedDigest(id) => write!(f, "split refused: item `{id}` repeats a select-side prompt on the report side"),
        }
    }
}

impl std::error::Error for Refused {}

/// Refuse a split whose report side is empty, that has an item with no family, or
/// whose report side shares an id, a family or a prompt with the select side.
pub fn ensure_disjoint(select: &[Entry], report: &[Entry]) -> Result<(), Refused> {
    if report.is_empty() {
        return Err(Refused::EmptyReport);
    }
    if let Some(e) = select.iter().chain(report).find(|e| e.family.trim().is_empty()) {
        return Err(Refused::MissingFamily(e.id.clone()));
    }
    for r in report {
        if select.iter().any(|s| s.id == r.id) {
            return Err(Refused::SharedId(r.id.clone()));
        }
        if select.iter().any(|s| s.family == r.family) {
            return Err(Refused::SharedFamily(r.id.clone()));
        }
        if select.iter().any(|s| s.digest == r.digest) {
            return Err(Refused::SharedDigest(r.id.clone()));
        }
    }
    Ok(())
}
