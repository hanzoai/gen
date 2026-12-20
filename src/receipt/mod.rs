//! `hanzo-run-receipt/v1`: one receipt for an eval or RSI run, and the verifier that recomputes
//! what it claims (`hanzo eval verify`).
//!
//! The contract is `spec/` (schema, fixtures); the Python mirror in hanzoai/python-sdk runs the same
//! fixtures. Nothing here reads a model: the receipt, a snapshot of the ledger and, for the top level,
//! the A-Chain's receipts go in, a verdict comes out.

pub mod build;
pub mod chain;
pub mod emit;
pub mod hash;
pub mod ledger;
pub mod power;
pub mod regrade;
pub mod schema;
pub mod verify;

pub use chain::{Chain, ChainSnapshot};
pub use ledger::{Ledger, Lookup, Origin, Snapshot};
pub use regrade::{Benchmark, Graded, RegradeSnapshot, Regrader};
pub use verify::{report, verify, Check, Inputs, State, Verdict};

/// The schema every receipt is checked against.
pub const SCHEMA_ID: &str = "hanzo-run-receipt/v1";
