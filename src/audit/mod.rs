//! `hanzo eval verify` and `hanzo eval register`: the checks of a run receipt, run by whoever holds the
//! receipt, and the design registered before the run.
//!
//! The receipt and a snapshot of the ledger go in; the verdict comes out. With no ledger the checks
//! that need one answer unknown, and unknown is never a pass. The ledger is read from the cloud over
//! the network (`ledger.rs`) unless `--offline`; `--ledger <file>`, `--chain <file>` and `--regrade <file>` are for fixtures
//! and cap the verdict below VERIFIED.

mod ledger;
mod register;
mod verify;

use anyhow::{bail, Result};

/// Dispatch `hanzo eval <verify> [flags]`.
pub async fn run(sub: &str, args: &[String]) -> Result<()> {
    match sub {
        "verify" => verify::run(args).await,
        "register" => register::run(args).await,
        other => bail!("`hanzo eval {other}` is not an audit command"),
    }
}
