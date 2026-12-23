#![deny(warnings)]
//! `hanzo-evo` — Pure-Rust, zero-env-var uniform-subspace evolutionary delta engine & fleet scheduler.

use anyhow::Result;

fn main() -> Result<()> {
    hanzo_gen::evo::cli::main_entry()
}
