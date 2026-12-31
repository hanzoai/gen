//! `gen` — start a coding session from the terminal, as `hanzo dev` does.

use std::sync::Arc;

use anyhow::Result;
use hanzo_gen::host::{Command, Host};
use hanzo_gen::Root;

#[tokio::main]
async fn main() -> Result<()> {
    let host = async { Arc::new(Command::found().await) as Arc<dyn Host> };
    hanzo_gen::cli::run(std::env::args().collect(), Root::user(), host).await
}
