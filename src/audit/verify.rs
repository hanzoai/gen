//! `hanzo eval verify <receipt|run id|sha256:...> [--ledger <file>] [--offline] [--api <url>] [--json]`.

use anyhow::{bail, Context, Result};
use serde_json::Value;

use super::ledger;
use crate::receipt::{report, verify, Chain, ChainSnapshot, Inputs, Ledger, Snapshot};

const USAGE: &str = "usage: hanzo eval verify <receipt.json | run id | sha256:...> [--ledger <file> | --offline] [--chain <file>] [--api <url>] [--json]";

pub async fn run(args: &[String]) -> Result<()> {
    let (mut target, mut ledger_file, mut chain_file, mut api) = (None, None, None, None);
    let (mut offline, mut as_json) = (false, false);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |flag: &str| it.next().cloned().with_context(|| format!("{flag} needs a value"));
        match a.as_str() {
            "--json" => as_json = true,
            "--offline" => offline = true,
            "--ledger" => ledger_file = Some(value("--ledger")?),
            "--chain" => chain_file = Some(value("--chain")?),
            "--api" => api = Some(value("--api")?),
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            flag if flag.starts_with('-') => bail!("unknown flag {flag}\n{USAGE}"),
            _ if target.is_none() => target = Some(a.clone()),
            _ => bail!("{USAGE}"),
        }
    }
    let Some(target) = target else { bail!("{USAGE}") };
    let receipt: Value = if std::path::Path::new(&target).is_file() {
        serde_json::from_slice(&std::fs::read(&target).with_context(|| format!("reading {target}"))?).with_context(|| format!("{target} is not JSON"))?
    } else {
        ledger::receipt(&target, api.as_deref()).await.with_context(|| format!("{target} is neither a file nor a receipt the ledger holds"))?
    };
    let mut notes: Vec<String> = Vec::new();
    let snapshot: Option<Snapshot> = match (&ledger_file, offline) {
        (Some(f), _) => Some(Snapshot(serde_json::from_slice(&std::fs::read(f).with_context(|| format!("reading {f}"))?).with_context(|| format!("{f} is not JSON"))?)),
        (None, true) => None,
        (None, false) => match ledger::fetch(&receipt, api.as_deref()).await {
            Ok(v) => Some(Snapshot(v)),
            Err(e) => {
                notes.push(format!("the ledger was not read ({e:#}): what it would show is unknown"));
                None
            }
        },
    };
    let chain: Option<ChainSnapshot> = chain_file.as_ref().map(|f| -> Result<ChainSnapshot> { Ok(ChainSnapshot(serde_json::from_slice(&std::fs::read(f).with_context(|| format!("reading {f}"))?).with_context(|| format!("{f} is not JSON"))?)) }).transpose()?;
    let inputs = Inputs { ledger: snapshot.as_ref().map(|s| s as &dyn Ledger), chain: chain.as_ref().map(|c| c as &dyn Chain) };
    let (checks, v) = verify(&receipt, &inputs);
    if as_json {
        println!("{}", serde_json::to_string_pretty(&report(&checks, &v))?);
    } else {
        println!("{}", v.verdict);
        for c in &checks {
            println!("{:>3}  {:<22} {}", c.id, c.name, c.state.as_str());
        }
        for r in &v.reasons {
            println!("  - {r}");
        }
        for n in &notes {
            println!("  - {n}");
        }
        if !v.scope.is_empty() {
            println!("{}", v.scope);
        }
        if v.level == "L1" && !v.l2.is_empty() {
            println!("L2 not reached:");
            for r in v.l2.iter().take(8) {
                println!("  - {r}");
            }
        }
    }
    let code = v.exit_code();
    if code != 0 {
        std::process::exit(code);
    }
    Ok(())
}
