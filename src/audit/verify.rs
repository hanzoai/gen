//! `hanzo eval verify <receipt.json | sha256:...> [--offline] [--api <url>] [--json]`, and for fixtures
//! `[--ledger <file>] [--chain <file>] [--regrade <file>]`. A file is not an outside source: it caps the verdict below
//! VERIFIED, and the report says where every outside fact was read from.

use anyhow::{bail, Context, Result};
use serde_json::Value;

use super::ledger;
use crate::receipt::{report, verify, Chain, ChainSnapshot, Inputs, Ledger, Origin, RegradeSnapshot, Regrader, Snapshot};

const USAGE: &str = "usage: hanzo eval verify <receipt.json | sha256:...> [--offline] [--api <url>] [--json]   (fixtures: [--ledger <file>] [--chain <file>] [--regrade <file>], which cap the verdict below VERIFIED)";

pub async fn run(args: &[String]) -> Result<()> {
    let (mut target, mut ledger_file, mut chain_file, mut regrade_file, mut api) = (None, None, None, None, None);
    let (mut offline, mut as_json) = (false, false);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |flag: &str| it.next().cloned().with_context(|| format!("{flag} needs a value"));
        match a.as_str() {
            "--json" => as_json = true,
            "--offline" => offline = true,
            "--ledger" => ledger_file = Some(value("--ledger")?),
            "--chain" => chain_file = Some(value("--chain")?),
            "--regrade" => regrade_file = Some(value("--regrade")?),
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
        ledger::receipt(&target, api.as_deref()).await.with_context(|| format!("{target} is neither a file nor a receipt the cloud holds"))?
    };
    let mut notes: Vec<String> = Vec::new();
    let file = |f: &String| -> Result<(Value, Origin)> { Ok((serde_json::from_slice(&std::fs::read(f).with_context(|| format!("reading {f}"))?).with_context(|| format!("{f} is not JSON"))?, Origin::Local(f.clone()))) };
    let snapshot: Option<Snapshot> = match (&ledger_file, offline) {
        (Some(f), _) => file(f).map(|(data, origin)| Some(Snapshot { data, origin }))?,
        (None, true) => None,
        (None, false) => match ledger::fetch(&receipt, api.as_deref()).await {
            Ok((s, why)) => {
                notes.extend(why);
                Some(s)
            }
            Err(e) => {
                notes.push(format!("the ledger was not read ({e:#}): what it would show is unknown"));
                None
            }
        },
    };
    let chain: Option<ChainSnapshot> = chain_file.as_ref().map(file).transpose()?.map(|(data, origin)| ChainSnapshot { data, origin });
    let regrade: Option<RegradeSnapshot> = regrade_file.as_ref().map(file).transpose()?.map(|(data, origin)| RegradeSnapshot { data, origin });
    let inputs = Inputs { ledger: snapshot.as_ref().map(|s| s as &dyn Ledger), chain: chain.as_ref().map(|c| c as &dyn Chain), regrade: regrade.as_ref().map(|g| g as &dyn Regrader) };
    let (checks, v) = verify(&receipt, &inputs);
    if as_json {
        let mut out = report(&checks, &v);
        out["notes"] = serde_json::json!(notes);
        println!("{}", serde_json::to_string_pretty(&out)?);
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
        if !v.unattested.is_empty() {
            println!("not verified:");
            for r in v.unattested.iter().take(8) {
                println!("  - {r}");
            }
        }
        let from = |k: &str| v.sources[k]["at"].as_str().unwrap_or("nothing").to_string();
        println!("read from: ledger {}, A-Chain {}, grader rerun {}", from("ledger"), from("chain"), from("regrade"));
    }
    let code = v.exit_code();
    if code != 0 {
        std::process::exit(code);
    }
    Ok(())
}
