//! CLI surface for `gen zoo` — query the Zoo Intelligence Network (`/v1/zoo/*`),
//! Model Zoo, shared `Mem` (`.mem`) Memory Banks, and `zoo.network` Commons.

use anyhow::Result;
use clap::{Parser, Subcommand};

use crate::host::{Command as HostCommand, Host, BRAND};
use crate::native_repl::is_loopback_api;

use super::{normalize_base_url, ZooClient, DEFAULT_ZOO_API_URL};

#[derive(Parser, Debug)]
#[command(
    name = "zoo",
    about = "Query the Zoo Intelligence Network (/v1/zoo/*): models, Mem (.mem) memory banks, commons, and chain status"
)]
pub struct ZooCli {
    /// API base URL (defaults to HANZO_API_URL or https://api.hanzo.ai)
    #[arg(long, global = true, value_name = "URL")]
    pub api: Option<String>,
    /// Bearer IAM or Pure-PQ token (defaults to HANZO_API_KEY / HANZO_TOKEN / HANZO_PQ_TOKEN)
    #[arg(long, global = true, value_name = "TOKEN")]
    pub token: Option<String>,
    /// Optional organization header (`X-Org-Id`)
    #[arg(long, global = true, value_name = "ORG")]
    pub org: Option<String>,
    /// Emit machine-readable JSON
    #[arg(long, global = true)]
    pub json: bool,
    #[command(subcommand)]
    pub command: ZooSubcommand,
}

#[derive(Subcommand, Debug, Clone)]
pub enum ZooSubcommand {
    /// Check `/v1/zoo/health`
    Health,
    /// Show `/v1/zoo/overview` network totals
    Overview,
    /// List `/v1/zoo/models` or inspect one model (`/v1/zoo/models/:id`)
    Models {
        /// Optional model id to fetch directly
        #[arg(value_name = "MODEL_ID")]
        id: Option<String>,
    },
    /// List `/v1/zoo/datasets`
    Datasets,
    /// List `/v1/zoo/runs`
    Runs,
    /// Show `/v1/zoo/federated` training rounds and active nodes
    Federated,
    /// Show `/v1/zoo/chain` network and block height status
    Chain,
    /// List shared `Mem` (`.mem`) memory banks (`/v1/zoo/memory-banks`)
    #[command(name = "memory-banks", alias = "mem")]
    MemoryBanks,
    /// List `zoo.network` Commons entries (`/v1/zoo/commons`)
    Commons,
}

pub async fn run_argv(argv: &[String]) -> Result<()> {
    let mut full = Vec::with_capacity(argv.len() + 1);
    full.push("gen zoo".to_string());
    full.extend_from_slice(argv);
    let cli = match ZooCli::try_parse_from(full) {
        Ok(cli) => cli,
        Err(err)
            if matches!(
                err.kind(),
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
            ) =>
        {
            print!("{err}");
            return Ok(());
        }
        Err(err) => return Err(err.into()),
    };
    run(cli).await
}

async fn resolve_client(cli: &ZooCli) -> Result<ZooClient> {
    let api = cli
        .api
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            std::env::var("HANZO_API_URL")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| DEFAULT_ZOO_API_URL.to_string());

    let mut token = cli
        .token
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            ["HANZO_API_KEY", "HANZO_TOKEN", "HANZO_PQ_TOKEN"]
                .iter()
                .find_map(|k| {
                    std::env::var(k)
                        .ok()
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                })
        });
    let mut org = cli
        .org
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    if token.is_none() && !is_loopback_api(&normalize_base_url(&api)) {
        let host = HostCommand::found().await;
        if let Ok(Some(acct)) = host.account(BRAND).await {
            if !acct.token.trim().is_empty() {
                token = Some(acct.token);
                if org.is_none() {
                    org = Some(acct.owner);
                }
            }
        }
    }

    Ok(ZooClient::new(api, token, org)?)
}

pub async fn run(cli: ZooCli) -> Result<()> {
    let client = resolve_client(&cli).await?;
    let as_json = cli.json;

    match cli.command {
        ZooSubcommand::Health => {
            let h = client.health().await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&h)?);
            } else {
                println!(
                    "zoo health: status={} ok={}",
                    if h.status.is_empty() { "ok" } else { &h.status },
                    h.ok.unwrap_or(true)
                );
            }
        }
        ZooSubcommand::Overview => {
            let ov = client.overview().await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&ov)?);
            } else {
                println!(
                    "Zoo Overview ({}) — models={} datasets={} runs={} mem_banks={} federated_nodes={}",
                    ov.network.as_deref().unwrap_or("zoo"),
                    ov.models.unwrap_or(0),
                    ov.datasets.unwrap_or(0),
                    ov.runs.unwrap_or(0),
                    ov.memory_banks.unwrap_or(0),
                    ov.federated_nodes.unwrap_or(0),
                );
            }
        }
        ZooSubcommand::Models { id: Some(id) } => {
            let m = client.model(&id).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&m)?);
            } else {
                println!(
                    "{} | family={} | visibility={} | license={}",
                    m.id,
                    m.family.as_deref().unwrap_or("-"),
                    m.visibility.as_deref().unwrap_or("public"),
                    m.license.as_deref().unwrap_or("-"),
                );
            }
        }
        ZooSubcommand::Models { id: None } => {
            let res = client.models().await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!("Zoo Models ({})", res.total.unwrap_or(res.models.len()));
                for m in &res.models {
                    println!(
                        "  {:28} | {:12} | {}",
                        m.id,
                        m.visibility.as_deref().unwrap_or("public"),
                        m.family.as_deref().unwrap_or("-"),
                    );
                }
            }
        }
        ZooSubcommand::Datasets => {
            let res = client.datasets().await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!("Zoo Datasets ({})", res.total.unwrap_or(res.datasets.len()));
                for d in &res.datasets {
                    println!(
                        "  {:28} | {:10} | records={}",
                        d.id,
                        d.visibility.as_deref().unwrap_or("public"),
                        d.records.unwrap_or(0),
                    );
                }
            }
        }
        ZooSubcommand::Runs => {
            let res = client.runs().await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!("Zoo Runs ({})", res.total.unwrap_or(res.runs.len()));
                for r in &res.runs {
                    println!(
                        "  {:28} | {:10} | {}",
                        r.id,
                        r.status.as_deref().unwrap_or("-"),
                        r.model.as_deref().unwrap_or("-"),
                    );
                }
            }
        }
        ZooSubcommand::Federated => {
            let res = client.federated().await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!(
                    "Zoo Federated — active_nodes={} rounds={}",
                    res.active_nodes.unwrap_or(0),
                    res.rounds.len()
                );
                for r in &res.rounds {
                    println!(
                        "  {:28} | {:10} | participants={}",
                        r.id,
                        r.status.as_deref().unwrap_or("-"),
                        r.participants.unwrap_or(0),
                    );
                }
            }
        }
        ZooSubcommand::Chain => {
            let c = client.chain().await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&c)?);
            } else {
                println!(
                    "Zoo Chain — network={} chain_id={} block_height={} synced={}",
                    c.network.as_deref().unwrap_or("zoo"),
                    c.chain_id.unwrap_or(0),
                    c.block_height.unwrap_or(0),
                    c.synced.unwrap_or(false),
                );
            }
        }
        ZooSubcommand::MemoryBanks => {
            let res = client.memory_banks().await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!("Zoo Mem (.mem) Memory Banks ({})", res.total.unwrap_or(res.banks.len()));
                for b in &res.banks {
                    println!(
                        "  {:28} | {:8} | {:10} | entries={}",
                        b.id,
                        b.kind.as_ref().map(|k| k.as_str()).unwrap_or("mem"),
                        b.visibility.as_deref().unwrap_or("public"),
                        b.entries.unwrap_or(0),
                    );
                }
            }
        }
        ZooSubcommand::Commons => {
            let res = client.commons().await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!(
                    "Zoo Commons ({}) — {} item(s)",
                    res.network.as_deref().unwrap_or("zoo.network"),
                    res.total.unwrap_or(res.items.len()),
                );
                for item in &res.items {
                    println!(
                        "  {:28} | {:10} | {}",
                        item.id,
                        item.kind.as_deref().unwrap_or("-"),
                        item.title.as_deref().unwrap_or(""),
                    );
                }
            }
        }
    }
    Ok(())
}
