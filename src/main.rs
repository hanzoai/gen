//! `gen` — start a coding session from the terminal, as `hanzo dev` does.

use std::sync::Arc;

use anyhow::Result;
use clap::{CommandFactory, FromArgMatches, Parser};

/// Hanzo Gen, the agentic harness: launch and route any coding agent with the
/// Hanzo MCP toolset attached, its model calls through api.hanzo.ai, and the
/// session streamed live to mission control
///
/// Runs our native in-process Hanzo Gen engine by default (no external `dev`
/// or `codex` binary required). Name another tool with a flag:
///
///   gen                  native in-process agent (interactive REPL, the default)
///   gen "fix the test"   native headless task run
///   gen exec --json ...  native headless JSONL execution (`ThreadEvent` stream)
///   gen app-server       native JSON-RPC 2.0 stdio server
///   gen solve ...        native K-way parallel coding solver
///   gen doc-solve ...    native zero-truncation doc/table/exact-math solver
///   gen bench ...        native benchmark runner (code, lcr, qa, omniscience, ifbench, tb, reward, stats, sync)
///   gen zoo <cmd>        query the Zoo Intelligence Network (/v1/zoo/*)
///   gen --claude         gen --codex     gen --cursor     gen --agy
///   gen --no-sandbox     (bare metal host with GPU pass-through)
///   gen --claude -- -c   (args after `--` go to the tool)
///
/// A trailing task runs headless (`gen "fix the failing test"`); omit it for an
/// interactive session. Sign in with `hanzo auth login`.
#[derive(Parser)]
#[command(name = "gen", version, verbatim_doc_comment)]
struct Cli {
    #[command(flatten)]
    args: hanzo_gen::Args,
}

#[tokio::main]
async fn main() -> Result<()> {
    let argv: Vec<String> = std::env::args().collect();
    // The lazy MCP proxy a coding agent is handed in place of hanzo-mcp: it runs
    // before the command is built, since the agent waits on it.
    if argv.get(1).map(String::as_str) == Some("__mcp") {
        return hanzo_gen::mcp::main(hanzo_gen::Root::user(), &argv[2..]).await;
    }
    if argv.get(1).map(String::as_str) == Some("__a2ui") {
        return hanzo_gen::a2ui::tool::main().await;
    }
    if argv.get(1).map(String::as_str) == Some("eval") {
        return hanzo_gen::embedded::minimal::cli::run(&argv[2..], hanzo_gen::Root::user()).await;
    }
    if argv.get(1).map(String::as_str) == Some("results") {
        let mut forwarded = vec!["results".to_string()];
        forwarded.extend_from_slice(&argv[2..]);
        return hanzo_gen::embedded::minimal::cli::run(&forwarded, hanzo_gen::Root::user()).await;
    }
    if argv.get(1).map(String::as_str) == Some("weights") {
        let cwd = std::env::current_dir()?;
        return hanzo_gen::learning::cli::run_argv(&argv[2..], &cwd).await;
    }
    if argv.get(1).map(String::as_str) == Some("corpus") {
        let cwd = std::env::current_dir()?;
        return hanzo_gen::learning::corpus::run_argv(&argv[2..], &cwd).await;
    }
    if argv.get(1).map(String::as_str) == Some("distill") {
        let cwd = std::env::current_dir()?;
        return hanzo_gen::learning::distill::run_argv(&argv[2..], &cwd).await;
    }
    if argv.get(1).map(String::as_str) == Some("memory") {
        let cwd = std::env::current_dir()?;
        return hanzo_gen::memory::cli::run_argv(&argv[2..], &cwd).await;
    }
    if argv.get(1).map(String::as_str) == Some("wsp") {
        let cwd = std::env::current_dir()?;
        return hanzo_gen::wsp::cli::run_argv(&argv[2..], &cwd).await;
    }
    if argv.get(1).map(String::as_str) == Some("autopilot") {
        let cwd = std::env::current_dir()?;
        return hanzo_gen::autopilot::cli::run_argv(&argv[2..], &cwd).await;
    }
    if argv.get(1).map(String::as_str) == Some("rsi") {
        let cwd = std::env::current_dir()?;
        return hanzo_gen::rsi::cli::run_argv(&argv[2..], &cwd).await;
    }
    if argv.get(1).map(String::as_str) == Some("zoo") {
        return hanzo_gen::zoo::cli::run_argv(&argv[2..]).await;
    }
    if argv.get(1).map(String::as_str) == Some("gate") {
        let cwd = std::env::current_dir()?;
        return hanzo_gen::mugen::cli::run_argv(&argv[2..], &cwd).await;
    }
    if argv.get(1).map(String::as_str) == Some("solve") {
        return hanzo_gen::solve::run_argv(&argv[2..]).await;
    }
    if argv.get(1).map(String::as_str) == Some("doc-solve") {
        return hanzo_gen::doc_solve::run_argv(&argv[2..]).await;
    }
    if argv.get(1).map(String::as_str) == Some("bench") {
        return hanzo_gen::bench_suite::run_argv(&argv[2..], hanzo_gen::Root::user()).await;
    }
    if argv.get(1).map(String::as_str) == Some("exec") {
        let root = hanzo_gen::Root::need()?;
        let host = Arc::new(hanzo_gen::host::Command::found().await);
        return hanzo_gen::exec::run_argv(&argv[2..], root, host).await;
    }
    if matches!(argv.get(1).map(String::as_str), Some("app-server")) {
        let root = hanzo_gen::Root::need()?;
        let host = Arc::new(hanzo_gen::host::Command::found().await);
        return hanzo_gen::app_server::run_argv(&argv[2..], root, host).await;
    }
    let argv = hanzo_gen::args::expand(&Cli::command(), argv);
    let cli = Cli::from_arg_matches(&Cli::command().get_matches_from(argv))?;
    let opts = cli.args.dev("gen")?.into_options(hanzo_gen::Root::need()?)?;
    hanzo_gen::run(Arc::new(hanzo_gen::host::Command::found().await), opts).await
}
