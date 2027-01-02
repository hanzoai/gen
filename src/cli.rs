//! Gen's command line: what `gen …` runs, and `hanzo gen …` with it.

use std::future::Future;
use std::sync::Arc;

use anyhow::Result;
use clap::{CommandFactory, FromArgMatches, Parser};

use crate::{Host, Root};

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
    args: crate::Args,
}

const HANZO_BENCH_SHORT_ABOUT: &str =
    "Hanzo Bench — native Rust benchmark runner, reward scorer, scientific statistics, and cryptographic receipt sync";

const HANZO_BENCH_LONG_ABOUT: &str = "\
Hanzo Bench — native Rust benchmark runner, parallel GRPO/RLVR reward scorer,
scientific statistics, and cryptographic receipt sync

Canonical benchmark CLI (preserves full `gen` subcommand compatibility):

  hanzo-bench bench ...              native benchmark runner (code, lcr, qa, omniscience, ifbench, tb, reward, export-rlvr, stats, sync)
  hanzo-bench bench --help           show all benchmark subcommands and flags
  hanzo-bench solve ...              native K-way parallel coding solver
  hanzo-bench doc-solve ...          native zero-truncation doc/table/exact-math solver
  hanzo-bench rsi ...                RSI evaluation and non-regression gate CLI
  hanzo-bench zoo <cmd>              query the Zoo Intelligence Network (/v1/zoo/*)

Sign in with `hanzo auth login`.";

fn is_hanzo_bench_bin(argv0: Option<&str>) -> bool {
    let Some(raw) = argv0 else {
        return false;
    };
    let name = raw.rsplit(['/', '\\']).next().unwrap_or(raw);
    let stem = name
        .strip_suffix(".exe")
        .or_else(|| name.strip_suffix(".EXE"))
        .unwrap_or(name);
    stem == "hanzo-bench"
}

fn build_cli_command(is_hanzo_bench: bool) -> clap::Command {
    let cmd = Cli::command();
    if is_hanzo_bench {
        cmd.name("hanzo-bench")
            .bin_name("hanzo-bench")
            .about(HANZO_BENCH_SHORT_ABOUT)
            .long_about(HANZO_BENCH_LONG_ABOUT)
    } else {
        cmd
    }
}

/// Runs one command line, `argv[0]` being the program's name. `host` is asked for only by the
/// commands that start a session.
pub async fn run(
    argv: Vec<String>,
    root: Option<Root>,
    host: impl Future<Output = Arc<dyn Host>>,
) -> Result<()> {
    let is_hanzo_bench = is_hanzo_bench_bin(argv.first().map(String::as_str));
    let args = argv.get(2..).unwrap_or_default();
    match argv.get(1).map(String::as_str).unwrap_or_default() {
        // The lazy MCP proxy a coding agent is handed in place of hanzo-mcp: it runs
        // before the command is built, since the agent waits on it.
        "__mcp" => return crate::mcp::main(root, args).await,
        "__a2ui" => return crate::a2ui::tool::main().await,
        "eval" => return crate::embedded::minimal::cli::run(args, root).await,
        "results" => return crate::embedded::minimal::cli::run(&argv[1..], root).await,
        "weights" => return crate::learning::cli::run_argv(args, &std::env::current_dir()?).await,
        "corpus" => return crate::learning::corpus::run_argv(args, &std::env::current_dir()?).await,
        "distill" => return crate::learning::distill::run_argv(args, &std::env::current_dir()?).await,
        "memory" => return crate::memory::cli::run_argv(args, &std::env::current_dir()?).await,
        "wsp" => return crate::wsp::cli::run_argv(args, &std::env::current_dir()?).await,
        "autopilot" => return crate::autopilot::cli::run_argv(args, &std::env::current_dir()?).await,
        "rsi" => return crate::rsi::cli::run_argv(args, &std::env::current_dir()?).await,
        "satori" => return crate::satori::cli::run_argv(args, &std::env::current_dir()?),
        "gate" => return crate::mugen::cli::run_argv(args, &std::env::current_dir()?).await,
        "zoo" => return crate::zoo::cli::run_argv(args).await,
        "solve" => return crate::solve::run_argv(args).await,
        "doc-solve" => return crate::doc_solve::run_argv(args).await,
        "bench" => {
            let prog = if is_hanzo_bench {
                "hanzo-bench bench"
            } else {
                "gen bench"
            };
            return crate::bench_suite::run_argv_as(prog, args, root).await;
        }
        "exec" => return crate::exec::run_argv(args, Root::given(root)?, host.await).await,
        "app-server" => return crate::app_server::run_argv(args, Root::given(root)?, host.await).await,
        _ => {}
    }
    let prog = if is_hanzo_bench { "hanzo-bench" } else { "gen" };
    let cmd = build_cli_command(is_hanzo_bench);
    let argv = crate::args::expand(&cmd, argv);
    let cli = Cli::from_arg_matches(&cmd.get_matches_from(argv))?;
    let opts = cli.args.dev(prog)?.into_options(Root::given(root)?)?;
    crate::run(host.await, opts).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_hanzo_bench_argv0_variants() {
        assert!(is_hanzo_bench_bin(Some("hanzo-bench")));
        assert!(is_hanzo_bench_bin(Some("/usr/local/bin/hanzo-bench")));
        assert!(is_hanzo_bench_bin(Some("C:\\bin\\hanzo-bench.exe")));
        assert!(is_hanzo_bench_bin(Some("hanzo-bench.EXE")));
        assert!(!is_hanzo_bench_bin(Some("gen")));
        assert!(!is_hanzo_bench_bin(Some("/usr/local/bin/gen")));
        assert!(!is_hanzo_bench_bin(Some("gen-bench")));
        assert!(!is_hanzo_bench_bin(None));
    }

    #[test]
    fn hanzo_bench_help_and_version_render_cleanly() {
        let mut cmd = build_cli_command(true);
        let help = cmd.render_long_help().to_string();
        assert!(help.contains("Hanzo Bench"), "{help}");
        assert!(help.contains("hanzo-bench bench ..."), "{help}");
        assert!(help.contains("Usage: hanzo-bench"), "{help}");
        assert_eq!(cmd.get_name(), "hanzo-bench");

        let mut gen_cmd = build_cli_command(false);
        let gen_help = gen_cmd.render_long_help().to_string();
        assert!(gen_help.contains("Hanzo Gen"), "{gen_help}");
        assert_eq!(gen_cmd.get_name(), "gen");
    }
}
