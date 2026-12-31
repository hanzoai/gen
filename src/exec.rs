//! Native `gen exec` subcommand wired directly to the canonical in-process
//! Hanzo Gen engine (zero duplication, zero external `dev` binary required).
//!
//! Emits canonical v2 `ThreadEvent` JSONL when `--json` is set:
//! - `{"type":"thread.started","thread_id":"..."}`
//! - `{"type":"turn.started"}`
//! - `{"type":"item.completed","item":{"id":"...","type":"command_execution",...}}`
//! - `{"type":"item.completed","item":{"id":"...","type":"agent_message","text":"..."}}`
//! - `{"type":"turn.completed","model":"...","usage":{"input_tokens":N,"cached_input_tokens":N,"output_tokens":N}}`
//! - `{"type":"error","message":"..."}` on any pre-flight or runtime failure.

use anyhow::{anyhow, bail, Result};
use serde_json::json;
use std::collections::HashMap;
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::backend::{effective_sandbox_mode, Approval, BackendKind};
use crate::contract::HarnessProfile;
use crate::embedded::minimal::{
    load_output_schema, run_with_project_memory, EventSink, Limits, MinimalPolicy, MinimalTurnParams,
    NativeTurnEvent, ToolkitSpec,
};
use crate::host::{self, Host};
use crate::native_repl::resolve_native_route;
use crate::policy::{is_bool_policy_flag, is_policy_flag, InferencePolicy};
use crate::reasoning::ReasoningEffort;
use crate::root::Root;
use crate::routing::{resolve_approval, resolve_effort, resolve_profile, resolve_routing};
use crate::settings::Settings;

/// Parsed `gen exec` arguments.
#[derive(Debug, Clone, Default)]
pub struct ExecArgs {
    pub json: bool,
    pub no_tools: bool,
    pub project_memory: Option<bool>,
    pub output_schema: Option<PathBuf>,
    pub model: Option<String>,
    pub cwd: Option<PathBuf>,
    pub sandbox: Option<String>,
    pub ask: bool,
    pub no_sandbox: bool,
    pub skip_git_repo_check: bool,
    pub effort: Option<ReasoningEffort>,
    pub profile: Option<HarnessProfile>,
    pub toolkit: ToolkitSpec,
    pub resume: Option<String>,
    pub brand: String,
    pub api: Option<String>,
    pub instructions: Option<String>,
    pub config_overrides: Vec<String>,
    pub limits: Limits,
    pub inference_policy: InferencePolicy,
    pub prompt: Option<String>,
}

/// Parse `-c key=value` overrides into a structured map (stripping outer TOML quotes).
#[derive(Debug, Default)]
pub struct ConfigOverrides {
    pub model: Option<String>,
    pub effort: Option<ReasoningEffort>,
    pub sandbox_mode: Option<String>,
    pub approval_policy: Option<String>,
    pub disable_tools: bool,
    pub developer_instructions: Option<String>,
    pub base_url: Option<String>,
    pub limits: Limits,
    pub inference_policy: InferencePolicy,
}

pub fn parse_config_overrides(entries: &[String]) -> Result<ConfigOverrides> {
    let mut out = ConfigOverrides::default();
    let mut selected_provider: Option<String> = None;
    let mut provider_urls: HashMap<String, String> = HashMap::new();

    for raw in entries {
        let Some((k, v)) = raw.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = unquote_toml_value(v.trim());
        match key {
            "model" if !val.is_empty() => out.model = Some(val),
            "model_reasoning_effort" => {
                if let Some(e) = ReasoningEffort::parse(&val) {
                    out.effort = Some(e);
                }
            }
            "sandbox_mode" if !val.is_empty() => out.sandbox_mode = Some(val),
            "approval_policy" if !val.is_empty() => out.approval_policy = Some(val),
            "disable_tools" => {
                if val.eq_ignore_ascii_case("true") || val == "1" {
                    out.disable_tools = true;
                }
            }
            "developer_instructions" if !val.is_empty() => out.developer_instructions = Some(val),
            "max_steps" | "max_wall_secs" | "max_cost_usd" | "max_tokens" => {
                out.limits.set(key, &val)?;
            }
            "model_provider" if !val.is_empty() => selected_provider = Some(val),
            other => {
                if out.inference_policy.set(other, &val)? {
                    continue;
                }
                if let Some(rest) = other.strip_prefix("model_providers.") {
                    if let Some(name) = rest.strip_suffix(".base_url") {
                        if !val.is_empty() {
                            provider_urls.insert(name.to_string(), val);
                        }
                    }
                }
            }
        }
    }

    if let Some(prov) = selected_provider {
        if let Some(url) = provider_urls.remove(&prov) {
            out.base_url = Some(url);
        }
    } else if provider_urls.len() == 1 {
        out.base_url = provider_urls.into_values().next();
    }
    Ok(out)
}

fn unquote_toml_value(v: &str) -> String {
    if let Ok(parsed) = serde_json::from_str::<String>(v) {
        return parsed;
    }
    if v.len() >= 2 && v.starts_with('\'') && v.ends_with('\'') {
        return v[1..v.len() - 1].to_string();
    }
    v.to_string()
}

fn print_help() {
    println!(
        "\
gen exec — run a headless turn natively on the in-process Hanzo Gen engine

USAGE:
  gen exec [OPTIONS] [PROMPT]
  gen exec resume [OPTIONS] <SESSION_ID> [PROMPT]

OPTIONS:
      --json                         Emit canonical ThreadEvent JSONL on stdout
      --output-schema <FILE>         Enforce JSON Schema on the final response
      --no-learn                     Skip automatic recall for this local turn
      --project-memory               Require indexed facts on a fresh local Engine turn
      --no-tools                     Omit all tools for pure text/JSON calls
  -m, --model <MODEL>                Model id (e.g. enso-auto, zen7, zen7-coder)
  -C, --cwd <DIR>                    Working directory for this run
  -s, --sandbox <MODE>               Sandbox mode: read-only | workspace-write | danger-full-access
      --ask                          Require approval before executing shell commands
      --no-sandbox                   Drop workspace sandbox (full host access)
      --skip-git-repo-check          Skip git repository trust check
      --effort <LEVEL>               Reasoning effort: auto | off | minimal | low | medium | high | xhigh | max
      --profile <PROFILE>            Harness profile: adaptive | minimal | structured
      --toolkit <SPEC>               Composable domain toolkit: solve (default) | factory | ops (e.g. factory+ops)
      --max-steps <N>                Most model rounds in the turn (unset: no limit)
      --max-wall-secs <N>            Most seconds the turn may run (unset: no limit)
      --max-cost-usd <N>             Most dollars the turn may spend when the route reports cost (unset: no limit)
      --max-tokens <N>               Most tokens the turn may use, input and output (unset: no limit)
      --loop-passes <N>              Recurrent loop pass count (1..=9)
      --early-halt-rms <FLOAT>       Early-halt relative RMS threshold ([0.0, 1.0])
      --qsa-top-k <TOKENS>           Sparse-attention top-k budget (power of 2 in 256..=65536)
      --qsa-unlimited-window         Enable Tier 0 unlimited QSA token window
      --qsa-prefill-chunk <TOKENS>   Tier 0 QSA prefill chunk size (power of 2 in 256..=131072)
      --router-temp <FLOAT>          MoE router logit temperature ([0.5, 2.0])
      --effort-gate <FLOAT>          Continuous reasoning-effort gate ([0.0, 1.0])
      --resume <SESSION_ID>          Resume a previous native session
      --api <URL>                    Override Hanzo gateway / OpenAI-compatible API URL
      --brand <BRAND>                Auth brand (default: hanzo)
  -c, --config <KEY=VALUE>           Config override (repeatable)
  -h, --help                         Print help"
    );
}

/// Parse `gen exec ...` argv (everything after `exec`).
pub fn parse_args(args: &[String]) -> Result<Option<ExecArgs>> {
    let mut out = ExecArgs {
        brand: host::BRAND.to_string(),
        ..Default::default()
    };
    let mut is_resume_subcmd = false;
    let mut lazy = false;
    let mut positionals: Vec<String> = Vec::new();
    let mut i = 0;

    if args.first().map(String::as_str) == Some("resume") {
        is_resume_subcmd = true;
        i = 1;
    }

    let next_val = |idx: &mut usize, flag: &str| -> Result<String> {
        *idx += 1;
        args.get(*idx)
            .cloned()
            .ok_or_else(|| anyhow!("{flag} requires a value"))
    };

    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            positionals.extend(args[i + 1..].iter().cloned());
            break;
        }
        match a {
            "-h" | "--help" => {
                print_help();
                return Ok(None);
            }
            "--json" => out.json = true,
            "--project-memory" | "--no-learn" => {
                let required = a == "--project-memory";
                if out.project_memory.replace(required).is_some_and(|old| old != required) {
                    bail!("conflicting project memory flags");
                }
            }
            "--no-tools" => out.no_tools = true,
            "--ask" => out.ask = true,
            "--no-sandbox" | "--dangerously-bypass-approvals-and-sandbox" => {
                out.no_sandbox = true;
            }
            "--skip-git-repo-check" => out.skip_git_repo_check = true,
            "--output-schema" => out.output_schema = Some(PathBuf::from(next_val(&mut i, "--output-schema")?)),
            "-m" | "--model" => out.model = Some(next_val(&mut i, a)?),
            "-C" | "--cwd" | "--cd" => out.cwd = Some(PathBuf::from(next_val(&mut i, a)?)),
            "-s" | "--sandbox" => out.sandbox = Some(next_val(&mut i, a)?),
            "--effort" => {
                let raw = next_val(&mut i, a)?;
                out.effort = Some(
                    ReasoningEffort::parse(&raw)
                        .ok_or_else(|| anyhow!("invalid reasoning effort '{raw}'"))?,
                );
            }
            "--profile" => {
                let raw = next_val(&mut i, a)?;
                out.profile = Some(HarnessProfile::parse(&raw)?);
            }
            "--toolkit" => {
                let raw = next_val(&mut i, a)?;
                out.toolkit = ToolkitSpec::parse(&raw)?;
            }
            "--lazy" => {
                lazy = true;
            }
            "--max-steps" | "--max-wall-secs" | "--max-cost-usd" | "--max-tokens" => {
                let value = next_val(&mut i, a)?;
                out.limits.set(a, &value)?;
            }
            flag if is_bool_policy_flag(flag) => {
                out.inference_policy.set(flag, "true")?;
            }
            flag if is_policy_flag(flag) => {
                let value = next_val(&mut i, flag)?;
                out.inference_policy.set(flag, &value)?;
            }
            "--resume" => out.resume = Some(next_val(&mut i, a)?),
            "--api" => out.api = Some(next_val(&mut i, a)?),
            "--brand" => out.brand = next_val(&mut i, a)?,
            "-c" | "--config" => out.config_overrides.push(next_val(&mut i, a)?),
            // Compatibility no-op flags used by external callers
            "--full-auto" => {}
            "--color" => {
                let _ = next_val(&mut i, a)?;
            }
            other => {
                if let Some(v) = other.strip_prefix("--output-schema=") {
                    out.output_schema = Some(PathBuf::from(v));
                } else if let Some(v) = other.strip_prefix("--model=").or_else(|| other.strip_prefix("-m=")) {
                    out.model = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--cwd=").or_else(|| other.strip_prefix("-C=")).or_else(|| other.strip_prefix("--cd=")) {
                    out.cwd = Some(PathBuf::from(v));
                } else if let Some(v) = other.strip_prefix("--sandbox=").or_else(|| other.strip_prefix("-s=")) {
                    out.sandbox = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--effort=") {
                    out.effort = Some(
                        ReasoningEffort::parse(v)
                            .ok_or_else(|| anyhow!("invalid reasoning effort '{v}'"))?,
                    );
                } else if let Some(v) = other.strip_prefix("--profile=") {
                    out.profile = Some(HarnessProfile::parse(v)?);
                } else if let Some(v) = other.strip_prefix("--toolkit=") {
                    out.toolkit = ToolkitSpec::parse(v)?;
                } else if let Some(v) = other.strip_prefix("--resume=") {
                    out.resume = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--api=") {
                    out.api = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--brand=") {
                    out.brand = v.to_string();
                } else if let Some(v) = other.strip_prefix("--config=").or_else(|| other.strip_prefix("-c=")) {
                    out.config_overrides.push(v.to_string());
                } else if other.split_once('=').map(|(k, v)| out.limits.set(k, v)).transpose()?.unwrap_or(false) {
                    // a limit given as --max-steps=300
                } else if other.split_once('=').map(|(k, v)| out.inference_policy.set(k, v)).transpose()?.unwrap_or(false) {
                    // an inference policy knob given as --loop-passes=3
                } else if other.starts_with('-') && other != "-" {
                    bail!("unexpected flag `{other}` to `gen exec`");
                } else {
                    positionals.push(other.to_string());
                }
            }
        }
        i += 1;
    }

    if lazy {
        out.toolkit = out.toolkit.with_lazy(true);
    }

    if out.ask && out.no_sandbox {
        bail!("--ask and --no-sandbox are mutually exclusive");
    }

    if is_resume_subcmd && out.resume.is_none() {
        if let Some(sid) = positionals.first().cloned() {
            out.resume = Some(sid);
            positionals.remove(0);
        } else {
            bail!("`gen exec resume` requires a <SESSION_ID>");
        }
    }

    if !positionals.is_empty() {
        let joined = positionals.join(" ");
        if joined == "-" {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            out.prompt = Some(buf);
        } else {
            out.prompt = Some(joined);
        }
    } else if !io::stdin().is_terminal() {
        let mut buf = String::new();
        if io::stdin().read_to_string(&mut buf).is_ok() && !buf.trim().is_empty() {
            out.prompt = Some(buf);
        }
    }

    Ok(Some(out))
}

/// Emit one ThreadEvent JSONL line to `w` and flush.
fn write_json_line(w: &mut impl Write, v: &serde_json::Value) {
    let _ = writeln!(w, "{v}");
    let _ = w.flush();
}

fn is_git_repo(dir: &Path) -> bool {
    dir.ancestors().any(|p| p.join(".git").exists())
}

/// Entrypoint for `gen exec ...` from `src/cli.rs` (and `hanzo gen exec ...`).
pub async fn run_argv(args: &[String], root: Root, host: Arc<dyn Host>) -> Result<()> {
    let json_requested = args.iter().any(|a| a == "--json");
    let emitted_error = Arc::new(AtomicBool::new(false));

    let res = run_argv_inner(args, root, host, Arc::clone(&emitted_error)).await;
    if let Err(err) = res {
        if json_requested && !emitted_error.swap(true, Ordering::SeqCst) {
            write_json_line(
                &mut io::stdout(),
                &json!({
                    "type": "error",
                    "message": format!("{err:#}"),
                }),
            );
        }
        return Err(err);
    }
    Ok(())
}

async fn run_argv_inner(
    args: &[String],
    root: Root,
    host: Arc<dyn Host>,
    emitted_error: Arc<AtomicBool>,
) -> Result<()> {
    let Some(parsed) = parse_args(args)? else {
        return Ok(());
    };
    run_exec(parsed, root, host, emitted_error).await
}

/// Execute a parsed `gen exec` invocation against the canonical native engine.
pub async fn run_exec(
    args: ExecArgs,
    root: Root,
    host: Arc<dyn Host>,
    emitted_error: Arc<AtomicBool>,
) -> Result<()> {
    let prompt = args
        .prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("`gen exec` requires a prompt argument (or stdin)"))?
        .to_string();

    let cwd = match &args.cwd {
        Some(dir) => {
            if !dir.is_dir() {
                bail!("working directory '{}' does not exist or is not a directory", dir.display());
            }
            dir.clone()
        }
        None => std::env::current_dir()
            .map_err(|e| anyhow!("current directory is unavailable: {e}"))?,
    };

    let require_git = matches!(
        std::env::var("HANZO_REQUIRE_GIT_REPO").ok().as_deref(),
        Some("1" | "true")
    );
    if require_git && !args.skip_git_repo_check && !is_git_repo(&cwd) {
        bail!(
            "directory '{}' is not inside a trusted git repository (pass --skip-git-repo-check to override)",
            cwd.display()
        );
    }

    let output_schema = match args.output_schema.as_deref() {
        Some(path) => Some(load_output_schema(path)?),
        None => None,
    };

    let overrides = parse_config_overrides(&args.config_overrides)?;
    let no_tools = args.no_tools || overrides.disable_tools;
    let model_flag = args.model.as_deref().or(overrides.model.as_deref());
    let api_override = args.api.as_deref().or(overrides.base_url.as_deref());

    let profile = host.profile().await;
    let identity = host.account(&args.brand).await?;
    let bearer = identity.as_ref().map(|a| a.token.clone());
    let settings = Settings::load_readonly(&root);

    let active_org = profile
        .org
        .as_deref()
        .or_else(|| identity.as_ref().map(|a| a.owner.as_str()));

    let base_routing = resolve_routing(
        &*host,
        profile.provider.as_deref(),
        &settings,
        true,
        BackendKind::Dev,
        &profile.api,
        bearer.as_deref(),
        active_org,
        model_flag,
    )?;
    let (routing, model_id) = resolve_native_route(
        base_routing,
        &profile.api,
        profile.local,
        active_org,
        model_flag,
        &settings,
        api_override,
    )?;

    let mut approval = resolve_approval(args.ask, args.no_sandbox, settings.auto_approve);
    if !args.ask && !args.no_sandbox {
        if let Some(pol) = overrides.approval_policy.as_deref() {
            if matches!(pol, "on-request" | "untrusted" | "ask") {
                approval = Approval::Ask;
            } else if pol == "never" {
                approval = Approval::Auto;
            }
        }
    }
    let sandbox_opt = args.sandbox.as_deref().or(overrides.sandbox_mode.as_deref());
    let sandbox_mode = effective_sandbox_mode(approval, sandbox_opt);
    let effort = resolve_effort(
        args.effort.or(overrides.effort),
        std::env::var("HANZO_REASONING_EFFORT").ok().as_deref(),
        settings.effort.as_deref(),
    );
    let harness_profile = resolve_profile(args.profile, settings.profile.as_deref())?;
    let instructions = args
        .instructions
        .as_deref()
        .or(overrides.developer_instructions.as_deref());

    let event_sink: Option<EventSink> = if args.json {
        let emitted = Arc::clone(&emitted_error);
        Some(Arc::new(move |ev: NativeTurnEvent| {
            let mut stdout = io::stdout();
            match ev {
                NativeTurnEvent::ThreadStarted { thread_id } => {
                    write_json_line(&mut stdout, &json!({
                        "type": "thread.started",
                        "thread_id": thread_id,
                    }));
                }
                NativeTurnEvent::TurnStarted { .. } => {
                    write_json_line(&mut stdout, &json!({
                        "type": "turn.started",
                    }));
                }
                NativeTurnEvent::ToolCompleted {
                    id,
                    command,
                    output,
                    exit_code,
                    timed_out,
                    ..
                } => {
                    let status = if exit_code == 0 && !timed_out { "completed" } else { "failed" };
                    write_json_line(&mut stdout, &json!({
                        "type": "item.completed",
                        "item": {
                            "id": id,
                            "type": "command_execution",
                            "command": command,
                            "aggregated_output": output,
                            "exit_code": exit_code,
                            "status": status,
                        }
                    }));
                }
                NativeTurnEvent::AssistantMessage { id, text } => {
                    write_json_line(&mut stdout, &json!({
                        "type": "item.completed",
                        "item": {
                            "id": id,
                            "type": "agent_message",
                            "text": text,
                        }
                    }));
                }
                NativeTurnEvent::TurnCompleted { model, usage, .. } => {
                    write_json_line(&mut stdout, &json!({
                        "type": "turn.completed",
                        "model": model,
                        "usage": {
                            "input_tokens": usage.input_tokens.unwrap_or(0),
                            "cached_input_tokens": usage.cache_read_tokens.unwrap_or(0),
                            "output_tokens": usage.output_tokens.unwrap_or(0),
                        }
                    }));
                }
                NativeTurnEvent::Error { message } => {
                    emitted.store(true, Ordering::SeqCst);
                    write_json_line(&mut stdout, &json!({
                        "type": "error",
                        "message": message,
                    }));
                }
                NativeTurnEvent::Retry { attempt: 1, message } => eprintln!("{message}"),
                NativeTurnEvent::ToolStarted { .. }
                | NativeTurnEvent::Delta { .. }
                | NativeTurnEvent::Output { .. }
                | NativeTurnEvent::Spent { .. }
                | NativeTurnEvent::Retry { .. } => {}
            }
        }))
    } else {
        None
    };

    let merged_policy = args
        .inference_policy
        .merge_with_default(&overrides.inference_policy)
        .normalized()?;
    let mut policy = MinimalPolicy {
        sandbox_mode,
        approval,
        no_tools,
        output_schema,
        event_sink,
        inference_policy: merged_policy,
        toolkit: args.toolkit,
        ..Default::default()
    };
    args.limits.or(overrides.limits).apply(&mut policy)?;

    let res = run_with_project_memory(MinimalTurnParams {
        root: &root,
        cwd: &cwd,
        prompt: &prompt,
        instructions,
        routing: &routing,
        model: &model_id,
        effort,
        requested_profile: harness_profile,
        resume_session_id: args.resume.as_deref(),
        policy,
        cloud: None,
        cancel: None,
        learning: None,
    }, args.project_memory)
    .await?;

    if !args.json {
        if let Some(text) = &res.text {
            println!("{text}");
        }
    }

    if !res.ok {
        bail!(
            "{}",
            res.error
                .unwrap_or_else(|| "native exec turn failed".to_string())
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn turn_limits_come_from_flags_and_config_and_a_flag_wins() {
        let args = parse_args(&argv(&["--max-steps", "300", "--max-wall-secs=7200", "-c", "max_steps=50", "-c", "max_tokens=9", "hello"]))
            .unwrap()
            .unwrap();
        let overrides = parse_config_overrides(&args.config_overrides).unwrap();
        let limits = args.limits.or(overrides.limits);
        assert_eq!((limits.max_steps, limits.max_wall_secs, limits.max_tokens), (Some(300), Some(7200), Some(9)));
        assert_eq!(args.prompt.as_deref(), Some("hello"));
    }

    #[test]
    fn a_limit_that_is_not_a_number_is_refused_not_ignored() {
        assert!(parse_args(&argv(&["--max-steps", "many", "hi"])).is_err());
        assert!(parse_args(&argv(&["--max-cost-usd=lots", "hi"])).is_err());
        assert!(parse_config_overrides(&argv(&["max_tokens=lots"])).is_err());
        assert!(parse_args(&argv(&["--max-steps"])).is_err(), "a flag with no value");
    }
}
