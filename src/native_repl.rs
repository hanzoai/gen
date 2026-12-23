//! Native in-process Hanzo Gen session runner (headless + interactive REPL)
//! and shared native route resolution used by `gen`, `gen exec`, and `gen app-server`.

use anyhow::{anyhow, bail, Result};
use colored::*;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::Arc;

use crate::backend::{Approval, BackendKind, Mode, Route, Routing};
use crate::context::Snapshot;
use crate::contract::HarnessProfile;
use crate::embedded::minimal::{
    load_output_schema, run_native_minimal_turn, EventSink, MinimalPolicy, MinimalTurnParams,
    NativeTurnEvent,
};
use crate::event::{Kind, Status};
use crate::host::{Account, Host, Profile};
use crate::learning::SessionLearning;
use crate::lifecycle::{finalize, register_session};
use crate::reasoning::ReasoningEffort;
use crate::render::{banner, report_link, session_title};
use crate::root::Root;
use crate::routing::{gateway_models, DEFAULT_MODEL};
use crate::session::SessionClient;
use crate::settings::Settings;
use crate::stream::{cut, Outcome, REASON_MAX};
use crate::Options;

/// True when `api` targets localhost / loopback (allowing unauthenticated local engines).
pub fn is_loopback_api(api: &str) -> bool {
    let trimmed = api.trim();
    trimmed.starts_with("http://127.0.0.1")
        || trimmed.starts_with("http://localhost")
        || trimmed.starts_with("http://[::1]")
        || crate::zap::ZapAddr::parse_if_zap(trimmed)
            .ok()
            .flatten()
            .is_some_and(|addr| addr.is_local())
}

/// Complete route resolution for native in-process execution (`gen`, `gen exec`,
/// `gen app-server`). Never falls back to an external `dev` binary.
///
/// Precedence when `routing` is `Route::Inherit`:
/// 1. Explicit `api_override` or `HANZO_API_URL`/`HANZO_API_BASE` with env token (`HANZO_API_KEY`/`HANZO_USER_KEY`) or loopback.
/// 2. `HANZO_USER_KEY` / `HANZO_API_KEY` against active `api`.
/// 3. `OPENAI_API_KEY` (direct OpenAI route).
/// 4. Local loopback `api` (`http://127.0.0.1:...` / `http://localhost:...` / local ZAP) with `"local"` token.
/// 5. Otherwise fails closed with an actionable sign-in error.
#[allow(clippy::too_many_arguments)]
pub fn resolve_native_route(
    routing: Route,
    api: &str,
    local: bool,
    org: Option<&str>,
    model_flag: Option<&str>,
    settings: &Settings,
    api_override: Option<&str>,
) -> Result<(Route, String)> {
    let effective_api = api_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| {
            std::env::var("HANZO_API_URL")
                .ok()
                .or_else(|| std::env::var("HANZO_API_BASE").ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| api.to_string());

    let models = gateway_models(BackendKind::Dev, model_flag, settings);
    let org_opt = org.map(str::trim).filter(|s| !s.is_empty()).map(String::from);

    match routing {
        Route::Via(Routing::Gateway {
            api: gw_api,
            token,
            org: gw_org,
            model,
            small_fast_model,
            context_window,
        }) => {
            let final_api = if api_override.is_some()
                || std::env::var("HANZO_API_URL")
                    .ok()
                    .or_else(|| std::env::var("HANZO_API_BASE").ok())
                    .is_some_and(|v| !v.trim().is_empty())
            {
                effective_api
            } else {
                gw_api
            };
            let final_model = model_flag
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|m| crate::enso::normalize_enso_model(m).to_string())
                .unwrap_or(model);
            let final_cw = settings
                .context_window
                .unwrap_or_else(|| crate::catalog::context_window_for(&final_model).min(context_window.max(crate::catalog::context_window_for(&final_model))));
            Ok((
                Route::Via(Routing::Gateway {
                    api: final_api,
                    token,
                    org: gw_org.or(org_opt),
                    model: final_model.clone(),
                    small_fast_model,
                    context_window: final_cw,
                }),
                final_model,
            ))
        }
        Route::Via(Routing::OpenAI { key }) => {
            let m = model_flag
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(DEFAULT_MODEL)
                .to_string();
            Ok((Route::Via(Routing::OpenAI { key }), m))
        }
        Route::Via(Routing::Anthropic { .. }) => {
            bail!(
                "direct Anthropic key is not supported by the native in-process engine \
                 (sign in with `hanzo auth login`, pass `--claude`, or set `HANZO_API_KEY`)"
            )
        }
        Route::FailClosed => {
            bail!(
                "selected provider has no usable credential — sign in with `hanzo auth login` \
                 or set `HANZO_API_KEY`"
            )
        }
        Route::Inherit => {
            let env_hanzo = std::env::var("HANZO_API_KEY")
                .ok()
                .or_else(|| std::env::var("HANZO_USER_KEY").ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            if let Some(token) = env_hanzo {
                let model = models.model.clone();
                return Ok((
                    Route::Via(Routing::Gateway {
                        api: effective_api,
                        token,
                        org: org_opt,
                        model: model.clone(),
                        small_fast_model: models.small_fast_model,
                        context_window: settings
                            .context_window
                            .unwrap_or_else(|| crate::catalog::context_window_for(&model)),
                    }),
                    model,
                ));
            }
            if local || is_loopback_api(&effective_api) {
                let model = models.model.clone();
                return Ok((
                    Route::Via(Routing::Gateway {
                        api: effective_api,
                        token: "local".to_string(),
                        org: org_opt,
                        model: model.clone(),
                        small_fast_model: models.small_fast_model,
                        context_window: settings
                            .context_window
                            .unwrap_or_else(|| crate::catalog::context_window_for(&model)),
                    }),
                    model,
                ));
            }
            if api_override.is_none() {
                if let Some(key) = std::env::var("OPENAI_API_KEY")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                {
                    let model = models.model.clone();
                    return Ok((Route::Via(Routing::OpenAI { key }), model));
                }
            }
            bail!(
                "not signed in — run `hanzo auth login` or set `HANZO_API_KEY` (or configure a local engine URL via `HANZO_API_URL`)"
            )
        }
    }
}

/// Parameters passed from `hanzo_gen::run` when running the default native engine.
pub(crate) struct NativeRunContext<'a> {
    pub host: Arc<dyn Host>,
    pub opts: &'a Options,
    pub mode: Mode,
    pub root: &'a Root,
    pub cwd: &'a Path,
    pub api: &'a str,
    pub profile: &'a Profile,
    pub identity: Option<&'a Account>,
    pub bearer: Option<&'a str>,
    pub who: &'a str,
    pub do_link: bool,
    pub resume_handle: Option<&'a str>,
    pub resume_from: Option<&'a str>,
    pub settings: &'a Settings,
    pub routing: Route,
    pub effort: Option<ReasoningEffort>,
    pub harness_profile: HarnessProfile,
    pub approval: Approval,
    pub sandbox_mode: String,
    pub session_learning: Option<&'a SessionLearning>,
    pub learning_engine_hint: Option<&'a str>,
}

/// Run the default native in-process Hanzo Gen session (headless OR interactive REPL).
pub(crate) async fn run_native_session(ctx: NativeRunContext<'_>) -> Result<()> {
    let output_schema = match ctx.opts.output_schema.as_deref() {
        Some(path) => Some(load_output_schema(path)?),
        None => None,
    };

    let active_org = ctx
        .profile
        .org
        .as_deref()
        .or_else(|| ctx.identity.map(|a| a.owner.as_str()));
    let (native_routing, mut active_model) = resolve_native_route(
        ctx.routing,
        ctx.api,
        ctx.profile.local,
        active_org,
        ctx.opts.model.as_deref(),
        ctx.settings,
        None,
    )?;

    let snapshot = Snapshot::capture(
        ctx.root,
        ctx.cwd,
        "native",
        Some(env!("CARGO_PKG_VERSION").to_string()),
    );
    let client = if ctx.do_link {
        if let Some(token) = ctx.bearer {
            Some(
                SessionClient::new(ctx.api, token)?
                    .with_org(ctx.profile.org.as_deref())
                    .with_host(ctx.host.clone(), &ctx.opts.brand),
            )
        } else {
            None
        }
    } else {
        None
    };

    let session_id = if let Some(c) = client.as_ref() {
        let title = session_title(ctx.opts);
        let (id, forked_from) = register_session(
            c,
            &snapshot,
            &title,
            ctx.resume_from,
            crate::REGISTER_WITHIN,
            crate::REGISTER_WAIT,
        )
        .await?;
        let _ = c
            .event(&id, Kind::Status, snapshot.context_payload(forked_from.as_deref()))
            .await;
        if let Some(st) = ctx.session_learning.and_then(|sl| sl.status.as_ref()) {
            let _ = c.project_learning_event(&id, st).await;
        }
        Some(id)
    } else {
        None
    };

    if ctx.mode == Mode::Headless {
        let sink: EventSink = Arc::new(|ev| match ev {
            NativeTurnEvent::ToolStarted { command, .. } => {
                eprintln!("{}", format!("→ shell {}", cut(&command, 120)).dimmed());
            }
            NativeTurnEvent::ToolCompleted {
                exit_code,
                timed_out,
                duration_ms,
                ..
            } => {
                let tag = if timed_out {
                    "timed out".to_string()
                } else {
                    format!("exit {exit_code}")
                };
                eprintln!("{}", format!("← {tag} ({duration_ms}ms)").dimmed());
            }
            _ => {}
        });
        let mut policy = MinimalPolicy {
            sandbox_mode: ctx.sandbox_mode.clone(),
            approval: ctx.approval,
            no_tools: ctx.opts.no_tools,
            output_schema,
            event_sink: Some(sink),
            inference_policy: ctx.opts.inference_policy.normalized()?,
            toolkit: ctx.opts.toolkit.clone(),
            ..Default::default()
        };
        ctx.opts.limits.apply(&mut policy)?;
        let cloud_ref = client.as_ref().zip(session_id.as_deref());
        let turn = run_native_minimal_turn(MinimalTurnParams {
            root: ctx.root,
            cwd: ctx.cwd,
            prompt: ctx.opts.task.as_deref().unwrap_or_default(),
            instructions: ctx.session_learning.and_then(|sl| sl.context.as_deref()),
            routing: &native_routing,
            model: &active_model,
            effort: ctx.effort,
            requested_profile: ctx.harness_profile,
            resume_session_id: ctx.resume_handle,
            policy,
            cloud: cloud_ref,
            cancel: None,
            learning: ctx.session_learning,
        })
        .await;
        match turn {
            Ok(res) => {
                if let Some(text) = &res.text {
                    println!("{text}");
                }
                let final_status = Status::of(res.ok);
                if let (Some(c), Some(id)) = (&client, &session_id) {
                    let outcome = Outcome {
                        backend_session: res.backend_session_id.clone(),
                        usage: res.usage.clone(),
                        tool_calls: res.tool_calls,
                        saw_error: !res.ok,
                        final_summary: res.text.clone(),
                        ..Default::default()
                    };
                    finalize(
                        c,
                        id,
                        &outcome,
                        final_status,
                        &snapshot,
                        ctx.api,
                        ctx.who,
                        None,
                        ctx.root,
                        res.error.as_deref(),
                    )
                    .await;
                    report_link(id);
                }
                if !res.ok {
                    bail!(
                        "{}",
                        res.error
                            .unwrap_or_else(|| "native engine did not complete the task".to_string())
                    );
                }
                if let Some(sl) = ctx.session_learning {
                    if let Some(note) = sl
                        .consolidate_on_session_exit(
                            ctx.learning_engine_hint,
                            ctx.bearer.map(String::from),
                        )
                        .await
                    {
                        eprintln!("{note}");
                    }
                }
                return Ok(());
            }
            Err(e) => {
                if let (Some(c), Some(id)) = (&client, &session_id) {
                    let why = cut(&format!("{e:#}"), REASON_MAX);
                    finalize(
                        c,
                        id,
                        &Outcome::default(),
                        Status::Error,
                        &snapshot,
                        ctx.api,
                        ctx.who,
                        None,
                        ctx.root,
                        Some(&why),
                    )
                    .await;
                }
                return Err(e);
            }
        }
    }

    // Interactive native multi-turn REPL
    banner(
        ctx.opts,
        "dev",
        ctx.cwd,
        ctx.api,
        native_routing.via(),
        ctx.bearer.is_some(),
        session_id.as_deref(),
    );
    if let Some(line) = ctx.session_learning.and_then(|sl| sl.banner_line()) {
        println!("  {}", line.cyan());
    }
    println!(
        "  {}",
        "native engine ready · commands: /model [id], /clear, /help, /exit".dimmed()
    );

    let mut current_session_id: Option<String> = ctx.resume_handle.map(String::from);
    let mut total_usage = crate::event::Usage::default();
    let mut total_tool_calls: u64 = 0;

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();

    loop {
        print!("\n{} ", format!("[{}]", crate::enso::format_model_id(&active_model)).cyan().bold());
        let _ = io::stdout().flush();
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| anyhow!("reading terminal input: {e}"))?;
        if n == 0 {
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if matches!(input, "/exit" | "/quit") {
            break;
        }
        if input == "/clear" {
            current_session_id = None;
            println!("{}", "session context cleared — next turn starts fresh.".dimmed());
            continue;
        }
        if input == "/help" {
            println!("  /model          show active model and available catalog");
            println!("  /model <id>     switch active model (e.g. zen7, zen7-coder, enso-auto)");
            println!("  /clear          reset conversation context");
            println!("  /exit, /quit    end the interactive session");
            continue;
        }
        if input == "/model" {
            println!("active model: {}", crate::enso::format_model_id(&active_model));
            for m in crate::catalog::NATIVE_MODELS {
                let mark = if m.id == active_model { "*" } else { " " };
                println!("  {mark} {:14} ({:>7} ctx) — {}", m.id, m.context_window, m.description);
            }
            continue;
        }
        if let Some(rest) = input.strip_prefix("/model ") {
            let next = crate::enso::normalize_enso_model(rest.trim());
            if !next.is_empty() {
                active_model = next.to_string();
                println!("switched model to {}", crate::enso::format_model_id(&active_model));
            }
            continue;
        }

        let sink: EventSink = Arc::new(|ev| match ev {
            NativeTurnEvent::ToolStarted { command, .. } => {
                println!("{}", format!("→ shell {}", cut(&command, 120)).dimmed());
            }
            NativeTurnEvent::ToolCompleted {
                exit_code,
                timed_out,
                duration_ms,
                ..
            } => {
                let tag = if timed_out {
                    "timed out".to_string()
                } else {
                    format!("exit {exit_code}")
                };
                println!("{}", format!("← {tag} ({duration_ms}ms)").dimmed());
            }
            NativeTurnEvent::AssistantMessage { text, .. } => {
                println!("\n{text}");
            }
            NativeTurnEvent::TurnCompleted { model, usage, .. } => {
                let inp = usage.input_tokens.unwrap_or(0);
                let out = usage.output_tokens.unwrap_or(0);
                println!("{}", format!("· {model} ({inp} in / {out} out)").dimmed());
            }
            NativeTurnEvent::Error { message } => {
                eprintln!("{} {message}", "error:".red().bold());
            }
            _ => {}
        });

        let approval_hook = (ctx.approval == Approval::Ask).then(|| {
            let hook: crate::embedded::minimal::ApprovalFn = Arc::new(|cmd: &str| {
                eprint!("Approve shell command `{}`? [y/N] ", cut(cmd, 120));
                let _ = io::stderr().flush();
                let mut answer = String::new();
                if io::stdin().read_line(&mut answer).is_ok() {
                    matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes")
                } else {
                    false
                }
            });
            hook
        });

        let mut policy = MinimalPolicy {
            sandbox_mode: ctx.sandbox_mode.clone(),
            approval: ctx.approval,
            approval_hook,
            no_tools: ctx.opts.no_tools,
            output_schema: output_schema.clone(),
            event_sink: Some(sink),
            inference_policy: ctx.opts.inference_policy.normalized()?,
            toolkit: ctx.opts.toolkit.clone(),
            ..Default::default()
        };
        ctx.opts.limits.apply(&mut policy)?;
        let cloud_ref = client.as_ref().zip(session_id.as_deref());
        match run_native_minimal_turn(MinimalTurnParams {
            root: ctx.root,
            cwd: ctx.cwd,
            prompt: input,
            instructions: ctx.session_learning.and_then(|sl| sl.context.as_deref()),
            routing: &native_routing,
            model: &active_model,
            effort: ctx.effort,
            requested_profile: ctx.harness_profile,
            resume_session_id: current_session_id.as_deref(),
            policy,
            cloud: cloud_ref,
            cancel: None,
            learning: ctx.session_learning,
        })
        .await
        {
            Ok(res) => {
                if res.backend_session_id.is_some() {
                    current_session_id = res.backend_session_id;
                }
                total_tool_calls += res.tool_calls;
                total_usage.merge(res.usage);
            }
            Err(e) => {
                eprintln!("{} {e:#}", "error:".red().bold());
            }
        }
    }

    if let (Some(c), Some(id)) = (&client, &session_id) {
        let outcome = Outcome {
            backend_session: current_session_id.clone(),
            usage: total_usage,
            tool_calls: total_tool_calls,
            ..Default::default()
        };
        let status = if current_session_id.is_some() {
            Status::Paused
        } else {
            Status::Done
        };
        finalize(c, id, &outcome, status, &snapshot, ctx.api, ctx.who, None, ctx.root, None).await;
        report_link(id);
    }
    if let Some(sl) = ctx.session_learning {
        if let Some(note) = sl
            .consolidate_on_session_exit(ctx.learning_engine_hint, ctx.bearer.map(String::from))
            .await
        {
            eprintln!("{note}");
        }
    }
    Ok(())
}
