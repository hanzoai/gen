//! Native in-process Hanzo Gen session runner (headless, and the terminal interface over the
//! app server) and shared native route resolution used by `gen`, `gen exec`, and
//! `gen app-server`.

use anyhow::{anyhow, bail, Result};
use colored::*;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use crate::backend::{Approval, BackendKind, McpAttach, Mode, Route, Routing};
use crate::context::Snapshot;
use crate::contract::HarnessProfile;
use crate::embedded::minimal::{
    load_output_schema, new_session_id, run_native_minimal_turn, EventSink, MinimalPolicy,
    MinimalTurnParams, NativeTurnEvent, SessionStore,
};
use crate::app_server::{socket, AppServerConfig, CloudLink, Session, SharedLearning, Tally};
use crate::event::{Kind, Status};
use crate::host::{Account, Host, Profile};
use crate::learning::SessionLearning;
use crate::lifecycle::{finalize, register_session};
use crate::reasoning::ReasoningEffort;
use crate::render::{report_link, session_title};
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
    pub mcp: Option<&'a McpAttach>,
    pub effort: Option<ReasoningEffort>,
    pub harness_profile: HarnessProfile,
    pub approval: Approval,
    pub sandbox_mode: String,
    pub session_learning: Option<Arc<SessionLearning>>,
    pub learning_engine_hint: Option<&'a str>,
    pub defer_learning: bool,
}

/// Parts of the interface that Gen has no engine for.
const UNANSWERED: [&str; 4] = ["apps", "goals", "guardian_approval", "plugins"];

/// Where the loopback socket's token is named for `dev`, on Windows.
const TOKEN_ENV: &str = "HANZO_APP_SERVER_TOKEN";

/// Maximum time allowed for the fast local `dev --help` / `--version` pre-flight probes.
const DEV_PROBE_TIMEOUT: Duration = Duration::from_secs(2);

/// Inspect `dev --help` output for `--remote` support.
///
/// Returns `Some(true)` when `--remote` is advertised, `Some(false)` when the
/// output is recognized CLI help text that omits `--remote`, and `None` when
/// the output is not recognizable help text (e.g. a minimal test stub).
pub(crate) fn dev_help_supports_remote(help: &str) -> Option<bool> {
    if help
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | '[' | ']' | '(' | ')' | '='))
        .any(|tok| tok == "--remote")
    {
        return Some(true);
    }
    let lower = help.to_ascii_lowercase();
    let looks_like_help = lower.contains("usage:")
        || lower.contains("options:")
        || lower.contains("flags:")
        || lower.contains("arguments:");
    looks_like_help.then_some(false)
}

fn format_dev_incompatible_error(dev: &Path, version: Option<&str>) -> anyhow::Error {
    let path = dev.display();
    match version.map(str::trim).filter(|v| !v.is_empty()) {
        Some(ver) => anyhow!(
            "the installed `dev` at {path} ({ver}) does not support `--remote` \
             (required by this version of `hanzo`) — run `hanzo upgrade dev` to update it"
        ),
        None => anyhow!(
            "the installed `dev` at {path} does not support `--remote` \
             (required by this version of `hanzo`) — run `hanzo upgrade dev` to update it"
        ),
    }
}

fn format_dev_arg_mismatch_error(dev: &Path, version: Option<&str>) -> anyhow::Error {
    let path = dev.display();
    match version.map(str::trim).filter(|v| !v.is_empty()) {
        Some(ver) => anyhow!(
            "the installed `dev` at {path} ({ver}) rejected the arguments it was started with \
             (exit 2) — run `hanzo upgrade dev` to update it"
        ),
        None => anyhow!(
            "the installed `dev` at {path} rejected the arguments it was started with \
             (exit 2) — run `hanzo upgrade dev` to update it"
        ),
    }
}

async fn probe_dev_version(dev: &Path) -> Option<String> {
    let dev_path = dev.to_string_lossy().into_owned();
    tokio::task::spawn_blocking(move || crate::exe::version(&dev_path, DEV_PROBE_TIMEOUT))
        .await
        .ok()
        .flatten()
}

/// Fast local pre-flight check verifying the installed `dev` binary supports
/// `--remote` before registering a cloud session or binding the app server.
///
/// Returns `Ok(true)` when `dev --help` explicitly confirmed `--remote` support,
/// `Ok(false)` when the probe could not determine support (e.g. non-help stub or
/// probe timeout), and `Err(...)` when recognizable CLI help omits `--remote`.
pub(crate) async fn check_dev_remote_compat(dev: &Path) -> Result<bool> {
    let mut cmd = crate::exe::tokio_command(dev);
    cmd.arg("--help")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    if let Some(parent) = dev.parent() {
        cmd.current_dir(parent);
    }
    let output = match tokio::time::timeout(DEV_PROBE_TIMEOUT, cmd.output()).await {
        Ok(Ok(out)) => out,
        _ => return Ok(false),
    };
    if !output.status.success() {
        return Ok(false);
    }
    let mut combined = String::from_utf8_lossy(&output.stdout).into_owned();
    if !output.stderr.is_empty() {
        combined.push('\n');
        combined.push_str(&String::from_utf8_lossy(&output.stderr));
    }
    match dev_help_supports_remote(&combined) {
        Some(true) => Ok(true),
        Some(false) => {
            let ver = probe_dev_version(dev).await;
            Err(format_dev_incompatible_error(dev, ver.as_deref()))
        }
        None => Ok(false),
    }
}

/// Run the default native in-process Hanzo Gen session (headless OR in the terminal interface).
pub(crate) async fn run_native_session(ctx: NativeRunContext<'_>) -> Result<()> {
    run_native_session_with_timing(ctx, crate::REGISTER_WITHIN, crate::REGISTER_WAIT).await
}

pub(crate) async fn run_native_session_with_timing(
    ctx: NativeRunContext<'_>,
    register_within: Duration,
    register_wait: Duration,
) -> Result<()> {
    // Found and checked before anything is registered: a session with no compatible
    // interface never wastes time registering a cloud session.
    let dev = match ctx.mode {
        Mode::Headless => None,
        _ => {
            let path = crate::exe::beside(ctx.root, "dev").ok_or_else(|| {
                anyhow!("the terminal interface `dev` is not installed — `hanzo upgrade dev` installs it")
            })?;
            let remote_confirmed = check_dev_remote_compat(&path).await?;
            Some((path, remote_confirmed))
        }
    };
    let output_schema = match ctx.opts.output_schema.as_deref() {
        Some(path) => Some(load_output_schema(path)?),
        None => None,
    };

    let active_org = ctx
        .profile
        .org
        .as_deref()
        .or_else(|| ctx.identity.map(|a| a.owner.as_str()));
    let (native_routing, active_model) = resolve_native_route(
        ctx.routing.clone(),
        ctx.api,
        ctx.profile.local,
        active_org,
        ctx.opts.model.as_deref(),
        ctx.settings,
        None,
    )?;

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

    if let Some((dev, remote_confirmed)) = dev {
        return run_terminal_with_timing(
            ctx,
            dev,
            remote_confirmed,
            Start {
                route: native_routing,
                model: active_model,
                output_schema,
                client,
            },
            register_within,
            register_wait,
        )
        .await;
    }

    let snapshot = Snapshot::capture_async(
        ctx.root,
        ctx.cwd,
        "native",
        Some(env!("CARGO_PKG_VERSION").to_string()),
    )
    .await;
    let session_id = if let Some(c) = client.as_ref() {
        let title = session_title(ctx.opts);
        let (id, forked_from) = register_session(
            c,
            &snapshot,
            &title,
            ctx.resume_from,
            register_within,
            register_wait,
        )
        .await?;
        let _ = c
            .event(&id, Kind::Status, snapshot.context_payload(forked_from.as_deref()))
            .await;
        if let Some(st) = ctx.session_learning.as_ref().and_then(|sl| sl.status.as_ref()) {
            let _ = c.project_learning_event(&id, st).await;
        }
        Some(id)
    } else {
        None
    };

    {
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
            NativeTurnEvent::Retry { attempt: 1, message } => eprintln!("{message}"),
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
            instructions: ctx.session_learning.as_ref().and_then(|sl| sl.context.as_deref()),
            routing: &native_routing,
            model: &active_model,
            effort: ctx.effort,
            requested_profile: ctx.harness_profile,
            resume_session_id: ctx.resume_handle,
            policy,
            cloud: cloud_ref,
            cancel: None,
            learning: ctx.session_learning.as_deref(),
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
                if let Some(sl) = &ctx.session_learning {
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
                Ok(())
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
                Err(e)
            }
        }
    }

}

/// What an interactive session settled before the interface starts.
struct Start {
    route: Route,
    model: String,
    output_schema: Option<serde_json::Value>,
    client: Option<SessionClient>,
}

/// The thread a resumed session continues. The interface names threads by UUID, so an engine
/// session named otherwise is copied to a thread that is.
fn thread_of(root: &Root, handle: &str) -> Result<String> {
    if handle.len() == 36 && handle.chars().all(|c| c.is_ascii_hexdigit() || c == '-') {
        return Ok(handle.to_string());
    }
    let Some(mut context) = SessionStore::open(root, handle)?.load_context()? else {
        bail!("cannot resume session '{handle}': working_context.json not found");
    };
    context.session_id = new_session_id();
    SessionStore::open(root, &context.session_id)?.save_context(&context)?;
    Ok(context.session_id)
}

/// Serve this session on a private socket and run `dev`, the terminal interface, against it on
/// the person's terminal.
async fn run_terminal_with_timing(
    ctx: NativeRunContext<'_>,
    dev: PathBuf,
    remote_confirmed: bool,
    start: Start,
    register_within: Duration,
    register_wait: Duration,
) -> Result<()> {
    let Start { route, model, output_schema, client } = start;
    let resume = ctx.resume_handle.map(|h| thread_of(ctx.root, h)).transpose()?;
    let mut policy = MinimalPolicy {
        no_tools: ctx.opts.no_tools,
        output_schema,
        inference_policy: ctx.opts.inference_policy.normalized()?,
        toolkit: ctx.opts.toolkit.clone(),
        ..Default::default()
    };
    ctx.opts.limits.apply(&mut policy)?;
    let gateway_env = match &route {
        Route::Via(Routing::Gateway { api, token, org, .. }) => {
            Some((api.clone(), token.clone(), org.clone()))
        }
        _ => None,
    };

    let should_probe_learning = ctx.defer_learning
        && (ctx.opts.learn || ctx.cwd.join(crate::learning::PROJECT_TOML_REL).is_file());
    let (shared_learning, learning_task) = if should_probe_learning {
        let slot = SharedLearning::empty();
        let bg_slot = slot.clone();
        let bg_cwd = ctx.cwd.to_path_buf();
        let cli_learn = ctx.opts.learn;
        let local = ctx.profile.local;
        let bg_api = ctx.api.to_string();
        let bg_bearer = ctx.bearer.map(str::to_string);
        let handle = tokio::spawn(async move {
            let activated = tokio::task::spawn_blocking(move || {
                SessionLearning::activate(&bg_cwd, cli_learn, None)
            })
            .await
            .ok()
            .flatten();
            let Some(mut sl) = activated else {
                return;
            };
            bg_slot.set(Arc::new(sl.clone()));
            let hint = crate::learning::resolve_engine_url(None, sl.project.policy())
                .or_else(|| local.then_some(bg_api));
            let _ = sl.auto_restore_quiet(hint.as_deref(), bg_bearer).await;
            bg_slot.set(Arc::new(sl));
        });
        (Some(slot), Some(handle))
    } else {
        (
            ctx.session_learning.clone().map(SharedLearning::ready),
            None,
        )
    };

    // Interactive TUI sessions always link asynchronously off the boot path so
    // transient cloud stalls never lock out local dev (even when a launcher sets
    // `opts.link = true` by default). Headless runs remain fail-closed above.
    let link_policy = crate::resolve_link_policy(ctx.mode, ctx.do_link);
    let bg_snapshot: Arc<tokio::sync::OnceCell<Snapshot>> = Arc::new(tokio::sync::OnceCell::new());
    let bg_link_err: Arc<tokio::sync::OnceCell<String>> = Arc::new(tokio::sync::OnceCell::new());
    let (cloud_link, link_task) = match (&client, link_policy) {
        (Some(c), crate::LinkPolicy::ImplicitInteractive) => {
            let link = CloudLink::new(c.clone());
            let bg_client = c.clone();
            let bg_link = link.clone();
            let bg_snapshot_tx = bg_snapshot.clone();
            let bg_err_tx = bg_link_err.clone();
            let bg_root = ctx.root.clone();
            let bg_cwd = ctx.cwd.to_path_buf();
            let title = session_title(ctx.opts);
            let resume_from = ctx.resume_from.map(str::to_string);
            let bg_learning = shared_learning.clone();
            let handle = tokio::spawn(async move {
                let snapshot = Snapshot::capture_async(
                    &bg_root,
                    &bg_cwd,
                    "native",
                    Some(env!("CARGO_PKG_VERSION").to_string()),
                )
                .await;
                let _ = bg_snapshot_tx.set(snapshot.clone());
                match register_session(
                    &bg_client,
                    &snapshot,
                    &title,
                    resume_from.as_deref(),
                    register_within,
                    register_wait,
                )
                .await
                {
                    Ok((id, forked_from)) => {
                        bg_link.set(id.clone());
                        let _ = bg_client
                            .event(&id, Kind::Status, snapshot.context_payload(forked_from.as_deref()))
                            .await;
                        if let Some(st) = bg_learning
                            .as_ref()
                            .and_then(SharedLearning::get)
                            .and_then(|sl| sl.status.clone())
                        {
                            let _ = bg_client.project_learning_event(&id, &st).await;
                        }
                        Some((id, snapshot))
                    }
                    Err(e) => {
                        let msg = format!("{e:#}");
                        tracing::warn!("background cloud session registration failed: {msg}");
                        let _ = bg_err_tx.set(msg);
                        None
                    }
                }
            });
            (Some(link), Some(handle))
        }
        _ => (None, None),
    };

    let tally = Arc::new(Mutex::new(Tally::default()));
    let server = socket::listen(
        AppServerConfig {
            default_cwd: ctx.cwd.to_path_buf(),
            default_model: Some(model.clone()),
            brand: ctx.opts.brand.clone(),
            session: Some(Session {
                route,
                model: model.clone(),
                effort: ctx.effort,
                approval: ctx.approval,
                sandbox: ctx.sandbox_mode.clone(),
                policy,
                profile: ctx.harness_profile,
                cloud: cloud_link.clone(),
                learning: shared_learning.clone(),
                tally: tally.clone(),
            }),
            ..Default::default()
        },
        ctx.root.clone(),
        ctx.host.clone(),
    )
    .await?;

    let mut command = tokio::process::Command::from(crate::exe::command(&dev));
    command.current_dir(ctx.cwd).args(["--remote", &server.address]);
    if let Some((api, token, org)) = gateway_env {
        crate::dev::apply_gateway_mcp_env(
            &mut command,
            &api,
            &token,
            org.as_deref(),
            crate::dev::inherited_hanzo_api_key().as_deref(),
        );
    }
    if let Some(token) = &server.token {
        command.env(TOKEN_ENV, token).args(["--remote-auth-token-env", TOKEN_ENV]);
    }
    if !ctx.opts.no_tools {
        if let Some(mcp) = ctx.mcp {
            command.args(crate::dev::hanzo_mcp_args(mcp, true));
        }
    }
    command.arg("-C").arg(ctx.cwd).args(["-m", &model]);
    command.args(["-a", if ctx.approval == Approval::Ask { "on-request" } else { "never" }]);
    command.args([
        "-s",
        match ctx.sandbox_mode.as_str() {
            "read-only" => "read-only",
            "danger-full-access" => "danger-full-access",
            _ => "workspace-write",
        },
    ]);
    if let Some(effort) = ctx.effort.and_then(ReasoningEffort::codex_wire) {
        command.args(["-c", &format!("model_reasoning_effort=\"{effort}\"")]);
    }
    // The interface lists no command this server does not answer.
    for feature in UNANSWERED {
        command.args(["-c", &format!("features.{feature}=false")]);
    }
    if let Some(thread) = &resume {
        command.args(["resume", thread]);
    }
    let ran = command.status().await;
    drop(server);

    if let Some(handle) = learning_task {
        if !handle.is_finished() {
            handle.abort();
        }
    }

    let resolved = if let Some(handle) = link_task {
        if handle.is_finished() {
            handle.await.ok().flatten()
        } else {
            handle.abort();
            cloud_link
                .as_ref()
                .and_then(|l| l.session_id().map(str::to_string))
                .zip(bg_snapshot.get().cloned())
        }
    } else {
        None
    };
    if resolved.is_none() {
        if let Some(err) = bg_link_err.get() {
            crate::warn(&format!(
                "cloud session link unavailable ({err}); continued locally — pass --no-link to skip cloud linking"
            ));
        }
    }

    let tally = tally.lock().unwrap_or_else(PoisonError::into_inner).clone();
    if let (Some(c), Some((id, snapshot))) = (&client, resolved) {
        let status = if tally.thread.is_some() { Status::Paused } else { Status::Done };
        let outcome = Outcome {
            backend_session: tally.thread.or(resume),
            usage: tally.usage,
            tool_calls: tally.tool_calls,
            ..Default::default()
        };
        if tokio::time::timeout(
            Duration::from_secs(3),
            finalize(
                c,
                &id,
                &outcome,
                status,
                &snapshot,
                ctx.api,
                ctx.who,
                None,
                ctx.root,
                None,
            ),
        )
        .await
        .is_err()
        {
            tracing::warn!("cloud session finalize timed out for {id}");
        }
        report_link(&id);
    }
    if let Some(sl) = shared_learning.as_ref().and_then(SharedLearning::get) {
        let hint = ctx.learning_engine_hint.map(str::to_string).or_else(|| {
            crate::learning::resolve_engine_url(None, sl.project.policy())
                .or_else(|| ctx.profile.local.then(|| ctx.api.to_string()))
        });
        if let Some(note) = sl
            .consolidate_on_session_exit(hint.as_deref(), ctx.bearer.map(String::from))
            .await
        {
            eprintln!("{note}");
        }
    }
    let status = ran.map_err(|e| anyhow!("running `dev`: {e}"))?;
    match status.code() {
        Some(0) => Ok(()),
        // An older or mismatched `dev` refuses the arguments it was started with.
        Some(2) => {
            let ver = probe_dev_version(&dev).await;
            if remote_confirmed {
                Err(format_dev_arg_mismatch_error(&dev, ver.as_deref()))
            } else {
                Err(format_dev_incompatible_error(&dev, ver.as_deref()))
            }
        }
        _ => bail!("`dev` ended with {status}"),
    }
}

#[cfg(test)]
#[path = "native_repl_tests.rs"]
mod tests;
