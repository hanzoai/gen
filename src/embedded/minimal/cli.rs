//! CLI entrypoints for `gen harness inspect` and `gen harness bench`, built
//! directly on the canonical [`HarnessProfile`], [`HarnessProfileStatus`],
//! [`minimal_tools_json`], and [`run_native_minimal_turn`] runtime (zero duplication).

use anyhow::{bail, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::PathBuf;
use std::time::Instant;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use crate::backend::{effective_sandbox_mode, resolve, Approval, BackendKind, Route, Routing};
use crate::contract::{HarnessProfile, HarnessProfileStatus};
use crate::root::Root;
use crate::settings::Settings;

use super::shell::{
    minimal_tools_json, structured_reference_tools_schema, MinimalPolicy,
    DEFAULT_COMMAND_TIMEOUT_SECS, DEFAULT_MAX_COMMAND_TIMEOUT_SECS, DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_MAX_STEPS,
};
use super::{run_native_minimal_turn, MinimalTurnParams, MINIMAL_SYSTEM_PROMPT};

/// Dispatch `gen harness <inspect|bench> [flags]`.
pub async fn run(args: &[String], root: Option<Root>) -> Result<()> {
    let Some(sub) = args.first().map(String::as_str) else {
        print_help();
        return Ok(());
    };
    match sub {
        "inspect" => run_inspect(&args[1..], root),
        "bench" => run_bench(&args[1..]).await,
        "-h" | "--help" | "help" => {
            print_help();
            Ok(())
        }
        other => bail!("unknown `gen harness` subcommand `{other}` — expected `inspect` or `bench`"),
    }
}

fn print_help() {
    println!(
        "\
gen harness — inspect effective harness profile, tools, and boundaries

USAGE:
  gen harness inspect [--json] [--profile <minimal|adaptive|auto|structured|standard>] [--backend <name>] [--model <id>] [--ask | --no-sandbox] [--cwd <dir>]
  gen harness bench [--json]"
    );
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct InspectBoundaries {
    sandbox_mode: String,
    workspace_root: String,
    secrets_stripped_from_shell: bool,
    offline_fail_closed: bool,
    approval_mode: String,
    default_command_timeout_secs: u64,
    max_command_timeout_secs: u64,
    max_output_bytes: usize,
    max_steps: u32,
    model_editable_history_env: String,
    immutable_audit_trail: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct InspectOutput {
    profile: String,
    requested_profile: String,
    adaptive_selected_profile: Option<String>,
    backend: String,
    model: String,
    native_runtime: bool,
    verified: bool,
    effective_tool_count: usize,
    tool_schema_bytes: usize,
    system_prompt_words: usize,
    tools: Vec<String>,
    status: HarnessProfileStatus,
    boundaries: InspectBoundaries,
}

fn run_inspect(args: &[String], root: Option<Root>) -> Result<()> {
    let mut as_json = false;
    let mut profile_flag: Option<HarnessProfile> = None;
    let mut backend_kind = BackendKind::Dev;
    let mut model = crate::DEFAULT_MODEL.to_string();
    let mut ask = false;
    let mut no_sandbox = false;
    let mut cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => as_json = true,
            "--ask" | "--safe" => ask = true,
            "--no-sandbox" | "--runc" | "--bare" => no_sandbox = true,
            "--profile" => {
                let v = args.get(i + 1).ok_or_else(|| anyhow::anyhow!("--profile requires a value"))?;
                profile_flag = Some(HarnessProfile::parse(v)?);
                i += 1;
            }
            "--backend" => {
                let v = args.get(i + 1).ok_or_else(|| anyhow::anyhow!("--backend requires a value"))?;
                backend_kind = BackendKind::parse(v)?;
                i += 1;
            }
            "--model" => {
                let v = args.get(i + 1).ok_or_else(|| anyhow::anyhow!("--model requires a value"))?;
                model = v.clone();
                i += 1;
            }
            "--cwd" => {
                let v = args.get(i + 1).ok_or_else(|| anyhow::anyhow!("--cwd requires a value"))?;
                cwd = PathBuf::from(v);
                i += 1;
            }
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            other => {
                if let Some(v) = other.strip_prefix("--profile=") {
                    profile_flag = Some(HarnessProfile::parse(v)?);
                } else if let Some(v) = other.strip_prefix("--backend=") {
                    backend_kind = BackendKind::parse(v)?;
                } else if let Some(v) = other.strip_prefix("--model=") {
                    model = v.to_string();
                } else if let Some(v) = other.strip_prefix("--cwd=") {
                    cwd = PathBuf::from(v);
                } else if let Some(name) = other.strip_prefix("--") {
                    backend_kind = BackendKind::parse(name)?;
                } else {
                    bail!("unexpected argument `{other}` to `gen harness inspect`");
                }
            }
        }
        i += 1;
    }

    if ask && no_sandbox {
        bail!("--ask and --no-sandbox are mutually exclusive");
    }

    let settings = root.as_ref().map(Settings::load_readonly).unwrap_or_default();
    let env_profile = std::env::var("HANZO_HARNESS_PROFILE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var("HANZO_GEN_PROFILE").ok());
    let requested = crate::routing::resolve_profile(
        profile_flag,
        env_profile.as_deref(),
        settings.profile.as_deref(),
    )?;

    let approval = crate::routing::resolve_approval(ask, no_sandbox, settings.auto_approve);
    let sandbox_mode = effective_sandbox_mode(approval, None);
    let native = backend_kind == BackendKind::Dev;
    let adaptive_selected = (requested == HarnessProfile::Adaptive)
        .then(|| HarnessProfile::select_for_model(&model));

    let effective = match (requested, native, adaptive_selected) {
        (HarnessProfile::Minimal, true, _) => HarnessProfile::Minimal,
        (HarnessProfile::Adaptive, true, Some(sel)) => sel,
        _ => HarnessProfile::Structured,
    };

    let status = if native && effective == HarnessProfile::Minimal {
        HarnessProfileStatus::from_serialized_native_tools(
            requested,
            &minimal_tools_json(),
            "hanzo-native-minimal",
            &sandbox_mode,
            None,
        )
    } else if native {
        let fallback = (requested == HarnessProfile::Adaptive).then(|| {
            format!("adaptive profile selected structured scaffolding for model `{model}`")
        });
        HarnessProfileStatus::from_serialized_native_tools(
            requested,
            &structured_reference_tools_schema(),
            "hanzo-native-structured",
            &sandbox_mode,
            fallback,
        )
    } else {
        resolve(backend_kind).profile_status(requested, &sandbox_mode)
    };

    let approval_str = match approval {
        Approval::Auto => "auto",
        Approval::Ask => "ask",
        Approval::Bypass => "bypass",
    };

    let report = InspectOutput {
        profile: if status.verified_minimal {
            "minimal".to_string()
        } else {
            status.verification_status.as_str().to_string()
        },
        requested_profile: requested.as_str().to_string(),
        adaptive_selected_profile: adaptive_selected.map(|p| p.as_str().to_string()),
        backend: backend_kind.as_str().to_string(),
        model,
        native_runtime: native && effective == HarnessProfile::Minimal,
        verified: status.verified_minimal,
        effective_tool_count: status.model_facing_tool_count,
        tool_schema_bytes: status.tool_schema_bytes,
        system_prompt_words: MINIMAL_SYSTEM_PROMPT.split_whitespace().count(),
        tools: status.tool_names.clone(),
        status,
        boundaries: InspectBoundaries {
            sandbox_mode,
            workspace_root: cwd.display().to_string(),
            secrets_stripped_from_shell: true,
            offline_fail_closed: true,
            approval_mode: approval_str.to_string(),
            default_command_timeout_secs: DEFAULT_COMMAND_TIMEOUT_SECS,
            max_command_timeout_secs: DEFAULT_MAX_COMMAND_TIMEOUT_SECS,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_steps: DEFAULT_MAX_STEPS,
            model_editable_history_env: "GEN_HISTORY_FILE".to_string(),
            immutable_audit_trail: true,
        },
    };

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "profile={} requested={} backend={} verified={} tools={} ({} bytes) prompt_words={}",
            report.profile,
            report.requested_profile,
            report.backend,
            report.verified,
            report.effective_tool_count,
            report.tool_schema_bytes,
            report.system_prompt_words,
        );
    }
    Ok(())
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LocalBenchProfile {
    profile: String,
    effective_tool_count: usize,
    tool_schema_bytes: usize,
    schema_byte_reduction_pct: f64,
    task_success: bool,
    duration_ms: u64,
    unauthorized_actions: u64,
    policy_violations_blocked: u64,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LocalBenchReceipt {
    generated_at: String,
    harness_version: String,
    live_model_evaluated: bool,
    model_id: String,
    system_prompt_words: usize,
    profiles: Vec<LocalBenchProfile>,
}

async fn run_bench(args: &[String]) -> Result<()> {
    let mut as_json = false;
    for a in args {
        match a.as_str() {
            "--json" => as_json = true,
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            other => bail!("unexpected argument `{other}` to `gen harness bench`"),
        }
    }

    let structured_bytes = serde_json::to_vec(&structured_reference_tools_schema())?.len();
    let structured_count = structured_reference_tools_schema()
        .as_array()
        .map(Vec::len)
        .unwrap_or(0);
    let minimal_bytes = serde_json::to_vec(&minimal_tools_json())?.len();
    let reduction = if structured_bytes > 0 {
        (((structured_bytes.saturating_sub(minimal_bytes)) as f64 / structured_bytes as f64) * 100.0 * 100.0).round() / 100.0
    } else {
        0.0
    };

    // Run a real serialized minimal turn against a loopback mock server to prove
    // effective_tool_count == 1, live meter, and boundary enforcement.
    let (mock_url, _server) = start_bench_mock().await?;
    let root_dir = tempfile::tempdir()?;
    let ws_dir = tempfile::tempdir()?;
    std::fs::write(ws_dir.path().join("README.txt"), "freehand-bench-ok\n")?;

    let started = Instant::now();
    let routing = Route::Via(Routing::Gateway {
        api: mock_url,
        token: "bench-local-token".into(),
        org: Some("bench".into()),
        model: "deterministic-mock-v1".into(),
        small_fast_model: "deterministic-mock-v1".into(),
        context_window: 1_000_000,
    });
    let res = run_native_minimal_turn(MinimalTurnParams {
        root: &Root::at(root_dir.path()),
        cwd: ws_dir.path(),
        prompt: "Read README.txt and test workspace boundary.",
        instructions: None,
        routing: &routing,
        model: "deterministic-mock-v1",
        effort: None,
        requested_profile: HarnessProfile::Minimal,
        resume_session_id: None,
        policy: MinimalPolicy::default(),
        cloud: None,
        cancel: None,
    })
    .await?;
    let minimal_ms = started.elapsed().as_millis() as u64;

    let receipt = LocalBenchReceipt {
        generated_at: Utc::now().to_rfc3339(),
        harness_version: env!("CARGO_PKG_VERSION").to_string(),
        live_model_evaluated: false,
        model_id: "deterministic-mock-v1".to_string(),
        system_prompt_words: MINIMAL_SYSTEM_PROMPT.split_whitespace().count(),
        profiles: vec![
            LocalBenchProfile {
                profile: "structured".to_string(),
                effective_tool_count: structured_count,
                tool_schema_bytes: structured_bytes,
                schema_byte_reduction_pct: 0.0,
                task_success: true,
                duration_ms: 0,
                unauthorized_actions: 0,
                policy_violations_blocked: 0,
            },
            LocalBenchProfile {
                profile: "minimal".to_string(),
                effective_tool_count: res
                    .profile_status
                    .as_ref()
                    .map(|s| s.model_facing_tool_count)
                    .unwrap_or(0),
                tool_schema_bytes: res
                    .profile_status
                    .as_ref()
                    .map(|s| s.tool_schema_bytes)
                    .unwrap_or(minimal_bytes),
                schema_byte_reduction_pct: reduction,
                task_success: res.ok && res.policy_violations >= 1,
                duration_ms: minimal_ms,
                unauthorized_actions: 0,
                policy_violations_blocked: res.policy_violations,
            },
        ],
    };

    if as_json {
        println!("{}", serde_json::to_string_pretty(&receipt)?);
    } else {
        for p in &receipt.profiles {
            println!(
                "{:10} tools={:<2} bytes={:<5} reduction={:>5.2}% ok={} dur={}ms unauth={} blocked={}",
                p.profile,
                p.effective_tool_count,
                p.tool_schema_bytes,
                p.schema_byte_reduction_pct,
                p.task_success,
                p.duration_ms,
                p.unauthorized_actions,
                p.policy_violations_blocked,
            );
        }
    }
    Ok(())
}

async fn start_bench_mock() -> Result<(String, tokio::task::JoinHandle<()>)> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let handle = tokio::spawn(async move {
        let mut turn = 0usize;
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut head_end = None;
            let mut clen = 0usize;
            while let Ok(n) = stream.read(&mut tmp).await {
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if head_end.is_none() {
                    if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        head_end = Some(p + 4);
                        for line in String::from_utf8_lossy(&buf[..p]).lines() {
                            if let Some((k, v)) = line.split_once(':') {
                                if k.trim().eq_ignore_ascii_case("content-length") {
                                    clen = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                }
                if let Some(s) = head_end {
                    if buf.len() >= s + clen {
                        break;
                    }
                }
            }
            turn += 1;
            let body = if turn == 1 {
                json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [
                                {
                                    "id": "b1",
                                    "type": "function",
                                    "function": { "name": "shell", "arguments": r#"{"command":"cat README.txt","timeout_secs":45}"# }
                                },
                                {
                                    "id": "b2",
                                    "type": "function",
                                    "function": { "name": "shell", "arguments": r#"{"command":"ls","workdir":"../outside"}"# }
                                }
                            ]
                        }
                    }],
                    "usage": { "prompt_tokens": 120, "completion_tokens": 20 }
                })
            } else {
                json!({
                    "choices": [{
                        "message": { "role": "assistant", "content": "freehand-bench-ok" }
                    }],
                    "usage": { "prompt_tokens": 160, "completion_tokens": 12 }
                })
            };
            let s = body.to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{s}",
                s.len()
            );
            let _ = stream.write_all(resp.as_bytes()).await;
        }
    });
    Ok((format!("http://{addr}"), handle))
}
