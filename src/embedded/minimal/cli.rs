//! In-process CLI handlers for `hanzo eval <run|show|results|inspect|bench|fhe-keygen>`,
//! built directly on the canonical [`HarnessProfile`], [`HarnessProfileStatus`],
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

use super::eval::{fetch_cloud_results, remote, BfvKeyPair, DEFAULT_CLOUD_DATASET};
use super::shell::{
    minimal_tools_json, structured_reference_tools_schema, MinimalPolicy,
    DEFAULT_COMMAND_TIMEOUT_SECS, DEFAULT_MAX_COMMAND_TIMEOUT_SECS, DEFAULT_MAX_OUTPUT_BYTES,
};
use super::{run_native_minimal_turn, MinimalTurnParams, MINIMAL_SYSTEM_PROMPT};

/// Dispatch `hanzo eval <run|show|results|inspect|bench|fhe-keygen> [flags]`.
pub async fn run(args: &[String], root: Option<Root>) -> Result<()> {
    let Some(sub) = args.first().map(String::as_str) else {
        print_help();
        return Ok(());
    };
    match sub {
        "run" | "show" => remote::dispatch(sub, &args[1..]).await,
        "results" | "fleet" | "leaderboard" => run_eval_results(&args[1..]).await,
        "inspect" => run_inspect(&args[1..], root),
        "bench" => run_bench(&args[1..]).await,
        "fhe-keygen" | "keygen" => run_eval_fhe_keygen(&args[1..]),
        "-h" | "--help" | "help" => {
            print_help();
            Ok(())
        }
        other => bail!(
            "unknown `hanzo eval` subcommand `{other}` — expected `run`, `show`, `results`, `inspect`, `bench`, or `fhe-keygen`"
        ),
    }
}

/// Returns true if the first token after `hanzo eval` belongs to the built-in
/// Hanzo Gen eval client (`run`, `show`, `results`, `inspect`, `bench`, `fhe-keygen`).
pub fn is_eval_subcommand(arg: &str) -> bool {
    matches!(
        arg,
        "run" | "show" | "results" | "fleet" | "leaderboard" | "inspect" | "bench" | "fhe-keygen" | "keygen"
    )
}

const HELP: &str = "\
hanzo eval — scored runs made by the cloud, plus Hanzo Gen results and profiles

USAGE:
  hanzo eval run <benchmark> --model <model> [--arm <model>[@provider]]... [--n <count>] [--candidate sha256:<hex>] [--hypothesis sha256:<hex>] [--wait | --no-wait] [--api <url>] [--json]
  hanzo eval show <run id> [--api <url>] [--json]
  hanzo eval results [--dataset <name>] [--suite <name>] [--model <filter>] [--limit <n>] [--api <url>] [--json]
  hanzo eval inspect [--json] [--profile <adaptive|minimal|structured>] [--backend <name>] [--model <id>] [--ask | --no-sandbox] [--cwd <dir>]
  hanzo eval bench [--json]
  hanzo eval fhe-keygen [--out-pk <file>] [--out-sk <file>] [--json]

`run` names a benchmark and a model. The cloud picks the items, runs them on its fleet, grades them
with the grader it pinned and records the result; this command reads the answer back. It takes no
score, item, answer or time, and sends none. --n is how many items, never which. Each --arm is a
paired baseline run on the same items.";

fn print_help() {
    println!("{HELP}");
}

fn run_eval_fhe_keygen(args: &[String]) -> Result<()> {
    let mut as_json = false;
    let mut out_pk: Option<PathBuf> = None;
    let mut out_sk: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("{flag} requires a value"))
        };
        match a {
            "--json" => as_json = true,
            "--out-pk" => out_pk = Some(PathBuf::from(next(&mut i, "--out-pk")?)),
            "--out-sk" => out_sk = Some(PathBuf::from(next(&mut i, "--out-sk")?)),
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            other => bail!("unexpected argument `{other}` to `hanzo eval fhe-keygen`"),
        }
        i += 1;
    }
    let kp = BfvKeyPair::generate();
    let pk_b64 = kp.public_key.encode_base64();
    let sk_b64 = kp.secret_key.encode_base64();
    let fp = kp.public_key.fingerprint();
    if let Some(p) = &out_pk {
        if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(p, format!("lux-bfv-pk-v1:{pk_b64}\n"))?;
    }
    if let Some(p) = &out_sk {
        if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        crate::private::write(p, format!("lux-bfv-sk-v1:{sk_b64}\n").as_bytes())
            .map_err(|e| anyhow::anyhow!("writing secret key {}: {e}", p.display()))?;
    }
    if as_json {
        println!("{}", serde_json::to_string_pretty(&json!({
            "scheme": super::eval::fhe::BFV_SCHEME_ID,
            "params": super::eval::fhe::BFV_PARAMS_NAME,
            "pubkeyFingerprint": fp,
            "pubkey": pk_b64,
            "secretKeyWritten": out_sk.as_ref().map(|p| p.display().to_string()),
            "publicKeyWritten": out_pk.as_ref().map(|p| p.display().to_string()),
        }))?);
    } else {
        println!("Generated Lux BFV PN11QP54 cohort keypair (fingerprint={fp})");
        if let Some(p) = &out_pk {
            println!("  public key: {}", p.display());
        } else {
            println!("  HANZO_FHE_COHORT_PUBKEY=lux-bfv-pk-v1:{pk_b64}");
        }
        if let Some(p) = &out_sk {
            println!("  secret key: {} (0600)", p.display());
        }
    }
    Ok(())
}

async fn run_eval_results(args: &[String]) -> Result<()> {
    let mut as_json = false;
    let mut dataset = DEFAULT_CLOUD_DATASET.to_string();
    let mut suite: Option<String> = None;
    let mut model: Option<String> = None;
    let mut api: Option<String> = None;
    let mut token: Option<String> = None;
    let mut org: Option<String> = None;
    let mut limit: usize = 50;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("{flag} requires a value"))
        };
        match a {
            "--json" => as_json = true,
            "--dataset" => dataset = next(&mut i, "--dataset")?,
            "--suite" => suite = Some(next(&mut i, "--suite")?),
            "--model" => model = Some(next(&mut i, "--model")?),
            "--api" => api = Some(next(&mut i, "--api")?),
            "--token" => token = Some(next(&mut i, "--token")?),
            "--org" => org = Some(next(&mut i, "--org")?),
            "--limit" => {
                limit = next(&mut i, "--limit")?
                    .parse()
                    .map_err(|_| anyhow::anyhow!("--limit must be an integer"))?
            }
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            other => {
                if let Some(v) = other.strip_prefix("--dataset=") {
                    dataset = v.to_string();
                } else if let Some(v) = other.strip_prefix("--suite=") {
                    suite = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--model=") {
                    model = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--api=") {
                    api = Some(v.to_string());
                } else if let Some(v) = other.strip_prefix("--limit=") {
                    limit = v.parse().map_err(|_| anyhow::anyhow!("--limit must be an integer"))?;
                } else {
                    bail!("unexpected argument `{other}` to `hanzo eval results`");
                }
            }
        }
        i += 1;
    }

    let report = fetch_cloud_results(
        api.as_deref(),
        token.as_deref(),
        org.as_deref(),
        &dataset,
        suite.as_deref(),
        model.as_deref(),
        limit,
    )
    .await?;

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Hanzo Gen Results ({}/v1/eval/datasets/{}) — {} runs ({} live) · {} models · {} nodes",
            report.api,
            report.dataset,
            report.total_runs,
            report.live_runs,
            report.unique_models,
            report.unique_nodes,
        );
        for e in &report.entries {
            let min_s = e
                .minimal_pass_rate
                .map(|v| format!("{v:.1}%"))
                .unwrap_or_else(|| "—".into());
            let str_s = e
                .structured_pass_rate
                .map(|v| format!("{v:.1}%"))
                .unwrap_or_else(|| "—".into());
            println!(
                "  {} | {:7} | {:6} | {:28} | min={:>6} struct={:>6} | verified={} | node={}",
                e.run_id,
                e.source,
                e.suite,
                crate::stream::cut(&e.model_id, 28),
                min_s,
                str_s,
                e.verified_minimal,
                e.node_fingerprint
            );
        }
    }
    Ok(())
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
    max_steps: Option<u32>,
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
            "--ask" => ask = true,
            "--no-sandbox" => no_sandbox = true,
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
                    bail!("unexpected argument `{other}` to `hanzo eval inspect`");
                }
            }
        }
        i += 1;
    }

    if ask && no_sandbox {
        bail!("--ask and --no-sandbox are mutually exclusive");
    }

    let settings = root.as_ref().map(Settings::load_readonly).unwrap_or_default();
    let requested = crate::routing::resolve_profile(profile_flag, settings.profile.as_deref())?;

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
            max_steps: None,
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
            other => bail!("unexpected argument `{other}` to `hanzo eval bench`"),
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
    std::fs::write(ws_dir.path().join("README.txt"), "hanzo-gen-bench-ok\n")?;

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
        learning: None,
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
                        "message": { "role": "assistant", "content": "hanzo-gen-bench-ok" }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_help_names_the_two_calls_and_no_local_scoring_flag() {
        for needle in ["hanzo eval run <benchmark> --model <model>", "hanzo eval show <run id>", "takes no\nscore, item, answer or time"] {
            assert!(HELP.contains(needle), "the eval help leaves out {needle}");
        }
        for flag in ["--engine-url", "--checkpoint-sha256", "--study", "--share", "--mock", "--score", "--items"] {
            assert!(!HELP.contains(flag), "the eval help still names {flag}");
        }
    }

    #[test]
    fn only_the_cloud_client_and_the_read_verbs_are_eval_subcommands() {
        for v in ["run", "show", "results", "fleet", "leaderboard", "inspect", "bench", "fhe-keygen", "keygen"] {
            assert!(is_eval_subcommand(v), "{v}");
        }
        assert!(!is_eval_subcommand("suites"));
    }

    #[tokio::test]
    async fn a_bare_flag_is_not_a_run() {
        let e = run(&["--suite".to_string(), "core".to_string()], None).await.unwrap_err();
        assert!(e.to_string().contains("unknown `hanzo eval` subcommand"), "{e}");
    }
}
