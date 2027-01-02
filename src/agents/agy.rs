//! Antigravity's CLI (`agy`). It keeps its own Google login, reads global MCP
//! servers from `~/.gemini/config/mcp_config.json` (provisioned before launch
//! by [`ensure_mcp_config`]), and takes no per-run MCP flag.

use std::path::Path;

use anyhow::Result;
use serde_json::{json, Value};

use super::{inside, Agent, Reader, Run, Toolset, Upgrade};
use crate::event::{Mapped, Usage};
use crate::root::Root;

pub const AGENT: Agent = Agent {
    name: "agy",
    aliases: &["antigravity"],
    title: "Antigravity",
    programs: &["agy"],
    upgrade: Upgrade::Own(&["update"]),
    routable: false,
    toolset: Toolset::Never,
    build,
    read,
};

fn build(r: &mut Run) -> Result<()> {
    if r.auto() && !r.has_passthrough_flag("--dangerously-skip-permissions") {
        r.arg("--dangerously-skip-permissions");
    }
    if let Some(model) = r
        .model()
        .filter(|m| !crate::catalog::is_hanzo_gateway_model(m))
    {
        if !r.has_passthrough_flag("--model") {
            r.args(["--model", model]);
        }
    }
    if let Some(effort) = r.effort().and_then(crate::reasoning::ReasoningEffort::agy_wire) {
        if !r.has_passthrough_flag("--effort") {
            r.args(["--effort", effort]);
        }
    }
    if let Some(sid) = r.resume() {
        if !r.has_passthrough_flag("--conversation")
            && !r.has_passthrough_flag("--resume")
            && !r.has_passthrough_flag("-r")
        {
            r.args(["--conversation", sid]);
        }
    }
    if r.headless() {
        if r.structured() && !r.has_passthrough_flag("--output-format") {
            r.args(["--output-format", "stream-json"]);
        }
        let task = r.task();
        r.arg("--print").arg(task);
    }
    Ok(())
}

/// `--output-format stream-json`: one `step_update` per change of a step, the
/// reply as `text_delta` pieces until its step is `DONE`, then one `result`.
fn read(r: &mut Reader, line: &str) -> Vec<Mapped> {
    let Ok(v) = serde_json::from_str::<Value>(line.trim()) else {
        return Vec::new();
    };
    match v["event"].as_str() {
        Some("step_update") => {
            let s = &v["step_update"];
            let done = s["state"] == "DONE";
            let id = s["step_index"].as_u64().map(|i| i.to_string());
            match s["step_type"].as_str() {
                Some("agent_response") => {
                    if let Some(t) = s["text_delta"].as_str() {
                        r.delta(t);
                    }
                    if done { r.flush().into_iter().collect() } else { Vec::new() }
                }
                Some("tool") => {
                    let name = s["tool_name"].as_str().unwrap_or("tool");
                    let info = &s["tool_info"];
                    if done {
                        vec![Mapped::tool_result(id.as_deref(), info["output"].as_str().unwrap_or_default().to_string(), false)]
                    } else {
                        vec![Mapped::tool_call(name, info["parameters"].clone(), id.as_deref())]
                    }
                }
                _ => Vec::new(),
            }
        }
        Some("result") => {
            let res = &v["result"];
            let u = &res["usage"];
            let mut out: Vec<Mapped> = r.flush().into_iter().collect();
            // Cache is counted apart from input.
            out.push(Mapped::Usage(Usage {
                input_tokens: inside(u["input_tokens"].as_u64(), u["cache_read_tokens"].as_u64(), None),
                output_tokens: u["output_tokens"].as_u64(),
                cache_read_tokens: u["cache_read_tokens"].as_u64(),
                num_turns: res["num_turns"].as_u64(),
                duration_ms: res["duration_seconds"].as_f64().map(|s| (s * 1000.0) as u64),
                ..Default::default()
            }));
            out.push(Mapped::Terminal { ok: res["status"] == "SUCCESS", summary: res["response"].as_str().map(|s| s.trim().to_string()) });
            out
        }
        _ => Vec::new(),
    }
}

/// Ensure Antigravity's global MCP config (`~/.gemini/config/mcp_config.json`)
/// registers `hanzo-mcp` over stdio and carries the active `HANZO_ORG` without
/// overwriting user-configured servers or custom env keys. Best-effort; never
/// writes tokens/secrets to disk and leaves malformed user JSON untouched.
pub(crate) fn ensure_mcp_config(root: &Root, mcp_bin: &Path, org: Option<&str>) {
    let path = root.home().join(".gemini").join("config").join("mcp_config.json");
    let mut doc = match std::fs::read_to_string(&path) {
        Ok(raw) => match serde_json::from_str::<Value>(&raw) {
            Ok(Value::Object(map)) => Value::Object(map),
            _ => return,
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => json!({}),
        Err(_) => return,
    };
    let Some(root_obj) = doc.as_object_mut() else {
        return;
    };
    let servers = root_obj.entry("mcpServers").or_insert_with(|| json!({}));
    let Some(servers_obj) = servers.as_object_mut() else {
        return;
    };

    let clean_org = org.map(str::trim).filter(|s| !s.is_empty());
    let mut changed = false;

    if !servers_obj.contains_key("hanzo") {
        let mut env = serde_json::Map::new();
        if let Some(o) = clean_org {
            env.insert("HANZO_ORG".into(), Value::String(o.to_string()));
        }
        servers_obj.insert(
            "hanzo".into(),
            json!({
                "command": mcp_bin.display().to_string(),
                "args": ["--transport", "stdio"],
                "env": Value::Object(env),
            }),
        );
        changed = true;
    } else if let (Some(o), Some(hanzo_obj)) = (
        clean_org,
        servers_obj.get_mut("hanzo").and_then(Value::as_object_mut),
    ) {
        let env_val = hanzo_obj.entry("env").or_insert_with(|| json!({}));
        if let Some(env_obj) = env_val.as_object_mut() {
            if env_obj.get("HANZO_ORG").and_then(Value::as_str) != Some(o) {
                env_obj.insert("HANZO_ORG".into(), Value::String(o.to_string()));
                changed = true;
            }
        }
    }

    if !changed {
        return;
    }
    if let Some(parent) = path.parent() {
        if std::fs::create_dir_all(parent).is_err() {
            return;
        }
    }
    if let Ok(body) = serde_json::to_string_pretty(&doc) {
        let _ = crate::private::write(&path, format!("{body}\n").as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::super::test::*;
    use crate::backend::{Approval, Mode, Route};
    use crate::reasoning::ReasoningEffort;

    #[test]
    fn agy_takes_its_task_by_print() {
        assert_eq!(argv(&build("agy", &spec(Mode::Headless, Route::Inherit))), ["--dangerously-skip-permissions", "--print", "fix the test"]);
    }

    #[test]
    fn agy_never_forwards_gateway_default_model_without_explicit_override() {
        let l = build("agy", &spec(Mode::Headless, gateway()));
        assert_eq!(argv(&l), ["--dangerously-skip-permissions", "--print", "fix the test"]);

        let mut blank = spec(Mode::Headless, gateway());
        blank.model = Some("   ".into());
        assert_eq!(argv(&build("agy", &blank)), ["--dangerously-skip-permissions", "--print", "fix the test"]);

        // Even if a caller populates Spec::model with a Hanzo gateway model,
        // agy never forwards it; valid own-account models pass through.
        let agy_kind = crate::backend::BackendKind::parse("agy").unwrap();
        for blocked in ["enso-auto", "zen5-coder", "zen7-coder", "hanzo/zen7", "default"] {
            assert_eq!(agy_kind.explicit_model(Some(blocked)), None, "{blocked}");
            let mut direct = spec(Mode::Headless, Route::Inherit);
            direct.model = Some(blocked.into());
            assert_eq!(
                argv(&build("agy", &direct)),
                ["--dangerously-skip-permissions", "--print", "fix the test"],
                "gateway model `{blocked}` must not reach agy --model"
            );
        }
        for allowed in ["gemini-neon", "claude-opus-4-6"] {
            assert_eq!(agy_kind.explicit_model(Some(allowed)).as_deref(), Some(allowed), "{allowed}");
            let mut direct = spec(Mode::Headless, Route::Inherit);
            direct.model = Some(allowed.into());
            assert_eq!(
                argv(&build("agy", &direct)),
                ["--dangerously-skip-permissions", "--model", allowed, "--print", "fix the test"],
                "valid own-account model `{allowed}` should reach agy --model"
            );
        }
    }

    #[test]
    fn agy_forwards_explicit_model_effort_and_structured_flags() {
        let mut s = spec(Mode::Headless, Route::Inherit);
        s.model = Some("gemini-3-pro".into());
        s.effort = Some(ReasoningEffort::XHigh);
        s.structured = true;
        assert_eq!(
            argv(&build("agy", &s)),
            [
                "--dangerously-skip-permissions",
                "--model",
                "gemini-3-pro",
                "--effort",
                "xhigh",
                "--output-format",
                "stream-json",
                "--print",
                "fix the test",
            ]
        );

        // Auto effort is omitted; Off maps to none; Minimal maps to low.
        for (eff, want) in [
            (ReasoningEffort::Auto, None),
            (ReasoningEffort::Off, Some("none")),
            (ReasoningEffort::Minimal, Some("low")),
            (ReasoningEffort::Low, Some("low")),
            (ReasoningEffort::Medium, Some("medium")),
            (ReasoningEffort::High, Some("high")),
            (ReasoningEffort::XHigh, Some("xhigh")),
            (ReasoningEffort::Max, Some("max")),
        ] {
            let mut e = spec(Mode::Interactive, Route::Inherit);
            e.approval = Approval::Ask;
            e.effort = Some(eff);
            let args = argv(&build("agy", &e));
            match want {
                Some(w) => assert_eq!(args, vec!["--effort", w], "{eff:?}"),
                None => assert!(args.is_empty(), "{eff:?}: {args:?}"),
            }
        }
    }

    #[test]
    fn agy_respects_passthrough_without_duplicating_flags() {
        let mut s = spec(Mode::Headless, Route::Inherit);
        s.model = Some("from-cli".into());
        s.effort = Some(ReasoningEffort::High);
        s.structured = true;
        s.passthrough = vec![
            "--dangerously-skip-permissions".into(),
            "--model=from-passthrough".into(),
            "--effort".into(),
            "low".into(),
            "--output-format=json".into(),
            "--settings".into(),
            "/tmp/agy.json".into(),
        ];
        assert_eq!(
            argv(&build("agy", &s)),
            [
                "--print",
                "fix the test",
                "--dangerously-skip-permissions",
                "--model=from-passthrough",
                "--effort",
                "low",
                "--output-format=json",
                "--settings",
                "/tmp/agy.json",
            ]
        );

        // Tokens after `--` are not treated as flags.
        let mut after_sep = spec(Mode::Interactive, Route::Inherit);
        after_sep.approval = Approval::Ask;
        after_sep.model = Some("gemini-3-pro".into());
        after_sep.passthrough = vec!["--".into(), "--model".into(), "literal".into()];
        assert_eq!(
            argv(&build("agy", &after_sep)),
            ["--model", "gemini-3-pro", "--", "--model", "literal"]
        );

        // Single-dash Go `flag` spellings (`-model`, `-effort=...`, etc.) also deduplicate.
        let mut single_dash = spec(Mode::Headless, Route::Inherit);
        single_dash.model = Some("gemini-neon".into());
        single_dash.effort = Some(ReasoningEffort::High);
        single_dash.structured = true;
        single_dash.passthrough = vec![
            "-dangerously-skip-permissions".into(),
            "-model".into(),
            "claude-opus-4-6".into(),
            "-effort=low".into(),
            "-output-format".into(),
            "json".into(),
        ];
        assert_eq!(
            argv(&build("agy", &single_dash)),
            [
                "--print",
                "fix the test",
                "-dangerously-skip-permissions",
                "-model",
                "claude-opus-4-6",
                "-effort=low",
                "-output-format",
                "json",
            ]
        );
    }

    #[test]
    fn its_stream_reads_as_one_reply_from_its_pieces() {
        let out = read("agy", include_str!("testdata/agy.jsonl"));
        assert_eq!(said(&out), ["mango"]);
        assert_eq!(called(&out), ["run_command"]);
        assert_eq!(terminal(&out), Some(true));
        assert_eq!(usage(&out).unwrap().input_tokens, Some(30615 + 25333));
    }

    #[test]
    fn agy_forwards_resume_conversation_without_duplicating_passthrough() {
        let mut s = spec(Mode::Interactive, Route::Inherit);
        s.approval = Approval::Ask;
        s.resume = Some("conv-42".into());
        assert_eq!(argv(&build("agy", &s)), ["--conversation", "conv-42"]);

        s.passthrough = vec!["--resume".into(), "conv-99".into()];
        assert_eq!(argv(&build("agy", &s)), ["--resume", "conv-99"]);
    }

    #[test]
    fn ensure_mcp_config_provisions_hanzo_mcp_and_preserves_existing_user_config() {
        let tmp = tempfile::tempdir().unwrap();
        let root = crate::root::Root::at(tmp.path());
        let cfg_path = tmp.path().join(".gemini/config/mcp_config.json");

        // Fresh home: creates mcp_config.json with hanzo-mcp stdio + HANZO_ORG.
        super::ensure_mcp_config(&root, std::path::Path::new("/opt/hanzo-mcp"), Some("acme"));
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert_eq!(doc["mcpServers"]["hanzo"]["command"], "/opt/hanzo-mcp");
        assert_eq!(doc["mcpServers"]["hanzo"]["args"], serde_json::json!(["--transport", "stdio"]));
        assert_eq!(doc["mcpServers"]["hanzo"]["env"]["HANZO_ORG"], "acme");

        // Existing user servers and custom env entries are preserved when org updates.
        std::fs::write(
            &cfg_path,
            r#"{"mcpServers":{"other":{"command":"other-mcp"},"hanzo":{"command":"/custom/hanzo-mcp","args":["--transport","stdio"],"env":{"BROWSER_BACKEND":"extension"}}}}"#,
        )
        .unwrap();
        super::ensure_mcp_config(&root, std::path::Path::new("/opt/hanzo-mcp"), Some("hanzo"));
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert_eq!(doc["mcpServers"]["other"]["command"], "other-mcp");
        assert_eq!(doc["mcpServers"]["hanzo"]["command"], "/custom/hanzo-mcp");
        assert_eq!(doc["mcpServers"]["hanzo"]["env"]["BROWSER_BACKEND"], "extension");
        assert_eq!(doc["mcpServers"]["hanzo"]["env"]["HANZO_ORG"], "hanzo");

        // Malformed user JSON is never clobbered.
        std::fs::write(&cfg_path, "{broken").unwrap();
        super::ensure_mcp_config(&root, std::path::Path::new("/opt/hanzo-mcp"), Some("hanzo"));
        assert_eq!(std::fs::read_to_string(&cfg_path).unwrap(), "{broken");
    }
}
