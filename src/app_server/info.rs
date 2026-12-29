//! What the interface reads about Gen itself: the account, the model catalog, the settings.

use serde_json::{json, Value};
use std::sync::Arc;

use crate::backend::Approval;
use crate::host;
use crate::routing::DEFAULT_MODEL;
use crate::settings::Settings;

use super::{invalid, param, thread, Fault, Reply, ServerState};

pub(super) fn initialize(state: &ServerState) -> Value {
    let platform_family = if cfg!(windows) { "windows" } else { "unix" };
    let platform_os = match std::env::consts::OS {
        "macos" => "macos",
        "windows" => "windows",
        _ => "linux",
    };
    json!({
        // Build metadata marks a server of another line, so the interface does not call it old.
        "userAgent": format!("hanzo-gen/{}+gen", env!("CARGO_PKG_VERSION")),
        "codexHome": state.root.hanzo().join("dev").display().to_string(),
        "platformFamily": platform_family,
        "platformOs": platform_os,
    })
}

async fn effective_api(state: &ServerState) -> (String, bool) {
    let profile = state.host.profile().await;
    let api = state
        .cfg
        .api_override
        .clone()
        .or_else(|| state.overrides.base_url.clone())
        .or_else(|| {
            std::env::var("HANZO_API_URL")
                .ok()
                .or_else(|| std::env::var("HANZO_API_BASE").ok())
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or(profile.api);
    (api, profile.local)
}

pub(super) async fn account(state: &ServerState) -> Value {
    let (api, local) = effective_api(state).await;
    let identity = state.host.account(&state.cfg.brand).await.ok().flatten();
    let set = |name: &str| std::env::var(name).ok().is_some_and(|s| !s.trim().is_empty());
    let hanzo_key = state.host.key(host::Provider::Hanzo).ok().flatten().is_some() || set("HANZO_USER_KEY");
    // The interface has no Hanzo account kind: a signed-in Hanzo session needs none.
    let hanzo = api.contains("hanzo.ai") && (identity.is_some() || hanzo_key);
    let other = identity.is_some()
        || hanzo_key
        || set("OPENAI_API_KEY")
        || local
        || crate::native_repl::is_loopback_api(&api);
    let account = (!hanzo && other).then(|| json!({ "type": "apiKey" }));
    json!({ "account": account, "requiresOpenaiAuth": false })
}

/// The model a new thread runs: the session's, else the flags', else the settings'.
pub(super) fn model(state: &ServerState) -> String {
    state
        .cfg
        .session
        .as_ref()
        .map(|s| s.model.clone())
        .or_else(|| state.cfg.default_model.clone())
        .or_else(|| state.overrides.model.clone())
        .or_else(|| Settings::load_readonly(&state.root).model)
        .unwrap_or_else(|| DEFAULT_MODEL.to_string())
}

pub(super) async fn config(state: &ServerState) -> Value {
    let (api, _) = effective_api(state).await;
    let trimmed = api.trim_end_matches('/');
    let base_url = if trimmed.ends_with("/v1") || trimmed.contains("/v1/") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/v1")
    };
    let model = model(state);
    let new = thread::fresh(state, &json!({}));
    let approval = if new.approval == Approval::Ask { "on-request" } else { "never" };
    json!({
        "config": {
            "model": model,
            "model_provider": "hanzo",
            "model_context_window": crate::catalog::context_window_for(&model),
            "model_reasoning_effort": new.effort.and_then(crate::reasoning::ReasoningEffort::codex_wire),
            "approval_policy": approval,
            "sandbox_mode": new.profile().1,
            "model_providers": { "hanzo": { "base_url": base_url } },
            "projects": projects(state),
        },
        "origins": {},
    })
}

/// The catalog, with the session's model as the default. Every model here is Hanzo's, so
/// asking for another provider's is refused rather than answered with the same list again.
pub(super) fn models(state: &ServerState, params: &Value) -> Reply {
    if let Some(other) = param(params, "modelProvider").filter(|p| *p != "hanzo") {
        return Err(invalid(format!("no provider `{other}`")));
    }
    let chosen = model(state);
    let mut data = crate::catalog::app_server_model_list();
    if data.iter().any(|m| m["model"] == chosen.as_str()) {
        for entry in &mut data {
            entry["isDefault"] = json!(entry["model"] == chosen.as_str());
        }
    }
    Ok(json!({ "data": data, "nextCursor": null }))
}

/// Gen's three sandbox modes, by the names the interface knows them.
pub(super) const PROFILES: [(&str, &str, &str); 3] = [
    (":read-only", "read-only", "Read files; change nothing"),
    (":workspace", "workspace-write", "Write inside the workspace"),
    (":danger-full-access", "danger-full-access", "No sandbox"),
];

/// Plan first, or work.
pub(super) fn modes() -> Value {
    let mode = |name: &str, mode: &str| json!({ "name": name, "mode": mode, "model": null, "reasoning_effort": null });
    json!({ "data": [mode("Plan", "plan"), mode("Default", "default")] })
}

pub(super) fn permissions() -> Value {
    let data: Vec<Value> = PROFILES
        .iter()
        .map(|(id, _, description)| json!({ "id": id, "description": description, "allowed": true }))
        .collect();
    json!({ "data": data, "nextCursor": null })
}

/// The folders the person trusted or not, as `~/.hanzo/settings.json` keeps them.
fn projects(state: &ServerState) -> Value {
    std::fs::read_to_string(Settings::path(&state.root))
        .ok()
        .and_then(|body| serde_json::from_str::<Value>(&body).ok())
        .map(|doc| doc["projects"].clone())
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({}))
}

/// The folder a `projects."<path>".trust_level` key names.
fn trusted_folder(key: &str) -> Option<String> {
    let path = key.strip_prefix("projects.\"")?.strip_suffix("\".trust_level")?;
    Some(path.replace("\\\"", "\"").replace("\\\\", "\\"))
}

/// Keep the model, effort and folder trust the person picked in `~/.hanzo/settings.json`;
/// Gen keeps no other key of the interface's.
pub(super) fn write(state: &Arc<ServerState>, edits: &[Value]) -> Reply {
    let mut kept = Vec::new();
    for edit in edits {
        let path = edit["keyPath"].as_str().unwrap_or("?");
        let value = edit["value"].clone();
        kept.push(match path {
            "model" => ("model", value),
            "model_reasoning_effort" => ("effort", value),
            _ => match trusted_folder(path) {
                Some(folder) => {
                    let mut all = projects(state);
                    all[folder] = json!({ "trust_level": value });
                    ("projects", all)
                }
                None => return Err((-32601, format!("Gen does not keep `{path}`"))),
            },
        });
    }
    for (key, value) in kept {
        Settings::remember(&state.root, key, value).map_err(|e| -> Fault { super::failed(e) })?;
    }
    Ok(json!({
        "status": "ok",
        "version": super::unix_ms().to_string(),
        "filePath": Settings::path(&state.root).display().to_string(),
    }))
}
