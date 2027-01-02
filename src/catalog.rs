//! Native Hanzo model catalog & default context window table.
//!
//! Covers the Enso adaptive router family (`enso-auto`, `enso-ultra`, `enso-max`,
//! `enso-pro`, `enso-flash`, `enso`) and the Zen 7 open-frontier model family
//! (`zen7`, `zen7-coder`, `zen7-cyber`, `zen7-mini`). Never exposes retired
//! `enso-free` or any internal routing metadata.

use serde_json::{json, Value};

/// One first-party model entry in Hanzo Gen's native catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CatalogModel {
    pub id: &'static str,
    pub display_name: &'static str,
    pub description: &'static str,
    pub context_window: u64,
    /// Takes images as well as text.
    pub vision: bool,
    pub is_default: bool,
    pub default_reasoning_effort: &'static str,
    pub free_tier: bool,
}

/// The context every Zen 7 model is served with.
const ZEN7_CONTEXT: u64 = 1_048_576;

/// First-party Hanzo models advertised by `gen` and `gen app-server`'s `model/list`.
pub const NATIVE_MODELS: &[CatalogModel] = &[
    CatalogModel {
        id: "enso-auto",
        display_name: "Enso Auto",
        description: "Adaptive router (default) — matches model and depth to each prompt",
        context_window: 1_000_000,
        vision: true,
        is_default: true,
        default_reasoning_effort: "medium",
        free_tier: true,
    },
    CatalogModel {
        id: "enso-ultra",
        display_name: "Enso Ultra",
        description: "Hardest turns, deep multi-model routing (1M context)",
        context_window: 1_000_000,
        vision: true,
        is_default: false,
        default_reasoning_effort: "high",
        free_tier: false,
    },
    CatalogModel {
        id: "enso-max",
        display_name: "Enso Max",
        description: "Hard turns, frontier reasoning (1M context)",
        context_window: 1_000_000,
        vision: true,
        is_default: false,
        default_reasoning_effort: "high",
        free_tier: false,
    },
    CatalogModel {
        id: "enso-pro",
        display_name: "Enso Pro",
        description: "Frontier coders, routed (1M context)",
        context_window: 1_000_000,
        vision: false,
        is_default: false,
        default_reasoning_effort: "medium",
        free_tier: false,
    },
    CatalogModel {
        id: "enso-flash",
        display_name: "Enso Flash",
        description: "Fast routine turns: reads, searches, small edits",
        context_window: 262_144,
        vision: true,
        is_default: false,
        default_reasoning_effort: "low",
        free_tier: true,
    },
    CatalogModel {
        id: "enso",
        display_name: "Enso",
        description: "Hanzo Enso standard router (1M context)",
        context_window: 1_000_000,
        vision: true,
        is_default: false,
        default_reasoning_effort: "medium",
        free_tier: false,
    },
    CatalogModel {
        id: "zen7",
        display_name: "Zen 7",
        description: "Hanzo Zen 7 flagship reasoning and agentic coding model (1M context)",
        context_window: ZEN7_CONTEXT,
        vision: true,
        is_default: false,
        default_reasoning_effort: "medium",
        free_tier: false,
    },
    CatalogModel {
        id: "zen7-coder",
        display_name: "Zen 7 Coder",
        description: "Hanzo Zen 7 specialist software engineering model (1M context)",
        context_window: ZEN7_CONTEXT,
        vision: true,
        is_default: false,
        default_reasoning_effort: "high",
        free_tier: false,
    },
    CatalogModel {
        id: "zen7-cyber",
        display_name: "Zen 7 Cyber",
        description: "Hanzo Zen 7 security analysis and auditing model (1M context)",
        context_window: ZEN7_CONTEXT,
        vision: true,
        is_default: false,
        default_reasoning_effort: "high",
        free_tier: false,
    },
    CatalogModel {
        id: "zen7-mini",
        display_name: "Zen 7 Mini",
        description: "Hanzo Zen 7 compact fast model (1M context)",
        context_window: ZEN7_CONTEXT,
        vision: true,
        is_default: false,
        default_reasoning_effort: "low",
        free_tier: true,
    },
];

fn normalize_id(model: &str) -> String {
    let trimmed = model.trim();
    let without_ctx = match trimmed.find('[') {
        Some(idx) => &trimmed[..idx],
        None => trimmed,
    };
    let tail = without_ctx.rsplit('/').next().unwrap_or(without_ctx).trim();
    tail.to_ascii_lowercase()
}

/// Look up a catalog model by id (tolerating `hanzo/` prefix and `[1m]` suffix).
pub fn find(model: &str) -> Option<&'static CatalogModel> {
    let slug = normalize_id(model);
    NATIVE_MODELS.iter().find(|m| m.id == slug)
}

/// Returns true if `model` names a Hanzo gateway-only model (`enso*`, retired
/// `enso-free`, `zen*`, `hanzo/*`, `hybrid/*`, catalog entries, or the
/// synthetic `"default"` placeholder) that non-routable own-account backends
/// (e.g. `agy`) can never serve.
pub fn is_hanzo_gateway_model(model: &str) -> bool {
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower == "default" || lower.starts_with("hanzo/") || lower.starts_with("hybrid/") {
        return true;
    }
    if find(trimmed).is_some()
        || crate::enso::is_enso_model(trimmed)
        || crate::enso::is_hidden_enso_model(trimmed)
    {
        return true;
    }
    let slug = normalize_id(trimmed);
    slug == "default"
        || slug == "zen"
        || slug.starts_with("zen-")
        || slug.starts_with("zen_")
        || slug
            .strip_prefix("zen")
            .is_some_and(|rest| rest.as_bytes().first().is_some_and(u8::is_ascii_digit))
}

/// Default context window (tokens) for a model id.
///
/// - Enso flagship tiers (`enso`, `enso-auto`, `enso-ultra`, `enso-max`, `enso-pro`): `1_000_000`
/// - every `zen7*`: `1_048_576`
/// - `enso-flash`: `262_144`
/// - Unknown models default to [`crate::DEFAULT_CONTEXT_WINDOW`] (`1_000_000`).
pub fn context_window_for(model: &str) -> u64 {
    let slug = normalize_id(model);
    if let Some(m) = NATIVE_MODELS.iter().find(|m| m.id == slug) {
        return m.context_window;
    }
    if slug.starts_with("zen7") {
        ZEN7_CONTEXT
    } else if slug.starts_with("enso-flash") {
        262_144
    } else {
        crate::DEFAULT_CONTEXT_WINDOW
    }
}

/// Supported reasoning effort entries formatted for `app-server` `model/list`.
pub fn supported_reasoning_efforts_json() -> Value {
    json!([
        { "reasoningEffort": "none", "description": "Disable extended reasoning" },
        { "reasoningEffort": "minimal", "description": "Minimal reasoning depth" },
        { "reasoningEffort": "low", "description": "Fast, lightweight reasoning" },
        { "reasoningEffort": "medium", "description": "Balanced reasoning depth" },
        { "reasoningEffort": "high", "description": "Deep reasoning for hard tasks" },
        { "reasoningEffort": "xhigh", "description": "Extra-high reasoning depth" }
    ])
}

/// Render [`NATIVE_MODELS`] into the `V2ModelListResponse` `data` array expected
/// by `hanzoai/dev` (`effect-codex-app-server`).
pub fn app_server_model_list() -> Vec<Value> {
    let efforts = supported_reasoning_efforts_json();
    NATIVE_MODELS
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "model": m.id,
                "displayName": m.display_name,
                "description": m.description,
                "hidden": false,
                "isDefault": m.is_default,
                "defaultReasoningEffort": m.default_reasoning_effort,
                "supportedReasoningEfforts": efforts,
                "inputModalities": if m.vision { json!(["text", "image"]) } else { json!(["text"]) },
                "contextWindow": m.context_window,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zen7_and_enso_models_have_expected_context_windows() {
        assert_eq!(context_window_for("enso-auto"), 1_000_000);
        assert_eq!(context_window_for("enso"), 1_000_000);
        assert_eq!(context_window_for("enso-ultra"), 1_000_000);
        assert_eq!(context_window_for("enso-flash"), 262_144);
        assert_eq!(context_window_for("zen7"), 1_048_576);
        assert_eq!(context_window_for("zen7-coder"), 1_048_576);
        assert_eq!(context_window_for("zen7-cyber"), 1_048_576);
        assert_eq!(context_window_for("zen7-mini"), 1_048_576);
        assert_eq!(context_window_for("hanzo/zen7-coder"), 1_048_576);
        assert_eq!(context_window_for("zen7-coder-35b-a3b"), 1_048_576);
    }

    #[test]
    fn catalog_includes_zen7_family_and_excludes_retired_enso_free() {
        for required in ["enso-auto", "enso", "zen7", "zen7-coder", "zen7-cyber", "zen7-mini"] {
            assert!(find(required).is_some(), "missing catalog model `{required}`");
        }
        assert!(NATIVE_MODELS.iter().all(|m| !crate::enso::is_hidden_enso_model(m.id)));
        assert_eq!(NATIVE_MODELS.iter().filter(|m| m.is_default).count(), 1);
        let list = app_server_model_list();
        assert_eq!(list.len(), NATIVE_MODELS.len());
        assert!(list.iter().all(|v| v["model"].is_string() && v["supportedReasoningEfforts"].is_array()));
    }

    #[test]
    fn hanzo_gateway_model_predicate_blocks_gateway_models_and_allows_third_party() {
        for gateway_model in [
            "enso",
            "enso-auto",
            "enso-ultra",
            "enso-free",
            "hanzo/enso-free",
            "hanzo/zen7",
            "hanzo/gemini-3-pro",
            "hybrid/auto",
            "zen5-coder",
            "zen6",
            "zen7",
            "zen7-coder",
            "zen7-cyber",
            "zen7-mini",
            "zen-coder",
            "default",
            "  DEFAULT ",
        ] {
            assert!(
                is_hanzo_gateway_model(gateway_model),
                "expected `{gateway_model}` to be classified as a Hanzo gateway model"
            );
        }
        for own_account_model in [
            "gemini-neon",
            "gemini-3-pro",
            "gemini-2.5-pro",
            "claude-opus-4-6",
            "claude-sonnet-4-6",
            "gpt-5.4",
            "zenith-1",
            "",
            "   ",
        ] {
            assert!(
                !is_hanzo_gateway_model(own_account_model),
                "expected `{own_account_model}` NOT to be classified as a Hanzo gateway model"
            );
        }
    }
}
