//! Native engine wire helpers: live turn event sink, served-model extraction,
//! `--no-tools` / `--output-schema` request construction, and bounded JSON Schema
//! response validation.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;

use crate::contract::{HarnessProfile, HarnessProfileStatus};
use crate::event::Usage;
use crate::policy::InferencePolicy;
use crate::reasoning::ReasoningEffort;

use super::request::build_verified_toolkit_request_with_policy;
use super::toolkit::{toolkit_system_prompt_section, ToolkitSpec};

/// Maximum corrective retries when the model returns output that does not
/// conform to `--output-schema`. Bounded so schema enforcement can never hang.
pub const MAX_SCHEMA_RETRIES: u32 = 2;

/// Clean system prompt used when `--no-tools` disables all execution tools.
pub const NO_TOOLS_SYSTEM_PROMPT: &str =
    "You are Hanzo Gen running in no-tools mode. Answer directly without attempting to call external tools.";

/// Structured lifecycle events emitted live by the native in-process engine.
#[derive(Debug, Clone)]
pub enum NativeTurnEvent {
    ThreadStarted {
        thread_id: String,
    },
    TurnStarted {
        thread_id: String,
        turn_id: String,
    },
    ToolStarted {
        id: String,
        command: String,
        workdir: String,
    },
    ToolCompleted {
        id: String,
        command: String,
        workdir: String,
        output: String,
        exit_code: i32,
        timed_out: bool,
        duration_ms: u64,
    },
    AssistantMessage {
        id: String,
        text: String,
    },
    /// Reply text, or reasoning, as it arrives; `AssistantMessage` carries the whole reply.
    Delta {
        reasoning: bool,
        text: String,
    },
    /// A running command's output as it arrives.
    Output {
        id: String,
        delta: String,
    },
    /// A model request failed and is being sent again; `attempt` counts from 1.
    Retry {
        attempt: usize,
        message: String,
    },
    /// The tokens of one model call, so the context in use is that of the last one.
    Spent {
        usage: Usage,
    },
    TurnCompleted {
        thread_id: String,
        turn_id: String,
        model: String,
        usage: Usage,
    },
    Error {
        message: String,
    },
}

/// Callback sink receiving live [`NativeTurnEvent`] notifications during a turn.
pub type EventSink = Arc<dyn Fn(NativeTurnEvent) + Send + Sync>;

/// Emit an event to an optional sink.
pub fn emit(sink: Option<&EventSink>, ev: NativeTurnEvent) {
    if let Some(cb) = sink {
        cb(ev);
    }
}

/// Extract the actual served model id from response headers and body.
///
/// Precedence:
/// 1. `x-routed-model` HTTP header
/// 2. `x-hanzo-served` HTTP header
/// 3. `model` field in JSON response body
/// 4. Fallback to the requested model id
pub fn extract_served_model(
    headers: &[(String, String)],
    resp_json: &Value,
    requested_model: &str,
) -> String {
    for target in ["x-routed-model", "x-hanzo-served"] {
        if let Some((_, val)) = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(target))
        {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    if let Some(model) = resp_json
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return model.to_string();
    }
    requested_model.to_string()
}

/// The id the serving side gave this model call: the `x-request-id` (or
/// `x-hanzo-request-id`) header, else the completion's own `id`. `None` when the
/// response names none, so a call nobody can look up is never recorded as one.
pub fn request_id(headers: &[(String, String)], resp_json: &Value) -> Option<String> {
    ["x-request-id", "x-hanzo-request-id"]
        .iter()
        .find_map(|target| {
            headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(target))
                .map(|(_, v)| v.trim())
        })
        .filter(|v| !v.is_empty())
        .or_else(|| {
            resp_json
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|v| !v.is_empty())
        })
        .map(str::to_string)
}

/// Read and validate a JSON Schema file passed via `--output-schema <FILE>`.
pub fn load_output_schema(path: &Path) -> Result<Value> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading --output-schema file '{}'", path.display()))?;
    let parsed: Value = serde_json::from_str(&raw)
        .with_context(|| format!("parsing --output-schema JSON '{}'", path.display()))?;
    if !parsed.is_object() {
        bail!(
            "--output-schema '{}' must contain a JSON object schema",
            path.display()
        );
    }
    Ok(parsed)
}

/// Build the OpenAI-compatible `response_format` JSON value for an output schema.
pub fn response_format_for_schema(schema: &Value) -> Value {
    let name = schema
        .get("title")
        .and_then(Value::as_str)
        .map(|s| {
            let clean: String = s
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
                .collect();
            if clean.is_empty() {
                "output_schema".to_string()
            } else {
                clean.chars().take(64).collect()
            }
        })
        .unwrap_or_else(|| "output_schema".to_string());
    json!({
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": true,
            "schema": schema,
        }
    })
}

/// Detect an HTTP 400 error caused by an upstream endpoint rejecting `response_format`.
pub fn is_response_format_unsupported(status_code: u16, body: &str) -> bool {
    if status_code != 400 && status_code != 422 {
        return false;
    }
    let lower = body.to_ascii_lowercase();
    lower.contains("response_format") || lower.contains("json_schema")
}

/// Build the serialized request body for a native turn, honoring `--no-tools`
/// and optional `--output-schema` (`response_format`), while preserving the
/// verified single-shell invariant whenever tools are enabled.
#[allow(clippy::too_many_arguments)]
pub fn build_native_request(
    requested_profile: HarnessProfile,
    model: &str,
    messages: &[Value],
    effort: Option<ReasoningEffort>,
    provider: &str,
    sandbox_mode: &str,
    no_tools: bool,
    output_schema: Option<&Value>,
    attach_response_format: bool,
) -> Result<(String, HarnessProfileStatus)> {
    build_native_request_with_policy(
        requested_profile,
        model,
        messages,
        effort,
        None,
        provider,
        sandbox_mode,
        no_tools,
        output_schema,
        attach_response_format,
    )
}

/// Variant of [`build_native_request`] that attaches `"inference_policy"` when
/// `inference_policy` is present and non-empty (omitted when default/empty).
#[allow(clippy::too_many_arguments)]
pub fn build_native_request_with_policy(
    requested_profile: HarnessProfile,
    model: &str,
    messages: &[Value],
    effort: Option<ReasoningEffort>,
    inference_policy: Option<&InferencePolicy>,
    provider: &str,
    sandbox_mode: &str,
    no_tools: bool,
    output_schema: Option<&Value>,
    attach_response_format: bool,
) -> Result<(String, HarnessProfileStatus)> {
    build_native_request_with_toolkit(
        requested_profile,
        model,
        messages,
        effort,
        inference_policy,
        &ToolkitSpec::solve(),
        provider,
        sandbox_mode,
        no_tools,
        output_schema,
        attach_response_format,
    )
}

/// Variant of [`build_native_request_with_policy`] that honors a composable [`ToolkitSpec`].
#[allow(clippy::too_many_arguments)]
pub fn build_native_request_with_toolkit(
    requested_profile: HarnessProfile,
    model: &str,
    messages: &[Value],
    effort: Option<ReasoningEffort>,
    inference_policy: Option<&InferencePolicy>,
    toolkit: &ToolkitSpec,
    provider: &str,
    sandbox_mode: &str,
    no_tools: bool,
    output_schema: Option<&Value>,
    attach_response_format: bool,
) -> Result<(String, HarnessProfileStatus)> {
    if no_tools {
        let mut body = json!({
            "model": model,
            "messages": messages,
        });
        if let Some(level) = effort.and_then(ReasoningEffort::codex_wire) {
            body["reasoning_effort"] = json!(level);
        }
        if let Some(pol) = inference_policy {
            pol.attach_to_request(&mut body)?;
        }
        if attach_response_format {
            if let Some(schema) = output_schema {
                body["response_format"] = response_format_for_schema(schema);
            }
        }
        let serialized = serde_json::to_string(&body).context("serializing no-tools model request")?;
        let status = HarnessProfileStatus::from_serialized_native_tools(
            requested_profile,
            &Value::Array(Vec::new()),
            provider,
            sandbox_mode,
            Some("no-tools mode omits all model tools".to_string()),
        );
        return Ok((serialized, status));
    }

    let (base_serialized, status) = build_verified_toolkit_request_with_policy(
        requested_profile,
        model,
        messages,
        effort,
        inference_policy,
        toolkit,
        provider,
        sandbox_mode,
    )?;
    if attach_response_format {
        if let Some(schema) = output_schema {
            let mut body: Value = serde_json::from_str(&base_serialized)
                .context("parsing verified toolkit request")?;
            body["response_format"] = response_format_for_schema(schema);
            let serialized = serde_json::to_string(&body)
                .context("serializing toolkit request with response_format")?;
            return Ok((serialized, status));
        }
    }
    Ok((base_serialized, status))
}

/// Validate that `text` is valid JSON conforming to the core structural
/// constraints of `schema` (`type`, `required`, `properties`, `additionalProperties`,
/// `enum`, `items`).
pub fn validate_output_against_schema(text: &str, schema: &Value) -> std::result::Result<Value, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("empty assistant response; expected JSON matching schema".to_string());
    }
    let parsed: Value = serde_json::from_str(trimmed)
        .map_err(|e| format!("response is not valid JSON: {e}"))?;
    validate_value(&parsed, schema, "$")?;
    Ok(parsed)
}

fn validate_value(val: &Value, schema: &Value, path: &str) -> std::result::Result<(), String> {
    let Some(obj) = schema.as_object() else {
        return Ok(());
    };

    if let Some(enum_vals) = obj.get("enum").and_then(Value::as_array) {
        if !enum_vals.iter().any(|allowed| allowed == val) {
            return Err(format!("{path}: value {val} is not in enum"));
        }
    }

    if let Some(expected_type) = obj.get("type") {
        let matches = match expected_type {
            Value::String(t) => matches_json_type(val, t),
            Value::Array(types) => types
                .iter()
                .filter_map(Value::as_str)
                .any(|t| matches_json_type(val, t)),
            _ => true,
        };
        if !matches {
            return Err(format!("{path}: expected type {expected_type}, got {val}"));
        }
    }

    if let Some(map) = val.as_object() {
        if let Some(req) = obj.get("required").and_then(Value::as_array) {
            for key in req.iter().filter_map(Value::as_str) {
                if !map.contains_key(key) {
                    return Err(format!("{path}: missing required property '{key}'"));
                }
            }
        }
        let props = obj.get("properties").and_then(Value::as_object);
        if obj.get("additionalProperties").and_then(Value::as_bool) == Some(false) {
            if let Some(props) = props {
                for key in map.keys() {
                    if !props.contains_key(key) {
                        return Err(format!("{path}: unexpected additional property '{key}'"));
                    }
                }
            }
        }
        if let Some(props) = props {
            for (key, prop_schema) in props {
                if let Some(prop_val) = map.get(key) {
                    validate_value(prop_val, prop_schema, &format!("{path}.{key}"))?;
                }
            }
        }
    }

    if let Some(arr) = val.as_array() {
        if let Some(item_schema) = obj.get("items") {
            for (idx, item) in arr.iter().enumerate() {
                validate_value(item, item_schema, &format!("{path}[{idx}]"))?;
            }
        }
    }

    Ok(())
}

fn matches_json_type(val: &Value, expected: &str) -> bool {
    match expected {
        "object" => val.is_object(),
        "array" => val.is_array(),
        "string" => val.is_string(),
        "boolean" => val.is_boolean(),
        "null" => val.is_null(),
        "number" => val.is_number(),
        "integer" => val.as_i64().is_some() || val.as_u64().is_some(),
        _ => true,
    }
}

/// Build the system prompt for a native turn, honoring `--no-tools`, extra
/// instructions, and optional `--output-schema`.
pub fn build_native_system_prompt(
    no_tools: bool,
    extra_instructions: Option<&str>,
    output_schema: Option<&Value>,
) -> String {
    build_native_system_prompt_with_toolkit(
        no_tools,
        &ToolkitSpec::solve(),
        extra_instructions,
        output_schema,
    )
}

/// Build the system prompt for a native turn, honoring `--no-tools`, active [`ToolkitSpec`],
/// extra instructions, and optional `--output-schema`. Byte-identical to
/// [`build_native_system_prompt`] for default `solve`.
pub fn build_native_system_prompt_with_toolkit(
    no_tools: bool,
    toolkit: &ToolkitSpec,
    extra_instructions: Option<&str>,
    output_schema: Option<&Value>,
) -> String {
    let base = if no_tools {
        NO_TOOLS_SYSTEM_PROMPT
    } else {
        super::MINIMAL_SYSTEM_PROMPT
    };
    let mut parts = vec![base.to_string()];
    if !no_tools {
        if let Some(tk_section) = toolkit_system_prompt_section(toolkit) {
            parts.push(tk_section);
        }
    }
    if let Some(extra) = extra_instructions.map(str::trim).filter(|s| !s.is_empty()) {
        parts.push(extra.to_string());
    }
    if let Some(schema) = output_schema {
        parts.push(format!(
            "Output requirement: your final response MUST be raw valid JSON (no markdown fences or commentary) conforming to this JSON Schema:\n{}",
            serde_json::to_string(schema).unwrap_or_default()
        ));
    }
    parts.join("\n\n")
}

/// A user message's content: the text alone, or the text and its images as parts.
pub fn user_content(text: &str, images: &[String]) -> Value {
    if images.is_empty() {
        return Value::String(text.to_string());
    }
    let text = (!text.is_empty()).then(|| json!({ "type": "text", "text": text }));
    let images = images.iter().map(|url| json!({ "type": "image_url", "image_url": { "url": url } }));
    Value::Array(text.into_iter().chain(images).collect())
}

/// Generate a unique turn id.
pub fn new_turn_id() -> String {
    let mut b = [0u8; 8];
    rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut b);
    let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!("turn_{hex}")
}

/// Validate a schema value passed inline (e.g. from `turn/start` `outputSchema`).
pub fn validate_schema_object(schema: Value) -> Result<Value> {
    if !schema.is_object() {
        return Err(anyhow!("outputSchema must be a JSON object"));
    }
    Ok(schema)
}

/// Append reported USD cost to the 1-line `[meter]` footer when available.
#[allow(clippy::too_many_arguments)]
pub fn format_live_meter_with_cost(
    turn: u64,
    input_tokens: u64,
    output_tokens: u64,
    cached_tokens: u64,
    context_bytes: usize,
    context_budget_bytes: usize,
    elapsed_secs: u64,
    cost_usd: Option<f64>,
) -> String {
    let base = super::format_live_meter(
        turn,
        input_tokens,
        output_tokens,
        cached_tokens,
        context_bytes,
        context_budget_bytes,
        elapsed_secs,
    );
    match cost_usd {
        Some(c) if c.is_finite() && c >= 0.0 => format!("{base} cost=${c:.4}"),
        _ => base,
    }
}

/// A reply the provider cut at its output limit is not an answer, and a half-written
/// tool call must never run, even when its arguments happen to parse.
pub(super) fn check_finish(response: &Value) -> Result<()> {
    match response.pointer("/choices/0/finish_reason").and_then(Value::as_str) {
        Some(reason @ ("length" | "max_tokens" | "max_output_tokens" | "MAX_TOKENS")) => {
            bail!("model output truncated at the token limit (finish_reason={reason})")
        }
        _ => Ok(()),
    }
}
