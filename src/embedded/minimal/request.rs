//! Request shaping for the native minimal loop: the verified one-tool body, the SSE stream
//! fields, and the usage accumulator.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

use crate::contract::{
    HarnessProfile, HarnessProfileStatus, HarnessVerificationStatus, PLATFORM_REPL_TOOL_NAME,
    PLATFORM_SHELL_TOOL_NAME,
};
use crate::event::Usage;
use crate::policy::InferencePolicy;
use crate::reasoning::ReasoningEffort;

use super::minimal_tools_json;
use super::toolkit::{toolkit_tools_json, ToolkitSpec};

/// Build the serialized OpenAI-compatible Chat Completions request body for
/// native minimal mode, along with its verified [`HarnessProfileStatus`].
///
/// Fails closed if the serialized `tools` array violates `model_facing_tool_count == 1`
/// with the platform shell tool exclusively.
pub fn build_verified_minimal_request(
    requested_profile: HarnessProfile,
    model: &str,
    messages: &[Value],
    effort: Option<ReasoningEffort>,
    provider: &str,
    sandbox_mode: &str,
) -> Result<(String, HarnessProfileStatus)> {
    build_verified_minimal_request_with_policy(
        requested_profile,
        model,
        messages,
        effort,
        None,
        provider,
        sandbox_mode,
    )
}

/// Variant of [`build_verified_minimal_request`] that attaches `"inference_policy"`
/// when `inference_policy` is present and non-empty (validated fail-closed).
#[allow(clippy::too_many_arguments)]
pub fn build_verified_minimal_request_with_policy(
    requested_profile: HarnessProfile,
    model: &str,
    messages: &[Value],
    effort: Option<ReasoningEffort>,
    inference_policy: Option<&InferencePolicy>,
    provider: &str,
    sandbox_mode: &str,
) -> Result<(String, HarnessProfileStatus)> {
    let tools = minimal_tools_json();
    let mut body = json!({
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
    });
    if let Some(level) = effort.and_then(ReasoningEffort::codex_wire) {
        body["reasoning_effort"] = json!(level);
    }
    if let Some(pol) = inference_policy {
        pol.attach_to_request(&mut body)?;
    }

    let serialized = serde_json::to_string(&body).context("serializing minimal model request")?;
    let parsed: Value =
        serde_json::from_str(&serialized).context("verifying serialized minimal model request")?;
    let wire_tools = parsed
        .get("tools")
        .ok_or_else(|| anyhow!("serialized minimal request missing 'tools' array"))?;
    let status = HarnessProfileStatus::from_serialized_native_tools(
        requested_profile,
        wire_tools,
        provider,
        sandbox_mode,
        None,
    );
    if !status.verified_minimal
        || status.verification_status != HarnessVerificationStatus::VerifiedMinimal
        || status.model_facing_tool_count != 2
        || status.tool_names.as_slice() != [PLATFORM_SHELL_TOOL_NAME, PLATFORM_REPL_TOOL_NAME]
    {
        bail!(
            "native minimal invariant violated on serialized request: tools={:?} count={}",
            status.tool_names,
            status.model_facing_tool_count
        );
    }
    Ok((serialized, status))
}

/// Build the serialized OpenAI-compatible Chat Completions request body for any
/// composable [`ToolkitSpec`]. For default `solve` (`["shell", "repl"]`), delegates
/// directly to [`build_verified_minimal_request_with_policy`] with zero extra bytes.
#[allow(clippy::too_many_arguments)]
pub fn build_verified_toolkit_request_with_policy(
    requested_profile: HarnessProfile,
    model: &str,
    messages: &[Value],
    effort: Option<ReasoningEffort>,
    inference_policy: Option<&InferencePolicy>,
    toolkit: &ToolkitSpec,
    provider: &str,
    sandbox_mode: &str,
) -> Result<(String, HarnessProfileStatus)> {
    if toolkit.is_default_minimal() {
        return build_verified_minimal_request_with_policy(
            requested_profile,
            model,
            messages,
            effort,
            inference_policy,
            provider,
            sandbox_mode,
        );
    }

    let tools = toolkit_tools_json(toolkit);
    let mut body = json!({
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
    });
    if let Some(level) = effort.and_then(ReasoningEffort::codex_wire) {
        body["reasoning_effort"] = json!(level);
    }
    if let Some(pol) = inference_policy {
        pol.attach_to_request(&mut body)?;
    }

    let serialized = serde_json::to_string(&body).context("serializing toolkit model request")?;
    let parsed: Value =
        serde_json::from_str(&serialized).context("verifying serialized toolkit model request")?;
    let wire_tools = parsed
        .get("tools")
        .ok_or_else(|| anyhow!("serialized toolkit request missing 'tools' array"))?;
    let expected_names: Vec<&str> = toolkit.tool_names();
    let fallback_reason = matches!(
        requested_profile,
        HarnessProfile::Minimal | HarnessProfile::Adaptive
    )
    .then(|| {
        format!(
            "composable toolkit '{}' enables {} tools",
            toolkit.canonical_expr(),
            expected_names.len()
        )
    });
    let status = HarnessProfileStatus::from_serialized_native_tools(
        requested_profile,
        wire_tools,
        provider,
        sandbox_mode,
        fallback_reason,
    );
    let actual_names: Vec<&str> = status.tool_names.iter().map(String::as_str).collect();
    if actual_names != expected_names || status.model_facing_tool_count != expected_names.len() {
        bail!(
            "toolkit '{}' wire invariant violated: expected {:?}, got {:?}",
            toolkit.canonical_expr(),
            expected_names,
            actual_names
        );
    }
    Ok((serialized, status))
}

pub(super) fn inject_http_stream_fields(body_json: &str, include_usage: bool) -> Result<String> {
    let mut body: Value =
        serde_json::from_str(body_json).context("parsing minimal request for SSE streaming")?;
    body["stream"] = json!(true);
    if include_usage {
        body["stream_options"] = json!({ "include_usage": true });
    }
    serde_json::to_string(&body).context("serializing SSE streaming minimal request")
}

/// Accumulate billing totals and return the size of this exchange alone.
pub(crate) fn accumulate_usage(acc: &mut Usage, u: &Value) -> u64 {
    let add_opt = |dst: &mut Option<u64>, val: Option<u64>| {
        if let Some(v) = val {
            *dst = Some(dst.unwrap_or(0).saturating_add(v));
        }
    };
    let input = u
        .get("prompt_tokens")
        .or_else(|| u.get("input_tokens"))
        .and_then(Value::as_u64);
    let output = u
        .get("completion_tokens")
        .or_else(|| u.get("output_tokens"))
        .and_then(Value::as_u64);
    let cached = u
        .pointer("/prompt_tokens_details/cached_tokens")
        .or_else(|| u.get("cached_tokens"))
        .or_else(|| u.get("cached_input_tokens"))
        .and_then(Value::as_u64);
    let cost = u
        .get("total_cost_usd")
        .or_else(|| u.get("cost_usd"))
        .and_then(Value::as_f64);

    add_opt(&mut acc.input_tokens, input);
    add_opt(&mut acc.output_tokens, output);
    add_opt(&mut acc.cache_read_tokens, cached);
    acc.num_turns = Some(acc.num_turns.unwrap_or(0) + 1);
    if let Some(c) = cost {
        acc.total_cost_usd = Some(acc.total_cost_usd.unwrap_or(0.0) + c);
    }
    input.unwrap_or(0).saturating_add(output.unwrap_or(0))
}
