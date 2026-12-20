//! Request shaping for the native minimal loop: the verified one-tool body, the SSE stream
//! fields, and the usage accumulator.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

use crate::contract::{
    HarnessProfile, HarnessProfileStatus, HarnessVerificationStatus, PLATFORM_SHELL_TOOL_NAME,
};
use crate::event::Usage;
use crate::reasoning::ReasoningEffort;

use super::minimal_tools_json;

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
        || status.model_facing_tool_count != 1
        || status.tool_names.as_slice() != [PLATFORM_SHELL_TOOL_NAME]
    {
        bail!(
            "native minimal invariant violated on serialized request: tools={:?} count={}",
            status.tool_names,
            status.model_facing_tool_count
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

/// Keep what the pinned engine says one response read and wrote (`usage.run`) with the digest of the text
/// it returned, for every call: one that carries no run record, or a malformed one, holds empty digests, so
/// the count of calls is the count of entries and a call cannot hide behind an absent record.
pub(crate) fn record_run(acc: &mut Usage, resp: &Value) {
    let digest = |k: &str| resp.pointer(&format!("/usage/run/{k}")).and_then(Value::as_str).filter(|d| crate::receipt::hash::unhex(d).is_some()).map(str::to_string).unwrap_or_default();
    let content = resp.pointer("/choices/0/message/content").and_then(Value::as_str).unwrap_or_default();
    acc.runs.push(crate::event::RunDigest { input_ids_sha256: digest("input_ids_sha256"), output_ids_sha256: digest("output_ids_sha256"), completion_sha256: crate::receipt::hash::sha256(content.as_bytes()) });
}

pub(crate) fn accumulate_usage(acc: &mut Usage, u: &Value) {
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
}

#[cfg(test)]
mod tests {
    use super::*;

    fn response(run: Value, content: &str) -> Value {
        json!({"choices": [{"message": {"role": "assistant", "content": content}}], "usage": {"prompt_tokens": 5, "completion_tokens": 2, "run": run}})
    }

    #[test]
    fn a_response_with_a_run_record_is_kept_with_the_digest_of_its_text() {
        let (p, o) = ("a".repeat(64), "b".repeat(64));
        let mut usage = Usage::default();
        record_run(&mut usage, &response(json!({"input_ids_sha256": p, "output_ids_sha256": o, "rounds": 1}), " the answer\n"));
        assert_eq!(usage.runs.len(), 1);
        assert_eq!((usage.runs[0].input_ids_sha256.as_str(), usage.runs[0].output_ids_sha256.as_str()), (p.as_str(), o.as_str()));
        assert_eq!(usage.runs[0].completion_sha256, crate::receipt::hash::sha256(b" the answer\n"), "the text as received, not trimmed");
    }

    #[test]
    fn a_response_with_no_run_record_or_a_malformed_one_is_still_a_call() {
        let mut usage = Usage::default();
        record_run(&mut usage, &json!({"choices": [{"message": {"content": "x"}}], "usage": {"prompt_tokens": 1}}));
        record_run(&mut usage, &response(json!({"input_ids_sha256": "A".repeat(64), "output_ids_sha256": "b".repeat(64)}), "x"));
        record_run(&mut usage, &response(json!({"input_ids_sha256": "a".repeat(64)}), "x"));
        assert_eq!(usage.runs.len(), 3, "every response is one entry");
        assert!(usage.runs.iter().all(|r| r.input_ids_sha256.is_empty() || r.output_ids_sha256.is_empty()), "a call that gave no complete record holds no complete pair");
        assert_eq!(usage.runs.iter().map(|r| (r.input_ids_sha256.is_empty(), r.output_ids_sha256.is_empty())).collect::<Vec<_>>(), [(true, true), (true, false), (false, true)], "a digest it gave, and only a well-formed one, is kept");
    }
}
