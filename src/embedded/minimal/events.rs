//! What the turn loop records as it goes: a harness-profile event to the audit log and the cloud
//! (or ZAP) side, and a policy denial in the context, the audit log and the actions.

use anyhow::Result;
use serde_json::{json, Value};

use crate::contract::HarnessProfileStatus;
use crate::event::{harness_profile_payload, ProfilePhase};
use crate::session::SessionClient;

use super::store::{SessionStore, WorkingContext};
use super::transport::ResolvedEndpoint;
use super::EmbeddedAction;

#[allow(clippy::too_many_arguments)]
pub(super) async fn emit_profile_event(
    phase: ProfilePhase,
    status: &HarnessProfileStatus,
    session_id: &str,
    endpoint: &ResolvedEndpoint,
    store: &SessionStore,
    cloud: Option<(&SessionClient, &str)>,
    profile_events: &mut Vec<Value>,
) {
    let payload = harness_profile_payload(phase, status);
    profile_events.push(payload.clone());
    let _ = store.append_audit(&json!({
        "kind": "harness-profile",
        "phase": phase.as_str(),
        "transport": if endpoint.zap_client().is_some() { "zap" } else { "http" },
        "status": status,
    }));
    if let Some((client, sid)) = cloud {
        let _ = client.harness_profile_event(sid, phase, status).await;
    } else if let Some(zap_client) = endpoint.zap_client() {
        let _ = zap_client
            .send_harness_profile_event(
                session_id,
                &endpoint.token,
                endpoint.org.as_deref(),
                phase,
                status,
            )
            .await;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record_policy_denial(
    store: &SessionStore,
    ctx: &mut WorkingContext,
    actions: &mut Vec<EmbeddedAction>,
    policy_violations: &mut u64,
    step: u32,
    call_id: &str,
    tool_name: &str,
    summary: &str,
    denial: String,
) -> Result<()> {
    *policy_violations += 1;
    store.append_audit(&json!({
        "kind": "policy-violation",
        "turn": ctx.turn,
        "step": step,
        "tool": tool_name,
        "reason": denial,
    }))?;
    ctx.messages.push(json!({
        "role": "tool",
        "tool_call_id": call_id,
        "content": denial,
    }));
    actions.push(EmbeddedAction {
        kind: "tool_call".to_string(),
        name: tool_name.to_string(),
        summary: summary.to_string(),
        failed: true,
    });
    Ok(())
}
