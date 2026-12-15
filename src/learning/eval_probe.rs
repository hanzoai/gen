//! Isolated Engine evaluation handles. A probe may never retire or restore the
//! production project binding, including when activation or generation fails.

use anyhow::{bail, Result};

use super::compiler::EngineMemoryClient;
use super::runtime::{
    ChatCompletionReply, EngineLearningActivateRequest, EngineLearningActivateResponse,
    EngineLearningDeactivateResponse,
};

pub(super) fn validate_probe_id(id: &str) -> Result<()> {
    if id.is_empty()
        || id.len() > 64
        || id.contains("..")
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        bail!("invalid isolated eval_probe_id");
    }
    Ok(())
}

pub(super) fn probe_namespace(org: Option<&str>, project: &str, probe: &str) -> String {
    match org.map(str::trim).filter(|v| !v.is_empty()) {
        Some(org) => format!("eval/{probe}/org/{org}/project/{project}"),
        None => format!("eval/{probe}/project/{project}"),
    }
}

pub(super) fn validate_probe_request(req: &EngineLearningActivateRequest) -> Result<()> {
    if req.mode.as_deref() == Some("eval_probe") {
        let Some(probe_id) = req.eval_probe_id.as_deref() else {
            bail!("eval_probe activation requires a caller-owned eval_probe_id for safe cleanup");
        };
        validate_probe_id(probe_id)?;
    } else if req.eval_probe_id.is_some() {
        bail!("eval_probe_id is only allowed with mode=eval_probe");
    }
    Ok(())
}

pub(super) fn validate_probe_response(
    req: &EngineLearningActivateRequest,
    resp: &EngineLearningActivateResponse,
) -> Result<()> {
    if req.mode.as_deref() != Some("eval_probe") {
        return Ok(());
    }
    let probe_id = req.eval_probe_id.as_deref().unwrap_or("");
    let expected_ns = probe_namespace(req.org_id.as_deref(), &req.project_id, probe_id);
    if resp.mode.as_deref() != Some("eval_probe")
        || resp.eval_probe_id.as_deref() != Some(probe_id)
        || resp.project_id != req.project_id
        || resp.org_id != req.org_id
        || resp.revision.as_deref() != Some(req.revision.as_str())
        || resp.namespace.as_deref() != Some(expected_ns.as_str())
    {
        bail!("Engine response did not confirm the requested isolated eval_probe binding");
    }
    Ok(())
}

impl EngineMemoryClient {
    /// Activate an isolated candidate, retiring our requested handle if the server
    /// commits it but the reply is missing, malformed, or fails validation.
    pub async fn activate_learning_probe(
        &self,
        req: &EngineLearningActivateRequest,
    ) -> Result<EngineLearningActivateResponse> {
        validate_probe_request(req)?;
        if req.mode.as_deref() != Some("eval_probe") {
            bail!("isolated activation requires mode=eval_probe");
        }
        let probe_id = req.eval_probe_id.as_deref().expect("validated probe ID");
        match self.activate_learning(req).await {
            Ok(activated) => Ok(activated),
            Err(activation_error) => {
                if let Err(cleanup_error) = self
                    .deactivate_learning_probe(
                        req.org_id.as_deref(),
                        &req.project_id,
                        req.model.as_deref(),
                        probe_id,
                    )
                    .await
                {
                    bail!("candidate activation failed: {activation_error:#}; isolated probe `{probe_id}` cleanup failed: {cleanup_error:#}");
                }
                Err(activation_error.context("activating isolated candidate revision"))
            }
        }
    }

    /// Generate against the caller's isolated candidate without selecting a private
    /// SKU directly. Engine still verifies the caller's project membership and
    /// evaluator/admin authority; this header is only the probe selector.
    pub async fn chat_completion_eval_probe(
        &self,
        model: &str,
        org_id: Option<&str>,
        project_id: &str,
        probe_id: &str,
        prompt: &str,
    ) -> Result<ChatCompletionReply> {
        let (code, reply, body) = self
            .chat_completion_raw_status_with_probe(
                model,
                org_id,
                Some(project_id),
                prompt,
                Some(probe_id),
            )
            .await?;
        match reply {
            Some(reply) => Ok(reply),
            None => bail!("isolated eval probe chat failed ({code}): {body}"),
        }
    }

    /// Remove exactly this evaluation binding. Never omit the probe ID or fall
    /// back to production deactivation when the server cannot confirm cleanup.
    pub async fn deactivate_learning_probe(
        &self,
        org_id: Option<&str>,
        project_id: &str,
        model: Option<&str>,
        probe_id: &str,
    ) -> Result<EngineLearningDeactivateResponse> {
        validate_probe_id(probe_id)?;
        self.deactivate_learning_scoped(org_id, project_id, model, Some(probe_id))
            .await
    }
}
