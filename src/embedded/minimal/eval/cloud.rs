//! The fail-closed placement policy guard and the credential the cloud client signs in with. Nothing
//! here reads or writes a result: a score is made by the cloud (`remote.rs`).

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::fmt;

use crate::host::{Command as HostCommand, Host, Provider, BRAND};

/// Structured fail-closed error returned when local placement policy forbids
/// remote Hanzo Cloud egress (`run` or `show`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlacementPolicyError {
    pub code: String,
    pub placement: String,
    pub air_gapped: bool,
    pub local_only: bool,
    pub reason: String,
}

impl fmt::Display for PlacementPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} (placement={}, air_gapped={}, local_only={}): {}",
            self.code, self.placement, self.air_gapped, self.local_only, self.reason
        )
    }
}

impl std::error::Error for PlacementPolicyError {}

fn is_env_truthy(val: Option<&str>) -> bool {
    matches!(
        val.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

/// Pure fail-closed placement policy evaluator.
///
/// Refuses remote Cloud egress whenever:
/// - `HANZO_PLACEMENT` is `sovereign` (case-insensitive, trimmed), OR
/// - `HANZO_AIRGAPPED` is truthy (`1`, `true`, `yes`, `on`), OR
/// - `HANZO_LOCAL_ONLY` is truthy (`1`, `true`, `yes`, `on`).
///
/// Allows normal egress under `cloud`, `hybrid`, `private`, or unset placement
/// when neither `HANZO_AIRGAPPED` nor `HANZO_LOCAL_ONLY` is enabled.
pub fn check_cloud_egress_policy(
    placement: Option<&str>,
    airgapped: Option<&str>,
    local_only: Option<&str>,
) -> std::result::Result<(), PlacementPolicyError> {
    let air_gapped = is_env_truthy(airgapped);
    let local_only_flag = is_env_truthy(local_only);
    let placement_norm = placement
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    if placement_norm == "sovereign" || air_gapped || local_only_flag {
        let mut triggers = Vec::new();
        if placement_norm == "sovereign" {
            triggers.push("HANZO_PLACEMENT=sovereign");
        }
        if air_gapped {
            triggers.push("HANZO_AIRGAPPED");
        }
        if local_only_flag {
            triggers.push("HANZO_LOCAL_ONLY");
        }
        return Err(PlacementPolicyError {
            code: "PLACEMENT_POLICY_DENIED".to_string(),
            placement: if placement_norm.is_empty() {
                "default".to_string()
            } else {
                placement_norm
            },
            air_gapped,
            local_only: local_only_flag,
            reason: format!(
                "remote Cloud sharing and fetching are disabled fail-closed by {}",
                triggers.join(", ")
            ),
        });
    }
    Ok(())
}

/// Evaluate fail-closed Cloud egress policy from the process environment.
pub fn check_cloud_egress_env() -> std::result::Result<(), PlacementPolicyError> {
    let placement = std::env::var("HANZO_PLACEMENT").ok();
    let airgapped = std::env::var("HANZO_AIRGAPPED").ok();
    let local_only = std::env::var("HANZO_LOCAL_ONLY").ok();
    check_cloud_egress_policy(
        placement.as_deref(),
        airgapped.as_deref(),
        local_only.as_deref(),
    )
}

/// Resolve Hanzo Cloud API origin, bearer token, and org without leaking secrets.
pub async fn resolve_cloud_auth(
    api_override: Option<&str>,
    token_override: Option<&str>,
    org_override: Option<&str>,
) -> Result<(String, String, Option<String>)> {
    let host = HostCommand::found().await;
    let profile = host.profile().await;

    let api = api_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            std::env::var("HANZO_API_URL")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or_else(|| {
            if profile.api.trim().is_empty() {
                "https://api.hanzo.ai".to_string()
            } else {
                profile.api.clone()
            }
        });
    let api = api.trim_end_matches('/').trim_end_matches("/v1").to_string();

    if let Some(tok) = token_override.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok((api, tok.to_string(), org_override.map(str::to_string).or(profile.org)));
    }
    for key_env in ["HANZO_API_KEY", "HANZO_TOKEN"] {
        if let Ok(tok) = std::env::var(key_env) {
            let t = tok.trim();
            if !t.is_empty() {
                return Ok((api, t.to_string(), org_override.map(str::to_string).or(profile.org)));
            }
        }
    }
    if let Ok(Some(acct)) = host.account(BRAND).await {
        if !acct.token.trim().is_empty() {
            let org = org_override
                .map(str::to_string)
                .or(profile.org)
                .or(Some(acct.owner));
            return Ok((api, acct.token, org));
        }
    }
    if let Ok(Some(stored_key)) = host.key(Provider::Hanzo) {
        if !stored_key.trim().is_empty() {
            return Ok((api, stored_key, org_override.map(str::to_string).or(profile.org)));
        }
    }
    bail!(
        "no Hanzo Cloud credential found (sign in with `hanzo auth login` or set HANZO_API_KEY)"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_policy_refuses_sovereign_airgapped_and_local_only_fail_closed() {
        for sovereign in ["sovereign", "SOVEREIGN", " Sovereign "] {
            let err = check_cloud_egress_policy(Some(sovereign), None, None).unwrap_err();
            assert_eq!(err.code, "PLACEMENT_POLICY_DENIED");
            assert_eq!(err.placement, "sovereign");
            assert!(!err.air_gapped);
            assert!(!err.local_only);
        }

        for truthy in ["1", "true", "TRUE", " True "] {
            let err = check_cloud_egress_policy(Some("cloud"), Some(truthy), None).unwrap_err();
            assert_eq!(err.code, "PLACEMENT_POLICY_DENIED");
            assert!(err.air_gapped);

            let err2 = check_cloud_egress_policy(Some("hybrid"), None, Some(truthy)).unwrap_err();
            assert_eq!(err2.code, "PLACEMENT_POLICY_DENIED");
            assert!(err2.local_only);
        }
    }

    #[test]
    fn placement_policy_allows_cloud_hybrid_private_and_unset() {
        for allowed in [None, Some(""), Some("cloud"), Some("CLOUD"), Some("hybrid"), Some("private")] {
            assert!(
                check_cloud_egress_policy(allowed, None, None).is_ok(),
                "expected allowed for placement={allowed:?}"
            );
            assert!(
                check_cloud_egress_policy(allowed, Some("0"), Some("false")).is_ok(),
                "expected allowed for placement={allowed:?} with falsy flags"
            );
        }
    }
}
