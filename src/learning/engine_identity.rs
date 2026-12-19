//! The engine a measurement is pinned to.
//!
//! A checkpoint is verified on the engine's own port (`GET /v1/learning/identity`),
//! never through a gateway alias: an alias can fall back to another model and still
//! answer. A run that names a checkpoint refuses unless the engine serves exactly it.

use anyhow::{bail, Context, Result};

use super::compiler::EngineMemoryClient;
use super::format::{is_valid_sha256_hex, verify_real_identity_digests};
use super::policy::LearningPolicy;
use super::runtime::EngineLearningIdentity;

/// What the engine reported, after the pin held.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedEngine {
    pub url: String,
    /// The id requests are sent under: the engine's own, never an alias.
    pub model_id: String,
    pub base_model_sha256: String,
    pub tokenizer_sha256: String,
    /// `<engine_version>@<git_rev>`; both are required.
    pub build: String,
}

/// Probe the engine at `engine_url` and refuse unless it serves `expected_sha256`.
pub async fn verify(
    engine_url: &str,
    expected_sha256: &str,
    requested_model: Option<&str>,
    token: Option<String>,
) -> Result<VerifiedEngine> {
    let url = engine_url.trim().trim_end_matches('/').to_string();
    let policy = LearningPolicy::default();
    policy.ensure_endpoint_allowed(&url)?;
    let client = EngineMemoryClient::new(&url, token, &policy)?;
    let identity = client
        .learning_identity(requested_model, None, None)
        .await
        .with_context(|| format!("verifying the checkpoint served at {url}"))?;
    pin(&url, &identity, expected_sha256, requested_model)
}

/// The pin itself, on an identity already read.
pub fn pin(
    url: &str,
    identity: &EngineLearningIdentity,
    expected_sha256: &str,
    requested_model: Option<&str>,
) -> Result<VerifiedEngine> {
    if !is_valid_sha256_hex(expected_sha256) {
        bail!("the pinned checkpoint `{expected_sha256}` is not a 64-hex SHA-256");
    }
    verify_real_identity_digests(
        identity.base_model_sha256.as_deref(),
        identity.tokenizer_sha256.as_deref(),
        &identity.model_id,
    )
    .with_context(|| format!("engine at {url} reported no real checkpoint identity"))?;
    let actual = identity.base_model_sha256.as_deref().unwrap_or_default();
    if !actual.eq_ignore_ascii_case(expected_sha256) {
        bail!("checkpoint mismatch: the engine at {url} serves {actual}, the run is pinned to {expected_sha256}; refusing to measure");
    }
    if let Some(model) = requested_model.filter(|m| !m.trim().is_empty()) {
        if model != identity.model_id && !identity.loaded_models.iter().any(|m| m == model) {
            bail!("model `{model}` is not loaded on the engine at {url} (it serves `{}`); an alias is never substituted", identity.model_id);
        }
    }
    let build = match (identity.engine_version.as_deref(), identity.git_rev.as_deref()) {
        (Some(v), Some(r)) if !v.trim().is_empty() && !r.trim().is_empty() => format!("{}@{}", v.trim(), r.trim()),
        _ => bail!("engine at {url} reports no build (engine_version and git_rev are both required); refusing to measure"),
    };
    Ok(VerifiedEngine {
        url: url.to_string(),
        model_id: identity.model_id.clone(),
        base_model_sha256: actual.to_ascii_lowercase(),
        tokenizer_sha256: identity.tokenizer_sha256.clone().unwrap_or_default().to_ascii_lowercase(),
        build,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(base: Option<&str>) -> EngineLearningIdentity {
        EngineLearningIdentity {
            model_id: "zen7-35b".into(),
            loaded_models: vec!["zen7-35b".into()],
            base_model_sha256: base.map(str::to_string),
            tokenizer_sha256: Some("b2".repeat(32)),
            ple_supported: None,
            ple_head_width: None,
            ple_hash_fingerprint: None,
            engine_version: Some("1.7.110".into()),
            git_rev: Some("abcdef0".into()),
            active_projects: Vec::new(),
        }
    }

    #[test]
    fn the_pin_holds_only_for_the_checkpoint_it_names() {
        let sha = "a1".repeat(32);
        let ok = pin("http://127.0.0.1:3690", &identity(Some(&sha)), &sha.to_uppercase(), None).unwrap();
        assert_eq!(ok.base_model_sha256, sha);
        assert_eq!(ok.build, "1.7.110@abcdef0");
        let other = "c3".repeat(32);
        let err = pin("http://127.0.0.1:3690", &identity(Some(&sha)), &other, None).unwrap_err();
        assert!(err.to_string().contains("checkpoint mismatch"), "{err}");
    }

    #[test]
    fn a_missing_synthetic_or_unpinned_identity_is_refused() {
        let sha = "a1".repeat(32);
        assert!(pin("u", &identity(None), &sha, None).is_err());
        assert!(pin("u", &identity(Some(&"0".repeat(64))), &"0".repeat(64), None).is_err());
        assert!(pin("u", &identity(Some(&sha)), "zen7", None).is_err());
        let mut no_build = identity(Some(&sha));
        no_build.git_rev = None;
        assert!(pin("u", &no_build, &sha, None).unwrap_err().to_string().contains("no build"));
    }

    #[test]
    fn an_alias_is_never_substituted_for_a_loaded_model() {
        let sha = "a1".repeat(32);
        assert!(pin("u", &identity(Some(&sha)), &sha, Some("zen7-35b")).is_ok());
        let err = pin("u", &identity(Some(&sha)), &sha, Some("zen7")).unwrap_err();
        assert!(err.to_string().contains("alias"), "{err}");
    }
}
