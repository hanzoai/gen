//! Zero-double-load in-process Engine compilation client (`POST /v1/learning/compile` ->
//! `GET /v1/learning/jobs/{job_id}`) and fast localhost private-AI auto-detection.
//!
//! When a local private `hanzo-server` / Zen 7 instance is already resident in GPU memory,
//! invoking `POST /v1/learning/compile` with `tier = "tier2_fitted"` runs Tier 2 Closed-Form
//! Neural Edit + persistent incremental Woodbury RLS directly on the resident weights —
//! eliminating the 21–44 GiB duplicate model load and 4-minute cold disk reload.

use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

use super::compiler::{
    resolve_engine_admin_token, CompilationPack, CompiledArtifactBundle, CompilerReceipt,
    ENGINE_URL_ENV,
};
use super::format::{
    sha256_bytes, verify_compressed_delta_safetensors, verify_real_identity_digests,
    ArtifactChecksums, ArtifactKind, DELTA_SAFETENSORS_FILE, PROJECT_HMEM_FILE,
};
use super::policy::{LearningPolicy, PROJECT_TOML_REL};

/// Default loopback endpoints checked when auto-detecting a running local private Zen 7 AI.
pub const LOCAL_PRIVATE_AI_URLS: &[&str] = &["http://127.0.0.1:36900", "http://127.0.0.1:3690"];

/// Returns `true` when `url` targets localhost / loopback (local private AI only).
pub fn is_loopback_url(url: &str) -> bool {
    let lower = url.trim().to_ascii_lowercase();
    let rest = lower
        .strip_prefix("http://")
        .or_else(|| lower.strip_prefix("https://"))
        .unwrap_or(&lower);
    let host_port = rest.split('/').next().unwrap_or("");
    let host = if let Some(stripped) = host_port.strip_prefix('[') {
        stripped.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    matches!(host, "localhost" | "127.0.0.1" | "::1")
}

/// Timeout for probing `GET /v1/learning/identity`: fast (350ms) during speculative
/// auto-discovery, generous (15s) when the operator explicitly named an engine URL
/// (`--engine-url` or `HANZO_ENGINE_URL`) that may be serving concurrent GPU requests.
pub(crate) fn identity_probe_timeout(has_explicit_url: bool) -> Duration {
    if has_explicit_url {
        Duration::from_secs(15)
    } else {
        Duration::from_millis(350)
    }
}

/// Fast non-blocking (`350 ms` speculative, `15 s` when explicitly configured) probe
/// detecting whether a local private Zen 7 learning-capable Engine is currently running
/// and serving `/v1/learning/identity`.
pub async fn detect_local_private_ai(explicit_url: Option<&str>) -> Option<String> {
    let mut candidates: Vec<String> = Vec::new();
    let mut push_if_local = |u: &str| {
        let trimmed = u.trim().trim_end_matches('/');
        if !trimmed.is_empty()
            && is_loopback_url(trimmed)
            && !candidates.iter().any(|c| c == trimmed)
        {
            candidates.push(trimmed.to_string());
        }
    };
    let mut has_explicit = false;
    if let Some(u) = explicit_url.map(str::trim).filter(|s| !s.is_empty()) {
        has_explicit = true;
        push_if_local(u);
    }
    if let Ok(u) = std::env::var(ENGINE_URL_ENV) {
        if !u.trim().is_empty() {
            has_explicit = true;
        }
        push_if_local(&u);
    }
    for &u in LOCAL_PRIVATE_AI_URLS {
        push_if_local(u);
    }

    let timeout = identity_probe_timeout(has_explicit);
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_millis(if has_explicit { 2000 } else { 200 }))
        .timeout(timeout)
        .build()
        .ok()?;

    for base in candidates {
        let url = format!("{base}/v1/learning/identity");
        let Ok(resp) = client.get(&url).send().await else {
            continue;
        };
        if !resp.status().is_success() {
            continue;
        }
        let Ok(val) = resp.json::<Value>().await else {
            continue;
        };
        let has_model = val
            .get("model_id")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
        if has_model {
            return Some(base);
        }
    }
    None
}

/// A shadow project requires a human opt-in on each session. Never synthesize
/// the `--learn` flag via local Engine discovery for such a project.
pub fn project_explicitly_disabled_learning(cwd: &Path) -> bool {
    let path = cwd.join(PROJECT_TOML_REL);
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return false;
    };
    let Ok(cfg) = toml::from_str::<super::policy::ProjectConfig>(&raw) else {
        return false;
    };
    cfg.learning.shadow_eval || !cfg.learning.enabled
}

/// Submit a resident compile job (`POST /v1/learning/compile` or `POST /v1/neural-edit`,
/// returning HTTP `202 Accepted` with `{ job_id }`) and poll `GET /v1/learning/jobs/{job_id}`
/// until `status == "compiled"`, returning the verified `receipt` JSON object.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn submit_and_poll_compile_job(
    http: &reqwest::Client,
    base: &str,
    submit_url: &str,
    payload: &Value,
    admin_token: Option<&str>,
    org_id: Option<&str>,
    project_id: &str,
    eval_probe_id: Option<&str>,
) -> Result<Value> {
    let apply_headers = |mut req: reqwest::RequestBuilder| -> reqwest::RequestBuilder {
        if let Some(tok) = admin_token {
            req = req.header("authorization", format!("Bearer {tok}"));
        }
        if let Some(org) = org_id.map(str::trim).filter(|s| !s.is_empty()) {
            req = req.header("x-org-id", org);
        }
        req = req
            .header("x-project-id", project_id)
            .header("x-hanzo-authorized-projects", project_id);
        if let Some(probe) = eval_probe_id.map(str::trim).filter(|s| !s.is_empty()) {
            req = req
                .header("x-hanzo-eval-probe-id", probe)
                .header("x-hanzo-eval-probe", probe);
        }
        req
    };

    let resp = apply_headers(http.post(submit_url).json(payload))
        .send()
        .await
        .with_context(|| format!("POST {submit_url}"))?;
    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!("POST {submit_url} failed ({status}): {body}");
    }
    let submitted: Value = serde_json::from_str(&body)
        .with_context(|| format!("parsing POST {submit_url} response: {body}"))?;
    let job_id = submitted
        .get("job_id")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("POST {submit_url} missing job_id: {body}"))?
        .to_string();

    let job_url = format!("{base}/v1/learning/jobs/{job_id}");
    let deadline = Instant::now() + Duration::from_secs(180);
    loop {
        if Instant::now() > deadline {
            bail!("in-process Engine compile job `{job_id}` timed out after 180s");
        }
        let jresp = apply_headers(http.get(&job_url))
            .send()
            .await
            .with_context(|| format!("GET {job_url}"))?;
        let jstatus = jresp.status();
        let jbody = jresp.text().await.unwrap_or_default();
        if !jstatus.is_success() {
            bail!("GET {job_url} failed ({jstatus}): {jbody}");
        }
        let parsed: Value = serde_json::from_str(&jbody)
            .with_context(|| format!("parsing GET {job_url} response: {jbody}"))?;
        match parsed.get("status").and_then(Value::as_str).unwrap_or("") {
            "compiled" => {
                return parsed
                    .get("receipt")
                    .cloned()
                    .ok_or_else(|| anyhow!("job `{job_id}` compiled without receipt"));
            }
            "failed" => {
                let err = parsed
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown compiler error");
                bail!("in-process Engine compile job `{job_id}` failed: {err}");
            }
            _ => tokio::time::sleep(Duration::from_millis(100)).await,
        }
    }
}

/// Build explicit decision-prompted, deduplicated, revocation-filtered `facts` and `experiences`
/// payloads for Engine's `POST /v1/learning/compile` / `POST /v1/neural-edit`.
///
/// Prevents two P0 training bugs:
/// 1. Always attaches explicit `train_prompts` (reconstructed from the original task/decision
///    before human intervention) so Engine never splits a prose sentence halfway.
/// 2. Deduplicates linked `facts` and `experiences` (by `evidence_ref`, `correction_id`, and
///    normalized content) and excludes any revoked/superseded corrections.
pub fn build_deduplicated_compile_inputs(
    pack: &CompilationPack,
    project_root: Option<&Path>,
) -> (Vec<Value>, Vec<Value>) {
    let Ok(revoked) = project_root
        .map(|root| super::corrections::CorrectionStore::new(root).revoked_ids())
        .transpose()
    else {
        return Default::default();
    };
    let (revoked_c, revoked_f, revoked_e) = revoked.unwrap_or_default();

    let mut seen_exp_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut seen_corr_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut seen_texts: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut facts_json = Vec::new();

    for f in &pack.facts {
        if revoked_f.contains(&f.id) {
            continue;
        }
        if let Some(ref cid) = f.correction_id {
            if revoked_c.contains(cid) {
                continue;
            }
            seen_corr_ids.insert(cid.clone());
        }
        if let Some(ref eref) = f.evidence_ref {
            seen_exp_ids.insert(eref.clone());
        }
        let norm = f.text.trim().to_ascii_lowercase();
        if norm.is_empty() || !seen_texts.insert(norm) {
            continue;
        }
        let prompts = if !f.train_prompts.is_empty() {
            f.train_prompts.clone()
        } else {
            super::corrections::build_decision_train_prompts(
                None,
                f.rejected_decision.as_deref(),
                super::corrections::FeedbackKind::FactualCorrection,
                super::corrections::CorrectionScope::Project,
                &f.text,
            )
        };
        let mut obj = json!({
            "id": f.id,
            "text": f.text.trim(),
            "train_prompts": prompts,
        });
        if let Some(map) = obj.as_object_mut() {
            if let Some(ref cid) = f.correction_id {
                map.insert("correction_id".to_string(), Value::String(cid.clone()));
            }
            if let Some(ref rej) = f.rejected_decision {
                map.insert("rejected_decision".to_string(), Value::String(rej.clone()));
            }
        }
        facts_json.push(obj);
    }

    let mut exps_json = Vec::new();
    for e in &pack.experiences {
        if revoked_e.contains(&e.id) || seen_exp_ids.contains(&e.id) {
            continue;
        }
        let norm = e.summary.trim().to_ascii_lowercase();
        if norm.is_empty() || !seen_texts.insert(norm) {
            continue;
        }
        let prompts = super::corrections::build_decision_train_prompts(
            e.command.as_deref(),
            None,
            super::corrections::FeedbackKind::ProceduralCorrection,
            super::corrections::CorrectionScope::Project,
            &e.summary,
        );
        exps_json.push(json!({
            "id": e.id,
            "summary": e.summary.trim(),
            "train_prompts": prompts,
        }));
    }
    let _ = seen_corr_ids;
    (facts_json, exps_json)
}

/// Submits an in-process Tier 2 Closed-Form Neural Edit (+ optional persistent Woodbury RLS)
/// compile job directly to the already-resident `hanzo-server` (`POST /v1/learning/compile` ->
/// `GET /v1/learning/jobs/{job_id}`), avoiding any duplicate 35B model load.
pub async fn invoke_engine_in_process_compiler(
    engine_url: &str,
    admin_token: Option<&str>,
    org_id: Option<&str>,
    policy: &LearningPolicy,
    pack: &CompilationPack,
    out_dir: &Path,
    woodbury_state: Option<&Path>,
) -> Result<CompiledArtifactBundle> {
    policy.ensure_updates_allowed()?;
    policy.ensure_endpoint_allowed(engine_url)?;
    std::fs::create_dir_all(out_dir)
        .with_context(|| format!("creating in-process compile out_dir {}", out_dir.display()))?;
    let canon_out = std::fs::canonicalize(out_dir)
        .with_context(|| format!("canonicalizing {}", out_dir.display()))?;

    let token = resolve_engine_admin_token(admin_token, policy);
    let base = engine_url.trim().trim_end_matches('/');
    let http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(120))
        .build()
        .context("building Engine in-process compile HTTP client")?;

    let apply_headers = |mut req: reqwest::RequestBuilder| -> reqwest::RequestBuilder {
        if let Some(ref tok) = token {
            req = req.header("authorization", format!("Bearer {tok}"));
        }
        if let Some(org) = org_id.map(str::trim).filter(|s| !s.is_empty()) {
            req = req.header("x-org-id", org);
        }
        req = req
            .header("x-project-id", &pack.project_id)
            .header("x-hanzo-authorized-projects", &pack.project_id);
        req
    };

    let inferred_root = canon_out
        .ancestors()
        .find(|p| p.join(".hanzo").is_dir());
    if let Some(root) = inferred_root {
        super::correction_store::CorrectionStore::new(root)
            .ensure_evidence_active(&pack.evidence_ids)?;
    }
    let (facts_json, exps_json) = build_deduplicated_compile_inputs(pack, inferred_root);

    // Resolve short family aliases (e.g. `zen7`, `zen7-coder`) to the resident Engine model ID
    // (e.g. `Zen7-Coder-35B-A3B-mlx-4bit`) so fresh repos work out of the box without manual toml edits.
    let mut compile_model = pack.model.clone();
    if let Ok(id_resp) = apply_headers(http.get(format!("{base}/v1/learning/identity"))).send().await {
        if id_resp.status().is_success() {
            if let Ok(id_val) = id_resp.json::<Value>().await {
                if let Some(resolved) = resolve_resident_model_id(&pack.model, &id_val) {
                    compile_model = resolved;
                }
            }
        }
    }

    let mut payload = json!({
        "project_id": pack.project_id,
        "org_id": org_id,
        "scope": pack.scope.as_canonical(),
        "revision": pack.revision,
        "model": compile_model,
        "tier": "tier2_fitted",
        "facts": facts_json,
        "experiences": exps_json,
        "out_dir": canon_out.display().to_string(),
        "git_rev": pack.git_rev,
    });
    if let Some(wb) = woodbury_state {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert(
                "woodbury_state".to_string(),
                Value::String(wb.display().to_string()),
            );
        }
    }

    let submit_url = format!("{base}/v1/learning/compile");
    let receipt_val = submit_and_poll_compile_job(
        &http,
        base,
        &submit_url,
        &payload,
        token.as_deref(),
        org_id,
        &pack.project_id,
        None,
    )
    .await?;

    let delta_path = canon_out.join(DELTA_SAFETENSORS_FILE);
    let hmem_path = canon_out.join(PROJECT_HMEM_FILE);
    let has_delta = delta_path.is_file();
    let has_hmem = hmem_path.is_file();
    if !has_delta && !has_hmem {
        bail!(
            "in-process Engine compile wrote neither {} nor {}",
            delta_path.display(),
            hmem_path.display()
        );
    }
    let delta_bytes_opt = if has_delta {
        Some(
            std::fs::read(&delta_path)
                .with_context(|| format!("reading compiled {}", delta_path.display()))?,
        )
    } else {
        None
    };
    let hmem_bytes_opt = if has_hmem {
        Some(
            std::fs::read(&hmem_path)
                .with_context(|| format!("reading compiled {}", hmem_path.display()))?,
        )
    } else {
        None
    };
    let hmem_sha256 = hmem_bytes_opt.as_deref().map(sha256_bytes);
    let delta_sha256 = delta_bytes_opt.as_deref().map(sha256_bytes);
    let content_sha256 = delta_sha256
        .clone()
        .or_else(|| hmem_sha256.clone())
        .expect("verified non-empty artifact");

    let base_model_sha256 = receipt_val
        .get("base_model_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("Engine compiler receipt missing base_model_sha256"))?
        .to_string();
    let tokenizer_sha256 = receipt_val
        .get("tokenizer_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("Engine compiler receipt missing tokenizer_sha256"))?
        .to_string();
    verify_real_identity_digests(
        Some(&base_model_sha256),
        Some(&tokenizer_sha256),
        &pack.model,
    )?;

    let mut changed_modules: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    if let Some(arr) = receipt_val.get("changed_tensors").and_then(Value::as_array) {
        for v in arr {
            if let Some(name) = v.get("name").and_then(Value::as_str) {
                let module = name
                    .split_once(".delta.")
                    .map(|(prefix, _)| prefix)
                    .unwrap_or(name);
                if !module.trim().is_empty() {
                    changed_modules.insert(module.to_string());
                }
            }
        }
    }
    let changed_tensors: Vec<String> = changed_modules.into_iter().collect();
    if has_delta {
        if changed_tensors.is_empty() {
            bail!("invalid artifact: Engine in-process compile returned empty changed_tensors");
        }
        verify_compressed_delta_safetensors(&delta_path, &changed_tensors)?;
    }

    let artifact_kind = match (has_delta, has_hmem) {
        (true, true) => ArtifactKind::Hybrid,
        (true, false) => ArtifactKind::CompressedDeltaBundle,
        (false, true) => ArtifactKind::HmemMemoryBank,
        (false, false) => unreachable!(),
    };
    let encoding = if has_delta { "int8_per_row" } else { "hmem_v1" }.to_string();
    let receipt = CompilerReceipt {
        compiler_id: receipt_val
            .get("fitted_solver")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                if s.contains(':') {
                    s.to_string()
                } else {
                    format!("hanzo-engine:{s}")
                }
            })
            .or_else(|| {
                receipt_val
                    .get("tier_used")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .map(|t| format!("hanzo-engine:{t}"))
            })
            .unwrap_or_else(|| "hanzo-engine:in_process".to_string()),
        model: compile_model,
        artifact_kind: Some(artifact_kind),
        base_model_sha256,
        tokenizer_sha256,
        content_sha256: content_sha256.clone(),
        encoding: encoding.clone(),
        trainable_variable_manifest: changed_tensors.clone(),
        compressed_delta_path: has_delta.then(|| DELTA_SAFETENSORS_FILE.to_string()),
        hmem_path: has_hmem.then(|| PROJECT_HMEM_FILE.to_string()),
        hmem_sha256: hmem_sha256.clone(),
        bank_id: receipt_val
            .get("bank_id")
            .and_then(Value::as_str)
            .map(String::from),
        namespace: Some(pack.namespace.clone()),
        eval_harness: None,
    };
    let receipt_bytes = serde_json::to_vec_pretty(&receipt)?;
    let total_bytes = (delta_bytes_opt.as_ref().map_or(0, Vec::len)
        + hmem_bytes_opt.as_ref().map_or(0, Vec::len)
        + receipt_bytes.len()) as u64;
    let checksums = ArtifactChecksums {
        delta_safetensors_sha256: delta_sha256.unwrap_or_default(),
        project_hmem_sha256: hmem_sha256,
        compiler_receipt_sha256: sha256_bytes(&receipt_bytes),
        eval_receipt_sha256: None,
        content_sha256,
        encoding,
        trainable_variable_manifest: changed_tensors,
        total_bytes,
    };

    Ok(CompiledArtifactBundle {
        artifact_kind,
        receipt,
        receipt_bytes,
        compressed_delta_bytes: delta_bytes_opt,
        project_hmem_bytes: hmem_bytes_opt,
        bank_id: receipt_val
            .get("bank_id")
            .and_then(Value::as_str)
            .map(String::from),
        checksums,
    })
}

/// Resolution result for [`resolve_compiler_target`]: either a live resident Engine (preferred,
/// zero double-load) or an external local semantic compiler binary.
#[derive(Debug, Clone)]
pub enum CompilerTarget {
    InProcessEngine { url: String, label: String },
    LocalBinary(super::compiler::ResolvedCompiler),
}

impl CompilerTarget {
    pub fn label(&self) -> &str {
        match self {
            Self::InProcessEngine { label, .. } => label,
            Self::LocalBinary(c) => &c.label,
        }
    }
}

/// Prefer zero-double-load in-process Engine compilation when no explicit `--compiler-bin` /
/// `HANZO_SEMANTIC_COMPILER_BIN` override is set and a live learning-capable Engine is reachable.
///
/// When `resident_only` is `true` (automatic session-end consolidation), ONLY a live local
/// resident Engine target is permitted — external compiler binaries are NEVER resolved so an
/// automatic consolidation pass can never double-load model weights.
pub async fn resolve_compiler_target(
    cli_bin: Option<&str>,
    cli_engine_url: Option<&str>,
    cli_admin_token: Option<&str>,
    policy: &LearningPolicy,
    resident_only: bool,
) -> Option<CompilerTarget> {
    if resident_only {
        let explicit_url = super::compiler::resolve_engine_url(cli_engine_url, policy);
        if let Some(live_url) = detect_local_private_ai(explicit_url.as_deref()).await {
            let label = format!("engine:neural_edit@{live_url}");
            return Some(CompilerTarget::InProcessEngine {
                url: live_url,
                label,
            });
        }
        return None;
    }
    let explicit_bin = cli_bin
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .is_some()
        || std::env::var(super::compiler::COMPILER_BIN_ENV)
            .ok()
            .is_some_and(|s| !s.trim().is_empty());
    if !explicit_bin {
        let explicit_url = super::compiler::resolve_engine_url(cli_engine_url, policy);
        let has_token = super::compiler::resolve_engine_admin_token(cli_admin_token, policy).is_some();
        if explicit_url.is_some() || has_token {
            if let Some(live_url) = detect_local_private_ai(explicit_url.as_deref()).await {
                let label = format!("engine:neural_edit@{live_url}");
                return Some(CompilerTarget::InProcessEngine {
                    url: live_url,
                    label,
                });
            }
        }
    }
    super::compiler::resolve_compiler_binary(cli_bin, policy).map(CompilerTarget::LocalBinary)
}

/// Execute compilation strictly against the selected [`CompilerTarget`].
///
/// Never falls back silently from `InProcessEngine` to an external compiler binary: if the
/// resident Engine is busy, incompatible (e.g. missing in-process compile support), or errors,
/// the error propagates so the caller can keep evidence `Pending` without double-loading weights.
#[allow(clippy::too_many_arguments)]
pub async fn execute_compiler_target(
    target: &CompilerTarget,
    admin_token: Option<&str>,
    org_id: Option<&str>,
    policy: &LearningPolicy,
    pack: &CompilationPack,
    rev_dir: &Path,
    woodbury_state: Option<&Path>,
) -> Result<CompiledArtifactBundle> {
    match target {
        CompilerTarget::InProcessEngine { url, .. } => {
            invoke_engine_in_process_compiler(
                url,
                admin_token,
                org_id,
                policy,
                pack,
                rev_dir,
                woodbury_state,
            )
            .await
        }
        CompilerTarget::LocalBinary(resolved) => {
            super::compiler::invoke_local_compiler(resolved, policy, pack).await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_url_filter_only_allows_local_private_ai() {
        assert!(is_loopback_url("http://127.0.0.1:36900"));
        assert!(is_loopback_url("http://localhost:3690/v1"));
        assert!(is_loopback_url("http://[::1]:36900"));
        assert!(!is_loopback_url("https://api.hanzo.ai"));
        assert!(!is_loopback_url("http://10.0.0.5:36900"));
    }

    #[test]
    fn project_explicit_opt_out_detected_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!project_explicitly_disabled_learning(dir.path()));
        std::fs::create_dir_all(dir.path().join(".hanzo")).unwrap();
        std::fs::write(
            dir.path().join(".hanzo/project.toml"),
            "[learning]\nenabled = false\n",
        )
        .unwrap();
        assert!(project_explicitly_disabled_learning(dir.path()));
    }
}



/// Resolve a short policy alias (e.g. `zen7`, `zen7-coder`, `zen-coder`) to the resident
/// Engine's exact `model_id` from `GET /v1/learning/identity` (e.g. `Zen7-Coder-35B-A3B-mlx-4bit`).
pub(crate) fn resolve_resident_model_id(requested: &str, identity: &Value) -> Option<String> {
    let req = requested.trim();
    if req.is_empty() {
        return identity.get("model_id").and_then(Value::as_str).map(String::from);
    }
    let loaded: Vec<&str> = identity
        .get("loaded_models")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    if loaded.contains(&req) {
        return Some(req.to_string());
    }
    let req_norm = req.to_ascii_lowercase().replace("zen-coder", "zen7-coder");
    if let Some(m) = loaded.iter().find(|m| m.to_ascii_lowercase().starts_with(&req_norm)) {
        return Some((*m).to_string());
    }
    if let Some(primary) = identity
        .get("model_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let p_low = primary.to_ascii_lowercase();
        if p_low == req_norm
            || p_low.starts_with(&req_norm)
            || (req_norm.starts_with("zen7") && p_low.starts_with("zen7"))
        {
            return Some(primary.to_string());
        }
    }
    None
}

#[cfg(test)]
mod resident_model_tests {
    use super::*;

    #[test]
    fn resolves_short_zen7_aliases_to_resident_engine_model_id() {
        let id = json!({
            "model_id": "Zen7-Coder-35B-A3B-mlx-4bit",
            "loaded_models": ["Zen7-Coder-35B-A3B-mlx-4bit"]
        });
        assert_eq!(
            resolve_resident_model_id("zen7", &id).as_deref(),
            Some("Zen7-Coder-35B-A3B-mlx-4bit")
        );
        assert_eq!(
            resolve_resident_model_id("zen-coder", &id).as_deref(),
            Some("Zen7-Coder-35B-A3B-mlx-4bit")
        );
        assert_eq!(
            resolve_resident_model_id("Zen7-Coder-35B-A3B-mlx-4bit", &id).as_deref(),
            Some("Zen7-Coder-35B-A3B-mlx-4bit")
        );
        assert_eq!(resolve_resident_model_id("claude-opus-4", &id), None);
    }

    #[tokio::test]
    async fn resident_only_never_falls_back_to_external_compiler_and_keeps_pending() {
        use std::os::unix::fs::PermissionsExt;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for _ in 0..4 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let (status, body) = if req.starts_with("GET /v1/learning/identity") {
                    (
                        "200 OK",
                        r#"{"model_id":"zen7","loaded_models":["zen7"],"base_model_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","tokenizer_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}"#,
                    )
                } else {
                    (
                        "400 Bad Request",
                        r#"{"error":{"message":"tier2_fitted requires real model material (tier2_fit: target_module, base_weight, keys, values)"}}"#,
                    )
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        let td = tempfile::tempdir().unwrap();
        let root = td.path();
        let marker = root.join("external_compiler_ran.marker");
        let fake_bin = root.join("fake_external_compiler.sh");
        std::fs::write(
            &fake_bin,
            format!("#!/bin/sh\necho RAN > '{}'\nexit 0\n", marker.display()),
        )
        .unwrap();
        std::fs::set_permissions(&fake_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

        let engine_url = format!("http://127.0.0.1:{}", addr.port());
        let project_toml = root.join(".hanzo/project.toml");
        std::fs::create_dir_all(project_toml.parent().unwrap()).unwrap();
        std::fs::write(
            &project_toml,
            format!(
                "[learning]\nenabled = true\nmodel = \"zen7\"\nauto_compile = true\n\n[learning.compiler]\nbinary = \"{}\"\nengine_url = \"{engine_url}\"\n",
                fake_bin.display()
            ),
        )
        .unwrap();

        let pl = super::super::ProjectLearning::open(root).unwrap();
        pl.learn(
            "All internal services use ZAP.",
            super::super::WeightScope::Project,
            vec!["rpc".to_string()],
        )
        .unwrap();

        let sl = super::super::SessionLearning::activate(root, true, None).unwrap();
        let note = sl
            .consolidate_on_session_exit(Some(&engine_url), None)
            .await
            .expect("expected pending consolidation note");
        assert!(
            !marker.exists(),
            "resident_only consolidation MUST NEVER launch an external compiler binary"
        );
        assert!(
            note.contains("kept evidence pending") && !note.contains("via engine:neural_edit"),
            "unexpected consolidation exit note: {note}"
        );
        let hist = pl.history(&super::super::WeightScope::Project).unwrap();
        assert_eq!(hist.revisions.len(), 1);
        assert_eq!(
            hist.revisions[0].status,
            super::super::format::RevisionStatus::Pending
        );
        assert!(hist.revisions[0]
            .pending_reason
            .as_deref()
            .unwrap_or("")
            .contains("tier2_fitted requires real model material"));

        server.abort();
    }

    #[test]
    fn explicit_engine_url_uses_generous_identity_probe_timeout() {
        assert_eq!(identity_probe_timeout(false), Duration::from_millis(350));
        assert_eq!(identity_probe_timeout(true), Duration::from_secs(15));
    }
}
