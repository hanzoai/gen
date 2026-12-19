//! Real local semantic compiler bridge and `hanzo-engine` HTTP memory bank client.
//!
//! This module implements two explicit contracts:
//! 1. **Local semantic compiler binary contract** (`zen7_semantic_compiler` / `--compiler-bin` /
//!    `HANZO_SEMANTIC_COMPILER_BIN` / `[learning.compiler].bin`): exports a secret-redacted
//!    scoped [`CompilationPack`] JSON, invokes the compiler binary, and strictly verifies the
//!    returned `CompressedDeltaBundle` `.safetensors`, optional Engine `.hmem` bank, and
//!    [`CompilerReceipt`] (binding actual `base_model_sha256`, `tokenizer_sha256`,
//!    `content_sha256`, `trainable_variable_manifest`, and `encoding`).
//! 2. **Engine HTTP memory bank + chat completions client** matching `hanzo-server-core`'s exact
//!    routes and JSON schemas:
//!    - `GET  /v1/memory/banks`
//!    - `POST /v1/memory/banks/mount`
//!    - `POST /v1/memory/banks/unmount`
//!    - `POST /v1/memory/banks/rollback`
//!    - `POST /v1/chat/completions`
//!
//!    Always passes `x-org-id` for strict project namespace isolation and parses exact JSON
//!    response payloads (never trusting HTTP 200 alone).

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::format::{
    is_valid_sha256_hex, sha256_bytes, verify_compressed_delta_safetensors,
    verify_engine_hmem_file, verify_real_identity_digests, ArtifactChecksums, ArtifactKind,
    COMPILER_RECEIPT_FILE, DELTA_SAFETENSORS_FILE, PROJECT_HMEM_FILE,
};
use super::memory::{ExperienceEvent, MemoryFact};
use super::policy::{LearningPolicy, MemoryPolicy, WeightScope};
use super::redact::{contains_secret, LearningError};

/// Env var overriding the semantic compiler binary path.
pub const COMPILER_BIN_ENV: &str = "HANZO_SEMANTIC_COMPILER_BIN";
/// Env var overriding the local `hanzo-engine` URL.
pub const ENGINE_URL_ENV: &str = "HANZO_ENGINE_URL";

/// Scoped, secret-redacted compilation pack exported to the external semantic compiler.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompilationPack {
    pub pack_version: u32,
    pub project_id: String,
    pub namespace: String,
    pub scope: WeightScope,
    pub model: String,
    pub revision: String,
    pub git_rev: String,
    pub memory_policy: MemoryPolicy,
    pub evidence_ids: Vec<String>,
    pub facts: Vec<MemoryFact>,
    pub experiences: Vec<ExperienceEvent>,
}

/// Optional generated-answer evaluation harness receipt emitted by a compiler run that
/// verified generated answers through Engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompilerEvalHarnessReceipt {
    #[serde(default)]
    pub engine_verified: bool,
    pub baseline_pass_rate: f64,
    pub mounted_pass_rate: f64,
    pub cross_project_leakage_count: usize,
    pub rollback_restored: bool,
    pub probe_count: usize,
    pub passed: bool,
    #[serde(default)]
    pub summary: String,
}

/// Receipt JSON emitted by the real local semantic compiler (`compiler_receipt.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompilerReceipt {
    pub compiler_id: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_kind: Option<ArtifactKind>,
    pub base_model_sha256: String,
    pub tokenizer_sha256: String,
    pub content_sha256: String,
    pub encoding: String,
    #[serde(default)]
    pub trainable_variable_manifest: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compressed_delta_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hmem_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hmem_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bank_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_harness: Option<CompilerEvalHarnessReceipt>,
}

/// Discovered local semantic compiler binary ready to execute.
#[derive(Debug, Clone)]
pub struct ResolvedCompiler {
    pub bin: PathBuf,
    pub subcommand: &'static str,
    pub label: String,
}

/// Verified artifact bundle returned by [`invoke_local_compiler`].
#[derive(Debug, Clone)]
pub struct CompiledArtifactBundle {
    pub artifact_kind: ArtifactKind,
    pub receipt: CompilerReceipt,
    pub receipt_bytes: Vec<u8>,
    pub compressed_delta_bytes: Option<Vec<u8>>,
    pub project_hmem_bytes: Option<Vec<u8>>,
    pub bank_id: Option<String>,
    pub checksums: ArtifactChecksums,
}

fn resolve_executable(spec: &str) -> Option<PathBuf> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return None;
    }
    let candidate = Path::new(trimmed);
    if candidate.is_file() {
        return Some(candidate.to_path_buf());
    }
    crate::exe::find(trimmed)
}

fn hanzo_engine_supports_compile_memory(bin: &Path) -> bool {
    let Ok(out) = crate::exe::command(bin).arg("--help").output() else {
        return false;
    };
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    text.contains("compile-memory")
}

/// Resolve the real local semantic compiler binary according to precedence:
/// 1. Explicit `--compiler-bin` flag
/// 2. `HANZO_SEMANTIC_COMPILER_BIN` env var
/// 3. `[learning.compiler].bin` in `.hanzo/project.toml`
/// 4. Auto-discover `zen7_semantic_compiler` on `PATH`
/// 5. Auto-discover `hanzo-engine` on `PATH` ONLY if it advertises `compile-memory`
///
/// Returns `None` when no real compiler binary is configured or available on disk.
pub fn resolve_compiler_binary(
    cli_bin: Option<&str>,
    policy: &LearningPolicy,
) -> Option<ResolvedCompiler> {
    let explicit = cli_bin
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| {
            std::env::var(COMPILER_BIN_ENV)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            policy
                .compiler
                .bin
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
        });

    if let Some(spec) = explicit {
        let bin = resolve_executable(&spec)?;
        let is_engine = bin
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == "hanzo-engine" || n == "hanzo-engine.exe");
        let subcommand = if is_engine { "compile-memory" } else { "compile" };
        let label = format!("{} {subcommand}", bin.display());
        return Some(ResolvedCompiler {
            bin,
            subcommand,
            label,
        });
    }

    if let Some(bin) = crate::exe::find("zen7_semantic_compiler") {
        let label = format!("{} compile", bin.display());
        return Some(ResolvedCompiler {
            bin,
            subcommand: "compile",
            label,
        });
    }

    if let Some(bin) = crate::exe::find("hanzo-engine") {
        if hanzo_engine_supports_compile_memory(&bin) {
            let label = format!("{} compile-memory", bin.display());
            return Some(ResolvedCompiler {
                bin,
                subcommand: "compile-memory",
                label,
            });
        }
    }

    None
}

fn resolve_artifact_path(out_dir: &Path, maybe_rel: Option<&str>, default_name: &str) -> Result<PathBuf> {
    let raw = match maybe_rel.map(str::trim).filter(|s| !s.is_empty()) {
        Some(p) => PathBuf::from(p),
        None => out_dir.join(default_name),
    };
    let resolved = if raw.is_absolute() {
        raw
    } else {
        out_dir.join(raw)
    };
    let canon_out = std::fs::canonicalize(out_dir)
        .with_context(|| format!("canonicalizing compiler output dir {}", out_dir.display()))?;
    let canon_file = std::fs::canonicalize(&resolved)
        .with_context(|| format!("resolving compiler artifact {}", resolved.display()))?;
    if !canon_file.starts_with(&canon_out) {
        bail!(
            "refusing compiler artifact outside output directory: {}",
            resolved.display()
        );
    }
    Ok(canon_file)
}

/// Export the secret-redacted [`CompilationPack`], invoke the real local compiler binary,
/// and strictly verify every returned artifact and cryptographic digest.
pub async fn invoke_local_compiler(
    compiler: &ResolvedCompiler,
    policy: &LearningPolicy,
    pack: &CompilationPack,
) -> Result<CompiledArtifactBundle> {
    let pack_json = serde_json::to_vec_pretty(pack).context("serializing compilation pack")?;
    if policy.privacy.exclude_secrets {
        let pack_text = std::str::from_utf8(&pack_json)
            .context("compilation pack must be valid UTF-8")?;
        if contains_secret(pack_text) {
            return Err(LearningError::SecretDetected {
                kinds: vec!["compilation-pack-secret".to_string()],
            }
            .into());
        }
    }

    let work_dir = tempfile::tempdir().context("creating compiler staging tempdir")?;
    let pack_path = work_dir.path().join("compilation_pack.json");
    let out_dir = work_dir.path().join("out");
    std::fs::create_dir_all(&out_dir)?;
    std::fs::write(&pack_path, &pack_json)?;

    let mut std_cmd = crate::exe::command(&compiler.bin);
    std_cmd
        .arg(compiler.subcommand)
        .arg("--pack")
        .arg(&pack_path)
        .arg("--out-dir")
        .arg(&out_dir)
        .arg("--model")
        .arg(&pack.model)
        .arg("--project-id")
        .arg(&pack.project_id)
        .arg("--namespace")
        .arg(&pack.namespace)
        .arg("--revision")
        .arg(&pack.revision);
    let output = tokio::process::Command::from(std_cmd)
        .output()
        .await
        .with_context(|| format!("spawning semantic compiler `{}`", compiler.bin.display()))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        bail!(
            "semantic compiler `{}` exited with status {}:\nstdout: {}\nstderr: {}",
            compiler.bin.display(),
            output.status,
            stdout.trim(),
            stderr.trim()
        );
    }

    let receipt_path = out_dir.join(COMPILER_RECEIPT_FILE);
    let receipt_bytes = std::fs::read(&receipt_path).with_context(|| {
        format!(
            "compiler did not emit required `{COMPILER_RECEIPT_FILE}` at {}",
            receipt_path.display()
        )
    })?;
    if policy.privacy.exclude_secrets {
        let receipt_str = std::str::from_utf8(&receipt_bytes)
            .context("compiler_receipt.json must be valid UTF-8")?;
        if contains_secret(receipt_str) {
            return Err(LearningError::SecretDetected {
                kinds: vec!["compiler-receipt-secret".to_string()],
            }
            .into());
        }
    }

    let receipt: CompilerReceipt = serde_json::from_slice(&receipt_bytes)
        .context("parsing compiler_receipt.json from semantic compiler")?;

    if receipt.compiler_id.trim().is_empty() {
        bail!("compiler_receipt.json missing non-empty `compiler_id`");
    }
    if receipt.model != policy.model {
        bail!(
            "invalid artifact: compiler_receipt.json model mismatch: expected `{}`, got `{}`",
            policy.model,
            receipt.model
        );
    }
    verify_real_identity_digests(
        Some(receipt.base_model_sha256.as_str()),
        Some(receipt.tokenizer_sha256.as_str()),
        &policy.model,
    )
    .map_err(|e| anyhow!("invalid artifact: {e}"))?;
    if !is_valid_sha256_hex(&receipt.content_sha256) {
        bail!(
            "invalid artifact: compiler_receipt.json has invalid or placeholder `content_sha256`: `{}`",
            receipt.content_sha256
        );
    }
    if receipt.encoding.trim().is_empty() {
        bail!("invalid artifact: compiler_receipt.json missing non-empty `encoding`");
    }
    if let Some(ns) = receipt.namespace.as_deref() {
        if ns != pack.namespace {
            bail!(
                "invalid artifact: compiler_receipt.json namespace mismatch: expected `{}`, got `{ns}`",
                pack.namespace
            );
        }
    }
    let has_delta = receipt.compressed_delta_path.is_some()
        || out_dir.join(DELTA_SAFETENSORS_FILE).is_file()
        || out_dir.join("compressed_delta.safetensors").is_file();
    let has_hmem = receipt.hmem_path.is_some() || out_dir.join(PROJECT_HMEM_FILE).is_file();
    let artifact_kind = match (has_delta, has_hmem) {
        (true, true) => ArtifactKind::Hybrid,
        (true, false) => ArtifactKind::CompressedDeltaBundle,
        (false, true) => ArtifactKind::HmemMemoryBank,
        (false, false) => {
            bail!("invalid artifact: compiler produced neither `{DELTA_SAFETENSORS_FILE}` nor `{PROJECT_HMEM_FILE}`");
        }
    };
    if let Some(declared) = receipt.artifact_kind {
        if declared != artifact_kind {
            bail!(
                "invalid artifact: compiler_receipt.json declared artifact_kind `{declared}`, but emitted `{artifact_kind}`"
            );
        }
    }

    let (compressed_delta_bytes, actual_delta_sha) = if has_delta {
        if receipt.trainable_variable_manifest.is_empty() {
            bail!("invalid artifact: compiler_receipt.json must declare at least one entry in `trainable_variable_manifest`");
        }
        let default_delta_name = if out_dir.join(DELTA_SAFETENSORS_FILE).is_file() {
            DELTA_SAFETENSORS_FILE
        } else {
            "compressed_delta.safetensors"
        };
        let delta_path = resolve_artifact_path(
            &out_dir,
            receipt.compressed_delta_path.as_deref(),
            default_delta_name,
        )
        .map_err(|e| anyhow!("invalid artifact: {e}"))?;
        let bytes = std::fs::read(&delta_path)
            .with_context(|| format!("reading compiled delta {}", delta_path.display()))?;
        let sha = sha256_bytes(&bytes);
        if sha != receipt.content_sha256 {
            bail!(
                "invalid artifact: compiled delta SHA-256 mismatch: receipt declared `{}`, actual bytes are `{sha}`",
                receipt.content_sha256
            );
        }
        verify_compressed_delta_safetensors(&delta_path, &receipt.trainable_variable_manifest)
            .map_err(|e| anyhow!("invalid artifact: {e}"))?;
        (Some(bytes), sha)
    } else {
        (None, String::new())
    };

    let (project_hmem_bytes, project_hmem_sha256, bank_id) = if has_hmem {
        let hmem_path =
            resolve_artifact_path(&out_dir, receipt.hmem_path.as_deref(), PROJECT_HMEM_FILE)
                .map_err(|e| anyhow!("invalid artifact: {e}"))?;
        let header = verify_engine_hmem_file(
            &hmem_path,
            Some(&pack.namespace),
            policy.privacy.exclude_secrets,
        )
        .map_err(|e| anyhow!("invalid artifact: {e}"))?;
        let bytes = std::fs::read(&hmem_path)?;
        let sha = sha256_bytes(&bytes);
        if let Some(expected_hmem_sha) = receipt.hmem_sha256.as_deref() {
            if sha != expected_hmem_sha {
                bail!(
                    "invalid artifact: compiled .hmem SHA-256 mismatch: receipt declared `{expected_hmem_sha}`, actual `{sha}`"
                );
            }
        }
        if !has_delta && sha != receipt.content_sha256 {
            bail!(
                "invalid artifact: pure .hmem SHA-256 mismatch: receipt content_sha256 `{}` != `{sha}`",
                receipt.content_sha256
            );
        }
        (Some(bytes), Some(sha), Some(header.bank_id))
    } else {
        (None, None, receipt.bank_id.clone())
    };

    let receipt_sha = sha256_bytes(&receipt_bytes);
    let total_bytes = (compressed_delta_bytes.as_ref().map_or(0, Vec::len)
        + project_hmem_bytes.as_ref().map_or(0, Vec::len)
        + receipt_bytes.len()) as u64;

    let checksums = ArtifactChecksums {
        delta_safetensors_sha256: actual_delta_sha,
        project_hmem_sha256,
        compiler_receipt_sha256: receipt_sha,
        eval_receipt_sha256: None,
        content_sha256: receipt.content_sha256.clone(),
        encoding: receipt.encoding.clone(),
        trainable_variable_manifest: receipt.trainable_variable_manifest.clone(),
        total_bytes,
    };

    Ok(CompiledArtifactBundle {
        artifact_kind,
        receipt,
        receipt_bytes,
        compressed_delta_bytes,
        project_hmem_bytes,
        bank_id,
        checksums,
    })
}

/// Summary of one mounted `.hmem` bank returned by `GET /v1/memory/banks` (matches
/// `hanzo_engine::memory::MountedBankSummary`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineMountedBankSummary {
    pub bank_id: String,
    pub namespace: String,
    #[serde(default)]
    pub version: u32,
    #[serde(default)]
    pub head_width: usize,
    #[serde(default)]
    pub sparse_rows: usize,
    #[serde(default)]
    pub symbol_entries: usize,
    #[serde(default)]
    pub has_low_rank_delta: bool,
    #[serde(default)]
    pub estimated_bytes: usize,
    #[serde(default)]
    pub content_sha256: String,
}

/// Response of `GET /v1/memory/banks` (matches `hanzo_engine::memory::MemoryBanksStatus`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineMemoryBanksStatus {
    pub model_id: String,
    pub supported: bool,
    pub mvcc_rev: u32,
    pub active: bool,
    #[serde(default)]
    pub head_width: usize,
    #[serde(default)]
    pub ple_hash_fingerprint: String,
    #[serde(default)]
    pub total_sparse_rows: usize,
    #[serde(default)]
    pub total_estimated_bytes: usize,
    #[serde(default)]
    pub content_digest_sha256: String,
    #[serde(default)]
    pub banks: Vec<EngineMountedBankSummary>,
}

/// Response of `POST /v1/memory/banks/{mount,unmount,rollback}` (matches
/// `hanzo_engine::memory::MemoryBankMutationResponse`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineMemoryBankMutationResponse {
    pub model_id: String,
    pub action: String,
    pub mvcc_rev: u32,
    pub active_banks: usize,
    #[serde(default)]
    pub bank_id: Option<String>,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub bank: Option<EngineMountedBankSummary>,
    #[serde(default)]
    pub removed: bool,
}

/// Resolve the Engine admin bearer token from explicit flag, policy env var, or standard env vars.
pub fn resolve_engine_admin_token(
    explicit: Option<&str>,
    policy: &LearningPolicy,
) -> Option<String> {
    if let Some(tok) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(tok.to_string());
    }
    if let Some(env_name) = policy.compiler.admin_token_env.as_deref() {
        if let Ok(val) = std::env::var(env_name) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    for var in [
        "HANZO_IAM_TOKEN",
        "ENGINE_IAM_TOKEN",
        "ENGINE_MEMORY_ADMIN_TOKEN",
        "HANZO_MEMORY_ADMIN_TOKEN",
        "ENGINE_ADMIN_TOKEN",
        "HANZO_ADMIN_TOKEN",
    ] {
        if let Ok(val) = std::env::var(var) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// Resolve the local Engine base URL from CLI flag, `HANZO_ENGINE_URL`, `ENGINE_URL`, or
/// `[learning.compiler].engine_url`.
pub fn resolve_engine_url(cli_url: Option<&str>, policy: &LearningPolicy) -> Option<String> {
    cli_url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| {
            std::env::var(ENGINE_URL_ENV)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            std::env::var("ENGINE_URL")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            policy
                .compiler
                .engine_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
        })
}

/// Typed HTTP client for `hanzo-engine`'s `/v1/learning/*`, `/v1/memory/banks*`, and
/// `/v1/chat/completions` APIs.
#[derive(Debug, Clone)]
pub struct EngineMemoryClient {
    pub(super) base_url: String,
    pub(super) admin_token: Option<String>,
    pub(super) gateway_secret: Option<String>,
    pub(super) authorized_projects: Vec<String>,
    pub(super) http: reqwest::Client,
}

impl EngineMemoryClient {
    pub fn new(
        base_url: &str,
        admin_token: Option<String>,
        policy: &LearningPolicy,
    ) -> Result<Self> {
        policy.ensure_endpoint_allowed(base_url)?;
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(30))
            .no_proxy()
            .build()
            .context("building Engine HTTP client")?;
        let gateway_secret = std::env::var("ENGINE_GATEWAY_SHARED_SECRET")
            .ok()
            .or_else(|| std::env::var("HANZO_GATEWAY_SHARED_SECRET").ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let authorized_projects = std::env::var("HANZO_AUTHORIZED_PROJECTS")
            .ok()
            .or_else(|| std::env::var("ENGINE_AUTHORIZED_PROJECTS").ok())
            .map(|s| {
                s.split(',')
                    .map(|p| p.trim().to_string())
                    .filter(|p| !p.is_empty())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            admin_token,
            gateway_secret,
            authorized_projects,
            http,
        })
    }

    /// The same client that refuses every redirect. An identity probe that followed one
    /// would read some other server's checkpoint and report it as this engine's.
    pub fn without_redirects(mut self) -> Result<Self> {
        self.http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(30))
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .context("building Engine HTTP client")?;
        Ok(self)
    }

    /// Attach a trusted gateway shared secret (`x-hanzo-gateway-auth`) for hosted Engine calls.
    pub fn with_gateway_secret(mut self, secret: Option<String>) -> Self {
        self.gateway_secret = secret
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        self
    }

    /// Attach an explicit `x-hanzo-authorized-projects` membership allowlist for hosted Engine calls.
    pub fn with_authorized_projects(mut self, projects: Vec<String>) -> Self {
        self.authorized_projects = projects
            .into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        self
    }

    pub(super) fn apply_headers(
        &self,
        mut req: reqwest::RequestBuilder,
        namespace: Option<&str>,
        with_admin_auth: bool,
    ) -> reqwest::RequestBuilder {
        if let Some(ns) = namespace.filter(|s| !s.is_empty()) {
            req = req.header("x-org-id", ns);
        }
        if with_admin_auth {
            if let Some(tok) = self.admin_token.as_deref() {
                req = req.bearer_auth(tok);
            }
        }
        req
    }

    pub(super) fn apply_scoped_headers(
        &self,
        req: reqwest::RequestBuilder,
        org_id: Option<&str>,
        project_id: Option<&str>,
        with_admin_auth: bool,
    ) -> reqwest::RequestBuilder {
        self.apply_scoped_headers_with_probe(req, org_id, project_id, None, with_admin_auth)
    }

    pub(super) fn apply_scoped_headers_with_probe(
        &self,
        mut req: reqwest::RequestBuilder,
        org_id: Option<&str>,
        project_id: Option<&str>,
        eval_probe_id: Option<&str>,
        with_admin_auth: bool,
    ) -> reqwest::RequestBuilder {
        if let Some(org) = org_id.map(str::trim).filter(|s| !s.is_empty()) {
            req = req.header("x-org-id", org);
        }
        if let Some(pid) = project_id.map(str::trim).filter(|s| !s.is_empty()) {
            req = req.header("x-project-id", pid);
        }
        if let Some(probe) = eval_probe_id.map(str::trim).filter(|s| !s.is_empty()) {
            req = req
                .header("x-hanzo-eval-probe-id", probe)
                .header("x-hanzo-eval-probe", probe);
        }
        if let Some(gw) = self.gateway_secret.as_deref() {
            req = req.header("x-hanzo-gateway-auth", gw);
        }
        if self.gateway_secret.is_some() || (with_admin_auth && self.admin_token.is_some()) {
            if !self.authorized_projects.is_empty() {
                req = req.header(
                    "x-hanzo-authorized-projects",
                    self.authorized_projects.join(","),
                );
            } else if let Some(pid) = project_id.map(str::trim).filter(|s| !s.is_empty()) {
                req = req.header("x-hanzo-authorized-projects", pid);
            }
        } else if !self.authorized_projects.is_empty() {
            req = req.header(
                "x-hanzo-authorized-projects",
                self.authorized_projects.join(","),
            );
        }
        if with_admin_auth {
            if let Some(tok) = self.admin_token.as_deref() {
                req = req.bearer_auth(tok);
            }
        }
        req
    }

    /// `GET /v1/memory/banks` (`?model=<optional>`) — inspect active mounted banks & MVCC rev.
    pub async fn list_banks(
        &self,
        model: Option<&str>,
        namespace: Option<&str>,
    ) -> Result<EngineMemoryBanksStatus> {
        let mut url = format!("{}/v1/memory/banks", self.base_url);
        if let Some(m) = model.filter(|s| !s.is_empty()) {
            url.push_str(&format!("?model={m}"));
        }
        let resp = self
            .apply_headers(self.http.get(&url), namespace, false)
            .send()
            .await
            .with_context(|| format!("GET {url}"))?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("GET {url} failed ({status}): {body}");
        }
        let parsed: EngineMemoryBanksStatus = serde_json::from_str(&body)
            .with_context(|| format!("invalid JSON response from GET {url}: {body}"))?;
        if parsed.model_id.trim().is_empty() {
            bail!("GET {url} returned empty model_id");
        }
        Ok(parsed)
    }

    /// `POST /v1/memory/banks/mount` — atomically mount a compiled `.hmem` bank for `namespace`.
    /// NEVER accepts `.safetensors` files (`CompressedDeltaBundle` must use `/v1/learning/activate`).
    pub async fn mount_bank(
        &self,
        hmem_path: &Path,
        model: Option<&str>,
        namespace: &str,
    ) -> Result<EngineMemoryBankMutationResponse> {
        if hmem_path.extension().and_then(|e| e.to_str()) != Some("hmem") {
            bail!(
                "refusing to send non-.hmem artifact `{}` to POST /v1/memory/banks/mount — use POST /v1/learning/activate for CompressedDeltaBundle (.safetensors)",
                hmem_path.display()
            );
        }
        let canon = std::fs::canonicalize(hmem_path)
            .with_context(|| format!("canonicalizing .hmem path {}", hmem_path.display()))?;
        let url = format!("{}/v1/memory/banks/mount", self.base_url);
        let payload = json!({
            "path": canon.display().to_string(),
            "model": model,
        });
        let resp = self
            .apply_headers(self.http.post(&url).json(&payload), Some(namespace), true)
            .send()
            .await
            .with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("POST {url} failed ({status}): {body}");
        }
        let parsed: EngineMemoryBankMutationResponse = serde_json::from_str(&body)
            .with_context(|| format!("invalid JSON response from POST {url}: {body}"))?;
        if parsed.action != "mount" {
            bail!(
                "POST {url} returned unexpected action `{}` (expected `mount`)",
                parsed.action
            );
        }
        if parsed.active_banks == 0 {
            bail!("POST {url} reported active_banks=0 after mount");
        }
        if let Some(resp_ns) = parsed.namespace.as_deref() {
            if resp_ns != namespace {
                bail!(
                    "POST {url} mounted bank in unexpected namespace `{resp_ns}` (expected `{namespace}`)"
                );
            }
        }
        Ok(parsed)
    }

    /// `POST /v1/memory/banks/unmount` — unmount a `.hmem` bank by `bank_id` and optional `namespace`.
    pub async fn unmount_bank(
        &self,
        bank_id: &str,
        namespace: Option<&str>,
        model: Option<&str>,
    ) -> Result<EngineMemoryBankMutationResponse> {
        let url = format!("{}/v1/memory/banks/unmount", self.base_url);
        let payload = json!({
            "bank_id": bank_id,
            "namespace": namespace,
            "model": model,
        });
        let resp = self
            .apply_headers(self.http.post(&url).json(&payload), namespace, true)
            .send()
            .await
            .with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("POST {url} failed ({status}): {body}");
        }
        let parsed: EngineMemoryBankMutationResponse = serde_json::from_str(&body)
            .with_context(|| format!("invalid JSON response from POST {url}: {body}"))?;
        if parsed.action != "unmount" {
            bail!(
                "POST {url} returned unexpected action `{}` (expected `unmount`)",
                parsed.action
            );
        }
        Ok(parsed)
    }

    /// `POST /v1/memory/banks/rollback` — roll back Engine memory banks to a retained MVCC revision.
    pub async fn rollback_banks(
        &self,
        target_rev: u32,
        model: Option<&str>,
        namespace: &str,
    ) -> Result<EngineMemoryBankMutationResponse> {
        let url = format!("{}/v1/memory/banks/rollback", self.base_url);
        let payload = json!({
            "target_rev": target_rev,
            "model": model,
        });
        let resp = self
            .apply_headers(self.http.post(&url).json(&payload), Some(namespace), true)
            .send()
            .await
            .with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("POST {url} failed ({status}): {body}");
        }
        let parsed: EngineMemoryBankMutationResponse = serde_json::from_str(&body)
            .with_context(|| format!("invalid JSON response from POST {url}: {body}"))?;
        if parsed.action != "rollback" {
            bail!(
                "POST {url} returned unexpected action `{}` (expected `rollback`)",
                parsed.action
            );
        }
        if parsed.mvcc_rev != target_rev {
            bail!(
                "POST {url} reported mvcc_rev={} after rollback to target_rev={target_rev}",
                parsed.mvcc_rev
            );
        }
        Ok(parsed)
    }

    /// `POST /v1/chat/completions` — run a deterministic generated-answer probe scoped by `x-org-id`.
    pub async fn chat_completion(
        &self,
        model: &str,
        namespace: &str,
        prompt: &str,
    ) -> Result<String> {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let payload = json!({
            "model": model,
            "messages": [
                { "role": "user", "content": prompt }
            ],
            "temperature": 0.0,
        });
        let resp = self
            .apply_headers(self.http.post(&url).json(&payload), Some(namespace), false)
            .send()
            .await
            .with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("POST {url} failed ({status}): {body}");
        }
        let parsed: Value = serde_json::from_str(&body)
            .with_context(|| format!("invalid JSON response from POST {url}: {body}"))?;
        let content = parsed
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("POST {url} response missing choices[0].message.content"))?;
        Ok(content.to_string())
    }
}
