//! Project learning policy (`.hanzo/project.toml`), scope definitions, and local `.hanzo/.gitignore` management.

use std::fmt;
use std::path::{Component, Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Default model name bound to continuous project-local learning.
pub const DEFAULT_MODEL: &str = "zen7";
/// Default relative weights directory under the project workspace.
pub const DEFAULT_WEIGHTS_DIR: &str = ".hanzo/weights";
/// Default maximum disk budget (MiB) for project-local weights.
pub const DEFAULT_MAX_WEIGHTS_MB: u64 = 256;
/// Relative path to the project configuration file.
pub const PROJECT_TOML_REL: &str = ".hanzo/project.toml";
/// Relative path to the local `.hanzo/.gitignore` file.
pub const HANZO_GITIGNORE_REL: &str = ".hanzo/.gitignore";

/// Root schema for `.hanzo/project.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProjectConfig {
    pub learning: LearningPolicy,
}

/// Execution mode for continuous project-local learning.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LearningMode {
    #[default]
    Local,
    Hybrid,
    Off,
}

impl LearningMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            LearningMode::Local => "local",
            LearningMode::Hybrid => "hybrid",
            LearningMode::Off => "off",
        }
    }
}

/// Promotion policy after compilation and verification.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AutoPromote {
    #[default]
    Verified,
    Manual,
    Off,
}

impl AutoPromote {
    pub const fn as_str(self) -> &'static str {
        match self {
            AutoPromote::Verified => "verified",
            AutoPromote::Manual => "manual",
            AutoPromote::Off => "off",
        }
    }
}

/// Memory substrate configuration (`[learning.memory]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryPolicy {
    pub engram: bool,
    pub compressed_deltas: bool,
    pub lora: bool,
}

impl Default for MemoryPolicy {
    fn default() -> Self {
        Self {
            engram: true,
            compressed_deltas: true,
            lora: false,
        }
    }
}

/// Scope isolation policy (`[learning.scope]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ScopePolicy {
    pub project: bool,
    pub agent: bool,
    pub share_verified_experiences: bool,
}

impl Default for ScopePolicy {
    fn default() -> Self {
        Self {
            project: true,
            agent: true,
            share_verified_experiences: false,
        }
    }
}

/// Fail-closed privacy posture (`[learning.privacy]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PrivacyPolicy {
    pub upload_weights: bool,
    pub upload_experiences: bool,
    pub exclude_secrets: bool,
}

impl Default for PrivacyPolicy {
    fn default() -> Self {
        Self {
            upload_weights: false,
            upload_experiences: false,
            exclude_secrets: true,
        }
    }
}

/// Resource and disk budget guardrails (`[learning.budget]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BudgetPolicy {
    pub max_weights_mb: u64,
    pub yield_to_inference: bool,
}

impl Default for BudgetPolicy {
    fn default() -> Self {
        Self {
            max_weights_mb: DEFAULT_MAX_WEIGHTS_MB,
            yield_to_inference: true,
        }
    }
}

/// External semantic compiler & local Engine activation settings (`[learning.compiler]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CompilerPolicy {
    /// Path or binary name for the real semantic compiler (e.g. `zen7_semantic_compiler`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bin: Option<String>,
    /// Optional local `hanzo-engine` URL (e.g. `http://127.0.0.1:1234`) exposing `/v1/memory/banks*`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_url: Option<String>,
    /// Optional env var name holding the Engine memory admin bearer token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub admin_token_env: Option<String>,
}

/// `[learning]` section of `.hanzo/project.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LearningPolicy {
    pub enabled: bool,
    /// Measure corrections locally, without recording or applying learning data.
    /// The user must also pass `--learn` for each observed session.
    pub shadow_eval: bool,
    pub model: String,
    pub mode: LearningMode,
    pub weights_dir: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    pub auto_compile: bool,
    pub require_eval: bool,
    pub auto_promote: AutoPromote,
    pub memory: MemoryPolicy,
    pub scope: ScopePolicy,
    pub privacy: PrivacyPolicy,
    pub budget: BudgetPolicy,
    pub compiler: CompilerPolicy,
}

impl Default for LearningPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            shadow_eval: false,
            model: DEFAULT_MODEL.to_string(),
            mode: LearningMode::Local,
            weights_dir: DEFAULT_WEIGHTS_DIR.to_string(),
            org_id: None,
            auto_compile: true,
            require_eval: true,
            auto_promote: AutoPromote::Verified,
            memory: MemoryPolicy::default(),
            scope: ScopePolicy::default(),
            privacy: PrivacyPolicy::default(),
            budget: BudgetPolicy::default(),
            compiler: CompilerPolicy::default(),
        }
    }
}

impl LearningPolicy {
    pub(crate) fn ensure_updates_allowed(&self) -> Result<()> {
        if self.shadow_eval {
            bail!("learning updates are disabled while learning.shadow_eval is true");
        }
        Ok(())
    }

    /// Validate policy invariants and resolve the weights directory inside `project_root`.
    pub fn resolve_weights_dir(&self, project_root: &Path) -> Result<PathBuf> {
        let rel = Path::new(&self.weights_dir);
        if rel.is_absolute() {
            bail!(
                "learning.weights_dir must be relative to the project root, got '{}'",
                self.weights_dir
            );
        }
        for comp in rel.components() {
            match comp {
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    bail!(
                        "learning.weights_dir must stay inside the project workspace, got '{}'",
                        self.weights_dir
                    );
                }
                Component::CurDir | Component::Normal(_) => {}
            }
        }
        if self.weights_dir.trim().is_empty() {
            bail!("learning.weights_dir cannot be empty");
        }
        Ok(project_root.join(rel))
    }

    /// Enforce privacy policy before contacting an inference/compiler endpoint.
    ///
    /// When `upload_weights` or `upload_experiences` is `false` (the fail-closed
    /// default), only loopback hosts (`127.0.0.1`, `localhost`, `::1`) may be contacted.
    pub fn ensure_endpoint_allowed(&self, engine_url: &str) -> Result<()> {
        if self.privacy.upload_weights && self.privacy.upload_experiences {
            return Ok(());
        }
        let parsed = reqwest::Url::parse(engine_url)
            .with_context(|| format!("invalid engine URL '{engine_url}'"))?;
        let host = parsed.host_str().unwrap_or_default();
        let is_loopback = matches!(host, "127.0.0.1" | "localhost" | "::1" | "[::1]");
        if !is_loopback {
            bail!(
                "refusing to send project learning data to non-local endpoint '{engine_url}' \
                 while privacy.upload_weights={} / privacy.upload_experiences={}",
                self.privacy.upload_weights,
                self.privacy.upload_experiences
            );
        }
        Ok(())
    }

    /// Maximum allowed weights directory footprint in bytes.
    pub fn max_weights_bytes(&self) -> u64 {
        self.budget.max_weights_mb.saturating_mul(1024 * 1024)
    }
}

/// Scope boundary for facts, experiences, and compiled weight revisions.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum WeightScope {
    Project,
    Agent(String),
    Domain,
    Personal,
    Org,
}

impl WeightScope {
    /// Sanitize an agent role name (`architect`, `developer`, `reviewer`, etc.).
    pub fn agent(role: impl AsRef<str>) -> Result<Self> {
        let role = sanitize_role(role.as_ref())?;
        Ok(WeightScope::Agent(role))
    }

    /// Parse canonical scope string (`project`, `agent/<role>`, `domain`, `personal`, `org`).
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("project") {
            return Ok(WeightScope::Project);
        }
        if trimmed.eq_ignore_ascii_case("domain") {
            return Ok(WeightScope::Domain);
        }
        if trimmed.eq_ignore_ascii_case("personal") {
            return Ok(WeightScope::Personal);
        }
        if trimmed.eq_ignore_ascii_case("org") {
            return Ok(WeightScope::Org);
        }
        if let Some(role) = trimmed.strip_prefix("agent/") {
            return WeightScope::agent(role);
        }
        bail!(
            "invalid learning scope '{raw}': expected `project`, `agent/<role>`, `domain`, `personal`, or `org`"
        )
    }

    /// Canonical string representation stored in manifests, JSONL, and safetensors metadata.
    pub fn as_canonical(&self) -> String {
        match self {
            WeightScope::Project => "project".to_string(),
            WeightScope::Agent(role) => format!("agent/{role}"),
            WeightScope::Domain => "domain".to_string(),
            WeightScope::Personal => "personal".to_string(),
            WeightScope::Org => "org".to_string(),
        }
    }

    /// Return the agent role if this is an `agent/<role>` scope.
    pub fn agent_role(&self) -> Option<&str> {
        match self {
            WeightScope::Agent(role) => Some(role.as_str()),
            _ => None,
        }
    }
}

impl fmt::Display for WeightScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.as_canonical())
    }
}

impl Serialize for WeightScope {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.as_canonical())
    }
}

impl<'de> Deserialize<'de> for WeightScope {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        WeightScope::parse(&s).map_err(serde::de::Error::custom)
    }
}

/// Validate and normalize an agent role identifier so it is safe as a single path segment.
pub fn sanitize_role(raw: &str) -> Result<String> {
    let role = raw.trim().to_ascii_lowercase();
    if role.is_empty() {
        bail!("agent role cannot be empty");
    }
    if role.len() > 64 {
        bail!("agent role '{role}' exceeds maximum length of 64 characters");
    }
    if role == "." || role == ".." {
        bail!("agent role cannot be '.' or '..'");
    }
    if !role
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_'))
    {
        bail!(
            "agent role '{raw}' contains invalid characters (allowed: lowercase ASCII letters, digits, '-', '_')"
        );
    }
    Ok(role)
}

/// Load `.hanzo/project.toml` if present, or return fail-closed defaults when absent.
pub fn load_project_config(project_root: &Path) -> Result<ProjectConfig> {
    let path = project_root.join(PROJECT_TOML_REL);
    if !path.is_file() {
        return Ok(ProjectConfig::default());
    }
    let raw = std::fs::read_to_string(&path)
        .with_context(|| format!("reading {}", path.display()))?;
    let cfg: ProjectConfig =
        toml::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
    // Validate path containment eagerly on load.
    let _ = cfg.learning.resolve_weights_dir(project_root)?;
    Ok(cfg)
}

/// Atomically persist `.hanzo/project.toml`.
pub fn save_project_config(project_root: &Path, cfg: &ProjectConfig) -> Result<PathBuf> {
    let _ = cfg.learning.resolve_weights_dir(project_root)?;
    let path = project_root.join(PROJECT_TOML_REL);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let rendered = toml::to_string_pretty(cfg).context("serializing .hanzo/project.toml")?;
    atomic_write(&path, rendered.as_bytes())?;
    Ok(path)
}

/// Ensure `.hanzo/.gitignore` excludes `weights/` and `memory/` locally without
/// touching tracked repository files.
pub fn ensure_hanzo_gitignore(project_root: &Path) -> Result<PathBuf> {
    let hanzo_dir = project_root.join(".hanzo");
    std::fs::create_dir_all(&hanzo_dir)
        .with_context(|| format!("creating {}", hanzo_dir.display()))?;
    let gitignore_path = project_root.join(HANZO_GITIGNORE_REL);

    let existing = if gitignore_path.is_file() {
        std::fs::read_to_string(&gitignore_path)
            .with_context(|| format!("reading {}", gitignore_path.display()))?
    } else {
        String::new()
    };

    let has_entry = |entry: &str| {
        existing.lines().any(|line| {
            let t = line.trim();
            t == entry || t == format!("/{entry}") || t == entry.trim_end_matches('/')
        })
    };

    let mut additions = Vec::new();
    if !has_entry("weights/") {
        additions.push("weights/");
    }
    if !has_entry("memory/") {
        additions.push("memory/");
    }

    if additions.is_empty() && gitignore_path.is_file() {
        return Ok(gitignore_path);
    }

    let mut updated = existing;
    if updated.is_empty() {
        updated.push_str("# Managed by Hanzo project-local learning — never commit weights or working memory\n");
    } else if !updated.ends_with('\n') {
        updated.push('\n');
    }
    for entry in additions {
        updated.push_str(entry);
        updated.push('\n');
    }
    atomic_write(&gitignore_path, updated.as_bytes())?;
    Ok(gitignore_path)
}

/// Check whether `.hanzo/.gitignore` currently excludes both `weights/` and `memory/`.
pub fn is_hanzo_gitignored(project_root: &Path) -> bool {
    let path = project_root.join(HANZO_GITIGNORE_REL);
    let Ok(raw) = std::fs::read_to_string(path) else {
        return false;
    };
    let has = |entry: &str| {
        raw.lines().any(|line| {
            let t = line.trim();
            t == entry || t == format!("/{entry}") || t == entry.trim_end_matches('/')
        })
    };
    has("weights/") && has("memory/")
}

/// Deterministic project identifier derived from git remote/root or canonical path.
pub fn compute_project_id(project_root: &Path) -> String {
    let repo = crate::context::Repo::capture(project_root);
    let basis = if let Some(remote) = repo.remote.as_deref().filter(|s| !s.is_empty()) {
        format!("remote:{remote}")
    } else if let Some(root) = repo.root.as_deref().filter(|s| !s.is_empty()) {
        format!("root:{root}")
    } else {
        let canonical = std::fs::canonicalize(project_root)
            .unwrap_or_else(|_| project_root.to_path_buf());
        format!("path:{}", canonical.display())
    };
    let digest = format!("{:x}", Sha256::digest(basis.as_bytes()));
    format!("proj_{}", &digest[..16])
}

/// Deterministic tenant/project namespace sent in Engine's `x-org-id` header and `.hmem`
/// `namespace` field to enforce strict cross-project and per-agent isolation.
pub fn compute_scope_namespace(project_id: &str, scope: &WeightScope) -> String {
    match scope {
        WeightScope::Project => project_id.to_string(),
        WeightScope::Agent(role) => format!("{project_id}:agent:{role}"),
        WeightScope::Domain => format!("{project_id}:domain"),
        WeightScope::Personal => format!("{project_id}:personal"),
        WeightScope::Org => format!("{project_id}:org"),
    }
}

/// Optional env var supplying the caller's organization identifier (`x-org-id`).
pub const ORG_ID_ENV: &str = "HANZO_ORG_ID";

/// Resolve the optional organization ID from explicit override, `[learning].org_id`, or `HANZO_ORG_ID`.
pub fn resolve_org_id(explicit: Option<&str>, policy: &LearningPolicy) -> Option<String> {
    explicit
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| {
            policy
                .org_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
        })
        .or_else(|| {
            std::env::var(ORG_ID_ENV)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
}

/// Canonical organization identifier used in `x-org-id` and `org:<o>:project:<p>:rev:<r>` SKUs.
pub fn effective_org_id(org_id: Option<&str>) -> String {
    org_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("local")
        .to_string()
}

/// Atomically write `bytes` to `path` via a sibling temporary file + `rename`.
pub(crate) fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("cannot atomically write path without parent: {}", path.display()))?;
    std::fs::create_dir_all(parent)
        .with_context(|| format!("creating parent dir {}", parent.display()))?;
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let nonce: u64 = rand::random();
    let tmp = parent.join(format!(".{file_name}.tmp.{nonce:016x}"));
    std::fs::write(&tmp, bytes)
        .with_context(|| format!("writing temp file {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| {
        let _ = std::fs::remove_file(&tmp);
        format!("atomically renaming {} -> {}", tmp.display(), path.display())
    })?;
    Ok(())
}
