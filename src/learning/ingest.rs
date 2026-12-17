//! Whole-repository source-to-memory ingestion for Zen 7 PLE (`.hmem`) and Tier 2 Neural Edit.
//!
//! Scans source files across Rust, Python, TypeScript/JavaScript, Go, and C/C++ with zero
//! external dependencies, extracts grounded symbols, exports, constants, module docstrings,
//! and explicit `INVARIANT:` / `SAFETY:` annotations, deduplicates against existing
//! `.hanzo/memory/facts.jsonl`, filters secrets fail-closed, persists verified facts with
//! `file:line` provenance, and optionally triggers `weights compile` -> `.hmem` + Tier 2
//! Closed-Form Neural Edit (`delta.safetensors`).

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use super::format::{CompileOptions, RevisionRecord, RevisionStatus};
use super::memory::SignalProvenance;
use super::policy::WeightScope;
use super::redact::contains_secret;
use super::ProjectLearning;

/// Default cap on scanned source files per ingestion run.
pub const DEFAULT_MAX_FILES: usize = 500;
/// Default cap on emitted facts per ingestion run.
pub const DEFAULT_MAX_FACTS: usize = 512;
/// Skip files larger than 512 KiB (generated bundles, lockfiles, vendored blobs).
const MAX_SOURCE_FILE_BYTES: u64 = 512 * 1024;
/// Maximum characters retained for a single constant value or doc snippet.
const MAX_SNIPPET_CHARS: usize = 180;

/// Directories skipped unconditionally during recursive repository scanning.
const IGNORED_DIRS: &[&str] = &[
    ".git",
    ".hanzo",
    ".hg",
    ".svn",
    "target",
    "node_modules",
    "dist",
    "build",
    "out",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".next",
    ".turbo",
    ".parcel-cache",
    "vendor",
    ".cargo",
    ".idea",
    ".vscode",
    "coverage",
    ".tox",
];

/// Supported source languages for zero-dependency structured fact extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceLanguage {
    Rust,
    Python,
    TypeScript,
    JavaScript,
    Go,
    Cpp,
}

impl SourceLanguage {
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "rs" => Some(Self::Rust),
            "py" => Some(Self::Python),
            "ts" | "tsx" | "mts" | "cts" => Some(Self::TypeScript),
            "js" | "jsx" | "mjs" | "cjs" => Some(Self::JavaScript),
            "go" => Some(Self::Go),
            "c" | "h" | "cc" | "cpp" | "cxx" | "hpp" | "hh" | "cu" | "cuh" => Some(Self::Cpp),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Python => "python",
            Self::TypeScript => "typescript",
            Self::JavaScript => "javascript",
            Self::Go => "go",
            Self::Cpp => "cpp",
        }
    }
}

/// One grounded repository fact extracted from a source file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractedRepoFact {
    pub kind: String,
    pub language: SourceLanguage,
    pub file: String,
    pub line: usize,
    pub symbol: String,
    pub text: String,
    pub tags: Vec<String>,
    pub evidence_ref: String,
}

/// Options controlling `hanzo weights ingest [DIR]`.
#[derive(Debug, Clone)]
pub struct IngestOptions {
    /// Directory to scan (defaults to `project_root`).
    pub dir: Option<PathBuf>,
    /// Target memory/weight scope (`Project` or `Agent(role)`).
    pub scope: WeightScope,
    /// When `true` (default), trigger `weights compile` immediately after persisting facts.
    pub compile: bool,
    /// Optional explicit semantic compiler binary path (auto-detected if omitted).
    pub compiler_bin: Option<String>,
    /// Optional local Engine URL (auto-detected on `127.0.0.1:36900` / `3690` if omitted).
    pub engine_url: Option<String>,
    /// Optional admin token for local Engine.
    pub admin_token: Option<String>,
    /// Maximum number of source files to scan.
    pub max_files: usize,
    /// Maximum number of extracted facts to keep.
    pub max_facts: usize,
}

impl Default for IngestOptions {
    fn default() -> Self {
        Self {
            dir: None,
            scope: WeightScope::Project,
            compile: true,
            compiler_bin: None,
            engine_url: None,
            admin_token: None,
            max_files: DEFAULT_MAX_FILES,
            max_facts: DEFAULT_MAX_FACTS,
        }
    }
}

/// Output of raw repository scanning prior to memory persistence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoScanOutput {
    pub root_dir: String,
    pub files_scanned: usize,
    pub languages: BTreeMap<String, usize>,
    pub extract_ms: f64,
    pub facts: Vec<ExtractedRepoFact>,
}

/// End-to-end report returned by `ProjectLearning::ingest_repo` and `hanzo weights ingest`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoIngestReport {
    pub root_dir: String,
    pub scope: WeightScope,
    pub files_scanned: usize,
    pub languages: BTreeMap<String, usize>,
    pub facts_extracted: usize,
    pub facts_recorded: usize,
    pub facts_deduplicated: usize,
    pub facts_skipped_secrets: usize,
    pub extract_ms: f64,
    pub compile_triggered: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<RevisionRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recorded_fact_ids: Vec<String>,
}

/// Scan `root_dir` deterministically and extract structured repository facts across
/// Rust, Python, TypeScript/JavaScript, Go, and C/C++.
pub fn extract_repo_facts(
    root_dir: &Path,
    max_files: usize,
    max_facts: usize,
) -> Result<RepoScanOutput> {
    if !root_dir.exists() {
        bail!("ingest directory does not exist: {}", root_dir.display());
    }
    let canon_root = std::fs::canonicalize(root_dir)
        .with_context(|| format!("canonicalizing ingest directory {}", root_dir.display()))?;
    let t0 = Instant::now();

    let mut source_files: Vec<(PathBuf, SourceLanguage)> = Vec::new();
    collect_source_files(&canon_root, &mut source_files, max_files)?;
    source_files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut languages: BTreeMap<String, usize> = BTreeMap::new();
    let mut facts: Vec<ExtractedRepoFact> = Vec::new();
    let mut seen_texts: HashSet<String> = HashSet::new();
    let mut files_scanned = 0usize;

    for (path, lang) in source_files {
        if facts.len() >= max_facts {
            break;
        }
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_SOURCE_FILE_BYTES {
            continue;
        }
        let Ok(src) = std::fs::read_to_string(&path) else {
            continue;
        };
        if src.trim().is_empty() || src.as_bytes().contains(&0) {
            continue;
        }
        files_scanned += 1;
        *languages.entry(lang.as_str().to_string()).or_insert(0) += 1;

        let rel = path
            .strip_prefix(&canon_root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");

        let mut file_facts = Vec::new();
        match lang {
            SourceLanguage::Rust => extract_rust(&rel, &src, &mut file_facts),
            SourceLanguage::Python => extract_python(&rel, &src, &mut file_facts),
            SourceLanguage::TypeScript | SourceLanguage::JavaScript => {
                extract_ts_js(&rel, lang, &src, &mut file_facts)
            }
            SourceLanguage::Go => extract_go(&rel, &src, &mut file_facts),
            SourceLanguage::Cpp => extract_cpp(&rel, &src, &mut file_facts),
        }
        extract_explicit_invariants(&rel, lang, &src, &mut file_facts);

        for fact in file_facts {
            if facts.len() >= max_facts {
                break;
            }
            let key = fact.text.trim().to_string();
            if !key.is_empty() && seen_texts.insert(key) {
                facts.push(fact);
            }
        }
    }

    let extract_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
    Ok(RepoScanOutput {
        root_dir: canon_root.display().to_string(),
        files_scanned,
        languages,
        extract_ms,
        facts,
    })
}

/// Ingest repository source facts into `.hanzo/memory/facts.jsonl` (deduplicated & secret-safe)
/// and optionally compile into `.hanzo/weights/versions/` (`.hmem` + Tier 2 Neural Edit).
pub async fn ingest_repository(
    learning: &ProjectLearning,
    opts: IngestOptions,
) -> Result<RepoIngestReport> {
    let target_dir = match &opts.dir {
        Some(d) if d.is_absolute() => d.clone(),
        Some(d) => learning.project_root().join(d),
        None => learning.project_root().to_path_buf(),
    };
    let scan = extract_repo_facts(&target_dir, opts.max_files, opts.max_facts)?;

    let memory = learning.memory();
    let existing = memory.load_facts(Some(&opts.scope))?;
    let mut existing_texts: HashSet<String> = existing
        .into_iter()
        .map(|f| f.text.trim().to_string())
        .collect();

    let mut facts_recorded = 0usize;
    let mut facts_deduplicated = 0usize;
    let mut facts_skipped_secrets = 0usize;
    let mut recorded_fact_ids = Vec::new();
    let exclude_secrets = learning.policy().privacy.exclude_secrets;

    for fact in &scan.facts {
        let cleaned = fact.text.trim();
        if cleaned.is_empty() {
            continue;
        }
        if exclude_secrets && contains_secret(cleaned) {
            facts_skipped_secrets += 1;
            continue;
        }
        if !existing_texts.insert(cleaned.to_string()) {
            facts_deduplicated += 1;
            continue;
        }
        let saved = memory.record_fact(
            learning.policy(),
            opts.scope.clone(),
            SignalProvenance::ExplicitFact,
            cleaned,
            fact.tags.clone(),
            Some(fact.evidence_ref.clone()),
        )?;
        recorded_fact_ids.push(saved.id);
        facts_recorded += 1;
    }

    let total_scoped_facts = existing_texts.len();
    let mut compile_triggered = false;
    let mut revision = None;
    if opts.compile && total_scoped_facts > 0 {
        compile_triggered = true;
        let rec = learning
            .compile(CompileOptions {
                scope: opts.scope.clone(),
                compiler_bin: opts.compiler_bin,
                engine_url: opts.engine_url,
                admin_token: opts.admin_token,
                resident_only: false,
            })
            .await?;
        revision = Some(rec);
    }

    Ok(RepoIngestReport {
        root_dir: scan.root_dir,
        scope: opts.scope,
        files_scanned: scan.files_scanned,
        languages: scan.languages,
        facts_extracted: scan.facts.len(),
        facts_recorded,
        facts_deduplicated,
        facts_skipped_secrets,
        extract_ms: scan.extract_ms,
        compile_triggered,
        revision,
        recorded_fact_ids,
    })
}

/// Format human-readable summary for `hanzo weights ingest` / `gen weights ingest`.
pub fn format_ingest_report(report: &RepoIngestReport) -> String {
    let langs = if report.languages.is_empty() {
        "none".to_string()
    } else {
        report
            .languages
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut out = format!(
        "Ingested repository {} [scope={}]\n  \
         scanned: {} files ({langs}) in {:.2} ms\n  \
         facts:   {} extracted, {} recorded, {} deduplicated, {} secrets skipped",
        report.root_dir,
        report.scope,
        report.files_scanned,
        report.extract_ms,
        report.facts_extracted,
        report.facts_recorded,
        report.facts_deduplicated,
        report.facts_skipped_secrets,
    );
    if let Some(ref rec) = report.revision {
        if rec.status == RevisionStatus::Pending {
            out.push_str(&format!(
                "\n  compile: revision {} PENDING [model={}, reason={}] (0 fake weights written)",
                rec.rev,
                rec.model,
                rec.pending_reason.as_deref().unwrap_or("compiler_unavailable"),
            ));
        } else {
            let delta_sha = rec
                .resolved_delta_sha256()
                .and_then(|s| s.get(..16))
                .unwrap_or("n/a");
            out.push_str(&format!(
                "\n  compile: revision {} [status={}, kind={}, compiler={}, delta_sha256={}]",
                rec.rev, rec.status, rec.artifact_kind, rec.compiler, delta_sha
            ));
        }
    } else if !report.compile_triggered {
        out.push_str("\n  compile: skipped (--no-compile); run `hanzo weights compile` to build .hmem + Tier 2 delta");
    }
    out
}

fn collect_source_files(
    dir: &Path,
    out: &mut Vec<(PathBuf, SourceLanguage)>,
    max_files: usize,
) -> Result<()> {
    if out.len() >= max_files {
        return Ok(());
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Ok(());
    };
    let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    children.sort();

    for path in children {
        if out.len() >= max_files {
            break;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            if IGNORED_DIRS.iter().any(|d| *d == name) {
                continue;
            }
            collect_source_files(&path, out, max_files)?;
        } else if meta.is_file() {
            if let Some(lang) = SourceLanguage::from_path(&path) {
                out.push((path, lang));
            }
        }
    }
    Ok(())
}

fn push_fact(
    out: &mut Vec<ExtractedRepoFact>,
    lang: SourceLanguage,
    kind: &str,
    file: &str,
    line: usize,
    symbol: impl Into<String>,
    text: String,
) {
    let symbol = symbol.into();
    out.push(ExtractedRepoFact {
        kind: kind.to_string(),
        language: lang,
        file: file.to_string(),
        line,
        symbol,
        text,
        tags: vec![
            "repo_ingest".to_string(),
            lang.as_str().to_string(),
            kind.to_string(),
            file.to_string(),
        ],
        evidence_ref: format!("{file}:{line}"),
    });
}

fn truncate_snippet(s: &str, max_chars: usize) -> String {
    let compact: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.chars().count() <= max_chars {
        compact
    } else {
        let mut t: String = compact.chars().take(max_chars).collect();
        t.push_str("...");
        t
    }
}

fn take_ident(s: &str) -> Option<&str> {
    let s = s.trim_start();
    let end = s
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(s.len());
    if end == 0 {
        None
    } else {
        Some(&s[..end])
    }
}

fn is_upper_const_name(name: &str) -> bool {
    !name.is_empty()
        && name.chars().any(|c| c.is_ascii_uppercase())
        && name
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
}

fn extract_explicit_invariants(
    rel: &str,
    lang: SourceLanguage,
    src: &str,
    out: &mut Vec<ExtractedRepoFact>,
) {
    for (idx, line) in src.lines().enumerate() {
        let trimmed = line.trim();
        let is_comment = trimmed.starts_with("//")
            || trimmed.starts_with('#')
            || trimmed.starts_with('*')
            || trimmed.starts_with("/*");
        if !is_comment {
            continue;
        }
        for marker in ["INVARIANT:", "SAFETY:"] {
            if let Some(pos) = trimmed.find(marker) {
                let detail = truncate_snippet(&trimmed[pos..], MAX_SNIPPET_CHARS);
                push_fact(
                    out,
                    lang,
                    "invariant",
                    rel,
                    idx + 1,
                    marker.trim_end_matches(':'),
                    format!("Invariant in {rel} (line {}): {detail}", idx + 1),
                );
            }
        }
    }
}

fn extract_rust(rel: &str, src: &str, out: &mut Vec<ExtractedRepoFact>) {
    let lines: Vec<&str> = src.lines().collect();
    // Module doc (`//! ...`)
    let mut mod_doc = Vec::new();
    for line in &lines {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("//!") {
            let clean = rest.trim();
            if !clean.is_empty() {
                mod_doc.push(clean);
            }
        } else if !t.is_empty() && !mod_doc.is_empty() {
            break;
        } else if !t.is_empty() && !t.starts_with("//") {
            break;
        }
    }
    if !mod_doc.is_empty() {
        let doc = truncate_snippet(&mod_doc.join(" "), MAX_SNIPPET_CHARS);
        push_fact(
            out,
            SourceLanguage::Rust,
            "module_invariant",
            rel,
            1,
            rel,
            format!("Rust module {rel}: {doc}"),
        );
    }

    let mut pending_doc: Vec<&str> = Vec::new();
    for (idx, raw_line) in lines.iter().enumerate() {
        let trimmed = raw_line.trim();
        let indent = raw_line.len() - raw_line.trim_start().len();
        if let Some(doc_line) = trimmed.strip_prefix("///") {
            let clean = doc_line.trim();
            if !clean.is_empty() {
                pending_doc.push(clean);
            }
            continue;
        }
        if trimmed.starts_with("#[") || trimmed.is_empty() {
            continue;
        }
        let doc_suffix = if pending_doc.is_empty() {
            String::new()
        } else {
            format!(" — {}", truncate_snippet(&pending_doc.join(" "), 120))
        };
        pending_doc.clear();

        if indent > 4 {
            continue;
        }
        let stripped = strip_rust_vis(trimmed);
        let is_pub = trimmed.starts_with("pub");

        // Constants: `pub const NAME: T = VAL;` or `const UPPER_NAME: T = VAL;`
        if let Some(rest) = stripped
            .strip_prefix("const ")
            .or_else(|| stripped.strip_prefix("static "))
        {
            let rest = rest.strip_prefix("mut ").unwrap_or(rest);
            if let Some(name) = take_ident(rest) {
                if is_pub || is_upper_const_name(name) {
                    let sig = truncate_snippet(
                        rest.trim_end_matches(';').trim_end_matches('{').trim(),
                        MAX_SNIPPET_CHARS,
                    );
                    push_fact(
                        out,
                        SourceLanguage::Rust,
                        "constant",
                        rel,
                        idx + 1,
                        name,
                        format!("Rust constant {sig} (defined in {rel}:{}){doc_suffix}", idx + 1),
                    );
                }
            }
            continue;
        }

        if !is_pub {
            continue;
        }

        // Public types: struct, enum, trait, type, mod
        for (kw, kind) in [
            ("struct ", "struct"),
            ("enum ", "enum"),
            ("trait ", "trait"),
            ("type ", "type_alias"),
            ("mod ", "module"),
        ] {
            if let Some(rest) = stripped.strip_prefix(kw) {
                if let Some(name) = take_ident(rest) {
                    push_fact(
                        out,
                        SourceLanguage::Rust,
                        kind,
                        rel,
                        idx + 1,
                        name,
                        format!(
                            "Rust pub {}{} in {rel} (line {}){doc_suffix}",
                            kw,
                            name,
                            idx + 1
                        ),
                    );
                }
                break;
            }
        }

        // Public functions: `pub [async] [unsafe] [const] fn name(...)`
        let fn_rest = stripped
            .strip_prefix("async ")
            .unwrap_or(stripped);
        let fn_rest = fn_rest.strip_prefix("unsafe ").unwrap_or(fn_rest);
        let fn_rest = fn_rest.strip_prefix("const ").unwrap_or(fn_rest);
        if let Some(rest) = fn_rest.strip_prefix("fn ") {
            if let Some(name) = take_ident(rest) {
                let sig = truncate_snippet(
                    rest.split('{').next().unwrap_or(rest).trim(),
                    MAX_SNIPPET_CHARS,
                );
                push_fact(
                    out,
                    SourceLanguage::Rust,
                    "function",
                    rel,
                    idx + 1,
                    name,
                    format!("Rust pub fn {sig} in {rel} (line {}){doc_suffix}", idx + 1),
                );
            }
        }
    }
}

fn strip_rust_vis(s: &str) -> &str {
    if let Some(rest) = s.strip_prefix("pub(") {
        if let Some(end) = rest.find(')') {
            return rest[end + 1..].trim_start();
        }
    }
    s.strip_prefix("pub ").map(str::trim_start).unwrap_or(s)
}

fn extract_python(rel: &str, src: &str, out: &mut Vec<ExtractedRepoFact>) {
    let lines: Vec<&str> = src.lines().collect();

    // Module docstring (first non-comment/non-blank triple-quoted literal)
    for (idx, line) in lines.iter().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some((doc, _end)) = extract_py_docstring(&lines, idx) {
            if !doc.is_empty() {
                push_fact(
                    out,
                    SourceLanguage::Python,
                    "module_invariant",
                    rel,
                    idx + 1,
                    rel,
                    format!(
                        "Python module {rel}: {}",
                        truncate_snippet(&doc, MAX_SNIPPET_CHARS)
                    ),
                );
            }
        }
        break;
    }

    let mut internal_imports = Vec::new();
    for (idx, raw) in lines.iter().enumerate() {
        // Top-level only (indent == 0)
        if raw.starts_with(' ') || raw.starts_with('\t') {
            continue;
        }
        let t = raw.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }

        // Relative / local imports
        if t.starts_with("from ") && t.contains(" import ") {
            if t.starts_with("from .") || rel.split('/').next().is_some_and(|pkg| t.starts_with(&format!("from {pkg}"))) {
                internal_imports.push(t);
            }
            continue;
        }

        // Top-level function
        if let Some(rest) = t.strip_prefix("def ").or_else(|| t.strip_prefix("async def ")) {
            if let Some(name) = take_ident(rest) {
                let sig = truncate_snippet(rest.trim_end_matches(':').trim(), MAX_SNIPPET_CHARS);
                let doc = extract_py_body_docstring(&lines, idx + 1)
                    .map(|d| format!(": {}", truncate_snippet(&d, 120)))
                    .unwrap_or_default();
                push_fact(
                    out,
                    SourceLanguage::Python,
                    "function",
                    rel,
                    idx + 1,
                    name,
                    format!("Python function {sig} in {rel} (line {}){doc}", idx + 1),
                );
            }
            continue;
        }

        // Top-level class + public methods
        if let Some(rest) = t.strip_prefix("class ") {
            if let Some(name) = take_ident(rest) {
                let doc = extract_py_body_docstring(&lines, idx + 1)
                    .map(|d| format!(": {}", truncate_snippet(&d, 120)))
                    .unwrap_or_default();
                let methods = collect_py_class_methods(&lines, idx + 1);
                let methods_str = if methods.is_empty() {
                    String::new()
                } else {
                    format!(" Methods: {}", methods.join(", "))
                };
                push_fact(
                    out,
                    SourceLanguage::Python,
                    "class",
                    rel,
                    idx + 1,
                    name,
                    format!("Python class {name} in {rel} (line {}){doc}{methods_str}", idx + 1),
                );
            }
            continue;
        }

        // Module-level UPPER_CASE constant: `NAME = val` or `NAME: Type = val`
        if let Some(name) = take_ident(t) {
            if is_upper_const_name(name) {
                let after = t[name.len()..].trim_start();
                if let Some(val_pos) = after.find('=') {
                    if !after[val_pos..].starts_with("==") {
                        let val = truncate_snippet(after[val_pos + 1..].trim(), MAX_SNIPPET_CHARS);
                        if !val.is_empty() {
                            push_fact(
                                out,
                                SourceLanguage::Python,
                                "constant",
                                rel,
                                idx + 1,
                                name,
                                format!("Constant {name} = {val} (defined in {rel}:{})", idx + 1),
                            );
                        }
                    }
                }
            }
        }
    }

    if !internal_imports.is_empty() {
        let joined = truncate_snippet(&internal_imports.join("; "), MAX_SNIPPET_CHARS);
        push_fact(
            out,
            SourceLanguage::Python,
            "import_graph",
            rel,
            1,
            rel,
            format!("File {rel} internal imports: {joined}"),
        );
    }
}

fn extract_py_docstring(lines: &[&str], start_idx: usize) -> Option<(String, usize)> {
    let t = lines.get(start_idx)?.trim();
    let quote = if t.starts_with("\"\"\"") {
        "\"\"\""
    } else if t.starts_with("'''") {
        "'''"
    } else {
        return None;
    };
    let after = &t[3..];
    if let Some(end) = after.find(quote) {
        return Some((after[..end].trim().to_string(), start_idx));
    }
    let mut parts = vec![after.trim()];
    for (offset, line) in lines.iter().enumerate().skip(start_idx + 1).take(12) {
        if let Some(end) = line.find(quote) {
            let tail = line[..end].trim();
            if !tail.is_empty() {
                parts.push(tail);
            }
            return Some((parts.join(" ").trim().to_string(), offset));
        }
        let c = line.trim();
        if !c.is_empty() {
            parts.push(c);
        }
    }
    Some((parts.join(" ").trim().to_string(), start_idx))
}

fn extract_py_body_docstring(lines: &[&str], start_idx: usize) -> Option<String> {
    for idx in start_idx..lines.len().min(start_idx + 4) {
        let raw = lines[idx];
        if raw.trim().is_empty() {
            continue;
        }
        if !raw.starts_with(' ') && !raw.starts_with('\t') {
            return None;
        }
        return extract_py_docstring(lines, idx).map(|(d, _)| d);
    }
    None
}

fn collect_py_class_methods(lines: &[&str], start_idx: usize) -> Vec<String> {
    let mut methods = Vec::new();
    for raw in lines.iter().skip(start_idx) {
        if !raw.trim().is_empty() && !raw.starts_with(' ') && !raw.starts_with('\t') {
            break;
        }
        let t = raw.trim();
        if let Some(rest) = t.strip_prefix("def ").or_else(|| t.strip_prefix("async def ")) {
            if let Some(name) = take_ident(rest) {
                if !name.starts_with('_') || name == "__init__" {
                    methods.push(name.to_string());
                }
            }
        }
        if methods.len() >= 12 {
            break;
        }
    }
    methods
}

fn extract_ts_js(rel: &str, lang: SourceLanguage, src: &str, out: &mut Vec<ExtractedRepoFact>) {
    for (idx, raw) in src.lines().enumerate() {
        if raw.starts_with(' ') || raw.starts_with('\t') {
            continue;
        }
        let t = raw.trim();
        let Some(after_export) = t.strip_prefix("export ") else {
            continue;
        };
        let rest = after_export
            .strip_prefix("default ")
            .unwrap_or(after_export)
            .strip_prefix("declare ")
            .unwrap_or(after_export.strip_prefix("default ").unwrap_or(after_export));

        if let Some(r) = rest.strip_prefix("const ").or_else(|| rest.strip_prefix("let ")) {
            if let Some(name) = take_ident(r) {
                let sig = truncate_snippet(r.trim_end_matches(';').trim(), MAX_SNIPPET_CHARS);
                push_fact(
                    out,
                    lang,
                    if is_upper_const_name(name) { "constant" } else { "export" },
                    rel,
                    idx + 1,
                    name,
                    format!("Exported const {sig} (defined in {rel}:{})", idx + 1),
                );
            }
            continue;
        }
        let fn_rest = rest.strip_prefix("async ").unwrap_or(rest);
        if let Some(r) = fn_rest.strip_prefix("function ") {
            if let Some(name) = take_ident(r) {
                let sig = truncate_snippet(r.split('{').next().unwrap_or(r).trim(), MAX_SNIPPET_CHARS);
                push_fact(
                    out,
                    lang,
                    "function",
                    rel,
                    idx + 1,
                    name,
                    format!("Exported function {sig} in {rel} (line {})", idx + 1),
                );
            }
            continue;
        }
        let cls_rest = rest.strip_prefix("abstract ").unwrap_or(rest);
        for (kw, kind) in [
            ("class ", "class"),
            ("interface ", "interface"),
            ("type ", "type_alias"),
            ("enum ", "enum"),
        ] {
            if let Some(r) = cls_rest.strip_prefix(kw) {
                if let Some(name) = take_ident(r) {
                    push_fact(
                        out,
                        lang,
                        kind,
                        rel,
                        idx + 1,
                        name,
                        format!("Exported {}{} in {rel} (line {})", kw, name, idx + 1),
                    );
                }
                break;
            }
        }
    }
}

fn extract_go(rel: &str, src: &str, out: &mut Vec<ExtractedRepoFact>) {
    let mut in_const_block = false;
    for (idx, raw) in src.lines().enumerate() {
        let t = raw.trim();
        if t.is_empty() || t.starts_with("//") {
            continue;
        }
        if t.starts_with("const (") || t == "const (" {
            in_const_block = true;
            continue;
        }
        if in_const_block {
            if t.starts_with(')') {
                in_const_block = false;
                continue;
            }
            if let Some(name) = take_ident(t) {
                if name.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                    let sig = truncate_snippet(t, MAX_SNIPPET_CHARS);
                    push_fact(
                        out,
                        SourceLanguage::Go,
                        "constant",
                        rel,
                        idx + 1,
                        name,
                        format!("Go const {sig} (defined in {rel}:{})", idx + 1),
                    );
                }
            }
            continue;
        }
        if raw.starts_with(' ') || raw.starts_with('\t') {
            continue;
        }
        if let Some(rest) = t.strip_prefix("const ") {
            if let Some(name) = take_ident(rest) {
                if name.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                    push_fact(
                        out,
                        SourceLanguage::Go,
                        "constant",
                        rel,
                        idx + 1,
                        name,
                        format!(
                            "Go const {} (defined in {rel}:{})",
                            truncate_snippet(rest, MAX_SNIPPET_CHARS),
                            idx + 1
                        ),
                    );
                }
            }
            continue;
        }
        if let Some(rest) = t.strip_prefix("type ") {
            if let Some(name) = take_ident(rest) {
                if name.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                    let sig = truncate_snippet(rest.split('{').next().unwrap_or(rest).trim(), MAX_SNIPPET_CHARS);
                    push_fact(
                        out,
                        SourceLanguage::Go,
                        "type",
                        rel,
                        idx + 1,
                        name,
                        format!("Go type {sig} in {rel} (line {})", idx + 1),
                    );
                }
            }
            continue;
        }
        if let Some(rest) = t.strip_prefix("func ") {
            // Handle both `func Name(...)` and `func (r *Recv) Name(...)`
            let fn_part = if let Some(after_recv) = rest.strip_prefix('(') {
                after_recv
                    .find(')')
                    .map(|p| after_recv[p + 1..].trim_start())
                    .unwrap_or(rest)
            } else {
                rest
            };
            if let Some(name) = take_ident(fn_part) {
                if name.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                    let sig = truncate_snippet(rest.split('{').next().unwrap_or(rest).trim(), MAX_SNIPPET_CHARS);
                    push_fact(
                        out,
                        SourceLanguage::Go,
                        "function",
                        rel,
                        idx + 1,
                        name,
                        format!("Go func {sig} in {rel} (line {})", idx + 1),
                    );
                }
            }
        }
    }
}

fn extract_cpp(rel: &str, src: &str, out: &mut Vec<ExtractedRepoFact>) {
    for (idx, raw) in src.lines().enumerate() {
        if raw.starts_with(' ') || raw.starts_with('\t') {
            continue;
        }
        let t = raw.trim();
        if let Some(rest) = t.strip_prefix("#define ") {
            if let Some(name) = take_ident(rest) {
                if is_upper_const_name(name) && !rest[name.len()..].starts_with('(') {
                    let val = truncate_snippet(rest[name.len()..].trim(), MAX_SNIPPET_CHARS);
                    if !val.is_empty() {
                        push_fact(
                            out,
                            SourceLanguage::Cpp,
                            "constant",
                            rel,
                            idx + 1,
                            name,
                            format!("Macro constant {name} = {val} (defined in {rel}:{})", idx + 1),
                        );
                    }
                }
            }
            continue;
        }
        if t.starts_with("constexpr ") || t.starts_with("static constexpr ") || t.starts_with("static const ") {
            if let Some(eq_pos) = t.find('=') {
                let lhs = t[..eq_pos].trim();
                if let Some(name) = lhs.split_whitespace().last() {
                    let clean_name = name.trim_start_matches('*').trim_start_matches('&');
                    if !clean_name.is_empty() {
                        push_fact(
                            out,
                            SourceLanguage::Cpp,
                            "constant",
                            rel,
                            idx + 1,
                            clean_name,
                            format!(
                                "C/C++ constant {} (defined in {rel}:{})",
                                truncate_snippet(t.trim_end_matches(';'), MAX_SNIPPET_CHARS),
                                idx + 1
                            ),
                        );
                    }
                }
            }
            continue;
        }
        for (kw, kind) in [
            ("struct ", "struct"),
            ("class ", "class"),
            ("enum class ", "enum"),
            ("enum ", "enum"),
            ("namespace ", "namespace"),
        ] {
            if let Some(rest) = t.strip_prefix(kw) {
                if let Some(name) = take_ident(rest) {
                    push_fact(
                        out,
                        SourceLanguage::Cpp,
                        kind,
                        rel,
                        idx + 1,
                        name,
                        format!("C/C++ {}{} in {rel} (line {})", kw, name, idx + 1),
                    );
                }
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;
    use crate::learning::cli::{self, WeightsCli, WeightsSubcommand};
    use crate::learning::format::{
        sha256_bytes, DELTA_SAFETENSORS_FILE, HMEM_FORMAT_VERSION, HMEM_MAGIC, PROJECT_HMEM_FILE,
    };
    use clap::Parser;

    fn write_sample_multilang_repo(root: &Path) {
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::create_dir_all(root.join("py")).unwrap();
        std::fs::create_dir_all(root.join("web")).unwrap();
        std::fs::create_dir_all(root.join("go")).unwrap();
        std::fs::create_dir_all(root.join("native")).unwrap();
        std::fs::create_dir_all(root.join("node_modules/ignored_pkg")).unwrap();
        std::fs::create_dir_all(root.join("target/debug")).unwrap();

        std::fs::write(
            root.join("src/ledger.rs"),
            r#"//! Meridian settlement ledger core engine.
// INVARIANT: Every batch commit must preserve double-entry balance == 0.
pub const MAX_BATCH_TXS: usize = 4096;

/// Validate and commit a settlement batch atomically.
pub fn commit_settlement_batch(batch_id: u64) -> bool {
    batch_id > 0
}

pub struct LedgerCheckpoint {
    pub height: u64,
}
"#,
        )
        .unwrap();

        std::fs::write(
            root.join("py/fees.py"),
            r#""""Tiered fee schedule for settlement accounts."""
from py.constants import BASIS_POINTS

PRIME_FEE_BPS: int = 7
DEFAULT_SETTLEMENT_PORT = 48120

def compute_fee(amount_cents: int, tier: str) -> int:
    """Compute exact integer fee in cents."""
    return amount_cents * PRIME_FEE_BPS // 10_000

class FeeCalculator:
    """Deterministic multi-tier fee engine."""
    def quote(self, amount: int) -> int:
        return amount
"#,
        )
        .unwrap();

        std::fs::write(
            root.join("web/client.ts"),
            r#"export const GATEWAY_TIMEOUT_MS = 15000;
export interface SettlementReceipt {
  id: string;
}
export async function submitBatch(id: string): Promise<SettlementReceipt> {
  return { id };
}
"#,
        )
        .unwrap();

        std::fs::write(
            root.join("go/router.go"),
            r#"package router

const (
    QuorumMinNodes = 3
    internalLimit = 10
)

type QuorumRouter struct{}

func (q *QuorumRouter) DispatchBatch(id string) error {
    return nil
}
"#,
        )
        .unwrap();

        std::fs::write(
            root.join("native/kernel.hpp"),
            r#"#define ZEN7_TILE_SIZE 128
constexpr int MAX_KV_SLOTS = 65536;
struct PagedAttentionKernel {};
"#,
        )
        .unwrap();

        // Ignored directories + secret-bearing file must never leak into facts.
        std::fs::write(
            root.join("node_modules/ignored_pkg/index.js"),
            "export const SHOULD_NOT_APPEAR = 999;\n",
        )
        .unwrap();
        std::fs::write(
            root.join("target/debug/generated.rs"),
            "pub const TARGET_IGNORED: usize = 1;\n",
        )
        .unwrap();
        std::fs::write(
            root.join("py/secrets_fixture.py"),
            "OPENAI_API_KEY = \"sk-proj-abcdefghijklmnopqrstuvwxyz1234567890\"\nSAFE_FLAG = True\n",
        )
        .unwrap();
    }

    #[test]
    fn extracts_symbols_constants_and_invariants_across_rust_python_ts_go_cpp() {
        let tmp = tempfile::tempdir().unwrap();
        write_sample_multilang_repo(tmp.path());

        let scan = extract_repo_facts(tmp.path(), DEFAULT_MAX_FILES, DEFAULT_MAX_FACTS).unwrap();
        assert_eq!(scan.files_scanned, 6);
        assert_eq!(scan.languages.get("rust"), Some(&1));
        assert_eq!(scan.languages.get("python"), Some(&2));
        assert_eq!(scan.languages.get("typescript"), Some(&1));
        assert_eq!(scan.languages.get("go"), Some(&1));
        assert_eq!(scan.languages.get("cpp"), Some(&1));

        let texts: Vec<&str> = scan.facts.iter().map(|f| f.text.as_str()).collect();
        assert!(texts.iter().any(|t| t.contains("MAX_BATCH_TXS") && t.contains("4096")));
        assert!(texts.iter().any(|t| t.contains("commit_settlement_batch")));
        assert!(texts.iter().any(|t| t.contains("LedgerCheckpoint")));
        assert!(texts.iter().any(|t| t.contains("INVARIANT: Every batch commit")));
        assert!(texts.iter().any(|t| t.contains("PRIME_FEE_BPS = 7")));
        assert!(texts.iter().any(|t| t.contains("DEFAULT_SETTLEMENT_PORT = 48120")));
        assert!(texts.iter().any(|t| t.contains("compute_fee")));
        assert!(texts.iter().any(|t| t.contains("FeeCalculator")));
        assert!(texts.iter().any(|t| t.contains("GATEWAY_TIMEOUT_MS = 15000")));
        assert!(texts.iter().any(|t| t.contains("submitBatch")));
        assert!(texts.iter().any(|t| t.contains("QuorumMinNodes = 3")));
        assert!(texts.iter().any(|t| t.contains("DispatchBatch")));
        assert!(texts.iter().any(|t| t.contains("ZEN7_TILE_SIZE = 128")));
        assert!(texts.iter().any(|t| t.contains("MAX_KV_SLOTS = 65536")));
        assert!(texts.iter().any(|t| t.contains("PagedAttentionKernel")));
        // Ignored dirs must never be scanned.
        assert!(!texts.iter().any(|t| t.contains("SHOULD_NOT_APPEAR")));
        assert!(!texts.iter().any(|t| t.contains("TARGET_IGNORED")));
    }

    #[tokio::test]
    async fn ingest_deduplicates_idempotently_filters_secrets_and_persists_facts() {
        let tmp = tempfile::tempdir().unwrap();
        write_sample_multilang_repo(tmp.path());

        let learning = ProjectLearning::init(tmp.path(), false).unwrap();
        let first = learning
            .ingest_repo(IngestOptions {
                compile: false,
                ..Default::default()
            })
            .await
            .unwrap();

        assert!(first.facts_recorded >= 15);
        assert_eq!(first.facts_deduplicated, 0);
        assert!(
            first.facts_skipped_secrets >= 1,
            "secret literal in py/secrets_fixture.py must be filtered without aborting ingest"
        );
        assert!(!first.compile_triggered);
        assert!(first.revision.is_none());

        let stored = learning.memory().load_facts(Some(&WeightScope::Project)).unwrap();
        assert_eq!(stored.len(), first.facts_recorded);
        assert!(stored.iter().all(|f| f.verified && f.evidence_ref.is_some()));
        assert!(!stored.iter().any(|f| f.text.contains("sk-proj-")));

        // Second ingest on unchanged repo must be 100% idempotent.
        let second = learning
            .ingest_repo(IngestOptions {
                compile: false,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(second.facts_recorded, 0);
        assert_eq!(second.facts_deduplicated, first.facts_recorded);
    }

    fn build_valid_hmem_bytes(namespace: &str, model_sha: &str, tok_sha: &str) -> Vec<u8> {
        let header = serde_json::json!({
            "bank_id": "bank-ingest-test-1",
            "namespace": namespace,
            "base_model_sha256": model_sha,
            "tokenizer_sha256": tok_sha,
            "ple_head_width": 128,
            "row_count": 4,
            "encoding": "int8",
        });
        let payload = serde_json::to_vec(&header).unwrap();
        let mut buf = Vec::new();
        buf.extend_from_slice(HMEM_MAGIC);
        buf.extend_from_slice(&HMEM_FORMAT_VERSION.to_le_bytes());
        buf.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        buf.extend_from_slice(&payload);
        buf
    }

    fn build_valid_delta_safetensors_bytes(parent_sha: &str) -> Vec<u8> {
        let header = serde_json::json!({
            "__metadata__": {
                "format": "hanzo.compressed_delta.v1",
                "parent_base_sha256": parent_sha,
                "encoding": "int8_per_row",
            },
            "layers.39.mlp.shared_expert.down_proj.u.q": {
                "dtype": "I8",
                "shape": [4, 1],
                "data_offsets": [0, 4],
            },
            "layers.39.mlp.shared_expert.down_proj.u.scale": {
                "dtype": "F32",
                "shape": [4],
                "data_offsets": [4, 20],
            },
            "layers.39.mlp.shared_expert.down_proj.v.q": {
                "dtype": "I8",
                "shape": [1, 4],
                "data_offsets": [20, 24],
            },
            "layers.39.mlp.shared_expert.down_proj.v.scale": {
                "dtype": "F32",
                "shape": [1],
                "data_offsets": [24, 28],
            },
        });
        let hbytes = serde_json::to_vec(&header).unwrap();
        let mut out = Vec::new();
        out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hbytes);
        out.extend_from_slice(&[0u8; 28]);
        out
    }

    #[tokio::test]
    async fn ingest_triggers_in_process_compile_request_with_extracted_repo_facts() {
        let tmp = tempfile::tempdir().unwrap();
        write_sample_multilang_repo(tmp.path());

        let base_sha = "a".repeat(64);
        let tok_sha = "b".repeat(64);
        let captured_compile_body: Arc<Mutex<Option<serde_json::Value>>> = Arc::new(Mutex::new(None));
        let captured_clone = Arc::clone(&captured_compile_body);
        let base_sha_srv = base_sha.clone();
        let tok_sha_srv = tok_sha.clone();

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for _ in 0..8 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 65536];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                if n == 0 {
                    continue;
                }
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let first_line = req.lines().next().unwrap_or("");
                let (status, body) = if first_line.starts_with("GET /v1/learning/identity") {
                    (
                        "200 OK",
                        serde_json::json!({
                            "model_id": "zen7-35b-a3b-nvfp4-v2f",
                            "base_model_sha256": base_sha_srv,
                            "tokenizer_sha256": tok_sha_srv,
                        })
                        .to_string(),
                    )
                } else if first_line.starts_with("POST /v1/learning/compile") {
                    let body_str = req.split("\r\n\r\n").nth(1).unwrap_or("{}");
                    let parsed: serde_json::Value =
                        serde_json::from_str(body_str).unwrap_or(serde_json::Value::Null);
                    if let Some(out_dir) = parsed.get("out_dir").and_then(|v| v.as_str()) {
                        let out_path = Path::new(out_dir);
                        let _ = std::fs::create_dir_all(out_path);
                        let delta_bytes = build_valid_delta_safetensors_bytes(&base_sha_srv);
                        let proj_id = parsed.get("project_id").and_then(|v| v.as_str()).unwrap_or("proj");
                        let ns = format!("project:{proj_id}");
                        let hmem_bytes = build_valid_hmem_bytes(&ns, &base_sha_srv, &tok_sha_srv);
                        let _ = std::fs::write(out_path.join(DELTA_SAFETENSORS_FILE), &delta_bytes);
                        let _ = std::fs::write(out_path.join(PROJECT_HMEM_FILE), &hmem_bytes);
                    }
                    *captured_clone.lock().unwrap() = Some(parsed);
                    (
                        "200 OK",
                        serde_json::json!({ "job_id": "job-ingest-test-1" }).to_string(),
                    )
                } else if first_line.starts_with("GET /v1/learning/jobs/job-ingest-test-1") {
                    let delta_bytes = build_valid_delta_safetensors_bytes(&base_sha_srv);
                    let delta_sha = sha256_bytes(&delta_bytes);
                    (
                        "200 OK",
                        serde_json::json!({
                            "status": "compiled",
                            "receipt": {
                                "fitted_solver": "engine:neural_edit",
                                "model": "zen7-35b-a3b-nvfp4-v2f",
                                "base_model_sha256": base_sha_srv,
                                "tokenizer_sha256": tok_sha_srv,
                                "delta_sha256": delta_sha,
                                "bank_id": "bank-ingest-test-1",
                                "changed_tensors": [
                                    {"name": "layers.39.mlp.shared_expert.down_proj.delta.u.q"}
                                ]
                            }
                        })
                        .to_string(),
                    )
                } else {
                    ("404 Not Found", "{}".to_string())
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        let learning = ProjectLearning::init(tmp.path(), false).unwrap();
        let report = learning
            .ingest_repo(IngestOptions {
                compile: true,
                engine_url: Some(format!("http://{addr}")),
                ..Default::default()
            })
            .await
            .unwrap();
        server.abort();

        assert!(report.compile_triggered);
        let rev = report.revision.as_ref().expect("compiled revision must be present");
        assert_eq!(rev.status, RevisionStatus::Compiled);
        assert_eq!(rev.compiler, "engine:neural_edit");
        assert_eq!(rev.fact_count, report.facts_recorded);

        let sent = captured_compile_body
            .lock()
            .unwrap()
            .clone()
            .expect("POST /v1/learning/compile must have been called");
        let sent_facts = sent.get("facts").and_then(|v| v.as_array()).unwrap();
        assert_eq!(sent_facts.len(), report.facts_recorded);
        let joined_texts: String = sent_facts
            .iter()
            .filter_map(|f| f.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(joined_texts.contains("MAX_BATCH_TXS"));
        assert!(joined_texts.contains("PRIME_FEE_BPS = 7"));
        assert!(joined_texts.contains("ZEN7_TILE_SIZE = 128"));
    }

    #[tokio::test]
    async fn weights_cli_parses_and_executes_ingest_subcommand() {
        let tmp = tempfile::tempdir().unwrap();
        write_sample_multilang_repo(tmp.path());

        let parsed = WeightsCli::try_parse_from([
            "weights",
            "ingest",
            tmp.path().to_str().unwrap(),
            "--no-compile",
            "--json",
        ])
        .unwrap();
        assert!(matches!(parsed.command, WeightsSubcommand::Ingest { .. }));

        let out = cli::execute(tmp.path(), parsed.command).await.unwrap();
        let report: RepoIngestReport = serde_json::from_str(&out).unwrap();
        assert!(report.facts_recorded >= 15);
        assert!(!report.compile_triggered);
    }
}
