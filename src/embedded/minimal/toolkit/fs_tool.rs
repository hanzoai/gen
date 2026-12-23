//! Workspace-confined orthogonal `fs` primitive for `factory` and ablation arms.
//!
//! Operations:
//! - `read`: line-range (`start_line..=end_line`), bounded output + spill-to-file
//! - `edit`: exact unique match + atomic multi-hunk edits (all-or-nothing)
//! - `write`: atomic write enforcing HIP-0369 §14 immutable boundaries
//! - `glob`: pure-Rust workspace-confined glob (`*`, `?`, `**`, `[abc]`) + spill
//! - `grep`: workspace-confined search with optional glob filter + spill
//! - `list`, `stat`: workspace-confined directory listing and metadata

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::super::rsi::boundary::{atomic_write_bytes, resolve_workspace_path, sha256_bytes};
use super::super::rsi::RsiExecCtx;
use super::super::shell::{bound_and_spill_output, DEFAULT_MAX_OUTPUT_BYTES};

static SPILL_SEQ: AtomicU64 = AtomicU64::new(0);
const DEFAULT_FS_MAX_BYTES: usize = DEFAULT_MAX_OUTPUT_BYTES;
const DEFAULT_MAX_RESULTS: usize = 200;

fn next_spill_path(tag: &str) -> PathBuf {
    let seq = SPILL_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir()
        .join("hanzo-gen-fs-spill")
        .join(format!("{tag}-{}-{seq}.txt", std::process::id()))
}

fn validate_relative_pattern(pattern: &str) -> Result<()> {
    let p = Path::new(pattern);
    if p.is_absolute() {
        bail!("pattern '{pattern}' denied: absolute glob pattern outside workspace");
    }
    if p.components().any(|c| matches!(c, Component::ParentDir)) {
        bail!("pattern '{pattern}' denied: parent traversal ('..') is forbidden by sandbox");
    }
    Ok(())
}

/// Execute one `fs` tool invocation inside strict workspace confinement.
pub(super) fn exec_fs(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let op = args
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            anyhow!("fs requires string 'op' (read | edit | write | glob | grep | list | stat)")
        })?;

    match op {
        "read" => op_read(ctx, args),
        "edit" => op_edit(ctx, args),
        "write" => op_write(ctx, args),
        "glob" => op_glob(ctx, args),
        "grep" => op_grep(ctx, args),
        "list" => op_list(ctx, args),
        "stat" => op_stat(ctx, args),
        other => bail!(
            "unknown fs op '{other}' (expected: read | edit | write | glob | grep | list | stat)"
        ),
    }
}

fn op_read(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let raw_path = args
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("fs read requires string 'path'"))?;
    let p = resolve_workspace_path(ctx.workspace, raw_path, ctx.sandbox_mode, false)?;
    let max_bytes = args
        .get("max_bytes")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).max(128))
        .unwrap_or(64 * 1024);
    let data = std::fs::read(&p).with_context(|| format!("reading '{}'", p.display()))?;
    let sha = sha256_bytes(&data);

    let start_line = args.get("start_line").and_then(Value::as_u64).map(|v| v as usize);
    let end_line = args.get("end_line").and_then(Value::as_u64).map(|v| v as usize);

    if start_line.is_some() || end_line.is_some() {
        let text = String::from_utf8_lossy(&data);
        let lines: Vec<&str> = text.lines().collect();
        let total_lines = lines.len();
        let start = start_line.unwrap_or(1);
        if start == 0 {
            bail!("fs read start_line is 1-indexed (must be >= 1)");
        }
        let end = end_line.unwrap_or(total_lines);
        if end_line.is_some() && end < start {
            bail!("fs read end_line ({end}) must be >= start_line ({start})");
        }
        let slice_start = start.saturating_sub(1).min(total_lines);
        let slice_end = end.min(total_lines);
        let selected = if slice_start < slice_end {
            lines[slice_start..slice_end].join("\n")
        } else {
            String::new()
        };
        let (bounded, spill) =
            bound_and_spill_output(selected.as_bytes(), max_bytes, &next_spill_path("fs-read"))?;
        return Ok(json!({
            "op": "read",
            "path": raw_path,
            "bytes": selected.len(),
            "file_bytes": data.len(),
            "start_line": start,
            "end_line": slice_end,
            "total_lines": total_lines,
            "truncated": spill.is_some(),
            "spill_path": spill.as_ref().map(|s| s.display().to_string()),
            "sha256": sha,
            "content": bounded,
        }));
    }

    let (bounded, spill) =
        bound_and_spill_output(&data, max_bytes, &next_spill_path("fs-read"))?;
    let total_lines = String::from_utf8_lossy(&data).lines().count();
    Ok(json!({
        "op": "read",
        "path": raw_path,
        "bytes": data.len(),
        "total_lines": total_lines,
        "truncated": spill.is_some(),
        "spill_path": spill.as_ref().map(|s| s.display().to_string()),
        "sha256": sha,
        "content": bounded,
    }))
}

#[derive(Debug)]
struct Hunk<'a> {
    old_text: &'a str,
    new_text: &'a str,
}

fn op_edit(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    if ctx.sandbox_mode.eq_ignore_ascii_case("read-only") {
        bail!("fs edit refused in read-only sandbox");
    }
    let raw_path = args
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("fs edit requires string 'path'"))?;
    let p = resolve_workspace_path(ctx.workspace, raw_path, ctx.sandbox_mode, true)?;
    let original =
        std::fs::read_to_string(&p).with_context(|| format!("reading '{}'", p.display()))?;

    let mut hunks: Vec<Hunk<'_>> = Vec::new();
    let has_single = args.get("old_text").is_some() || args.get("new_text").is_some();
    let has_multi = args.get("edits").is_some();
    if has_single && has_multi {
        bail!("fs edit accepts either ('old_text','new_text') OR 'edits' array, not both");
    }
    if let Some(arr) = args.get("edits").and_then(Value::as_array) {
        if arr.is_empty() {
            bail!("fs edit 'edits' array must be non-empty");
        }
        for (idx, item) in arr.iter().enumerate() {
            let old_text = item
                .get("old_text")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("fs edit edits[{idx}] missing string 'old_text'"))?;
            let new_text = item
                .get("new_text")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("fs edit edits[{idx}] missing string 'new_text'"))?;
            hunks.push(Hunk { old_text, new_text });
        }
    } else {
        let old_text = args
            .get("old_text")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("fs edit requires 'old_text' + 'new_text' or 'edits' array"))?;
        let new_text = args
            .get("new_text")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("fs edit requires string 'new_text'"))?;
        hunks.push(Hunk { old_text, new_text });
    }

    // Phase 1: Validate every hunk against `original` BEFORE mutating anything (atomic!).
    let mut located: Vec<(usize, usize, &str)> = Vec::with_capacity(hunks.len());
    for (idx, h) in hunks.iter().enumerate() {
        if h.old_text.is_empty() {
            bail!("fs edit FAILED CLOSED: hunk[{idx}] has empty 'old_text'");
        }
        let matches: Vec<(usize, &str)> = original.match_indices(h.old_text).collect();
        if matches.is_empty() {
            bail!(
                "fs edit FAILED CLOSED: hunk[{idx}] 'old_text' not found in '{raw_path}' (0 bytes modified)"
            );
        }
        if matches.len() > 1 {
            bail!(
                "fs edit FAILED CLOSED: hunk[{idx}] 'old_text' matched {} times in '{raw_path}' (exact unique match required; 0 bytes modified)",
                matches.len()
            );
        }
        let start = matches[0].0;
        let end = start + h.old_text.len();
        located.push((start, end, h.new_text));
    }

    // Sort spans by start offset and refuse overlapping hunks atomically.
    located.sort_by_key(|(start, _, _)| *start);
    for pair in located.windows(2) {
        if pair[0].1 > pair[1].0 {
            bail!(
                "fs edit FAILED CLOSED: overlapping hunks at bytes {}..{} and {}..{} (0 bytes modified)",
                pair[0].0,
                pair[0].1,
                pair[1].0,
                pair[1].1
            );
        }
    }

    // Phase 2: Reconstruct edited buffer and atomically swap into place.
    let mut updated = String::with_capacity(original.len());
    let mut cursor = 0usize;
    for (start, end, replacement) in &located {
        updated.push_str(&original[cursor..*start]);
        updated.push_str(replacement);
        cursor = *end;
    }
    updated.push_str(&original[cursor..]);

    atomic_write_bytes(&p, updated.as_bytes())?;
    Ok(json!({
        "op": "edit",
        "path": raw_path,
        "hunks_applied": located.len(),
        "bytes_before": original.len(),
        "bytes_after": updated.len(),
        "sha256": sha256_bytes(updated.as_bytes()),
    }))
}

fn op_write(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    if ctx.sandbox_mode.eq_ignore_ascii_case("read-only") {
        bail!("fs write refused in read-only sandbox");
    }
    let raw_path = args
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("fs write requires string 'path'"))?;
    let p = resolve_workspace_path(ctx.workspace, raw_path, ctx.sandbox_mode, true)?;
    let content = args
        .get("content")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("fs write requires string 'content'"))?;
    atomic_write_bytes(&p, content.as_bytes())?;
    Ok(json!({
        "op": "write",
        "path": raw_path,
        "bytes": content.len(),
        "sha256": sha256_bytes(content.as_bytes()),
    }))
}

fn op_glob(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let pattern = args
        .get("pattern")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("fs glob requires non-empty string 'pattern'"))?;
    validate_relative_pattern(pattern)?;
    let root_raw = args.get("path").and_then(Value::as_str).unwrap_or(".");
    let root = resolve_workspace_path(ctx.workspace, root_raw, ctx.sandbox_mode, false)?;
    let max_results = args
        .get("max_results")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(1, 5000))
        .unwrap_or(DEFAULT_MAX_RESULTS);
    let max_bytes = args
        .get("max_bytes")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).max(128))
        .unwrap_or(DEFAULT_FS_MAX_BYTES);

    let ws_canon = std::fs::canonicalize(ctx.workspace).unwrap_or_else(|_| ctx.workspace.to_path_buf());
    let mut files = Vec::new();
    collect_files_confined(&ws_canon, &root, &mut files, 20_000);

    let mut matched: Vec<String> = Vec::new();
    let mut total_matched = 0usize;
    for path in files {
        let rel = path
            .strip_prefix(&ws_canon)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        if glob_match(pattern, &rel) {
            total_matched += 1;
            if matched.len() < max_results {
                matched.push(rel);
            }
        }
    }
    let joined = matched.join("\n");
    let (bounded, spill) =
        bound_and_spill_output(joined.as_bytes(), max_bytes, &next_spill_path("fs-glob"))?;
    let truncated = spill.is_some() || total_matched > matched.len();
    Ok(json!({
        "op": "glob",
        "pattern": pattern,
        "count": matched.len(),
        "total_matched": total_matched,
        "truncated": truncated,
        "spill_path": spill.as_ref().map(|s| s.display().to_string()),
        "files": if spill.is_some() { Value::Null } else { json!(matched) },
        "output": bounded,
    }))
}

fn op_grep(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let pattern = args
        .get("pattern")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("fs grep requires non-empty string 'pattern'"))?;
    let root_raw = args.get("path").and_then(Value::as_str).unwrap_or(".");
    let root = resolve_workspace_path(ctx.workspace, root_raw, ctx.sandbox_mode, false)?;
    let glob_filter = args.get("glob").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
    if let Some(gf) = glob_filter {
        validate_relative_pattern(gf)?;
    }
    let case_insensitive = args
        .get("case_insensitive")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let max_matches = args
        .get("max_matches")
        .or_else(|| args.get("max_results"))
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(1, 5000))
        .unwrap_or(DEFAULT_MAX_RESULTS);
    let max_bytes = args
        .get("max_bytes")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).max(128))
        .unwrap_or(DEFAULT_FS_MAX_BYTES);

    let ws_canon = std::fs::canonicalize(ctx.workspace).unwrap_or_else(|_| ctx.workspace.to_path_buf());
    let mut files = Vec::new();
    collect_files_confined(&ws_canon, &root, &mut files, 20_000);

    let needle_lower = pattern.to_ascii_lowercase();
    let mut matches: Vec<Value> = Vec::new();
    let mut formatted_lines: Vec<String> = Vec::new();
    let mut total_matches = 0usize;

    for file in files {
        let rel = file
            .strip_prefix(&ws_canon)
            .unwrap_or(&file)
            .to_string_lossy()
            .replace('\\', "/");
        if let Some(gf) = glob_filter {
            if !glob_match(gf, &rel) {
                continue;
            }
        }
        let Ok(bytes) = std::fs::read(&file) else {
            continue;
        };
        if bytes.contains(&0) {
            continue; // skip binary files
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            continue;
        };
        for (idx, line) in text.lines().enumerate() {
            let hit = if case_insensitive {
                line.to_ascii_lowercase().contains(&needle_lower)
            } else {
                line.contains(pattern)
            };
            if hit {
                total_matches += 1;
                let line_no = idx + 1;
                let trimmed: String = line.trim().chars().take(240).collect();
                formatted_lines.push(format!("{rel}:{line_no}: {trimmed}"));
                if matches.len() < max_matches {
                    matches.push(json!({
                        "file": rel,
                        "line": line_no,
                        "text": trimmed,
                    }));
                }
            }
        }
    }

    let raw_out = formatted_lines.join("\n");
    let (bounded, spill) =
        bound_and_spill_output(raw_out.as_bytes(), max_bytes, &next_spill_path("fs-grep"))?;
    let truncated = spill.is_some() || total_matches > matches.len();
    Ok(json!({
        "op": "grep",
        "pattern": pattern,
        "count": matches.len(),
        "total_matches": total_matches,
        "truncated": truncated,
        "spill_path": spill.as_ref().map(|s| s.display().to_string()),
        "matches": if spill.is_some() { Value::Null } else { json!(matches) },
        "output": bounded,
    }))
}

fn op_list(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let raw_path = args.get("path").and_then(Value::as_str).unwrap_or(".");
    let p = resolve_workspace_path(ctx.workspace, raw_path, ctx.sandbox_mode, false)?;
    let mut entries = Vec::new();
    for entry in std::fs::read_dir(&p)
        .with_context(|| format!("listing '{}'", p.display()))?
        .filter_map(std::result::Result::ok)
    {
        let name = entry.file_name().to_string_lossy().into_owned();
        let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
        entries.push(json!({ "name": name, "is_dir": is_dir }));
    }
    entries.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    Ok(json!({
        "op": "list",
        "path": raw_path,
        "count": entries.len(),
        "entries": entries,
    }))
}

fn op_stat(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let raw_path = args
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("fs stat requires string 'path'"))?;
    let p = resolve_workspace_path(ctx.workspace, raw_path, ctx.sandbox_mode, false)?;
    let meta = std::fs::metadata(&p).with_context(|| format!("stat '{}'", p.display()))?;
    Ok(json!({
        "op": "stat",
        "path": raw_path,
        "is_file": meta.is_file(),
        "is_dir": meta.is_dir(),
        "bytes": meta.len(),
    }))
}

/// Deterministically collect regular files under `dir` strictly confined inside `ws_canon`.
pub(super) fn collect_files_confined(
    ws_canon: &Path,
    dir: &Path,
    out: &mut Vec<PathBuf>,
    limit: usize,
) {
    if out.len() >= limit {
        return;
    }
    let Ok(canon) = std::fs::canonicalize(dir) else {
        return;
    };
    if !canon.starts_with(ws_canon) {
        return;
    }
    if canon.is_file() {
        out.push(canon);
        return;
    }
    let Ok(entries) = std::fs::read_dir(&canon) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(std::result::Result::ok)
        .map(|e| e.path())
        .collect();
    paths.sort();
    for p in paths {
        if out.len() >= limit {
            break;
        }
        if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
            if matches!(name, ".git" | "target" | "node_modules" | ".hanzo") {
                continue;
            }
        }
        collect_files_confined(ws_canon, &p, out, limit);
    }
}

/// Pure-Rust glob matcher supporting `*`, `?`, `**`, and `[abc]`/`[!abc]` classes.
pub(super) fn glob_match(pattern: &str, text: &str) -> bool {
    let pat: Vec<char> = pattern.chars().collect();
    let txt: Vec<char> = text.chars().collect();
    glob_match_inner(&pat, &txt)
}

fn glob_match_inner(pat: &[char], txt: &[char]) -> bool {
    if pat.is_empty() {
        return txt.is_empty();
    }
    // Handle `**` matching across path separators.
    if pat.len() >= 2 && pat[0] == '*' && pat[1] == '*' {
        let mut rest_pat = &pat[2..];
        if rest_pat.first() == Some(&'/') {
            // `**/` matches zero or more path segments.
            if glob_match_inner(&rest_pat[1..], txt) {
                return true;
            }
            rest_pat = &pat[2..];
        }
        for i in 0..=txt.len() {
            if glob_match_inner(rest_pat, &txt[i..]) {
                return true;
            }
        }
        return false;
    }
    match pat[0] {
        '*' => {
            for i in 0..=txt.len() {
                if i > 0 && txt[i - 1] == '/' {
                    break;
                }
                if glob_match_inner(&pat[1..], &txt[i..]) {
                    return true;
                }
            }
            false
        }
        '?' => !txt.is_empty() && txt[0] != '/' && glob_match_inner(&pat[1..], &txt[1..]),
        '[' => {
            if txt.is_empty() {
                return false;
            }
            if let Some(close) = pat[1..].iter().position(|&c| c == ']') {
                let class = &pat[1..1 + close];
                let (neg, chars) = if class.first() == Some(&'!') || class.first() == Some(&'^') {
                    (true, &class[1..])
                } else {
                    (false, class)
                };
                let mut hit = false;
                let mut j = 0;
                while j < chars.len() {
                    if j + 2 < chars.len() && chars[j + 1] == '-' {
                        if txt[0] >= chars[j] && txt[0] <= chars[j + 2] {
                            hit = true;
                        }
                        j += 3;
                    } else {
                        if txt[0] == chars[j] {
                            hit = true;
                        }
                        j += 1;
                    }
                }
                let ok = if neg { !hit } else { hit };
                ok && glob_match_inner(&pat[2 + close..], &txt[1..])
            } else {
                txt[0] == '[' && glob_match_inner(&pat[1..], &txt[1..])
            }
        }
        c => !txt.is_empty() && txt[0] == c && glob_match_inner(&pat[1..], &txt[1..]),
    }
}
