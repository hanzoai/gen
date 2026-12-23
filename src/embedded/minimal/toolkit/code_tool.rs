//! Pure-Rust workspace symbol indexer & structural outline/diagnostic helper for `code`.
//!
//! Supports `.rs`, `.ts`, `.tsx`, `.py`, and `.go` files with deterministic lexical
//! scanning, exact `file` + `line` + `column` coordinates, identifier-boundary
//! reference resolution (skipping comments & string literals), and scope-aware
//! outlines with delimiter-balance diagnostics.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::path::Path;

use super::super::rsi::boundary::{atomic_write_bytes, resolve_workspace_path, sha256_bytes};
use super::super::rsi::RsiExecCtx;
use super::fs_tool::collect_files_confined;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lang {
    Rust,
    TypeScript,
    Python,
    Go,
}

impl Lang {
    fn from_path(path: &Path) -> Option<Self> {
        match path.extension().and_then(|e| e.to_str())?.to_ascii_lowercase().as_str() {
            "rs" => Some(Self::Rust),
            "ts" | "tsx" => Some(Self::TypeScript),
            "py" => Some(Self::Python),
            "go" => Some(Self::Go),
            _ => None,
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::TypeScript => "typescript",
            Self::Python => "python",
            Self::Go => "go",
        }
    }
}

#[derive(Debug, Clone)]
struct SymbolEntry {
    file: String,
    line: usize,
    end_line: usize,
    column: usize,
    kind: &'static str,
    name: String,
    language: &'static str,
    signature: String,
    parent: Option<String>,
}

impl SymbolEntry {
    fn to_json(&self) -> Value {
        json!({
            "file": self.file,
            "line": self.line,
            "end_line": self.end_line,
            "column": self.column,
            "kind": self.kind,
            "name": self.name,
            "language": self.language,
            "signature": self.signature,
            "parent": self.parent,
        })
    }
}

/// Execute one `code` tool invocation inside strict workspace confinement.
pub(super) fn exec_code(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let op = args
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            anyhow!(
                "code requires string 'op' (symbols | find_def | find_refs | outline | search | patch)"
            )
        })?;

    match op {
        "symbols" => op_symbols(ctx, args),
        "find_def" => op_find_def(ctx, args),
        "find_refs" => op_find_refs(ctx, args),
        "outline" => op_outline(ctx, args),
        "search" => op_search(ctx, args),
        "patch" => op_patch(ctx, args),
        other => bail!(
            "unknown code op '{other}' (expected: symbols | find_def | find_refs | outline | search | patch)"
        ),
    }
}

fn op_symbols(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let raw_path = args.get("path").and_then(Value::as_str).unwrap_or(".");
    let kind_filter = args.get("kind").and_then(Value::as_str).map(str::to_ascii_lowercase);
    let query_filter = args.get("query").and_then(Value::as_str).map(str::to_ascii_lowercase);
    let max_results = args
        .get("max_results")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(1, 2000))
        .unwrap_or(500);

    let mut syms = index_symbols_under(ctx, raw_path)?;
    if let Some(kf) = &kind_filter {
        syms.retain(|s| s.kind.eq_ignore_ascii_case(kf));
    }
    if let Some(qf) = &query_filter {
        syms.retain(|s| s.name.to_ascii_lowercase().contains(qf));
    }
    let total = syms.len();
    syms.truncate(max_results);

    Ok(json!({
        "op": "symbols",
        "path": raw_path,
        "count": syms.len(),
        "total": total,
        "symbols": syms.iter().map(SymbolEntry::to_json).collect::<Vec<_>>(),
    }))
}

fn op_find_def(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let symbol = args
        .get("symbol")
        .or_else(|| args.get("name"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("code find_def requires non-empty string 'symbol'"))?;
    let raw_path = args.get("path").and_then(Value::as_str).unwrap_or(".");
    let defs: Vec<SymbolEntry> = index_symbols_under(ctx, raw_path)?
        .into_iter()
        .filter(|s| s.name == symbol)
        .collect();
    Ok(json!({
        "op": "find_def",
        "symbol": symbol,
        "count": defs.len(),
        "definitions": defs.iter().map(SymbolEntry::to_json).collect::<Vec<_>>(),
    }))
}

fn op_find_refs(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let symbol = args
        .get("symbol")
        .or_else(|| args.get("name"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("code find_refs requires non-empty string 'symbol'"))?;
    let raw_path = args.get("path").and_then(Value::as_str).unwrap_or(".");
    let max_results = args
        .get("max_results")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(1, 2000))
        .unwrap_or(200);

    let root = resolve_workspace_path(ctx.workspace, raw_path, ctx.sandbox_mode, false)?;
    let ws_canon = std::fs::canonicalize(ctx.workspace).unwrap_or_else(|_| ctx.workspace.to_path_buf());
    let mut files = Vec::new();
    collect_files_confined(&ws_canon, &root, &mut files, 10_000);

    let mut refs: Vec<Value> = Vec::new();
    for file in files {
        let Some(lang) = Lang::from_path(&file) else {
            continue;
        };
        let Ok(text) = std::fs::read_to_string(&file) else {
            continue;
        };
        let rel = file
            .strip_prefix(&ws_canon)
            .unwrap_or(&file)
            .to_string_lossy()
            .replace('\\', "/");
        let defs = scan_file_symbols(&rel, &text, lang);
        let def_lines: std::collections::HashSet<usize> =
            defs.iter().filter(|d| d.name == symbol).map(|d| d.line).collect();

        for (line_no, col_no, line_text) in find_identifier_occurrences(&text, symbol, lang) {
            refs.push(json!({
                "file": rel,
                "line": line_no,
                "column": col_no,
                "is_definition": def_lines.contains(&line_no),
                "text": line_text.trim().chars().take(180).collect::<String>(),
            }));
            if refs.len() >= max_results {
                break;
            }
        }
        if refs.len() >= max_results {
            break;
        }
    }

    Ok(json!({
        "op": "find_refs",
        "symbol": symbol,
        "count": refs.len(),
        "references": refs,
    }))
}

fn op_outline(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let raw_path = args
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("code outline requires string 'path'"))?;
    let p = resolve_workspace_path(ctx.workspace, raw_path, ctx.sandbox_mode, false)?;
    let ws_canon = std::fs::canonicalize(ctx.workspace).unwrap_or_else(|_| ctx.workspace.to_path_buf());
    let text = std::fs::read_to_string(&p).with_context(|| format!("reading '{}'", p.display()))?;
    let rel = p
        .strip_prefix(&ws_canon)
        .unwrap_or(&p)
        .to_string_lossy()
        .replace('\\', "/");
    let lang = Lang::from_path(&p).ok_or_else(|| {
        anyhow!(
            "code outline supports .rs, .ts, .tsx, .py, .go files (got '{}')",
            raw_path
        )
    })?;
    let syms = scan_file_symbols(&rel, &text, lang);
    let diagnostics = check_lexical_diagnostics(&text, lang);

    Ok(json!({
        "op": "outline",
        "path": raw_path,
        "language": lang.as_str(),
        "total_lines": text.lines().count(),
        "count": syms.len(),
        "outline": syms.iter().map(SymbolEntry::to_json).collect::<Vec<_>>(),
        "diagnostics": diagnostics,
    }))
}

fn op_search(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    let pattern = args
        .get("pattern")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("code search requires non-empty 'pattern'"))?;
    let root_raw = args.get("path").and_then(Value::as_str).unwrap_or(".");
    let root = resolve_workspace_path(ctx.workspace, root_raw, ctx.sandbox_mode, false)?;
    let ws_canon = std::fs::canonicalize(ctx.workspace).unwrap_or_else(|_| ctx.workspace.to_path_buf());
    let mut files = Vec::new();
    collect_files_confined(&ws_canon, &root, &mut files, 10_000);

    let mut matches = Vec::new();
    for file in files {
        let Ok(text) = std::fs::read_to_string(&file) else {
            continue;
        };
        let rel = file
            .strip_prefix(&ws_canon)
            .unwrap_or(&file)
            .to_string_lossy()
            .replace('\\', "/");
        for (idx, line) in text.lines().enumerate() {
            if line.contains(pattern) {
                matches.push(json!({
                    "file": rel,
                    "line": idx + 1,
                    "text": line.trim().chars().take(160).collect::<String>(),
                }));
                if matches.len() >= 100 {
                    break;
                }
            }
        }
        if matches.len() >= 100 {
            break;
        }
    }
    Ok(json!({
        "op": "search",
        "pattern": pattern,
        "count": matches.len(),
        "matches": matches,
    }))
}

fn op_patch(ctx: &RsiExecCtx<'_>, args: &Value) -> Result<Value> {
    if ctx.sandbox_mode.eq_ignore_ascii_case("read-only") {
        bail!("code patch refused in read-only sandbox");
    }
    let raw_path = args
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("code patch requires string 'path'"))?;
    let old_text = args
        .get("old_text")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("code patch requires string 'old_text'"))?;
    let new_text = args
        .get("new_text")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("code patch requires string 'new_text'"))?;
    let p = resolve_workspace_path(ctx.workspace, raw_path, ctx.sandbox_mode, true)?;
    let original =
        std::fs::read_to_string(&p).with_context(|| format!("reading '{}'", p.display()))?;
    if old_text.is_empty() {
        bail!("code patch requires non-empty 'old_text'");
    }
    let count = original.matches(old_text).count();
    if count == 0 {
        bail!("code patch FAILED CLOSED: 'old_text' not found in '{raw_path}'");
    }
    if count > 1 {
        bail!("code patch FAILED CLOSED: 'old_text' matched {count} times in '{raw_path}' (must be unique)");
    }
    let updated = original.replacen(old_text, new_text, 1);
    atomic_write_bytes(&p, updated.as_bytes())?;
    Ok(json!({
        "op": "patch",
        "path": raw_path,
        "patched": true,
        "sha256": sha256_bytes(updated.as_bytes()),
    }))
}

fn index_symbols_under(ctx: &RsiExecCtx<'_>, raw_path: &str) -> Result<Vec<SymbolEntry>> {
    let root = resolve_workspace_path(ctx.workspace, raw_path, ctx.sandbox_mode, false)?;
    let ws_canon = std::fs::canonicalize(ctx.workspace).unwrap_or_else(|_| ctx.workspace.to_path_buf());
    let mut files = Vec::new();
    collect_files_confined(&ws_canon, &root, &mut files, 10_000);
    let mut all = Vec::new();
    for file in files {
        let Some(lang) = Lang::from_path(&file) else {
            continue;
        };
        let Ok(text) = std::fs::read_to_string(&file) else {
            continue;
        };
        let rel = file
            .strip_prefix(&ws_canon)
            .unwrap_or(&file)
            .to_string_lossy()
            .replace('\\', "/");
        all.extend(scan_file_symbols(&rel, &text, lang));
    }
    Ok(all)
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}

fn extract_ident(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    let start = bytes
        .iter()
        .position(|&b| b.is_ascii_alphabetic() || b == b'_' || b == b'$')?;
    let mut end = start + 1;
    while end < bytes.len() && is_ident_char(bytes[end]) {
        end += 1;
    }
    Some(&s[start..end])
}

fn strip_rust_vis(mut s: &str) -> &str {
    loop {
        s = s.trim_start();
        if let Some(rest) = s.strip_prefix("pub(") {
            if let Some(close) = rest.find(')') {
                s = &rest[close + 1..];
                continue;
            }
        }
        if let Some(rest) = s.strip_prefix("pub ") {
            s = rest;
            continue;
        }
        if let Some(rest) = s.strip_prefix("async ") {
            s = rest;
            continue;
        }
        if let Some(rest) = s.strip_prefix("unsafe ") {
            s = rest;
            continue;
        }
        if let Some(rest) = s.strip_prefix("const ") {
            if rest.trim_start().starts_with("fn ") || rest.trim_start().starts_with("unsafe ") {
                s = rest;
                continue;
            }
        }
        break;
    }
    s.trim_start()
}

fn scan_file_symbols(rel: &str, text: &str, lang: Lang) -> Vec<SymbolEntry> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    let mut in_block_comment = false;
    let mut scope_stack: Vec<(String, i32)> = Vec::new(); // (parent_name, brace_depth_at_entry)
    let mut brace_depth: i32 = 0;
    let mut py_scopes: Vec<(String, usize)> = Vec::new(); // (parent_name, indent)

    for (idx, &raw_line) in lines.iter().enumerate() {
        let line_no = idx + 1;
        let code_only = strip_comments_and_strings_line(raw_line, lang, &mut in_block_comment);
        let trimmed = code_only.trim_start();
        let col = raw_line.len().saturating_sub(raw_line.trim_start().len()) + 1;

        if lang == Lang::Python && !trimmed.is_empty() {
            let indent = raw_line.chars().take_while(|c| *c == ' ' || *c == '\t').count();
            while py_scopes.last().is_some_and(|(_, ind)| *ind >= indent) {
                py_scopes.pop();
            }
        }

        let parent = match lang {
            Lang::Python => py_scopes.last().map(|(n, _)| n.clone()),
            _ => scope_stack.last().map(|(n, _)| n.clone()),
        };

        if let Some((kind, name)) = parse_decl_line(trimmed, lang) {
            let end_line = match lang {
                Lang::Python => find_python_block_end(&lines, idx),
                _ => find_brace_block_end(&lines, idx, lang),
            };
            let sig: String = raw_line.trim().chars().take(160).collect();
            out.push(SymbolEntry {
                file: rel.to_string(),
                line: line_no,
                end_line,
                column: col,
                kind,
                name: name.clone(),
                language: lang.as_str(),
                signature: sig,
                parent,
            });
            if lang == Lang::Python && matches!(kind, "class" | "fn") {
                let indent = raw_line.chars().take_while(|c| *c == ' ' || *c == '\t').count();
                py_scopes.push((name, indent));
            } else if matches!(kind, "impl" | "class" | "trait" | "interface" | "mod") {
                scope_stack.push((name, brace_depth));
            }
        }

        if lang != Lang::Python {
            for ch in code_only.chars() {
                if ch == '{' {
                    brace_depth += 1;
                } else if ch == '}' {
                    brace_depth = (brace_depth - 1).max(0);
                    while scope_stack.last().is_some_and(|(_, d)| brace_depth <= *d) {
                        scope_stack.pop();
                    }
                }
            }
        }
    }
    out
}

fn parse_decl_line(trimmed: &str, lang: Lang) -> Option<(&'static str, String)> {
    if trimmed.is_empty() {
        return None;
    }
    match lang {
        Lang::Rust => {
            let s = strip_rust_vis(trimmed);
            for (kw, kind) in [
                ("fn ", "fn"),
                ("struct ", "struct"),
                ("enum ", "enum"),
                ("trait ", "trait"),
                ("type ", "type"),
                ("const ", "const"),
                ("static ", "const"),
                ("mod ", "mod"),
            ] {
                if let Some(rest) = s.strip_prefix(kw) {
                    return extract_ident(rest).map(|n| (kind, n.to_string()));
                }
            }
            if let Some(rest) = s.strip_prefix("impl") {
                if rest.starts_with('<') || rest.starts_with(' ') {
                    let after_gen = if rest.starts_with('<') {
                        rest.find('>').map(|i| &rest[i + 1..]).unwrap_or(rest)
                    } else {
                        rest
                    };
                    let target = if let Some(pos) = after_gen.find(" for ") {
                        &after_gen[pos + 5..]
                    } else {
                        after_gen
                    };
                    return extract_ident(target.trim_start()).map(|n| ("impl", n.to_string()));
                }
            }
            None
        }
        Lang::TypeScript => {
            let mut s = trimmed;
            for prefix in ["export ", "default ", "declare ", "abstract ", "async "] {
                if let Some(rest) = s.strip_prefix(prefix) {
                    s = rest.trim_start();
                }
            }
            for (kw, kind) in [
                ("function ", "fn"),
                ("class ", "class"),
                ("interface ", "interface"),
                ("type ", "type"),
                ("enum ", "enum"),
            ] {
                if let Some(rest) = s.strip_prefix(kw) {
                    return extract_ident(rest).map(|n| (kind, n.to_string()));
                }
            }
            for kw in ["const ", "let ", "var "] {
                if let Some(rest) = s.strip_prefix(kw) {
                    if let Some(name) = extract_ident(rest) {
                        let is_fn = rest.contains("=>") || rest.contains("function");
                        if trimmed.starts_with("export ") || is_fn {
                            return Some((if is_fn { "fn" } else { "const" }, name.to_string()));
                        }
                    }
                }
            }
            None
        }
        Lang::Python => {
            let s = trimmed.strip_prefix("async ").unwrap_or(trimmed);
            if let Some(rest) = s.strip_prefix("def ") {
                return extract_ident(rest).map(|n| ("fn", n.to_string()));
            }
            if let Some(rest) = s.strip_prefix("class ") {
                return extract_ident(rest).map(|n| ("class", n.to_string()));
            }
            None
        }
        Lang::Go => {
            if let Some(rest) = trimmed.strip_prefix("func ") {
                let rest = rest.trim_start();
                if let Some(after_recv) = rest.strip_prefix('(') {
                    if let Some(close) = after_recv.find(')') {
                        let method_part = after_recv[close + 1..].trim_start();
                        return extract_ident(method_part).map(|n| ("method", n.to_string()));
                    }
                }
                return extract_ident(rest).map(|n| ("fn", n.to_string()));
            }
            if let Some(rest) = trimmed.strip_prefix("type ") {
                if let Some(name) = extract_ident(rest) {
                    let after = rest[name.len()..].trim_start();
                    let kind = if after.starts_with("struct") {
                        "struct"
                    } else if after.starts_with("interface") {
                        "interface"
                    } else {
                        "type"
                    };
                    return Some((kind, name.to_string()));
                }
            }
            None
        }
    }
}

fn find_brace_block_end(lines: &[&str], start_idx: usize, lang: Lang) -> usize {
    let mut depth = 0i32;
    let mut saw_open = false;
    let mut in_block = false;
    for (i, &line) in lines.iter().enumerate().skip(start_idx) {
        let code = strip_comments_and_strings_line(line, lang, &mut in_block);
        for ch in code.chars() {
            if ch == '{' {
                depth += 1;
                saw_open = true;
            } else if ch == '}' {
                depth -= 1;
                if saw_open && depth <= 0 {
                    return i + 1;
                }
            } else if !saw_open && ch == ';' {
                return i + 1;
            }
        }
        if !saw_open && i > start_idx + 4 {
            return start_idx + 1;
        }
    }
    start_idx + 1
}

fn find_python_block_end(lines: &[&str], start_idx: usize) -> usize {
    let base_indent = lines[start_idx]
        .chars()
        .take_while(|c| *c == ' ' || *c == '\t')
        .count();
    let mut last_non_empty = start_idx + 1;
    for (i, &line) in lines.iter().enumerate().skip(start_idx + 1) {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let ind = line.chars().take_while(|c| *c == ' ' || *c == '\t').count();
        if ind <= base_indent {
            return last_non_empty;
        }
        last_non_empty = i + 1;
    }
    last_non_empty
}

/// Replace string literals and comments with spaces while preserving line length/columns.
fn strip_comments_and_strings_line(line: &str, lang: Lang, in_block_comment: &mut bool) -> String {
    let bytes = line.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    let mut quote: Option<u8> = None;

    while i < bytes.len() {
        if *in_block_comment {
            if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                *in_block_comment = false;
                out.push(b' ');
                out.push(b' ');
                i += 2;
            } else {
                out.push(b' ');
                i += 1;
            }
            continue;
        }
        if let Some(q) = quote {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                out.push(b' ');
                out.push(b' ');
                i += 2;
                continue;
            }
            if bytes[i] == q {
                quote = None;
            }
            out.push(b' ');
            i += 1;
            continue;
        }
        if lang == Lang::Python && bytes[i] == b'#' {
            while i < bytes.len() {
                out.push(b' ');
                i += 1;
            }
            break;
        }
        if lang != Lang::Python && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() {
                out.push(b' ');
                i += 1;
            }
            break;
        }
        if lang != Lang::Python && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            *in_block_comment = true;
            out.push(b' ');
            out.push(b' ');
            i += 2;
            continue;
        }
        if bytes[i] == b'"' || (bytes[i] == b'\'' && lang != Lang::Rust) || (bytes[i] == b'`' && lang != Lang::Python) {
            quote = Some(bytes[i]);
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| line.to_string())
}

fn find_identifier_occurrences(text: &str, symbol: &str, lang: Lang) -> Vec<(usize, usize, String)> {
    let mut hits = Vec::new();
    let mut in_block_comment = false;
    let sym_bytes = symbol.as_bytes();
    for (idx, line) in text.lines().enumerate() {
        let stripped = strip_comments_and_strings_line(line, lang, &mut in_block_comment);
        let bytes = stripped.as_bytes();
        let mut pos = 0;
        while pos + sym_bytes.len() <= bytes.len() {
            if let Some(found) = stripped[pos..].find(symbol) {
                let abs = pos + found;
                let left_ok = abs == 0 || !is_ident_char(bytes[abs - 1]);
                let right_idx = abs + sym_bytes.len();
                let right_ok = right_idx == bytes.len() || !is_ident_char(bytes[right_idx]);
                if left_ok && right_ok {
                    hits.push((idx + 1, abs + 1, line.to_string()));
                }
                pos = abs + sym_bytes.len();
            } else {
                break;
            }
        }
    }
    hits
}

fn check_lexical_diagnostics(text: &str, lang: Lang) -> Vec<Value> {
    let mut diags = Vec::new();
    let mut stack: Vec<(char, usize)> = Vec::new();
    let mut in_block_comment = false;
    for (idx, line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let code = strip_comments_and_strings_line(line, lang, &mut in_block_comment);
        for ch in code.chars() {
            match ch {
                '(' | '[' | '{' => stack.push((ch, line_no)),
                ')' | ']' | '}' => {
                    let expected = match ch {
                        ')' => '(',
                        ']' => '[',
                        _ => '{',
                    };
                    match stack.last() {
                        Some(&(open, _)) if open == expected => {
                            stack.pop();
                        }
                        Some(&(open, open_line)) => {
                            diags.push(json!({
                                "severity": "error",
                                "line": line_no,
                                "message": format!("mismatched closing '{ch}' (expected match for '{open}' opened at line {open_line})"),
                            }));
                        }
                        None => {
                            diags.push(json!({
                                "severity": "error",
                                "line": line_no,
                                "message": format!("unexpected closing '{ch}' with no matching opener"),
                            }));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    for (open, open_line) in stack {
        diags.push(json!({
            "severity": "error",
            "line": open_line,
            "message": format!("unclosed delimiter '{open}' opened at line {open_line}"),
        }));
    }
    diags
}
