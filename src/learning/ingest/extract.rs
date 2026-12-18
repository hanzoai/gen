//! Language-specific, state-free repository fact extraction.

use super::{ExtractedRepoFact, SourceLanguage, MAX_SNIPPET_CHARS};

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

pub(super) fn extract_explicit_invariants(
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

pub(super) fn extract_rust(rel: &str, src: &str, out: &mut Vec<ExtractedRepoFact>) {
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
                        format!(
                            "Rust constant {sig} (defined in {rel}:{}){doc_suffix}",
                            idx + 1
                        ),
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
        let fn_rest = stripped.strip_prefix("async ").unwrap_or(stripped);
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

pub(super) fn extract_python(rel: &str, src: &str, out: &mut Vec<ExtractedRepoFact>) {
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
            if t.starts_with("from .")
                || rel
                    .split('/')
                    .next()
                    .is_some_and(|pkg| t.starts_with(&format!("from {pkg}")))
            {
                internal_imports.push(t);
            }
            continue;
        }

        // Top-level function
        if let Some(rest) = t
            .strip_prefix("def ")
            .or_else(|| t.strip_prefix("async def "))
        {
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
                    format!(
                        "Python class {name} in {rel} (line {}){doc}{methods_str}",
                        idx + 1
                    ),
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
        if let Some(rest) = t
            .strip_prefix("def ")
            .or_else(|| t.strip_prefix("async def "))
        {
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

pub(super) fn extract_ts_js(
    rel: &str,
    lang: SourceLanguage,
    src: &str,
    out: &mut Vec<ExtractedRepoFact>,
) {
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
            .unwrap_or(
                after_export
                    .strip_prefix("default ")
                    .unwrap_or(after_export),
            );

        if let Some(r) = rest
            .strip_prefix("const ")
            .or_else(|| rest.strip_prefix("let "))
        {
            if let Some(name) = take_ident(r) {
                let sig = truncate_snippet(r.trim_end_matches(';').trim(), MAX_SNIPPET_CHARS);
                push_fact(
                    out,
                    lang,
                    if is_upper_const_name(name) {
                        "constant"
                    } else {
                        "export"
                    },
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
                let sig =
                    truncate_snippet(r.split('{').next().unwrap_or(r).trim(), MAX_SNIPPET_CHARS);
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

pub(super) fn extract_go(rel: &str, src: &str, out: &mut Vec<ExtractedRepoFact>) {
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
                    let sig = truncate_snippet(
                        rest.split('{').next().unwrap_or(rest).trim(),
                        MAX_SNIPPET_CHARS,
                    );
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
                    let sig = truncate_snippet(
                        rest.split('{').next().unwrap_or(rest).trim(),
                        MAX_SNIPPET_CHARS,
                    );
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

pub(super) fn extract_cpp(rel: &str, src: &str, out: &mut Vec<ExtractedRepoFact>) {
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
                            format!(
                                "Macro constant {name} = {val} (defined in {rel}:{})",
                                idx + 1
                            ),
                        );
                    }
                }
            }
            continue;
        }
        if t.starts_with("constexpr ")
            || t.starts_with("static constexpr ")
            || t.starts_with("static const ")
        {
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
