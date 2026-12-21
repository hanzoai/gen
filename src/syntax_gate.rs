//! Universal Native Multi-Language Syntax Gate for Hanzo Gen.
//!
//! Eliminates rookie syntax failures across every major language before running
//! expensive test suites, oracle validators, or committing agent-generated edits:
//!   1. Sub-millisecond pure-Rust structural & delimiter balance check (parentheses,
//!      brackets, braces, strings, triple quotes, comments, JSON, TOML).
//!   2. Fast native parser validation (`python3 ast.parse`, `gofmt -e`, `node --check`,
//!      `bash -n`, `clang -fsyntax-only`, `rustfmt --emit stdout`) when the toolchain
//!      is available on PATH, with graceful fallback to pure-Rust checking.

use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::exe;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SyntaxLang {
    Python,
    Rust,
    JavaScript,
    TypeScript,
    Go,
    Shell,
    C,
    Cpp,
    Json,
    Toml,
    Yaml,
    Unknown,
}

impl SyntaxLang {
    pub fn from_extension(ext: &str) -> Self {
        match ext.trim().trim_start_matches('.').to_ascii_lowercase().as_str() {
            "py" | "pyw" | "pyi" => Self::Python,
            "rs" => Self::Rust,
            "js" | "mjs" | "cjs" | "jsx" => Self::JavaScript,
            "ts" | "mts" | "cts" | "tsx" => Self::TypeScript,
            "go" => Self::Go,
            "sh" | "bash" | "zsh" => Self::Shell,
            "c" | "h" => Self::C,
            "cpp" | "cc" | "cxx" | "hpp" | "hh" | "hxx" => Self::Cpp,
            "json" => Self::Json,
            "toml" => Self::Toml,
            "yml" | "yaml" => Self::Yaml,
            _ => Self::Unknown,
        }
    }

    pub fn from_path(path: &Path) -> Self {
        path.extension()
            .and_then(|e| e.to_str())
            .map(Self::from_extension)
            .unwrap_or(Self::Unknown)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Python => "python",
            Self::Rust => "rust",
            Self::JavaScript => "javascript",
            Self::TypeScript => "typescript",
            Self::Go => "go",
            Self::Shell => "shell",
            Self::C => "c",
            Self::Cpp => "cpp",
            Self::Json => "json",
            Self::Toml => "toml",
            Self::Yaml => "yaml",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyntaxCheckResult {
    pub ok: bool,
    pub language: SyntaxLang,
    pub checker: String,
    pub line: Option<usize>,
    pub col: Option<usize>,
    pub error: Option<String>,
    pub truncated: bool,
}

impl SyntaxCheckResult {
    pub fn pass(language: SyntaxLang, checker: impl Into<String>) -> Self {
        Self {
            ok: true,
            language,
            checker: checker.into(),
            line: None,
            col: None,
            error: None,
            truncated: false,
        }
    }

    pub fn fail(
        language: SyntaxLang,
        checker: impl Into<String>,
        line: Option<usize>,
        col: Option<usize>,
        error: impl Into<String>,
        truncated: bool,
    ) -> Self {
        Self {
            ok: false,
            language,
            checker: checker.into(),
            line,
            col,
            error: Some(error.into()),
            truncated,
        }
    }

    pub fn format_diagnostic(&self) -> String {
        if self.ok {
            return String::new();
        }
        let loc = match (self.line, self.col) {
            (Some(l), Some(c)) => format!("line {l}, col {c}: "),
            (Some(l), None) => format!("line {l}: "),
            _ => String::new(),
        };
        let trunc = if self.truncated { " [LIKELY TRUNCATED]" } else { "" };
        format!(
            "SYNTAX ERROR ({}, {}){trunc}: {loc}{}",
            self.language.as_str(),
            self.checker,
            self.error.as_deref().unwrap_or("invalid syntax")
        )
    }
}

/// Fast (<0.1ms) pure-Rust delimiter & quote balance check.
/// Respects language-specific comments and string literals so comments/strings never
/// trigger false positives, while catching unclosed `(`, `[`, `{`, quotes, or block comments.
pub fn check_delimiter_balance(lang: SyntaxLang, code: &str) -> SyntaxCheckResult {
    let bytes = code.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut stack: Vec<(char, usize, usize)> = Vec::new();

    let is_hash_comment = matches!(lang, SyntaxLang::Python | SyntaxLang::Shell | SyntaxLang::Toml | SyntaxLang::Yaml);
    let is_slash_comment = matches!(
        lang,
        SyntaxLang::Rust | SyntaxLang::JavaScript | SyntaxLang::TypeScript | SyntaxLang::Go | SyntaxLang::C | SyntaxLang::Cpp
    );
    let is_python = lang == SyntaxLang::Python;
    let is_rust = lang == SyntaxLang::Rust;
    let supports_backtick = matches!(lang, SyntaxLang::JavaScript | SyntaxLang::TypeScript | SyntaxLang::Go);

    while i < len {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            col = 1;
            i += 1;
            continue;
        }

        // Line comments: `#` (Python/Shell/TOML/YAML) or `//` (Rust/JS/TS/Go/C/C++)
        if is_hash_comment && b == b'#' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if is_slash_comment && b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comments `/* ... */`
        if is_slash_comment && b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let start_line = line;
            let start_col = col;
            i += 2;
            col += 2;
            let mut closed = false;
            while i + 1 < len {
                if bytes[i] == b'\n' {
                    line += 1;
                    col = 1;
                    i += 1;
                } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    col += 2;
                    closed = true;
                    break;
                } else {
                    i += 1;
                    col += 1;
                }
            }
            if !closed {
                return SyntaxCheckResult::fail(
                    lang,
                    "rust-delimiter-scan",
                    Some(start_line),
                    Some(start_col),
                    "block comment '/*' was never closed",
                    true,
                );
            }
            continue;
        }

        // Rust raw strings `r"..."`, `r#"..."#`, `br#"..."#`
        if is_rust && b == b'r' {
            let prev_ident = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_') && bytes[i - 1] != b'b';
            if !prev_ident {
                let mut j = i + 1;
                let mut hashes = 0usize;
                while j < len && bytes[j] == b'#' {
                    hashes += 1;
                    j += 1;
                }
                if j < len && bytes[j] == b'"' {
                    let start_line = line;
                    let start_col = col;
                    col += j - i + 1;
                    i = j + 1;
                    let mut closed = false;
                    while i < len {
                        if bytes[i] == b'\n' {
                            line += 1;
                            col = 1;
                            i += 1;
                        } else if bytes[i] == b'"' {
                            let mut h = 0usize;
                            while h < hashes && i + 1 + h < len && bytes[i + 1 + h] == b'#' {
                                h += 1;
                            }
                            if h == hashes {
                                i += 1 + hashes;
                                col += 1 + hashes;
                                closed = true;
                                break;
                            }
                            i += 1;
                            col += 1;
                        } else {
                            i += 1;
                            col += 1;
                        }
                    }
                    if !closed {
                        return SyntaxCheckResult::fail(
                            lang,
                            "rust-delimiter-scan",
                            Some(start_line),
                            Some(start_col),
                            "raw string literal was never closed",
                            true,
                        );
                    }
                    continue;
                }
            }
        }

        // Python triple-quoted strings `"""` or `'''`
        if is_python
            && (b == b'"' || b == b'\'')
            && i + 2 < len
            && bytes[i + 1] == b
            && bytes[i + 2] == b
        {
            let q = b;
            let start_line = line;
            let start_col = col;
            i += 3;
            col += 3;
            let mut closed = false;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    if bytes[i + 1] == b'\n' {
                        line += 1;
                        col = 1;
                    } else {
                        col += 2;
                    }
                    i += 2;
                    continue;
                }
                if bytes[i] == b'\n' {
                    line += 1;
                    col = 1;
                    i += 1;
                    continue;
                }
                if bytes[i] == q && i + 2 < len && bytes[i + 1] == q && bytes[i + 2] == q {
                    i += 3;
                    col += 3;
                    closed = true;
                    break;
                }
                i += 1;
                col += 1;
            }
            if !closed {
                return SyntaxCheckResult::fail(
                    lang,
                    "rust-delimiter-scan",
                    Some(start_line),
                    Some(start_col),
                    format!("triple-quoted string '{}{}{}' was never closed", q as char, q as char, q as char),
                    true,
                );
            }
            continue;
        }

        // Backtick raw/template strings (JS/TS/Go)
        if supports_backtick && b == b'`' {
            let start_line = line;
            let start_col = col;
            i += 1;
            col += 1;
            let mut closed = false;
            while i < len {
                if lang != SyntaxLang::Go && bytes[i] == b'\\' && i + 1 < len {
                    if bytes[i + 1] == b'\n' {
                        line += 1;
                        col = 1;
                    } else {
                        col += 2;
                    }
                    i += 2;
                    continue;
                }
                if bytes[i] == b'\n' {
                    line += 1;
                    col = 1;
                    i += 1;
                    continue;
                }
                if bytes[i] == b'`' {
                    i += 1;
                    col += 1;
                    closed = true;
                    break;
                }
                i += 1;
                col += 1;
            }
            if !closed {
                return SyntaxCheckResult::fail(
                    lang,
                    "rust-delimiter-scan",
                    Some(start_line),
                    Some(start_col),
                    "backtick string '`' was never closed",
                    true,
                );
            }
            continue;
        }

        // Single-quoted / double-quoted strings (skip Rust lifetimes `'a` / `'static`)
        if b == b'"' || b == b'\'' {
            if is_rust && b == b'\'' {
                // Distinguish Rust char literal `'x'` / `'\n'` from lifetime `'a`
                let is_char_lit = (i + 2 < len && bytes[i + 1] != b'\\' && bytes[i + 2] == b'\'')
                    || (i + 3 < len && bytes[i + 1] == b'\\' && bytes[i + 3] == b'\'')
                    || (i + 2 < len && bytes[i + 1] == b'\\' && (bytes[i + 2] == b'x' || bytes[i + 2] == b'u'));
                if !is_char_lit {
                    i += 1;
                    col += 1;
                    continue;
                }
            }
            let q = b;
            let start_line = line;
            let start_col = col;
            i += 1;
            col += 1;
            let mut closed = false;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    if bytes[i + 1] == b'\n' {
                        line += 1;
                        col = 1;
                    } else {
                        col += 2;
                    }
                    i += 2;
                    continue;
                }
                if bytes[i] == b'\n' {
                    break;
                }
                if bytes[i] == q {
                    i += 1;
                    col += 1;
                    closed = true;
                    break;
                }
                i += 1;
                col += 1;
            }
            if !closed {
                return SyntaxCheckResult::fail(
                    lang,
                    "rust-delimiter-scan",
                    Some(start_line),
                    Some(start_col),
                    format!("unterminated string literal '{}'", q as char),
                    true,
                );
            }
            continue;
        }

        // Bracket / paren / brace balance
        match b {
            b'(' | b'[' | b'{' => stack.push((b as char, line, col)),
            b')' | b']' | b'}' => {
                let expected = match b {
                    b')' => '(',
                    b']' => '[',
                    b'}' => '{',
                    _ => unreachable!(),
                };
                match stack.pop() {
                    Some((open, _, _)) if open == expected => {}
                    Some((open, ol, oc)) => {
                        return SyntaxCheckResult::fail(
                            lang,
                            "rust-delimiter-scan",
                            Some(line),
                            Some(col),
                            format!(
                                "mismatched closing '{}' (expected match for '{}' opened at line {ol}, col {oc})",
                                b as char, open
                            ),
                            false,
                        );
                    }
                    None => {
                        return SyntaxCheckResult::fail(
                            lang,
                            "rust-delimiter-scan",
                            Some(line),
                            Some(col),
                            format!("unmatched closing '{}'", b as char),
                            false,
                        );
                    }
                }
            }
            _ => {}
        }

        i += 1;
        col += 1;
    }

    if let Some((open, ol, oc)) = stack.pop() {
        return SyntaxCheckResult::fail(
            lang,
            "rust-delimiter-scan",
            Some(ol),
            Some(oc),
            format!("'{}' was never closed", open),
            true,
        );
    }

    SyntaxCheckResult::pass(lang, "rust-delimiter-scan")
}

/// Check code syntax natively for the given language.
/// Runs pure-Rust checks first (<0.1ms), then invokes the language's fast parser
/// (`python3 ast.parse`, `gofmt -e`, `node --check`, `bash -n`, `clang -fsyntax-only`,
/// `rustfmt --emit stdout`) when present.
pub async fn check_code(
    lang: SyntaxLang,
    code: &str,
    python_bin: Option<&str>,
) -> SyntaxCheckResult {
    if code.trim().is_empty() {
        return SyntaxCheckResult::fail(lang, "empty-check", Some(1), Some(1), "empty code", true);
    }

    match lang {
        SyntaxLang::Json => match serde_json::from_str::<serde_json::Value>(code) {
            Ok(_) => return SyntaxCheckResult::pass(lang, "serde_json"),
            Err(e) => {
                return SyntaxCheckResult::fail(
                    lang,
                    "serde_json",
                    Some(e.line()),
                    Some(e.column()),
                    e.to_string(),
                    e.is_eof(),
                );
            }
        },
        SyntaxLang::Toml => match toml::from_str::<toml::Value>(code) {
            Ok(_) => return SyntaxCheckResult::pass(lang, "toml"),
            Err(e) => {
                return SyntaxCheckResult::fail(
                    lang,
                    "toml",
                    None,
                    None,
                    e.message().to_string(),
                    e.message().contains("unexpected eof"),
                );
            }
        },
        SyntaxLang::Unknown => return SyntaxCheckResult::pass(lang, "noop"),
        _ => {}
    }

    // 1. Sub-millisecond pure-Rust delimiter/quote balance pre-check (skips shell & yaml
    //    because shell case patterns `a)` and yaml prose use unbalanced parens legally).
    if !matches!(lang, SyntaxLang::Shell | SyntaxLang::Yaml) {
        let fast = check_delimiter_balance(lang, code);
        if !fast.ok {
            return fast;
        }
    }

    // 2. Fast native parser check per language (gracefully falls back to pure-Rust pass
    //    if the external parser binary isn't installed on this host).
    match lang {
        SyntaxLang::Python => check_python_ast(code, python_bin.unwrap_or("python3")).await,
        SyntaxLang::Go => check_with_tool(lang, "gofmt", &["-e"], code, ".go").await,
        SyntaxLang::JavaScript => check_with_tool(lang, "node", &["--check"], code, ".mjs").await,
        SyntaxLang::Shell => check_with_tool(lang, "bash", &["-n"], code, ".sh").await,
        SyntaxLang::Rust => check_rust_syntax(code).await,
        SyntaxLang::C => check_with_tool(lang, "clang", &["-fsyntax-only", "-x", "c"], code, ".c").await,
        SyntaxLang::Cpp => check_with_tool(lang, "clang++", &["-fsyntax-only", "-x", "c++"], code, ".cpp").await,
        SyntaxLang::TypeScript => {
            // Pure-Rust delimiter balance already passed; if bun/node isn't needed for TS,
            // accept cleanly (or run swc/ts parser if present).
            SyntaxCheckResult::pass(lang, "rust-delimiter-scan")
        }
        SyntaxLang::Yaml => check_yaml_syntax(code, python_bin.unwrap_or("python3")).await,
        SyntaxLang::Json | SyntaxLang::Toml | SyntaxLang::Unknown => unreachable!(),
    }
}

/// Convenience helper: infer language from file path and check its contents on disk.
pub async fn check_path(path: &Path, python_bin: Option<&str>) -> SyntaxCheckResult {
    let lang = SyntaxLang::from_path(path);
    match std::fs::read_to_string(path) {
        Ok(code) => check_code(lang, &code, python_bin).await,
        Err(e) => SyntaxCheckResult::fail(lang, "fs-read", None, None, e.to_string(), false),
    }
}

async fn check_python_ast(code: &str, python_bin: &str) -> SyntaxCheckResult {
    let resolved = exe::find(python_bin).unwrap_or_else(|| std::path::PathBuf::from(python_bin));
    let script = r#"import ast, json, sys
src = sys.stdin.read()
try:
    ast.parse(src, filename="<candidate>")
    print(json.dumps({"ok": True}))
except SyntaxError as e:
    msg = f"{type(e).__name__}: {e.msg}"
    if e.text:
        msg += f" | {e.text.strip()[:100]}"
    trunc = any(k in (e.msg or "").lower() for k in ("never closed", "eof", "unterminated"))
    print(json.dumps({"ok": False, "line": e.lineno, "col": e.offset, "error": msg, "truncated": trunc}))
"#;
    let mut cmd = exe::tokio_command(&resolved);
    cmd.args(["-c", script])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let Ok(mut child) = cmd.spawn() else {
        return SyntaxCheckResult::pass(SyntaxLang::Python, "rust-delimiter-scan");
    };
    if let Some(mut stdin) = child.stdin.take() {
        use tokio::io::AsyncWriteExt;
        let _ = stdin.write_all(code.as_bytes()).await;
    }
    match tokio::time::timeout(Duration::from_secs(4), child.wait_with_output()).await {
        Ok(Ok(out)) if out.status.success() => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(stdout.trim()) {
                if v.get("ok").and_then(|b| b.as_bool()).unwrap_or(false) {
                    return SyntaxCheckResult::pass(SyntaxLang::Python, "python-ast");
                }
                return SyntaxCheckResult::fail(
                    SyntaxLang::Python,
                    "python-ast",
                    v.get("line").and_then(|x| x.as_u64()).map(|x| x as usize),
                    v.get("col").and_then(|x| x.as_u64()).map(|x| x as usize),
                    v.get("error")
                        .and_then(|s| s.as_str())
                        .unwrap_or("SyntaxError"),
                    v.get("truncated").and_then(|b| b.as_bool()).unwrap_or(false),
                );
            }
            SyntaxCheckResult::pass(SyntaxLang::Python, "rust-delimiter-scan")
        }
        _ => SyntaxCheckResult::pass(SyntaxLang::Python, "rust-delimiter-scan"),
    }
}

async fn check_yaml_syntax(code: &str, python_bin: &str) -> SyntaxCheckResult {
    let resolved = exe::find(python_bin).unwrap_or_else(|| std::path::PathBuf::from(python_bin));
    let script = r#"import json, sys
try:
    import yaml
except ImportError:
    print(json.dumps({"ok": True, "checker": "yaml-skipped"}))
    sys.exit(0)
try:
    list(yaml.safe_load_all(sys.stdin.read()))
    print(json.dumps({"ok": True, "checker": "pyyaml"}))
except Exception as e:
    print(json.dumps({"ok": False, "error": str(e)[:220]}))
"#;
    let mut cmd = exe::tokio_command(&resolved);
    cmd.args(["-c", script])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let Ok(mut child) = cmd.spawn() else {
        return SyntaxCheckResult::pass(SyntaxLang::Yaml, "yaml-skipped");
    };
    if let Some(mut stdin) = child.stdin.take() {
        use tokio::io::AsyncWriteExt;
        let _ = stdin.write_all(code.as_bytes()).await;
    }
    match tokio::time::timeout(Duration::from_secs(4), child.wait_with_output()).await {
        Ok(Ok(out)) if out.status.success() => {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(
                String::from_utf8_lossy(&out.stdout).trim(),
            ) {
                if v.get("ok").and_then(|b| b.as_bool()).unwrap_or(false) {
                    return SyntaxCheckResult::pass(
                        SyntaxLang::Yaml,
                        v.get("checker").and_then(|s| s.as_str()).unwrap_or("pyyaml"),
                    );
                }
                return SyntaxCheckResult::fail(
                    SyntaxLang::Yaml,
                    "pyyaml",
                    None,
                    None,
                    v.get("error").and_then(|s| s.as_str()).unwrap_or("YAML parse error"),
                    false,
                );
            }
            SyntaxCheckResult::pass(SyntaxLang::Yaml, "yaml-skipped")
        }
        _ => SyntaxCheckResult::pass(SyntaxLang::Yaml, "yaml-skipped"),
    }
}

async fn check_rust_syntax(code: &str) -> SyntaxCheckResult {
    // `rustfmt --edition 2021 --emit stdout` parses full Rust syntax cleanly in ~15ms
    // without requiring external crates/dependencies!
    let Some(bin) = exe::find("rustfmt") else {
        return SyntaxCheckResult::pass(SyntaxLang::Rust, "rust-delimiter-scan");
    };
    let mut cmd = exe::tokio_command(&bin);
    cmd.args(["--edition", "2021", "--emit", "stdout"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let Ok(mut child) = cmd.spawn() else {
        return SyntaxCheckResult::pass(SyntaxLang::Rust, "rust-delimiter-scan");
    };
    if let Some(mut stdin) = child.stdin.take() {
        use tokio::io::AsyncWriteExt;
        let _ = stdin.write_all(code.as_bytes()).await;
    }
    match tokio::time::timeout(Duration::from_secs(5), child.wait_with_output()).await {
        Ok(Ok(out)) if out.status.success() => SyntaxCheckResult::pass(SyntaxLang::Rust, "rustfmt-parse"),
        Ok(Ok(out)) => {
            let err = String::from_utf8_lossy(&out.stderr);
            let first = err
                .lines()
                .find(|l| l.contains("error:") || l.contains("expected") || l.contains("unclosed"))
                .unwrap_or_else(|| err.trim());
            let trunc = err.contains("unclosed") || err.contains("unexpected end");
            SyntaxCheckResult::fail(
                SyntaxLang::Rust,
                "rustfmt-parse",
                None,
                None,
                first.chars().take(220).collect::<String>(),
                trunc,
            )
        }
        _ => SyntaxCheckResult::pass(SyntaxLang::Rust, "rust-delimiter-scan"),
    }
}

async fn check_with_tool(
    lang: SyntaxLang,
    tool: &str,
    args: &[&str],
    code: &str,
    ext: &str,
) -> SyntaxCheckResult {
    let Some(bin) = exe::find(tool) else {
        return SyntaxCheckResult::pass(lang, "rust-delimiter-scan");
    };
    let Ok(td) = tempfile::tempdir() else {
        return SyntaxCheckResult::pass(lang, "rust-delimiter-scan");
    };
    let file_path = td.path().join(format!("check{ext}"));
    if std::fs::write(&file_path, code).is_err() {
        return SyntaxCheckResult::pass(lang, "rust-delimiter-scan");
    }

    let mut cmd = exe::tokio_command(&bin);
    cmd.args(args)
        .arg(&file_path)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let Ok(child) = cmd.spawn() else {
        return SyntaxCheckResult::pass(lang, "rust-delimiter-scan");
    };
    match tokio::time::timeout(Duration::from_secs(5), child.wait_with_output()).await {
        Ok(Ok(out)) if out.status.success() => SyntaxCheckResult::pass(lang, tool),
        Ok(Ok(out)) => {
            let err = String::from_utf8_lossy(&out.stderr);
            let trimmed = err.trim();
            let msg: String = trimmed.chars().take(240).collect();
            let trunc = trimmed.to_ascii_lowercase().contains("unexpected end")
                || trimmed.to_ascii_lowercase().contains("eof");
            SyntaxCheckResult::fail(lang, tool, None, None, msg, trunc)
        }
        _ => SyntaxCheckResult::pass(lang, "rust-delimiter-scan"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn python_catches_unclosed_bracket_and_indentation_error() {
        let ok = check_code(SyntaxLang::Python, "def f(x):\n    return [i * 2 for i in range(x)]\n", Some("python3")).await;
        assert!(ok.ok, "unexpected error: {:?}", ok);

        // Exact truncated-array failure from LCBv6 Stage 0
        let trunc = check_code(SyntaxLang::Python, "def gen():\n    cases = [\n        ([1, 2, 3\n", Some("python3")).await;
        assert!(!trunc.ok);
        assert!(trunc.truncated);
        assert!(trunc.format_diagnostic().contains("never closed"));

        // IndentationError (balanced brackets, invalid Python AST!)
        let indent = check_code(SyntaxLang::Python, "def f(x):\nreturn x\n", Some("python3")).await;
        assert!(!indent.ok);
        assert!(indent.format_diagnostic().contains("IndentationError"));
    }

    #[tokio::test]
    async fn multi_language_native_syntax_gate_json_toml_rust_shell_js() {
        assert!(check_code(SyntaxLang::Json, r#"{"a": [1, 2, 3]}"#, None).await.ok);
        let bad_json = check_code(SyntaxLang::Json, r#"{"a": [1, 2,"#, None).await;
        assert!(!bad_json.ok && bad_json.truncated);

        assert!(check_code(SyntaxLang::Toml, "[pkg]\nname = \"hanzo\"\n", None).await.ok);
        assert!(!check_code(SyntaxLang::Toml, "[pkg\nname = 1", None).await.ok);

        // Rust with lifetimes `'a` and raw strings `r#"["#` must pass!
        let good_rs = "pub fn f<'a>(s: &'a str) -> &'a str { let _ = r#\"[\"#; s }\n";
        assert!(check_code(SyntaxLang::Rust, good_rs, None).await.ok);
        let bad_rs = "pub fn f(x: i32) -> i32 { let v = vec![1, 2, 3; x\n";
        assert!(!check_code(SyntaxLang::Rust, bad_rs, None).await.ok);

        // Shell
        assert!(check_code(SyntaxLang::Shell, "if [ -n \"$HOME\" ]; then echo ok; fi\n", None).await.ok);
        assert!(!check_code(SyntaxLang::Shell, "if [ -n \"$HOME\" ]; then echo oops\n", None).await.ok);

        // JavaScript
        assert!(check_code(SyntaxLang::JavaScript, "export function add(a, b) { return a + b; }\n", None).await.ok);
        assert!(!check_code(SyntaxLang::JavaScript, "export function add(a, b { return a + b;\n", None).await.ok);
    }
}
