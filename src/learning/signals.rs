//! What a shell command or tool name says about the run: test, build, edit, and the one line of an error worth keeping.

pub(super) fn is_test_or_build_command(cmd: &str) -> bool {
    if is_test_command(cmd) {
        return true;
    }
    let lower = cmd.to_ascii_lowercase();
    [
        "cargo check",
        "cargo build",
        "cargo clippy",
        "go build",
        "go vet",
        "npm run build",
        "pnpm build",
        "yarn build",
        "bun build",
        "tsc",
        "mypy",
        "cmake --build",
        "make",
        "ninja",
        "bazel build",
        "gradle",
        "mvn",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

pub(super) fn extract_concise_error_line(output: &str) -> Option<&str> {
    const MARKERS: &[&str] = &[
        "error[",
        "error:",
        "failed",
        "panic",
        "assertion",
        "exception",
        "traceback",
        "syntaxerror",
        "typeerror",
        "valueerror",
        "nameerror",
        "importerror",
        "modulenotfounderror",
        "cannot find",
        "undefined",
    ];
    output
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .find(|line| {
            let lower = line.to_ascii_lowercase();
            MARKERS.iter().any(|m| lower.contains(m))
        })
        .or_else(|| first_non_empty_line(output))
}

pub(super) fn is_test_command(cmd: &str) -> bool {
    let lower = cmd.to_ascii_lowercase();
    [
        "cargo test",
        "cargo nextest",
        "pytest",
        "npm test",
        "pnpm test",
        "yarn test",
        "bun test",
        "go test",
        "jest",
        "vitest",
        "unittest",
        "rspec",
        "make test",
        "ctest",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

pub(super) fn is_edit_tool(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "edit"
            | "write"
            | "apply_patch"
            | "applypatch"
            | "str_replace"
            | "str_replace_editor"
            | "write_to_file"
            | "replace_file_content"
            | "multi_replace_file_content"
            | "notebookedit"
    )
}

pub(super) fn first_non_empty_line(s: &str) -> Option<&str> {
    s.lines().map(str::trim).find(|l| !l.is_empty())
}
