//! A score is made by `POST /v1/eval/runs` on the cloud. No source of this crate names an
//! operation that takes a number from the caller, so none can be sent from here.

use std::fs;
use std::path::{Path, PathBuf};

/// The paths of the writes the cloud refuses a number on: its research ledger's runs,
/// experiments, claims and candidates, the benchmark claims, the eval scores and the science runs.
const DOORS: [&str; 7] = [
    "/v1/research/runs",
    "/v1/research/experiments",
    "/v1/research/claims",
    "/v1/research/candidates",
    "/v1/benchmark/claims",
    "/v1/eval/scores",
    "/v1/science/runs",
];

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            sources(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
            if stem != "tests" && !stem.ends_with("_tests") {
                out.push(path);
            }
        }
    }
}

/// The code of a source file: before its first `#[cfg(test)]`, without comment lines.
fn code(path: &Path) -> String {
    let text = fs::read_to_string(path).unwrap();
    let text = match text.find("#[cfg(test)]") {
        Some(at) => &text[..at],
        None => &text,
    };
    text.lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n")
}

#[test]
fn no_source_names_a_write_of_a_number_the_cloud_makes() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    sources(&root, &mut files);
    assert!(files.len() > 100, "only {} sources read", files.len());
    let mut found = Vec::new();
    for file in &files {
        let text = code(file);
        for door in DOORS {
            if text.contains(door) {
                found.push(format!("{} names {door}", file.strip_prefix(&root).unwrap().display()));
            }
        }
    }
    assert!(found.is_empty(), "{found:#?}");
}

#[test]
fn the_cloud_client_is_the_one_source_that_starts_a_run() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    sources(&root, &mut files);
    let naming: Vec<String> = files
        .iter()
        .filter(|f| code(f).contains("\"/v1/eval/runs\""))
        .map(|f| f.strip_prefix(&root).unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(naming, ["embedded/minimal/eval/remote.rs"]);
}
