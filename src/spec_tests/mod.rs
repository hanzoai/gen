//! Conformance to the language-neutral spec in `spec/`.
//!
//! `spec/fixtures/*.json` are the contract between this
//! crate (authoritative) and the Python mirror in hanzoai/python-sdk
//! (`pkg/hanzo-gen`), which runs the same files through its own code. A change to
//! behaviour changes a fixture; a change to a fixture moves `spec/DIGEST`, and the
//! Python copy refuses to pass until it is synced and its pin moved.
//!
//! These tests live in the crate, not in `tests/`, because they reach crate-private
//! items (the retry judge, the budget, the request id).

use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};

mod autopilot;
mod budget;

pub(super) fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("spec")
}

pub(super) fn read(path: &Path) -> Value {
    let raw = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parsing {}: {e}", path.display()))
}

pub(super) fn fixture(name: &str) -> Value {
    read(&root().join("fixtures").join(format!("{name}.json")))
}

pub(super) fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9
}

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let p = entry.unwrap().path();
        if p.is_dir() {
            files(&p, out);
        } else {
            out.push(p);
        }
    }
}

/// SHA-256 over `"<sha256>  <path>\n"` for every file under `spec/` but `DIGEST`, sorted by path.
pub(super) fn digest() -> String {
    let base = root();
    let mut all = Vec::new();
    files(&base, &mut all);
    let mut rows: Vec<(String, String)> = all
        .into_iter()
        .filter(|p| p.file_name().is_some_and(|n| n != "DIGEST"))
        .map(|p| {
            let rel = p.strip_prefix(&base).unwrap().to_string_lossy().replace('\\', "/");
            (rel, crate::wsp::math::hex_encode(&Sha256::digest(std::fs::read(&p).unwrap())))
        })
        .collect();
    rows.sort();
    let manifest: String = rows.iter().map(|(rel, sha)| format!("{sha}  {rel}\n")).collect();
    crate::wsp::math::hex_encode(&Sha256::digest(manifest.as_bytes()))
}

#[test]
fn the_spec_digest_is_current() {
    let recorded = std::fs::read_to_string(root().join("DIGEST")).expect("spec/DIGEST");
    assert_eq!(
        recorded.trim(),
        digest(),
        "spec/ changed: write the new digest to spec/DIGEST, then sync spec/ into python-sdk (pkg/hanzo-gen) and move its pin"
    );
}
