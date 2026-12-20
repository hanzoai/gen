//! Records the commit the harness was built from, so a receipt names the source it ran. CI sets
//! `HANZO_GEN_COMMIT` (and `HANZO_GEN_DIRTY`); otherwise the checkout's own git answers. A build from a
//! source archive or a git dependency's checkout has no commit to record, and a receipt then says so.

use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn main() {
    for var in ["HANZO_GEN_COMMIT", "HANZO_GEN_DIRTY"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rerun-if-changed=build.rs");
    if let Some(head) = git(&["rev-parse", "--git-path", "HEAD"]) {
        println!("cargo:rerun-if-changed={head}");
    }
    let Some(commit) = std::env::var("HANZO_GEN_COMMIT").ok().or_else(|| git(&["rev-parse", "HEAD"])).filter(|c| c.len() == 40 && c.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))) else {
        return;
    };
    let dirty = std::env::var("HANZO_GEN_DIRTY").ok().or_else(|| git(&["status", "--porcelain"]).map(|s| (!s.is_empty()).to_string()));
    println!("cargo:rustc-env=HANZO_GEN_COMMIT={commit}");
    if let Some(d) = dirty {
        println!("cargo:rustc-env=HANZO_GEN_DIRTY={}", d == "true");
    }
}
