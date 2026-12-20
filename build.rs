//! Records the commit the harness was built from, so a receipt names the source it ran: the checkout's own
//! git answers, on every build, and nothing the builder's environment says. Tracked changes and files git
//! does not ignore (cargo's own `.cargo-ok` marker aside) make the tree dirty. A build from a source
//! archive has no git to ask, and a receipt then names no commit.
//!
//! No `rerun-if` line is emitted, so cargo runs this again whenever any file of the package changed.

use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn main() {
    let Some(commit) = git(&["rev-parse", "HEAD"]).filter(|c| c.len() == 40 && c.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))) else {
        return;
    };
    let changed = git(&["status", "--porcelain", "--untracked-files=no"]).map(|s| !s.is_empty());
    let untracked = git(&["ls-files", "--others", "--exclude-standard"]).map(|s| s.lines().any(|f| f != ".cargo-ok"));
    println!("cargo:rustc-env=HANZO_GEN_COMMIT={commit}");
    if let (Some(a), Some(b)) = (changed, untracked) {
        println!("cargo:rustc-env=HANZO_GEN_DIRTY={}", a || b);
    }
}
