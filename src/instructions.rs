//! Local agent instructions (`~/.hanzo/dev/AGENTS.md`) resolution and SHA-256 digest.
//!
//! Linked machines report `instructionsHash` in their target registration and
//! heartbeat payloads so operators can detect drift across linked machines.

use sha2::{Digest, Sha256};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::root::Root;

/// Default filename inside the dev home directory.
pub const AGENTS_MD: &str = "AGENTS.md";

/// Resolve the local `AGENTS.md` path:
/// 1. `$HANZO_DEV_HOME/AGENTS.md` (when set and non-empty)
/// 2. `$DEV_HOME/AGENTS.md` (when set and non-empty)
/// 3. `<root.hanzo()>/dev/AGENTS.md` (`~/.hanzo/dev/AGENTS.md`, honoring `HOME` via [`Root`]).
pub fn path(root: &Root) -> PathBuf {
    path_with(root, |name| std::env::var_os(name))
}

/// Pure path resolver over `var`, testable without mutating process env.
pub(crate) fn path_with(root: &Root, var: impl Fn(&str) -> Option<OsString>) -> PathBuf {
    let dir = var("HANZO_DEV_HOME")
        .filter(|v| !v.is_empty())
        .or_else(|| var("DEV_HOME").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
        .unwrap_or_else(|| root.hanzo().join("dev"));
    dir.join(AGENTS_MD)
}

/// Lowercase hex SHA-256 of raw instruction bytes.
pub fn hash_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Compute the SHA-256 hex digest of the instructions file at `path`, or `None` if absent/unreadable.
pub fn hash_at(path: &Path) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    Some(hash_bytes(&bytes))
}

/// Compute the SHA-256 hex digest of this machine's local `AGENTS.md`, or `None` if absent.
///
/// Under `cfg(test)`, reads only from `root` so host `HANZO_DEV_HOME`/`DEV_HOME` never
/// leak into hermetic tests; path resolution with env overrides is tested via [`path_with`].
#[cfg(not(test))]
pub fn hash(root: &Root) -> Option<String> {
    hash_at(&path(root))
}

#[cfg(test)]
pub fn hash(root: &Root) -> Option<String> {
    hash_at(&root.hanzo().join("dev").join(AGENTS_MD))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_honors_hanzo_dev_home_then_dev_home_then_root() {
        let root = Root::at("/tmp/fake-home");

        let from_root = path_with(&root, |_| None);
        assert_eq!(from_root, PathBuf::from("/tmp/fake-home/.hanzo/dev/AGENTS.md"));

        let from_dev_home = path_with(&root, |k| (k == "DEV_HOME").then(|| OsString::from("/opt/dev")));
        assert_eq!(from_dev_home, PathBuf::from("/opt/dev/AGENTS.md"));

        let from_hanzo_dev_home = path_with(&root, |k| match k {
            "HANZO_DEV_HOME" => Some(OsString::from("/srv/hanzo-dev")),
            "DEV_HOME" => Some(OsString::from("/opt/dev")),
            _ => None,
        });
        assert_eq!(from_hanzo_dev_home, PathBuf::from("/srv/hanzo-dev/AGENTS.md"));

        // Empty env vars fall through cleanly.
        let empty = path_with(&root, |k| match k {
            "HANZO_DEV_HOME" | "DEV_HOME" => Some(OsString::new()),
            _ => None,
        });
        assert_eq!(empty, PathBuf::from("/tmp/fake-home/.hanzo/dev/AGENTS.md"));
    }

    #[test]
    fn hash_at_computes_sha256_and_returns_none_when_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("AGENTS.md");
        assert_eq!(hash_at(&file), None);

        std::fs::write(&file, b"# Hanzo Rules\n").unwrap();
        let got = hash_at(&file).expect("digest present");
        assert_eq!(got.len(), 64);
        assert_eq!(got, hash_bytes(b"# Hanzo Rules\n"));
        assert!(got.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
    }
}
