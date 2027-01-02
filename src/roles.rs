//! Standard-issue built-in agent roles and write-once provisioning across
//! coding backends (`dev`, `claude`, `codex`, `agy`).
//!
//! Each backend keeps its role definitions in its own config directory:
//! - `dev`    -> `~/.hanzo/dev/agents/`
//! - `claude` -> `<config home>/agents/` (`~/.hanzo/claude/agents/` routed, `~/.claude/agents/` hands-off)
//! - `codex`  -> `~/.codex/agents/`
//! - `agy`    -> `~/.gemini/config/agents/`
//!
//! Provisioning is strictly write-once: missing standard-issue files are
//! created atomically and owner-only, while any existing user-customized file
//! or symlink is never overwritten.

use std::path::{Path, PathBuf};

use crate::backend::{BackendKind, Route};
use crate::home;
use crate::root::Root;

/// One bundled role or shared philosophy markdown document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Role {
    pub name: &'static str,
    pub filename: &'static str,
    pub content: &'static str,
}

/// Shared engineering principles referenced by every role.
pub const PHILOSOPHY: Role = Role {
    name: "philosophy",
    filename: "PHILOSOPHY.md",
    content: include_str!("../assets/agents/PHILOSOPHY.md"),
};

/// The 11 standard-issue engineering and security roles.
pub const ROLES: &[Role] = &[
    Role {
        name: "dev",
        filename: "dev.md",
        content: include_str!("../assets/agents/dev.md"),
    },
    Role {
        name: "cto",
        filename: "cto.md",
        content: include_str!("../assets/agents/cto.md"),
    },
    Role {
        name: "red",
        filename: "red.md",
        content: include_str!("../assets/agents/red.md"),
    },
    Role {
        name: "blue",
        filename: "blue.md",
        content: include_str!("../assets/agents/blue.md"),
    },
    Role {
        name: "scientist",
        filename: "scientist.md",
        content: include_str!("../assets/agents/scientist.md"),
    },
    Role {
        name: "architect",
        filename: "architect.md",
        content: include_str!("../assets/agents/architect.md"),
    },
    Role {
        name: "reviewer",
        filename: "reviewer.md",
        content: include_str!("../assets/agents/reviewer.md"),
    },
    Role {
        name: "cryptographer",
        filename: "cryptographer.md",
        content: include_str!("../assets/agents/cryptographer.md"),
    },
    Role {
        name: "playwright",
        filename: "playwright.md",
        content: include_str!("../assets/agents/playwright.md"),
    },
    Role {
        name: "tpope",
        filename: "tpope.md",
        content: include_str!("../assets/agents/tpope.md"),
    },
    Role {
        name: "vp",
        filename: "vp.md",
        content: include_str!("../assets/agents/vp.md"),
    },
];

/// Every bundled file provisioned into a backend's agents directory
/// (`PHILOSOPHY.md` plus all 11 standard-issue roles).
pub fn all() -> impl Iterator<Item = &'static Role> {
    std::iter::once(&PHILOSOPHY).chain(ROLES.iter())
}

/// Target agents directory for `kind` under `root` and `route`, or `None` for
/// backends that do not use a standard role directory.
pub fn dir(root: &Root, kind: BackendKind, route: &Route) -> Option<PathBuf> {
    match kind {
        BackendKind::Dev => Some(root.hanzo().join("dev").join("agents")),
        BackendKind::Claude => Some(home::of(root, route).join("agents")),
        BackendKind::Codex => Some(root.home().join(".codex").join("agents")),
        BackendKind::Tool(a) if a.name == "agy" => {
            Some(root.home().join(".gemini").join("config").join("agents"))
        }
        _ => None,
    }
}

/// Provision any missing standard-issue role files for `kind` under `root` and
/// `route`. Best-effort and strictly write-once: existing files are never
/// overwritten and I/O errors never block session launch.
pub fn provision(root: &Root, kind: BackendKind, route: &Route) -> Option<PathBuf> {
    let target = dir(root, kind, route)?;
    provision_dir(&target);
    Some(target)
}

/// Write any missing bundled role files into `target` without touching files
/// or symlinks that already exist.
pub fn provision_dir(target: &Path) {
    if std::fs::create_dir_all(target).is_err() {
        return;
    }
    for role in all() {
        let path = target.join(role.filename);
        if std::fs::symlink_metadata(&path).is_err() {
            let _ = crate::private::create(&path, role.content.as_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Routing;
    use std::collections::HashSet;

    fn gateway() -> Route {
        Route::Via(Routing::Gateway {
            api: "https://api.hanzo.ai".into(),
            token: "T".into(),
            org: Some("hanzo".into()),
            model: "enso-auto".into(),
            small_fast_model: "enso-flash".into(),
            context_window: 1_000_000,
        })
    }

    #[test]
    fn bundled_roles_are_complete_valid_and_oss_safe() {
        assert_eq!(ROLES.len(), 11);
        let mut names = HashSet::new();
        let mut files = HashSet::new();
        let forbidden = [
            "dgx",
            "hanzo-inc",
            "10.0.0.",
            "24.199.",
            "134.199.",
            "adnexus",
            "linearis",
            "LINEAR_API_KEY",
            "/Users/z/",
            "ringtail",
            "do-sfo3-",
        ];

        for role in all() {
            assert!(
                names.insert(role.name),
                "duplicate role name: {}",
                role.name
            );
            assert!(
                files.insert(role.filename),
                "duplicate role filename: {}",
                role.filename
            );
            assert!(!role.content.trim().is_empty(), "empty role: {}", role.name);
            let lower = role.content.to_ascii_lowercase();
            for bad in forbidden {
                assert!(
                    !lower.contains(&bad.to_ascii_lowercase()),
                    "role {} leaked forbidden token {bad}",
                    role.name
                );
            }
        }

        for role in ROLES {
            let header = format!("---\nname: {}\n", role.name);
            assert!(
                role.content.starts_with(&header),
                "role {} missing canonical YAML frontmatter header",
                role.name
            );
            assert!(
                role.content.contains("msg"),
                "role {} must reference native hanzo-mcp `msg` coordination",
                role.name
            );
        }
    }

    #[test]
    fn target_dir_matches_each_backend_home() {
        let root = Root::at("/h");
        assert_eq!(
            dir(&root, BackendKind::Dev, &gateway()),
            Some(PathBuf::from("/h/.hanzo/dev/agents"))
        );
        assert_eq!(
            dir(&root, BackendKind::Claude, &gateway()),
            Some(PathBuf::from("/h/.hanzo/claude/agents"))
        );
        assert_eq!(
            dir(&root, BackendKind::Claude, &Route::Inherit),
            Some(PathBuf::from("/h/.claude/agents"))
        );
        assert_eq!(
            dir(&root, BackendKind::Codex, &Route::Inherit),
            Some(PathBuf::from("/h/.codex/agents"))
        );
        let agy = BackendKind::parse("agy").unwrap();
        assert_eq!(
            dir(&root, agy, &Route::Inherit),
            Some(PathBuf::from("/h/.gemini/config/agents"))
        );
        let cursor = BackendKind::parse("cursor").unwrap();
        assert_eq!(dir(&root, cursor, &Route::Inherit), None);
    }

    #[test]
    fn provision_writes_missing_roles_and_never_overwrites_user_customizations() {
        let tmp = tempfile::tempdir().unwrap();
        let root = Root::at(tmp.path());

        // Pre-customize dev.md on the hands-off Claude home.
        let hands_off = tmp.path().join(".claude").join("agents");
        std::fs::create_dir_all(&hands_off).unwrap();
        std::fs::write(hands_off.join("dev.md"), "# custom dev\n").unwrap();

        let out = provision(&root, BackendKind::Claude, &Route::Inherit).unwrap();
        assert_eq!(out, hands_off);
        assert_eq!(
            std::fs::read_to_string(hands_off.join("dev.md")).unwrap(),
            "# custom dev\n",
            "user-customized role file must never be overwritten"
        );
        assert!(hands_off.join("PHILOSOPHY.md").is_file());
        assert!(hands_off.join("cto.md").is_file());
        assert!(hands_off.join("red.md").is_file());
        assert!(hands_off.join("blue.md").is_file());

        // Routed Claude, Dev, Codex, and Antigravity all get every standard file.
        for (kind, route) in [
            (BackendKind::Claude, gateway()),
            (BackendKind::Dev, gateway()),
            (BackendKind::Codex, Route::Inherit),
            (BackendKind::parse("agy").unwrap(), Route::Inherit),
        ] {
            let provisioned = provision(&root, kind, &route).unwrap();
            for role in all() {
                let p = provisioned.join(role.filename);
                assert!(p.is_file(), "missing {} for {kind:?}", p.display());
            }
        }
    }
}
