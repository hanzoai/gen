//! Private observations of host-staged inputs. No grader access during task
//! discovery or model turns. These digests are not VM or model attestations.
use super::StagedWorkspace;
use sha2::{Digest, Sha256};
use std::{fs, io, path::Path};

pub(super) struct Environment([u8; 32]);

pub(super) struct Grade {
    pub inputs: String,
    pub event: String,
}

// Length-frame names, file bytes and directory arity. Include permissions
// actually present on staged files. Links and special files cannot be bound.
fn hash_entry(h: &mut Sha256, path: &Path, depth: usize) -> io::Result<()> {
    if depth > 128 {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let meta = fs::symlink_metadata(path)?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return Err(io::ErrorKind::InvalidData.into());
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        h.update((meta.permissions().mode() & 0o7777).to_be_bytes());
    }
    #[cfg(not(unix))]
    h.update([u8::from(meta.permissions().readonly())]);
    if meta.is_dir() {
        h.update(b"d");
        let mut entries = fs::read_dir(path)?.collect::<io::Result<Vec<_>>>()?;
        entries.sort_by_key(|entry| entry.file_name());
        h.update((entries.len() as u64).to_be_bytes());
        for entry in entries {
            let name = entry.file_name();
            let name = name.to_str().ok_or(io::ErrorKind::InvalidData)?;
            h.update((name.len() as u64).to_be_bytes());
            h.update(name.as_bytes());
            hash_entry(h, &entry.path(), depth + 1)?;
        }
    } else if meta.is_file() {
        h.update(b"f");
        h.update(meta.len().to_be_bytes());
        let mut file = io::Read::take(fs::File::open(path)?, meta.len().saturating_add(1));
        if io::copy(&mut file, h)? != meta.len() {
            return Err(io::ErrorKind::InvalidData.into());
        }
    } else {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let end = fs::symlink_metadata(path)?;
    if meta.file_type() != end.file_type()
        || meta.len() != end.len()
        || meta.modified()? != end.modified()?
        || meta.permissions() != end.permissions()
    {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(())
}

/// Called after workspace staging and before the guest process starts.
pub(super) fn environment(workspace: &StagedWorkspace) -> Option<Environment> {
    let mut h = Sha256::new();
    h.update(b"hanzo-gen.tb.environment.v1\0");
    hash_entry(&mut h, &workspace.task_env_dir, 0).ok()?;
    hash_entry(&mut h, &workspace.bootstrap_script_path, 0).ok()?;
    hash_entry(&mut h, &workspace.daemon_script_path, 0).ok()?;
    Some(Environment(h.finalize().into()))
}

impl Environment {
    /// Called only on the post-commit copy. Do not open the source tests or
    /// send even the digest to the agent. A missing observation leaves the
    /// verdict readable, but ineligible for comparison.
    pub(super) fn grade(&self, stage: &Path, nonce: &str) -> Option<Grade> {
        let mut h = Sha256::new();
        h.update(b"hanzo-gen.tb.staging.v1\0");
        h.update(self.0);
        hash_entry(&mut h, stage, 0).ok()?;
        let mut event = Sha256::new();
        event.update(b"hanzo-gen.tb.event.v1\0");
        event.update(nonce.as_bytes());
        Some(Grade {
            inputs: format!("{:x}", h.finalize()),
            event: format!("{:x}", event.finalize()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observes_only_host_staging_and_distinguishes_a_copied_event() -> anyhow::Result<()> {
        // Exercise the actual tree reader on source code only. No task or score.
        let root = tempfile::tempdir()?;
        let ws = StagedWorkspace {
            session_root: root.path().to_owned(),
            ipc_dir: root.path().join("ipc"),
            task_env_dir: root.path().join("environment"),
            bootstrap_script_path: root.path().join("bootstrap"),
            daemon_script_path: root.path().join("daemon"),
        };
        fs::create_dir(&ws.task_env_dir)?;
        fs::write(&ws.bootstrap_script_path, include_bytes!("identity.rs"))?;
        fs::write(&ws.daemon_script_path, include_bytes!("resume.rs"))?;
        let env = environment(&ws).unwrap();
        assert!(env.grade(&ws.ipc_dir, file!()).is_none());
        fs::create_dir(&ws.ipc_dir)?;
        let p = ws.ipc_dir.join("source");
        fs::write(&p, include_bytes!("identity.rs"))?;
        let one = env.grade(&ws.ipc_dir, file!()).unwrap();
        let two = environment(&ws)
            .unwrap()
            .grade(&ws.ipc_dir, module_path!())
            .unwrap();
        assert_eq!(one.inputs, two.inputs);
        assert_ne!(one.event, two.event);
        fs::write(ws.task_env_dir.join("source"), include_bytes!("resume.rs"))?;
        let changed = environment(&ws)
            .unwrap()
            .grade(&ws.ipc_dir, module_path!())
            .unwrap();
        assert_ne!(one.inputs, changed.inputs);
        fs::write(&p, include_bytes!("resume.rs"))?;
        let modified = env.grade(&ws.ipc_dir, file!()).unwrap();
        assert_ne!(one.inputs, modified.inputs);
        fs::rename(&p, ws.ipc_dir.join("renamed"))?;
        assert_ne!(
            modified.inputs,
            env.grade(&ws.ipc_dir, file!()).unwrap().inputs
        );
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&ws.daemon_script_path, &p)?;
            assert!(env.grade(&ws.ipc_dir, file!()).is_none());
        }
        Ok(())
    }
}
