//! AA-LCR binds source bytes on stable disk. DocSolve owns extraction, and
//! its report does not identify the PDF backend or the indexed text digest.
use super::{LcrBenchArgs, LcrQuestion};
use crate::doc_solve::is_supported_doc_ext;
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::{self, File, Metadata},
    io::{ErrorKind, Read},
    path::{Component, Path, PathBuf},
    time::SystemTime,
};

#[derive(PartialEq, Eq)]
struct Source {
    path: PathBuf,
    len: u64,
    modified: SystemTime,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}

impl Source {
    fn new(path: PathBuf, meta: &Metadata) -> Result<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        ensure!(meta.is_file(), "expected a regular AA-LCR source");
        Ok(Self {
            path,
            len: meta.len(),
            modified: meta.modified()?,
            #[cfg(unix)]
            identity: (meta.dev(), meta.ino(), meta.ctime(), meta.ctime_nsec()),
        })
    }
}

fn is_link(meta: &Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
        meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
    }
    #[cfg(not(windows))]
    meta.is_symlink()
}

// Match DocSolve's sorted directory traversal. Fail on unreadable entries or
// links instead of recording a partial set or following a cycle.
fn sources(root: &Path) -> Result<Vec<Source>> {
    let mut pending = vec![root.to_path_buf()];
    let mut files = Vec::new();
    #[cfg(unix)]
    let mut directories = std::collections::HashSet::new();
    while let Some(path) = pending.pop() {
        let meta = fs::symlink_metadata(&path)?;
        ensure!(!is_link(&meta), "AA-LCR document sets cannot contain links");
        if meta.is_dir() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                ensure!(
                    directories.insert((meta.dev(), meta.ino())),
                    "AA-LCR directory cycle"
                );
            }
            let mut children = Vec::new();
            for entry in fs::read_dir(&path)? {
                let entry = entry?;
                let name = entry.file_name();
                let name = name
                    .to_str()
                    .context("AA-LCR requires UTF-8 source names")?;
                if !name.starts_with('.') && name != "__MACOSX" {
                    children.push(entry.path());
                }
            }
            children.sort_unstable_by(|a, b| b.cmp(a));
            pending.extend(children);
        } else if meta.is_file() && is_supported_doc_ext(&path) {
            files.push(Source::new(path, &meta)?);
        }
    }
    Ok(files)
}

fn locate(
    data_dir: &Path,
    document_category: &str,
    document_set_id: &str,
) -> Result<(PathBuf, Vec<Source>)> {
    ensure!(
        !is_link(&fs::symlink_metadata(data_dir)?),
        "AA-LCR requires a direct data directory"
    );
    for value in [document_category, document_set_id] {
        ensure!(
            !value.is_empty()
                && Path::new(value)
                    .components()
                    .all(|c| matches!(c, Component::Normal(_))),
            "expected relative AA-LCR category and set names"
        );
    }
    let cat_under = document_category.replace(' ', "_");
    let candidates = [
        data_dir
            .join("extracted")
            .join("lcr")
            .join(document_category)
            .join(document_set_id),
        data_dir
            .join("extracted")
            .join("lcr")
            .join(&cat_under)
            .join(document_set_id),
        data_dir
            .join("extracted")
            .join(document_category)
            .join(document_set_id),
        data_dir
            .join("extracted")
            .join(&cat_under)
            .join(document_set_id),
        data_dir
            .join("lcr")
            .join(document_category)
            .join(document_set_id),
        data_dir.join(document_category).join(document_set_id),
    ];
    'candidate: for dir in candidates {
        let mut part = data_dir.to_path_buf();
        for name in dir.strip_prefix(data_dir)?.components() {
            part.push(name);
            match fs::symlink_metadata(&part) {
                Ok(meta) => {
                    ensure!(!is_link(&meta), "AA-LCR document sets cannot use links");
                    if !meta.is_dir() {
                        continue 'candidate;
                    }
                }
                Err(e) if e.kind() == ErrorKind::NotFound => continue 'candidate,
                Err(e) => return Err(e.into()),
            }
        }
        let files = sources(&dir)?;
        if !files.is_empty() {
            return Ok((dir, files));
        }
    }
    anyhow::bail!("AA-LCR document set directory missing or empty")
}

/// Resolve the document directory using the same layout as the benchmark.
pub fn resolve_doc_set_dir(
    data_dir: &Path,
    document_category: &str,
    document_set_id: &str,
) -> Result<PathBuf> {
    locate(data_dir, document_category, document_set_id).map(|(root, _)| root)
}

// Check new paths before the reservation creates directories or output files.
// Existing hard links are also checked by the journal's input reservations.
fn check_destination(path: &Path, set: &Path, _sources: &[Source]) -> Result<()> {
    let path = std::path::absolute(path)?;
    let mut current = path.as_path();
    loop {
        match fs::symlink_metadata(current) {
            Ok(_) => {
                ensure!(
                    !current.canonicalize()?.starts_with(set),
                    "AA-LCR journals must be outside document sets"
                );
                #[cfg(unix)]
                if current == path {
                    use std::os::unix::fs::MetadataExt;
                    let meta = current.metadata()?;
                    ensure!(
                        !_sources
                            .iter()
                            .any(|s| s.identity.0 == meta.dev() && s.identity.1 == meta.ino()),
                        "AA-LCR journal aliases a document"
                    );
                }
                return Ok(());
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {
                ensure!(
                    current.file_name().is_some(),
                    "ambiguous AA-LCR journal path"
                );
                current = current.parent().context("missing AA-LCR journal parent")?;
            }
            Err(e) => return Err(e.into()),
        }
    }
}

// Length-frame the UTF-8 logical path and the exact bytes of each source.
// Never read beyond the measured length or load an entire document into RAM.
fn fingerprint(root: &Path, files: &[Source]) -> Result<String> {
    let mut hash = Sha256::new();
    hash.update(b"hanzo-gen.bench.lcr.sources.v1\0");
    hash.update((files.len() as u64).to_be_bytes());
    let mut buf = [0u8; 16_384];
    for source in files {
        let relative = source
            .path
            .strip_prefix(root)?
            .to_str()
            .context("AA-LCR requires UTF-8 source names")?
            .replace(std::path::MAIN_SEPARATOR, "/");
        hash.update((relative.len() as u64).to_be_bytes());
        hash.update(relative.as_bytes());
        hash.update(source.len.to_be_bytes());
        let mut file = File::open(&source.path)?;
        ensure!(
            Source::new(source.path.clone(), &file.metadata()?)? == *source,
            "AA-LCR source changed before hashing"
        );
        let mut remaining = source.len;
        while remaining > 0 {
            let n = remaining.min(buf.len() as u64) as usize;
            file.read_exact(&mut buf[..n])?;
            hash.update(&buf[..n]);
            remaining -= n as u64;
        }
        ensure!(
            Source::new(source.path.clone(), &file.metadata()?)? == *source,
            "AA-LCR source changed during hashing"
        );
    }
    Ok(format!("{:x}", hash.finalize()))
}

pub(super) struct Documents {
    pub(super) root: PathBuf,
    pub(super) digest: String,
    sources: Vec<Source>,
}

impl Documents {
    pub(super) fn check(&self) -> Result<()> {
        ensure!(
            sources(&self.root)? == self.sources,
            "AA-LCR source membership or metadata changed during the run"
        );
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Corpus<'a> {
    sets: HashMap<(&'a str, &'a str), Documents>,
}

impl<'a> Corpus<'a> {
    pub(super) fn prepare(args: &LcrBenchArgs, questions: &'a [LcrQuestion]) -> Result<Self> {
        let mut sets = HashMap::new();
        for q in questions {
            let key = (q.document_category.as_str(), q.document_set_id.as_str());
            if sets.contains_key(&key) {
                continue;
            }
            let (root, sources) = locate(&args.data_dir, key.0, key.1)?;
            let canonical = root.canonicalize()?;
            for path in [
                Some(args.out_jsonl.as_path()),
                args.summary_json.as_deref(),
                args.resume_jsonl.as_deref(),
                args.baseline_jsonl.as_deref(),
            ]
            .into_iter()
            .flatten()
            {
                check_destination(path, &canonical, &sources)?;
            }
            let digest = fingerprint(&root, &sources)?;
            sets.insert(
                key,
                Documents {
                    root,
                    digest,
                    sources,
                },
            );
        }
        Ok(Self { sets })
    }

    pub(super) fn get<'q>(&'q self, question: &'q LcrQuestion) -> Result<&'q Documents> {
        self.sets
            .get(&(
                question.document_category.as_str(),
                question.document_set_id.as_str(),
            ))
            .context("missing AA-LCR document binding")
    }

    pub(super) fn files(&self) -> impl Iterator<Item = &Path> {
        self.sets
            .values()
            .flat_map(|set| set.sources.iter().map(|s| s.path.as_path()))
    }

    pub(super) fn check(&self) -> Result<()> {
        for set in self.sets.values() {
            set.check()?;
        }
        Ok(())
    }
}
