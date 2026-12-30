//! Reserve benchmark files before reading a resume. The reservation lives
//! through the final digest, paired comparison and summary write.
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde::Serialize;

pub struct Journals<'a> {
    pub output: Option<&'a Path>,
    pub summary: Option<&'a Path>,
    pub baseline: Option<&'a Path>,
    pub resume: Option<&'a Path>,
    pub dry_run: bool,
}

pub struct Reservation<'a> {
    paths: Journals<'a>,
    output: Option<File>,
    summary: Option<File>,
    _baseline: Option<File>,
    _resume: Option<File>,
}

fn acquire(path: &Path, write: bool) -> Result<File> {
    if write {
        if let Some(dir) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(dir)?;
        }
    }
    let mut options = OpenOptions::new();
    options
        .read(true)
        .write(write)
        .create(write)
        .truncate(false);
    // Windows byte-range locks would prevent the grader from reading its
    // own records. Permit additional readers but no second writer or unlink.
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(1); // FILE_SHARE_READ
    }
    let f = options.open(path).context("opening a benchmark journal")?;
    ensure!(f.metadata()?.is_file(), "expected a regular benchmark file");
    #[cfg(not(windows))]
    if write {
        f.try_lock()
            .context("benchmark output in use or aliases an input")?;
    } else {
        f.try_lock_shared().context("benchmark input in use")?;
    }
    Ok(f)
}

impl<'a> Journals<'a> {
    pub fn reserve(self) -> Result<Reservation<'a>> {
        if let Some(path) = self.summary {
            ensure!(
                self.output != Some(path)
                    && self.resume != Some(path)
                    && self.baseline != Some(path),
                "summary must have a distinct path"
            );
        }
        if let Some(path) = self.baseline {
            ensure!(
                self.output != Some(path) && self.resume != Some(path),
                "comparison inputs must be independent"
            );
        }
        let baseline = match self.baseline {
            Some(path) if !self.dry_run || path.try_exists()? => Some(acquire(path, false)?),
            _ => None,
        };
        if let Some(source) = self.resume {
            ensure!(source.is_file(), "missing resume journal");
        }
        let resume = match self.resume {
            Some(path) if self.output != Some(path) => {
                let file = acquire(path, false)?;
                if let Some(input) = &baseline {
                    disjoint(input, &file)?;
                }
                Some(file)
            }
            _ => None,
        };
        let output = self.output.map(|p| acquire(p, true)).transpose()?;
        let summary = self.summary.map(|p| acquire(p, true)).transpose()?;
        Ok(Reservation {
            paths: self,
            output,
            summary,
            _baseline: baseline,
            _resume: resume,
        })
    }
}

// Two read-only inputs may refer to the same file under different names.
#[cfg(unix)]
fn disjoint(a: &File, b: &File) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let (a, b) = (a.metadata()?, b.metadata()?);
    ensure!(
        (a.dev(), a.ino()) != (b.dev(), b.ino()),
        "resume aliases the baseline"
    );
    Ok(())
}
#[cfg(not(unix))]
fn disjoint(a: &File, b: &File) -> Result<()> {
    a.try_lock_shared()?;
    b.try_lock()
        .context("resume in use or aliases the baseline")?;
    b.unlock()?;
    a.unlock()?;
    Ok(())
}

impl Reservation<'_> {
    pub fn appending(&self) -> bool {
        self.paths.resume.is_some() && self.paths.output == self.paths.resume
    }

    /// Match the physical resume, the records the suite accepted and the
    /// requested selection. Multiple spellings of one question count once.
    pub fn check_selection<'a>(
        &self,
        selected: impl Iterator<Item = (&'a str, Option<&'a str>)>,
        completed: &HashSet<String>,
    ) -> Result<()> {
        let Some(source) = self.paths.resume else {
            return Ok(());
        };
        if source.metadata()?.len() == 0 && completed.is_empty() {
            return Ok(());
        }
        if self.paths.dry_run {
            let text = fs::read_to_string(source)?;
            let mut count = 0;
            for line in text.lines().map(str::trim).filter(|s| !s.is_empty()) {
                let row: serde_json::Value = serde_json::from_str(line)
                    .map_err(|_| anyhow::anyhow!("invalid dry resume row"))?;
                ensure!(
                    row["dry_run"] == true
                        || [
                            "score_kind",
                            "finish_reason",
                            "extract_method",
                            "winning_branch",
                            "kai_gate_reason"
                        ]
                        .iter()
                        .any(|key| row[*key] == "dry_run"),
                    "cannot resume measured rows in a dry run"
                );
                count += 1;
            }
            ensure!(count == completed.len(), "dry resume would discard records");
        } else if self.paths.baseline.is_none() && !self.appending() {
            return Ok(());
        }
        let mut ids = HashMap::new();
        for (primary, alias) in selected {
            for key in std::iter::once(primary).chain(alias) {
                ensure!(
                    ids.insert(key, (primary, alias))
                        .is_none_or(|prior| prior == (primary, alias)),
                    "ambiguous benchmark task alias"
                );
            }
        }
        let mut seen = HashSet::new();
        for key in completed {
            let &(primary, _) = ids
                .get(key.as_str())
                .context("resume contains an unselected task")?;
            ensure!(seen.insert(primary), "multiple rows for one selected task");
        }
        if self.paths.dry_run {
            return Ok(());
        }
        let data = super::load_outcome_map(source)?;
        ensure!(
            data.rows.len() == completed.len() && data.rows.keys().all(|id| completed.contains(id)),
            "resume contains rows omitted by the benchmark reader"
        );
        for (key, row) in &data.rows {
            if let (Some(expected), Some(found)) = (ids[key.as_str()].1, row.question_id.as_deref())
            {
                ensure!(
                    expected == found,
                    "resumed question identity disagrees with selection"
                );
            }
        }
        Ok(())
    }

    pub fn writer<T: Serialize>(&self, rows: &[T]) -> Result<File> {
        let mut file = self
            .output
            .as_ref()
            .context("missing benchmark output")?
            .try_clone()?;
        if self.appending() {
            if file.metadata()?.len() > 0 {
                file.seek(SeekFrom::End(-1))?;
                let mut byte = [0];
                file.read_exact(&mut byte)?;
                if byte[0] != b'\n' {
                    file.write_all(b"\n")?;
                }
            }
        } else {
            file.set_len(0)?;
            for row in rows {
                serde_json::to_writer(&mut file, row)?;
                file.write_all(b"\n")?;
            }
            file.flush()?;
        }
        Ok(file)
    }

    pub fn write_summary(self, summary: &impl Serialize) -> Result<()> {
        if let Some(mut file) = self.summary {
            let bytes = serde_json::to_vec_pretty(summary)?;
            file.set_len(0)?;
            file.write_all(&bytes)?;
            file.flush()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paths<'a>(output: &'a Path, baseline: &'a Path) -> Journals<'a> {
        Journals {
            output: Some(output),
            baseline: Some(baseline),
            resume: None,
            summary: None,
            dry_run: false,
        }
    }

    #[test]
    fn protects_baseline_content_from_truncation_append_and_summary() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let baseline = dir.path().join("reference");
        let alias = dir.path().join("alias");
        let candidate = dir.path().join("candidate");
        let original = include_bytes!("journals.rs");
        fs::write(&baseline, original)?;
        fs::hard_link(&baseline, &alias)?;
        for dest in [&baseline, &alias] {
            for resume in [None, Some(dest.as_path())] {
                let mut journals = paths(dest, &baseline);
                journals.resume = resume;
                assert!(journals.reserve().is_err());
                let mut journals = paths(&candidate, &baseline);
                journals.summary = Some(dest);
                assert!(journals.reserve().is_err());
                assert_eq!(fs::read(&baseline)?, original);
            }
        }
        Ok(())
    }

    #[test]
    fn refuses_baseline_as_resume_or_missing_live_reference() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let baseline = dir.path().join("prior");
        let candidate = dir.path().join("next");
        assert!(paths(&candidate, &baseline).reserve().is_err());
        assert!(!candidate.exists());
        fs::write(&baseline, include_bytes!("journals.rs"))?;
        let mut journals = paths(&candidate, &baseline);
        journals.resume = Some(&baseline);
        assert!(journals.reserve().is_err());
        assert!(!candidate.exists());
        Ok(())
    }

    #[test]
    fn locks_result_and_summary_until_finalization() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let baseline = dir.path().join("baseline");
        fs::write(&baseline, include_bytes!("journals.rs"))?;
        let output = dir.path().join("one");
        let other = dir.path().join("two");
        let summary = dir.path().join("summary");
        let mut files = paths(&output, &baseline);
        files.summary = Some(&summary);
        let active = files.reserve()?;
        let mut f = active.writer::<String>(&[])?;
        f.write_all(file!().as_bytes())?;
        drop(f);
        assert_eq!(fs::read_to_string(&output)?, file!());
        assert!(paths(&output, &baseline).reserve().is_err());
        let mut conflict = paths(&other, &baseline);
        conflict.summary = Some(&summary);
        assert!(conflict.reserve().is_err());
        active.write_summary(&file!().len())?;
        assert_eq!(fs::read_to_string(summary)?, file!().len().to_string());
        let _released = paths(&output, &baseline).reserve()?;
        Ok(())
    }

    #[test]
    fn guards_selection_and_aliases_before_overwriting_earlier_work() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let baseline = dir.path().join("baseline");
        let source = dir.path().join("source");
        let dest = dir.path().join("dest");
        for file in [&baseline, &source, &dest] {
            fs::write(file, include_bytes!("journals.rs"))?;
        }
        let mut journals = paths(&dest, &baseline);
        journals.resume = Some(&source);
        let run = journals.reserve()?;
        let selected = [(file!(), Some(module_path!()))];
        let mut completed = HashSet::from([String::from("excluded")]);
        let err = run
            .check_selection(selected.into_iter(), &completed)
            .unwrap_err();
        assert!(err.to_string().contains("unselected"));
        completed = HashSet::from([file!().to_owned(), module_path!().to_owned()]);
        let err = run
            .check_selection(selected.into_iter(), &completed)
            .unwrap_err();
        assert!(err.to_string().contains("one selected task"));
        // A lossy resume reader cannot turn an unrelated file into a paired run.
        completed.remove(module_path!());
        assert!(run
            .check_selection(selected.into_iter(), &completed)
            .is_err());
        assert_eq!(fs::read(&dest)?, include_bytes!("journals.rs"));
        Ok(())
    }

    #[test]
    fn resumes_a_distinct_file_and_preserves_record_boundaries() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let baseline = dir.path().join("reference");
        let candidate = dir.path().join("new").join("run");
        fs::write(&baseline, include_bytes!("journals.rs"))?;
        let bytes = serde_json::to_vec(file!())?;
        let run = paths(&candidate, &baseline).reserve()?;
        let mut file = run.writer::<String>(&[])?;
        file.write_all(&bytes)?;
        drop(file);
        drop(run);
        let mut journals = paths(&candidate, &baseline);
        journals.resume = Some(&candidate);
        let active = journals.reserve()?;
        let mut append = active.writer::<String>(&[])?;
        append.write_all(&bytes)?;
        append.write_all(b"\n")?;
        drop(append);
        let got = fs::read_to_string(&candidate)?;
        assert_eq!(
            got.lines().collect::<Vec<_>>(),
            [std::str::from_utf8(&bytes)?; 2]
        );
        Ok(())
    }
}
