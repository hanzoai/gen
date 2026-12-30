//! Reserve benchmark files before reading a resume. The reservation lives
//! through the final digest, paired comparison and summary write.
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::OnceLock;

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
    checked: OnceLock<CheckedResume>,
    dataset_sha256: Option<String>,
}

/// Information that is known from the selected task before a model runs.
pub enum Task<'a> {
    Id(&'a str),
    Coding(&'a str, usize),
    Question(&'a str, &'a str),
    Reading(&'a str, &'a str, &'a str),
    Hashed(&'a str, &'a str),
}

struct CheckedResume {
    digest: String,
    retained: HashMap<String, super::BenchOutcomeRow>,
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

pub(super) fn comparison_inputs(candidate: &Path, baseline: &Path) -> Result<(File, File)> {
    let a = acquire(candidate, false)?;
    let b = acquire(baseline, false)?;
    disjoint(&a, &b)?;
    Ok((a, b))
}

impl<'a> Journals<'a> {
    pub fn reserve_with_input(self, dataset: &Path) -> Result<Reservation<'a>> {
        self.reserve_with_inputs([dataset])
    }

    pub fn reserve_with_inputs(
        self,
        datasets: impl IntoIterator<Item = impl AsRef<Path>>,
    ) -> Result<Reservation<'a>> {
        let held = self.reserve()?;
        // Check aliases against both locked destinations, one shard at a time.
        for input in datasets {
            let _reader = acquire(input.as_ref(), false)
                .context("dataset must be readable and distinct from benchmark output")?;
        }
        Ok(held)
    }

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
        if self.dry_run {
            if let Some(file) = &output {
                ensure!(
                    self.output == self.resume || file.metadata()?.len() == 0,
                    "dry run requires an empty output or an explicit in-place dry resume"
                );
            }
            if let (Some(file), Some(path)) = (&summary, self.summary) {
                if file.metadata()?.len() != 0 {
                    let dry = serde_json::from_slice::<serde_json::Value>(&fs::read(path)?)
                        .is_ok_and(|v| v["dry_run"] == true);
                    ensure!(dry, "dry run cannot replace an existing measured summary");
                }
            }
        }
        Ok(Reservation {
            paths: self,
            output,
            summary,
            _baseline: baseline,
            _resume: resume,
            checked: OnceLock::new(),
            dataset_sha256: None,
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
        "comparison inputs refer to the same file"
    );
    Ok(())
}
#[cfg(not(unix))]
fn disjoint(a: &File, b: &File) -> Result<()> {
    a.try_lock_shared()?;
    b.try_lock()
        .context("comparison input in use or aliases the baseline")?;
    b.unlock()?;
    a.unlock()?;
    Ok(())
}

impl Reservation<'_> {
    /// Establish dataset identity independently of model, server or sampling policy.
    pub fn with_dataset(mut self, sha256: &str) -> Result<Self> {
        ensure!(super::valid_sha256(sha256), "invalid dataset SHA-256");
        self.dataset_sha256 = Some(sha256.to_ascii_lowercase());
        Ok(self)
    }

    /// Fail before inference when the selected inputs cannot be paired.
    /// The final comparison reads the journal again under the same reservation.
    pub fn check_baseline<'a>(
        &self,
        suite: Option<&str>,
        tasks: impl Iterator<Item = Result<Task<'a>>>,
    ) -> Result<()> {
        let Some(path) = self.paths.baseline.filter(|_| !self.paths.dry_run) else {
            return Ok(());
        };
        let baseline = super::load_outcome_map(path)?;
        ensure!(
            self.dataset_sha256 == baseline.coverage.dataset_sha256,
            "baseline requires the same dataset digest"
        );
        // None of these native writers can attest to the serving runtime's track.
        ensure!(
            baseline.suite.as_deref() == suite && baseline.track.is_none(),
            "baseline suite or declared track does not match"
        );
        let mut shared = false;
        for task in tasks {
            let (id, question, digest, docs, tests) = match task? {
                Task::Id(id) => (id, None, None, None, None),
                Task::Coding(id, n) => (id, None, None, None, Some(n)),
                Task::Question(id, q) => (id, Some(q), None, None, None),
                Task::Reading(id, q, d) => (id, Some(q), None, Some(d), None),
                Task::Hashed(id, h) => (id, None, Some(h), None, None),
            };
            let Some(row) = baseline.rows.get(id) else {
                continue;
            };
            shared = true;
            ensure!(
                row.question_id.as_deref().filter(|&q| q != id) == question.filter(|&q| q != id)
                    && row.task_sha256.as_deref() == digest
                    && row.document_set_sha256.as_deref() == docs,
                "baseline question, task or document identity does not match"
            );
            if digest.is_some() {
                ensure!(
                    row.grading.is_some(),
                    "unqualified Terminal-Bench baseline: missing independent post-commit grading evidence"
                );
            }
            if row.passed {
                ensure!(
                    row.private_total == tests,
                    "baseline test count does not match"
                );
            }
        }
        ensure!(shared, "baseline shares no tasks with the selected input");
        Ok(())
    }

    /// Keep the journal flat and the dataset digest outside each suite's grader.
    pub fn dataset_row(&self, row: &impl Serialize) -> Result<String> {
        #[derive(Serialize)]
        struct Entry<'a, T> {
            dataset_sha256: &'a str,
            #[serde(flatten)]
            row: &'a T,
        }
        let dataset_sha256 = self
            .dataset_sha256
            .as_deref()
            .context("missing dataset digest")?;
        Ok(serde_json::to_string(&Entry {
            dataset_sha256,
            row,
        })?)
    }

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
            return self.remember(super::super::sha256_hex(&[]), HashMap::new());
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
        for key in completed {
            ensure!(
                ids.contains_key(key.as_str()),
                "resume contains an unselected task"
            );
        }
        let data = super::read_journal(source, self.paths.dry_run)?;
        if self.dataset_sha256.is_some() {
            ensure!(
                self.dataset_sha256 == data.coverage.dataset_sha256
                    || (self.paths.dry_run && data.coverage.dataset_sha256.is_none()),
                "resumed rows require the same dataset digest"
            );
        }
        let mut retained = HashMap::new();
        let mut seen = HashSet::new();
        for (key, row) in data.rows {
            let &(primary, alias) = ids
                .get(key.as_str())
                .context("resume contains an unselected task")?;
            ensure!(seen.insert(primary), "multiple rows for one selected task");
            if let (Some(expected), Some(found)) = (alias, row.question_id.as_deref()) {
                ensure!(
                    expected == found,
                    "resumed question identity disagrees with selection"
                );
            }
            if completed.contains(&key) {
                retained.insert(key, row);
            } else if alias == Some(&key)
                && row.question_id.as_ref() == Some(&key)
                && completed.contains(primary)
            {
                // LCR can normalize a question-only legacy row to its selected task ID.
                retained.insert(primary.to_owned(), row);
            } else {
                ensure!(
                    !self.appending() && !self.paths.dry_run && row.reported_error && !row.passed,
                    "resume would discard records, retry failed tasks into a separate output"
                );
            }
        }
        ensure!(
            retained.len() == completed.len(),
            "resume reader added an unknown task"
        );
        self.remember(data.coverage.jsonl_sha256, retained)
    }

    fn remember(
        &self,
        digest: String,
        retained: HashMap<String, super::BenchOutcomeRow>,
    ) -> Result<()> {
        self.checked
            .set(CheckedResume { digest, retained })
            .map_err(|_| anyhow::anyhow!("resume selection already bound"))
    }

    pub fn writer<T: Serialize>(&self, rows: &[T]) -> Result<File> {
        // Validate even an in-place resume before appending a missing newline.
        // Suite structs may drop unknown evidence or default unset metrics to zero.
        let mut keep = HashSet::new();
        let source = if let Some(path) = self.paths.resume {
            let checked = self.checked.get().context("resume selection required")?;
            ensure!(
                rows.len() == checked.retained.len(),
                "resume row count changed"
            );
            for row in rows {
                let typed: super::BenchOutcomeRowRaw = serde_json::to_vec(row)
                    .and_then(|bytes| serde_json::from_slice(&bytes))
                    .map_err(|_| anyhow::anyhow!("invalid typed resume record"))?;
                let key = typed
                    .id
                    .as_ref()
                    .or(typed.task_id.as_ref())
                    .or(typed.question_id.as_ref())
                    .context("missing typed resume identity")?;
                let original = checked
                    .retained
                    .get(key)
                    .context("unselected typed resume task")?;
                ensure!(
                    typed.task_id.as_ref().is_none_or(|id| id == key)
                        && typed.question_id == original.question_id
                        && original.passed == typed.passed
                        && keep.insert(original.source_line),
                    "typed resume identity or verdict changed"
                );
            }
            let body = fs::read_to_string(path).context("reading checked resume")?;
            ensure!(
                super::super::sha256_hex(body.as_bytes()) == checked.digest,
                "resume changed after validation"
            );
            body
        } else {
            ensure!(rows.is_empty(), "records require a checked resume");
            String::new()
        };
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
            for (idx, line) in source.split_inclusive('\n').enumerate() {
                if keep.contains(&idx) {
                    file.write_all(line.as_bytes())?;
                    if !line.ends_with('\n') {
                        file.write_all(b"\n")?;
                    }
                }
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
    fn dataset_identity_survives_serialization_and_must_match_before_work() -> Result<()> {
        let baseline = tempfile::NamedTempFile::new()?;
        let result = tempfile::NamedTempFile::new()?;
        let a = super::super::super::sha256_hex(include_bytes!("journals.rs"));
        let b = super::super::super::sha256_hex(include_bytes!("tests.rs"));
        let first = Journals {
            baseline: None,
            ..paths(baseline.path(), result.path())
        }
        .reserve()?
        .with_dataset(&a)?;
        let row = serde_json::json!({"id":file!(), "passed":false});
        let mut file = first.writer::<serde_json::Value>(&[])?;
        writeln!(file, "{}", first.dataset_row(&row)?)?;
        drop(file);
        drop(first);
        let parsed = super::super::load_outcome_map(baseline.path())?;
        assert_eq!(parsed.coverage.dataset_sha256.as_ref(), Some(&a));
        assert!(parsed.rows.contains_key(file!()));
        let next = || paths(result.path(), baseline.path()).reserve();
        let selected = || std::iter::once(Ok(Task::Id(file!())));
        assert!(next()?
            .with_dataset(&b)?
            .check_baseline(None, selected())
            .is_err());
        assert!(next()?.with_dataset(&a[..60]).is_err());
        let active = next()?.with_dataset(&a.to_ascii_uppercase())?;
        active.check_baseline(None, selected())?;
        assert!(active.check_baseline(Some("custom"), selected()).is_err());
        for task in [
            Task::Id("other"),
            Task::Reading(file!(), file!(), &b),
            Task::Hashed(file!(), &a),
            Task::Question(file!(), "another"),
        ] {
            assert!(active
                .check_baseline(None, std::iter::once(Ok(task)))
                .is_err());
        }
        assert!(fs::read(result.path())?.is_empty());
        drop(active);
        let inputs = || Journals {
            baseline: None,
            resume: Some(baseline.path()),
            ..paths(result.path(), baseline.path())
        };
        let selection = || std::iter::once((file!(), None));
        let done = HashSet::from([file!().to_owned()]);
        assert!(inputs()
            .reserve()?
            .with_dataset(&b)?
            .check_selection(selection(), &done)
            .is_err());
        inputs()
            .reserve()?
            .with_dataset(&a)?
            .check_selection(selection(), &done)?;
        Ok(())
    }

    #[test]
    fn coding_preflight_uses_both_recorded_and_selected_case_counts() -> Result<()> {
        use super::super::super::lcb::{CaseVerdict, CodingBenchRecord, Verdict};
        let file = tempfile::NamedTempFile::new()?;
        let result = tempfile::NamedTempFile::new()?;
        let digest = super::super::super::sha256_hex(include_bytes!("journals.rs"));
        let mut row = CodingBenchRecord {
            id: file!().into(),
            passed: true,
            outcome: "graded".into(),
            private_total: 1,
            private_loaded: 1,
            private_graded: 1,
            private_passed: 1,
            private_verdicts: vec![CaseVerdict {
                verdict: Verdict::Pass,
                ms: 0,
            }],
            ..Default::default()
        };
        let check = |row: &CodingBenchRecord, count| -> Result<()> {
            let fresh = Journals {
                baseline: None,
                ..paths(file.path(), result.path())
            }
            .reserve()?
            .with_dataset(&digest)?;
            let mut writer = fresh.writer::<CodingBenchRecord>(&[])?;
            writeln!(writer, "{}", fresh.dataset_row(row)?)?;
            drop(writer);
            drop(fresh);
            let run = paths(result.path(), file.path())
                .reserve()?
                .with_dataset(&digest)?;
            run.check_baseline(None, std::iter::once(Ok(Task::Coding(file!(), count))))
        };
        check(&row, 1)?;
        assert!(check(&row, 2).is_err());
        row.private_verdicts[0].verdict = Verdict::NotRun;
        assert!(check(&row, 1).is_err());
        assert!(file.path().metadata()?.len() > 0);
        assert_eq!(result.path().metadata()?.len(), 0);
        Ok(())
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
    fn read_only_comparison_rejects_aliases_and_open_writers() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let a = dir.path().join("a");
        let b = dir.path().join("b");
        let alias = dir.path().join("link");
        fs::write(&a, include_bytes!("journals.rs"))?;
        fs::hard_link(&a, &alias)?;
        assert!(comparison_inputs(&a, &alias).is_err());
        let guard = paths(&b, &a).reserve()?;
        assert!(comparison_inputs(&a, &b).is_err());
        drop(guard);
        let _pair = comparison_inputs(&a, &b)?;
        assert!(paths(&b, &a).reserve().is_err());
        Ok(())
    }

    #[test]
    fn protects_dataset_shards_and_existing_results() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("source");
        let alias = dir.path().join("alias");
        let output = dir.path().join("output");
        let original = include_bytes!("journals.rs");
        fs::write(&source, original)?;
        fs::hard_link(&source, &alias)?;
        let fresh = || Journals {
            baseline: None,
            ..paths(&alias, &source)
        };
        assert!(fresh().reserve_with_input(&source).is_err());
        let mut run = fresh();
        run.output = Some(&output);
        run.summary = Some(&alias);
        assert!(run.reserve_with_inputs([&source]).is_err());
        let mut dry = fresh();
        dry.dry_run = true;
        assert!(dry.reserve().is_err());
        assert_eq!(fs::read(&source)?, original);
        Ok(())
    }

    #[test]
    fn unpaired_copy_checks_both_mode_and_selection() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("source");
        let dest = dir.path().join("destination");
        let inputs = || Journals {
            baseline: None,
            resume: Some(&source),
            ..paths(&dest, &source)
        };
        let id = file!();
        let selected = [(id, None)];
        let done = HashSet::from([id.to_string()]);
        let plan = serde_json::json!({"id":id,"dry_run":true,"passed":false});
        fs::write(&source, plan.to_string())?;
        let run = inputs().reserve()?;
        let err = run
            .check_selection(selected.into_iter(), &done)
            .unwrap_err();
        assert!(err.to_string().contains("dry run"));
        assert!(run.check_selection(std::iter::empty(), &done).is_err());
        drop(run);
        let dry = || Journals {
            dry_run: true,
            ..inputs()
        };
        let plan_run = dry().reserve()?;
        plan_run.check_selection(selected.into_iter(), &done)?;
        drop(plan_run);
        fs::write(
            &source,
            serde_json::json!({"id":id,"passed":false}).to_string(),
        )?;
        let dry_run = dry().reserve()?;
        let err = dry_run
            .check_selection(selected.into_iter(), &done)
            .unwrap_err();
        assert!(err.to_string().contains("measured"));
        assert_eq!(dest.metadata()?.len(), 0);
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
        let selected = [(file!(), Some(module_path!()))];
        let plan = |id: &str| serde_json::json!({"id":id,"passed":false,"dry_run":true});
        fs::write(
            &source,
            format!("{}\n{}", plan(file!()), plan(module_path!())),
        )?;
        journals.dry_run = true;
        journals.output = None;
        let run = journals.reserve()?;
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
        let plan = serde_json::json!({"id":file!(),"passed":false,"dry_run":true});
        let bytes = serde_json::to_vec(&plan)?;
        let run = paths(&candidate, &baseline).reserve()?;
        let mut file = run.writer::<String>(&[])?;
        file.write_all(&bytes)?;
        drop(file);
        drop(run);
        let mut journals = paths(&candidate, &baseline);
        journals.resume = Some(&candidate);
        journals.dry_run = true;
        let active = journals.reserve()?;
        active.check_selection(
            [(file!(), None)].into_iter(),
            &HashSet::from([file!().to_owned()]),
        )?;
        assert!(active.writer::<String>(&[]).is_err());
        assert_eq!(fs::read(&candidate)?, bytes);
        let mut append = active.writer(&[plan])?;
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

    #[test]
    fn copies_only_retained_original_rows_without_inventing_observations() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("prior");
        let dest = dir.path().join("next");
        let first =
            r#" {"question_id":18,"correct":false,"track":"weight_only","note":"retained"} "#;
        let retry = r#"{"id":"retry","passed":false,"error":"interrupted","track":"weight_only"}"#;
        let last = r#"{"id":"last","passed":false,"track":"weight_only","total_tokens":0}"#;
        fs::write(&source, format!("\n{first}\r\n{retry}\n{last}"))?;
        let run = Journals {
            baseline: None,
            resume: Some(&source),
            ..paths(&dest, &source)
        }
        .reserve()?;
        let selected = [("aa_lcr_18", Some("18")), ("last", None), ("retry", None)];
        let done = HashSet::from(["aa_lcr_18".to_owned(), "last".to_owned()]);
        run.check_selection(selected.into_iter(), &done)?;
        let first_typed = serde_json::json!({
            "id":"aa_lcr_18", "task_id":"aa_lcr_18", "question_id":"18",
            "passed":false, "total_tokens":0, "wall_ms":0
        });
        let last_typed = serde_json::json!({"id":"last", "passed":false});
        assert!(run.writer(&[&last_typed, &last_typed]).is_err());
        drop(run.writer(&[last_typed, first_typed])?);
        assert_eq!(fs::read_to_string(&dest)?, format!("{first}\r\n{last}\n"));
        let checked = super::super::load_outcome_map(&dest)?;
        assert!(checked.rows["18"].total_tokens.is_none());
        assert!(checked.rows["18"].wall_ms.is_none());
        assert_eq!(checked.rows["last"].total_tokens, Some(0.0));
        Ok(())
    }

    #[test]
    fn rejects_lossy_suite_verdict_and_identity_before_mutating_either_file() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("prior");
        let dest = dir.path().join("next");
        let original = br#"{"id":"task","question_id":"q","correct":false}"#;
        fs::write(&source, original)?;
        fs::write(&dest, include_bytes!("journals.rs"))?;
        for output in [&source, &dest] {
            let run = Journals {
                baseline: None,
                resume: Some(&source),
                ..paths(output, &source)
            }
            .reserve()?;
            let selected = [("task", Some("q"))];
            assert!(run
                .check_selection(
                    [("task", Some("task"))].into_iter(),
                    &HashSet::from(["task".to_owned()])
                )
                .is_err());
            run.check_selection(selected.into_iter(), &HashSet::from(["task".to_owned()]))?;
            for bad in [
                serde_json::json!({"id":"task","question_id":"q","passed":true}),
                serde_json::json!({"id":"task","question_id":"other","passed":false}),
                serde_json::json!({"id":"task","task_id":"other","question_id":"q","passed":false}),
                serde_json::json!({"id":"other","question_id":"q","passed":false}),
            ] {
                assert!(run.writer(&[bad]).is_err());
                assert_eq!(fs::read(&source)?, original);
                assert_eq!(fs::read(&dest)?, include_bytes!("journals.rs"));
            }
        }
        Ok(())
    }
}
