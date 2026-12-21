//! Narrow a run to chosen problems: the ones named, or the ones an earlier run failed.
//!
//! A narrowed run answers "did these get fixed", never "what is the score". Its selection mode
//! carries the label so the two cannot be confused.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::Deserialize;

use super::lcb::CodingBenchProblem;

/// The two fields a results line must carry. Everything else in the line is ignored, so results
/// written by another version of the runner, or by another suite, still work.
#[derive(Deserialize)]
struct Row {
    #[serde(alias = "task_id", alias = "question_id")]
    id: String,
    passed: bool,
}

/// Keep only the problems asked for, in dataset order.
///
/// - `only`: exactly these ids; an id the dataset does not hold is an error.
/// - `losers`: ids whose last record in that results file did not pass.
///
/// With both, a problem must satisfy both. With neither, everything is kept and the label is `None`.
pub fn narrow(
    all: Vec<CodingBenchProblem>,
    only: &[String],
    losers: Option<&Path>,
) -> Result<(Vec<CodingBenchProblem>, Option<&'static str>)> {
    let label = match (only.is_empty(), losers.is_some()) {
        (true, false) => return Ok((all, None)),
        (false, false) => "only",
        (true, true) => "losers",
        (false, true) => "losers+only",
    };
    let wanted: BTreeSet<&str> = only.iter().map(String::as_str).collect();
    let known: BTreeSet<&str> = all.iter().map(|p| p.id.as_str()).collect();
    let stray: Vec<&str> = wanted.iter().filter(|id| !known.contains(*id)).copied().collect();
    if !stray.is_empty() {
        bail!("--only names ids that are not in the dataset: {}", stray.join(", "));
    }
    let failed: Option<BTreeSet<String>> = match losers {
        None => None,
        Some(path) => {
            if !path.is_file() {
                bail!("--losers file not found: {}", path.display());
            }
            let body = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
            let mut last: HashMap<String, bool> = HashMap::new();
            for (n, line) in body.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
                let row: Row = serde_json::from_str(line)
                    .with_context(|| format!("{} line {}: needs `id` and `passed`", path.display(), n + 1))?;
                last.insert(row.id, row.passed);
            }
            Some(last.into_iter().filter(|(_, passed)| !passed).map(|(id, _)| id).collect())
        }
    };
    let kept: Vec<CodingBenchProblem> = all
        .into_iter()
        .filter(|p| wanted.is_empty() || wanted.contains(p.id.as_str()))
        .filter(|p| failed.as_ref().is_none_or(|f| f.contains(&p.id)))
        .collect();
    Ok((kept, Some(label)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(ids: &[&str]) -> Vec<CodingBenchProblem> {
        ids.iter().map(|id| serde_json::from_value(serde_json::json!({"id": id, "problem": "p"})).unwrap()).collect()
    }

    fn ids(problems: &[CodingBenchProblem]) -> Vec<&str> {
        problems.iter().map(|p| p.id.as_str()).collect()
    }

    fn results(name: &str, lines: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("gen-narrow-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rows.jsonl");
        std::fs::write(&path, lines).unwrap();
        path
    }

    #[test]
    fn nothing_asked_keeps_everything_unlabelled() {
        let (kept, label) = narrow(pool(&["a", "b"]), &[], None).unwrap();
        assert_eq!((ids(&kept), label), (vec!["a", "b"], None));
    }

    #[test]
    fn only_keeps_named_ids_in_dataset_order_and_rejects_strangers() {
        let (kept, label) = narrow(pool(&["a", "b", "c"]), &["c".into(), "a".into()], None).unwrap();
        assert_eq!((ids(&kept), label), (vec!["a", "c"], Some("only")));
        let err = narrow(pool(&["a"]), &["zz".into()], None).unwrap_err().to_string();
        assert!(err.contains("zz"), "{err}");
    }

    #[test]
    fn losers_keeps_what_the_last_record_failed() {
        // b failed then passed on a later line: it is no longer a loser. Extra fields are ignored.
        let path = results(
            "losers",
            "{\"id\":\"a\",\"passed\":true}\n{\"id\":\"b\",\"passed\":false}\n\n\
             {\"task_id\":\"c\",\"passed\":false,\"difficulty\":\"hard\"}\n{\"id\":\"b\",\"passed\":true}\n",
        );
        let (kept, label) = narrow(pool(&["a", "b", "c", "d"]), &[], Some(&path)).unwrap();
        assert_eq!((ids(&kept), label), (vec!["c"], Some("losers")));
        // A problem the earlier run never reached is not a loser: it has not been measured.
        assert!(!ids(&kept).contains(&"d"));
    }

    #[test]
    fn both_filters_must_agree_and_a_missing_or_malformed_file_is_an_error() {
        let path = results("both", "{\"id\":\"a\",\"passed\":false}\n{\"id\":\"b\",\"passed\":false}\n");
        let (kept, label) = narrow(pool(&["a", "b"]), &["b".into()], Some(&path)).unwrap();
        assert_eq!((ids(&kept), label), (vec!["b"], Some("losers+only")));
        assert!(narrow(pool(&["a"]), &[], Some(Path::new("/nonexistent/rows.jsonl"))).is_err());
        let bad = results("bad", "{\"id\":\"a\"}\n");
        let err = format!("{:#}", narrow(pool(&["a"]), &[], Some(&bad)).unwrap_err());
        assert!(err.contains("line 1"), "{err}");
    }
}
