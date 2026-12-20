//! Check 12, the benchmark and the verdict reproduced. The items and the grader a run names are held to
//! the benchmark the registry holds at the commit the design registered: its item list, every sample's
//! item among them, its grader's digest and kind. Then the registered deterministic grader run again on
//! the recorded item input and completion gives every sample's score and grader output. What differs
//! fails the run; a grader that is a judge, a rubric or a workspace, a registry or a regrader that was not
//! read, or a sample the regrader cannot reproduce, leaves the run unattested.

use serde_json::Value;

use super::super::hash::list_sha256;
use super::super::ledger::Lookup;
use super::super::regrade::Regrader;
use super::{num, st, Check, Ctx, Out};

/// The items and the grader of the run, against the benchmark at the registered commit.
fn anchor(c: &Ctx, regrader: &dyn Regrader, grader: &Value, o: &mut Out) {
    let src = &c.r["benchmark"]["source"];
    let (repo, commit) = (st(&src["repo"]), st(&src["commit"]));
    if commit.is_empty() {
        o.unknown("the run names no benchmark commit: its items and its grader are anchored to nothing");
        return;
    }
    match regrader.benchmark(repo, commit) {
        Lookup::Found(b) => {
            if list_sha256(&b.items) != st(&c.r["benchmark"]["items"]["list_sha256"]) {
                o.fail(format!("the item list the run names is not the one {repo} holds at {commit}"));
            }
            let held: std::collections::BTreeSet<(&str, &str)> = b.items.iter().map(|(id, input)| (id.as_str(), input.as_str())).collect();
            let strays = c.samples.iter().filter(|s| !held.contains(&(st(&s["item_id"]), st(&s["item_input_sha256"])))).map(|s| st(&s["item_id"])).collect::<std::collections::BTreeSet<_>>();
            if !strays.is_empty() {
                o.fail(format!("{} items the run measured are not items of {repo} at {commit}, or have another input: {}", strays.len(), strays.iter().take(5).copied().collect::<Vec<_>>().join(", ")));
            }
            if b.grader_digest != st(&grader["digest"]) || b.grader_kind != st(&grader["kind"]) {
                o.fail(format!("the grader the run names is not the one {repo} holds at {commit}"));
            }
        }
        Lookup::Missing => o.unknown(format!("the benchmark registry holds no {repo} at {commit}")),
        Lookup::Unreachable => o.unknown("the benchmark registry could not be read"),
    }
}

pub(super) fn check(c: &Ctx) -> Check {
    let mut o = Out::new(12, "regrade", "the items and the grader are the benchmark's at its registered commit; a deterministic grader run again on each sample's item input and completion gives its score and grader output; a judge, a rubric or a workspace cannot be re-run and caps the run");
    // The grader the design registered; a run with no design (a smoke run) names its own.
    let grader = if c.design["benchmark"]["grader"].is_object() { &c.design["benchmark"]["grader"] } else { &c.r["benchmark"]["grader"] };
    let Some(regrader) = c.inp.regrade else {
        return o.skip("no regrader: the benchmark was not read and the grader was not run again");
    };
    anchor(c, regrader, grader, &mut o);
    if st(&grader["kind"]) != "program" {
        o.unknown(format!("the grader is a {}: its verdicts are not reproducible, so none is run again", st(&grader["kind"])));
        return o.done_level();
    }
    let digest = st(&grader["digest"]);
    for s in c.samples.iter().filter(|s| c.side().is_none_or(|side| st(&s["split"]) == side) && matches!(st(&s["outcome"]), "pass" | "fail")) {
        let who = format!("{} item {} repeat {}", st(&s["arm"]), st(&s["item_id"]), num(&s["repeat"]));
        match regrader.grade(digest, st(&s["item_input_sha256"]), st(&s["completion_sha256"])) {
            Lookup::Found(g) => {
                let pass = g.score_micros == 1_000_000;
                if Some(g.score_micros) != s["score_micros"].as_u64() || g.out_sha256 != st(&s["grader_out_sha256"]) || pass != (st(&s["outcome"]) == "pass") {
                    o.fail(format!("{who}: the grader run again gave score {} and another output than the sample records", g.score_micros));
                }
            }
            Lookup::Missing => o.unknown(format!("{who}: the regrader holds no run of this grader on this item and completion")),
            Lookup::Unreachable => o.unknown(format!("{who}: the regrader could not be read")),
        }
    }
    o.done_level()
}
