//! Check 12, the verdict reproduced: the registered deterministic grader run again on the recorded item input and
//! completion gives every sample's score and grader output. A sample that differs fails the run; a
//! grader that is a judge or a rubric, or a sample the regrader cannot reproduce, leaves the run
//! unattested.

use super::super::hash::sha256;
use super::super::ledger::Lookup;
use super::{num, st, Check, Ctx, Out};

pub(super) fn check(c: &Ctx) -> Check {
    let mut o = Out::new(12, "regrade", "a deterministic grader run again on each sample's item input and completion gives its score and grader output; a judge or a rubric cannot be re-run and caps the run");
    // The grader the design registered; a run with no design (a smoke run) names its own.
    let grader = if c.design["benchmark"]["grader"].is_object() { &c.design["benchmark"]["grader"] } else { &c.r["benchmark"]["grader"] };
    if st(&grader["kind"]) != "program" {
        return o.skip(&format!("the grader is a {}: its verdicts are not reproducible, so none is run again", st(&grader["kind"])));
    }
    let Some(regrader) = c.inp.regrade else {
        return o.skip("no regrader: the grader was not run again");
    };
    let digest = st(&grader["digest"]);
    let (unrecorded, empty) = (sha256(super::super::emit::NOT_RECORDED), sha256(b""));
    for s in c.samples.iter().filter(|s| c.side().is_none_or(|side| st(&s["split"]) == side) && matches!(st(&s["outcome"]), "pass" | "fail")) {
        let who = format!("{} item {} repeat {}", st(&s["arm"]), st(&s["item_id"]), num(&s["repeat"]));
        let completion = st(&s["completion_sha256"]);
        if completion == unrecorded || completion == empty {
            o.unknown(format!("{who}: no completion was recorded, so the grader cannot be run on it"));
            continue;
        }
        match regrader.grade(digest, st(&s["item_input_sha256"]), completion) {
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
