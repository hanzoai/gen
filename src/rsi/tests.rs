use std::collections::BTreeMap;

use super::*;
use crate::embedded::minimal::budget::RunCaps;
use crate::embedded::minimal::eval::HostContention;

#[test]
fn sandbox_policy_enforces_hanzo_vm_and_rejects_docker_runc_orbstack_colima() {
    for allowed in ["hanzo-vm", "hanzo-vm-microvm", "hanzo-vm-firecracker"] {
        let p = SandboxIsolationPolicy {
            runtime: allowed.into(),
            ..SandboxIsolationPolicy::default()
        };
        assert!(p.validate().is_ok(), "expected '{allowed}' to be accepted");
    }

    for forbidden in [
        "docker",
        "runc",
        "orbstack",
        "colima",
        "podman",
        "containerd",
        "lima",
        "none",
        "",
        "docker-desktop",
    ] {
        let p = SandboxIsolationPolicy {
            runtime: forbidden.into(),
            ..SandboxIsolationPolicy::default()
        };
        assert!(
            p.validate().is_err(),
            "expected '{forbidden}' to be rejected fail-closed"
        );
    }
}

#[test]
fn exact_paired_mcnemar_matches_analytical_binomial_p_values() {
    // 10 baseline fails -> candidate passes, 0 regressions: exact 2-sided p = 2 * 2^-10 = 1/512.
    let mut pairs = vec![(false, true); 10];
    pairs.extend(vec![(true, true); 5]);
    pairs.extend(vec![(false, false); 5]);
    let res = paired_mcnemar(&pairs);
    assert_eq!(res.baseline_only_b, 0);
    assert_eq!(res.candidate_only_c, 10);
    assert!((res.exact_p_value - (2.0 / 1024.0)).abs() < 1e-12);
    assert!((res.delta_pp - 50.0).abs() < 1e-9);
    // Continuity-corrected chi2 = (|0 - 10| - 1)^2 / 10 = 81 / 10 = 8.1
    assert!((res.chi2_corrected - 8.1).abs() < 1e-12);

    // Symmetric discordant pairs (b=5, c=5) => exact p = 1.0, delta_pp = 0.0.
    let mut tie_pairs = vec![(true, false); 5];
    tie_pairs.extend(vec![(false, true); 5]);
    let tie = paired_mcnemar(&tie_pairs);
    assert!((tie.exact_p_value - 1.0).abs() < 1e-12);
    assert!((tie.delta_pp).abs() < 1e-12);

    // Zero discordant pairs => exact p = 1.0.
    let zero = paired_mcnemar(&[(true, true), (false, false)]);
    assert!((zero.exact_p_value - 1.0).abs() < 1e-12);
}

#[test]
fn wilson_95_ci_and_efficiency_and_attribution_math() {
    let ci = wilson_ci_95(50, 100);
    assert!((ci.rate - 0.5).abs() < 1e-12);
    assert!((ci.lower - 0.403831).abs() < 1e-4);
    assert!((ci.upper - 0.596169).abs() < 1e-4);

    let ci_zero = wilson_ci_95(0, 20);
    assert_eq!(ci_zero.lower, 0.0);
    assert!(ci_zero.upper > 0.1 && ci_zero.upper < 0.2);

    // No items is unknown, not 0%: the interval is the whole range.
    let ci_none = wilson_ci_95(0, 0);
    assert_eq!((ci_none.lower, ci_none.upper), (0.0, 1.0));

    let eff = compute_efficiency(Some(2.50), Some(0.40), Some(1.00), Some(0.10), Some(15.0));
    assert!((eff.usd_per_pp.unwrap() - 0.10).abs() < 1e-12);
    assert!((eff.kwh_per_pp.unwrap() - 0.02).abs() < 1e-12);

    let no_gain = compute_efficiency(Some(2.0), Some(0.5), Some(1.0), Some(0.1), Some(0.0));
    assert!(no_gain.usd_per_pp.is_none());
    assert!(no_gain.kwh_per_pp.is_none());

    // An unknown cost is not a free one.
    let unknown = compute_efficiency(None, Some(0.5), Some(1.0), Some(0.1), Some(10.0));
    assert!(unknown.usd_per_pp.is_none());
    assert!(unknown.kwh_per_pp.is_some());

    // No decided comparison is no difference: unknown, and nothing is priced.
    let undecided = compute_efficiency(Some(2.0), Some(0.5), Some(1.0), Some(0.1), None);
    assert!(undecided.delta_pp_vs_baseline.is_none() && undecided.usd_per_pp.is_none() && undecided.kwh_per_pp.is_none());

    let mut rates = BTreeMap::new();
    rates.insert(AblationArm::FrozenBaseline, 0.50);
    rates.insert(AblationArm::Rag, 0.55); // +5 pp
    rates.insert(AblationArm::PersistentMemory, 0.54); // +4 pp
    rates.insert(AblationArm::NeuralEdit, 0.65); // +15 pp
    rates.insert(AblationArm::HarnessEvolution, 0.56); // +6 pp
    assert!(compute_weight_vs_system_attribution(&rates).is_none(), "a missing arm is unknown, not 0%");
    rates.insert(AblationArm::UnrestrictedCombined, 0.85); // +35 pp (synergy +5 pp)

    let attr = compute_weight_vs_system_attribution(&rates).unwrap();
    assert!((attr.total_gain_pp - 35.0).abs() < 1e-9);
    assert!((attr.weight_gain_pp - 15.0).abs() < 1e-9);
    assert!((attr.system_additive_gain_pp - 15.0).abs() < 1e-9);
    assert!((attr.interaction_synergy_pp - 5.0).abs() < 1e-9);
    assert!(
        ((attr.weight_share + attr.system_share + attr.interaction_share) - 1.0).abs() < 1e-12
    );
}

const HARNESS: &str = "b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2";
const CHECKPOINT: &str = "a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1";

fn cfg(run: &str) -> RsiRunConfig {
    RsiRunConfig::full_matrix(run, "engine-model", &CHECKPOINT[..64], HARNESS)
}

/// A model answer as the analysis requires it: with the call behind it.
fn answered(task: &RsiTask, arm: AblationArm, passed: bool) -> ItemOutcome {
    ItemOutcome {
        item_id: task.item_id.clone(),
        track: task.track,
        arm,
        split: task.split,
        passed,
        infra_error: None,
        model_calls: 1,
        request_ids: vec![format!("req-{}-{}", task.item_id, arm.as_str())],
        usd_cost_micros: Some(1_000),
        watt_hours_micros: None,
        tokens: Some(10),
        engine_build: "1.7.110@abcdef0".into(),
        host_contention: HostContention { invalidated: false, detail: "idle".into() },
        trainable: false,
    }
}

fn task(id: &str, family: &str, prompt: &str, track: RsiTrack, split: Split) -> RsiTask {
    RsiTask {
        item_id: id.into(),
        track,
        family: family.into(),
        prompt: prompt.into(),
        verifier_cmd: "true".into(),
        split,
        setup_files: Default::default(),
        verifier_files: Vec::new(),
        grader_files: Default::default(),
        sealed: false,
    }
}

/// A prompt no other item's reads like: the number spelled out, because the split masks digits.
fn prompt_of(track: RsiTrack, i: usize) -> String {
    const DIGITS: [&str; 10] = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];
    let spelled: Vec<&str> = format!("{i:02}").bytes().map(|b| DIGITS[(b - b'0') as usize]).collect();
    format!("explain {} case {}", track.as_str().to_lowercase(), spelled.join(" "))
}

/// `n_report` report items and `n_select` select items per track, each its own family.
fn tasks_for(tracks: &[RsiTrack], n_report: usize, n_select: usize) -> Vec<RsiTask> {
    let mut out = Vec::new();
    for &t in tracks {
        for i in 0..n_report + n_select {
            let split = if i < n_report { Split::Report } else { Split::Select };
            let id = format!("{}-{i:02}", t.as_str());
            out.push(task(&id, &format!("fam-{id}"), &prompt_of(t, i), t, split));
        }
    }
    out
}

/// Deterministic but arm-dependent answers: the test's stand-in for what a model said.
fn rate_by_arm(arm: AblationArm, idx: usize) -> bool {
    let k = AblationArm::ALL.iter().position(|a| *a == arm).unwrap();
    (idx * 7 + k * 3) % 10 < 4 + k
}

#[test]
fn full_six_by_six_matrix_run_and_anti_tamper_seal_verification() {
    let c = cfg("rsi-full-matrix-1");
    let tasks = tasks_for(&c.tracks, 24, 4);
    assert_eq!((c.tracks.len(), c.arms.len()), (6, 6));
    let model = GenHarnessExecutor::new(|_c, t, arm| {
        let idx: usize = t.item_id.rsplit('-').next().unwrap().parse().unwrap();
        Ok(answered(t, arm, rate_by_arm(arm, idx)))
    });

    // Reject forbidden docker runtime before running anything.
    let mut bad_cfg = c.clone();
    bad_cfg.sandbox.runtime = "docker".into();
    assert!(run_recursive_si(&bad_cfg, &tasks, &model).is_err());
    // A placeholder checkpoint seals an unattested run: refused.
    let mut unpinned = c.clone();
    unpinned.checkpoint_sha256 = "checkpoint-unset".into();
    assert!(run_recursive_si(&unpinned, &tasks, &model).is_err());

    let mut report = run_recursive_si(&c, &tasks, &model).unwrap();
    assert_eq!(report.summaries.len(), 36);
    assert_eq!(report.per_track_attribution.len(), 6);
    assert!(report.global_attribution.is_some());
    assert!(report.verify_seal().is_ok());
    for track in RsiTrack::ALL {
        assert!(report.per_track_attribution.contains_key(track.as_str()));
    }
    for arm in AblationArm::ALL {
        assert!(report.summaries.iter().any(|s| s.arm == arm));
    }
    assert!(report
        .summaries
        .iter()
        .filter(|s| s.arm != AblationArm::FrozenBaseline)
        .all(|s| s.mcnemar_vs_baseline.is_some() && s.comparison_refused.is_none()));

    // Tamper with a single item outcome bit -> AntiTamperSeal MUST fail!
    report.outcomes[0].passed = !report.outcomes[0].passed;
    assert!(report.verify_seal().is_err());
}

#[test]
fn an_outcome_no_model_produced_is_refused() {
    let c = cfg("rsi-no-call-1");
    let tasks = tasks_for(&[RsiTrack::RsiCode], 4, 1);
    let no_calls = |mutate: fn(&mut ItemOutcome)| {
        let exec = GenHarnessExecutor::new(move |_c, t, arm| {
            let mut o = answered(t, arm, true);
            mutate(&mut o);
            Ok(o)
        });
        run_recursive_si(&c, &tasks, &exec).unwrap_err().to_string()
    };
    // Whatever it claims, an outcome with no model call, or none an engine can look up, is not a result.
    assert!(no_calls(|o| o.model_calls = 0).contains("no model call behind it"));
    assert!(no_calls(|o| o.request_ids.clear()).contains("no model call behind it"));

    // An item the model never answered is recorded as an error, with nothing claimed for it.
    let mut one_cfg = c.clone();
    one_cfg.arms = vec![AblationArm::FrozenBaseline];
    let tasks24 = tasks_for(&[RsiTrack::RsiCode], 40, 1);
    let flaky = GenHarnessExecutor::new(|_c, t, arm| {
        let mut o = answered(t, arm, true);
        if t.item_id.ends_with("-03") {
            o.passed = false;
            o.infra_error = Some("HTTP 404: model not available".into());
            o.model_calls = 0;
            o.request_ids.clear();
        }
        Ok(o)
    });
    let report = run_recursive_si(&one_cfg, &tasks24, &flaky).unwrap();
    let s = &report.summaries[0];
    assert_eq!((s.wilson_95.passes, s.wilson_95.total, s.infra_errors), (39, 39, 1), "an infra error is not a failed item");
}

#[test]
fn a_run_that_mostly_missed_the_model_is_refused() {
    let mut one_cfg = cfg("rsi-infra-1");
    one_cfg.arms = vec![AblationArm::FrozenBaseline];
    let tasks = tasks_for(&[RsiTrack::RsiCode], 24, 1);
    let down = GenHarnessExecutor::new(|_c, t, arm| {
        let mut o = answered(t, arm, true);
        if t.item_id.ends_with("-03") || t.item_id.ends_with("-04") || t.item_id.ends_with("-05") {
            o.passed = false;
            o.infra_error = Some("reading model response body".into());
            o.model_calls = 0;
            o.request_ids.clear();
        }
        Ok(o)
    });
    let err = run_recursive_si(&one_cfg, &tasks, &down).unwrap_err().to_string();
    assert!(err.contains("never reached the model"), "{err}");
}

#[test]
fn comparisons_that_cannot_be_labelled_are_refused() {
    let mut two = cfg("rsi-refuse-1");
    two.tracks = vec![RsiTrack::RsiCode];
    two.arms = vec![AblationArm::FrozenBaseline, AblationArm::Rag];
    let run = |n: usize, base: fn(usize) -> bool, rag: fn(usize) -> bool, same_run: bool| {
        let exec = GenHarnessExecutor::new(move |_c, t, arm| {
            let idx: usize = t.item_id.rsplit('-').next().unwrap().parse().unwrap();
            let mut o = answered(t, arm, if arm == AblationArm::Rag { rag(idx) } else { base(idx) });
            if same_run {
                o.request_ids = vec![format!("req-{}", t.item_id)];
            }
            Ok(o)
        });
        let report = run_recursive_si(&two, &tasks_for(&[RsiTrack::RsiCode], n, 1), &exec).unwrap();
        let s = report.summaries.iter().find(|s| s.arm == AblationArm::Rag).unwrap().clone();
        (s.comparison_refused, s.mcnemar_vs_baseline.is_some(), s.inconclusive)
    };
    let some = |i: usize| i.is_multiple_of(2);
    let more = |i: usize| i.is_multiple_of(2) || i.is_multiple_of(3) || i.is_multiple_of(5) || i.is_multiple_of(7);
    let barely = |i: usize| i.is_multiple_of(2) || i.is_multiple_of(3);
    // 24 items, a baseline that passes some, a different run: a comparison that decides.
    assert_eq!(run(24, some, more, false), (None, true, false));
    // The candidate rows are the baseline rows: a run compared to itself.
    assert_eq!(run(24, some, some, true), (Some("self_paired".to_string()), false, false));
    // Too few items for an exact test to say anything.
    assert_eq!(run(8, some, more, false), (Some("too_few_items".to_string()), false, false));
    // A baseline that passes nothing is a floor, not a model.
    assert_eq!(run(24, |_| false, more, false), (Some("baseline_zero".to_string()), false, false));
    // Enough items, but too few that differ: not refused. The comparison is made and says it decides nothing.
    assert_eq!(run(24, some, barely, false), (None, true, true));
}

/// Too few discordant pairs is a result with its counts, its p and an interval on the difference; the
/// arm is out of the attribution and has no cost per point, and its difference is not read as zero.
#[test]
fn a_comparison_with_too_few_discordant_pairs_is_inconclusive_with_its_numbers() {
    let mut two = cfg("rsi-inconclusive-1");
    two.tracks = vec![RsiTrack::RsiCode];
    two.arms = vec![AblationArm::FrozenBaseline, AblationArm::Rag];
    let exec = GenHarnessExecutor::new(|_c, t, arm| {
        let idx: usize = t.item_id.rsplit('-').next().unwrap().parse().unwrap();
        // The candidate passes what the baseline passes, and items 1 and 3 besides.
        Ok(answered(t, arm, idx.is_multiple_of(2) || (arm == AblationArm::Rag && (idx == 1 || idx == 3))))
    });
    let report = run_recursive_si(&two, &tasks_for(&[RsiTrack::RsiCode], 24, 1), &exec).unwrap();
    let rag = report.summaries.iter().find(|s| s.arm == AblationArm::Rag).unwrap();
    assert!(rag.inconclusive && rag.comparison_refused.is_none());
    let m = rag.mcnemar_vs_baseline.as_ref().expect("counts, p and an interval are reported");
    assert_eq!((m.baseline_only_b, m.candidate_only_c), (0, 2));
    assert!(m.exact_p_value > 0.05);
    assert!(m.delta_pp > 0.0 && m.delta_pp_lower < 0.0 && m.delta_pp_upper > m.delta_pp, "{m:?}");
    assert_eq!(rag.efficiency.delta_pp_vs_baseline, None, "an undecided difference is not priced, and is not zero");
    assert_eq!(rag.efficiency.usd_per_pp, None);
    let base = report.summaries.iter().find(|s| s.arm == AblationArm::FrozenBaseline).unwrap();
    assert_eq!(base.efficiency.delta_pp_vs_baseline, None, "the baseline has no difference from itself to report");
}

#[test]
fn one_model_call_counted_for_both_arms_makes_the_pair_self_paired() {
    let mut two = cfg("rsi-refuse-2");
    two.tracks = vec![RsiTrack::RsiCode];
    two.arms = vec![AblationArm::FrozenBaseline, AblationArm::Rag];
    let exec = GenHarnessExecutor::new(|_c, t, arm| {
        let idx: usize = t.item_id.rsplit('-').next().unwrap().parse().unwrap();
        let mut o = answered(t, arm, if arm == AblationArm::Rag { idx.is_multiple_of(2) || idx.is_multiple_of(3) || idx.is_multiple_of(5) || idx.is_multiple_of(7) } else { idx.is_multiple_of(2) });
        if idx == 5 {
            o.request_ids = vec!["req-the-same-call".to_string()];
        }
        Ok(o)
    });
    let report = run_recursive_si(&two, &tasks_for(&[RsiTrack::RsiCode], 24, 1), &exec).unwrap();
    let rag = report.summaries.iter().find(|s| s.arm == AblationArm::Rag).unwrap();
    assert_eq!(rag.comparison_refused.as_deref(), Some("self_paired"));
    assert!(rag.mcnemar_vs_baseline.is_none());
}

#[test]
fn a_contended_outcome_is_counted_apart_and_never_scored() {
    let mut one = cfg("rsi-contended-1");
    one.tracks = vec![RsiTrack::RsiCode];
    one.arms = vec![AblationArm::FrozenBaseline];
    let exec = GenHarnessExecutor::new(|_c, t, arm| {
        let mut o = answered(t, arm, true);
        if t.item_id.ends_with("-03") {
            o.passed = false;
            o.host_contention = HostContention { invalidated: true, detail: "load 9.1 above 4.0".into() };
        }
        Ok(o)
    });
    let report = run_recursive_si(&one, &tasks_for(&[RsiTrack::RsiCode], 40, 1), &exec).unwrap();
    let s = &report.summaries[0];
    assert_eq!((s.wilson_95.passes, s.wilson_95.total, s.contended, s.infra_errors), (39, 39, 1, 0));
}

#[test]
fn two_outcomes_for_one_item_are_refused() {
    let mut one = cfg("rsi-dup-1");
    one.tracks = vec![RsiTrack::RsiCode];
    one.arms = vec![AblationArm::FrozenBaseline];
    let mut tasks = tasks_for(&[RsiTrack::RsiCode], 24, 1);
    let twin = RsiTask { prompt: "something else entirely about parsing dates".into(), family: "fam-other".into(), ..tasks[3].clone() };
    tasks.push(twin);
    let exec = GenHarnessExecutor::new(|_c, t, arm| Ok(answered(t, arm, true)));
    let err = run_recursive_si(&one, &tasks, &exec).unwrap_err().to_string();
    assert!(err.contains("more than one task"), "{err}");

    // The same holds one level down, for outcomes handed to the analysis directly.
    let o = answered(&tasks[0], AblationArm::FrozenBaseline, true);
    let err = analyze_outcomes(&one, vec![o.clone(), o]).unwrap_err().to_string();
    assert!(err.contains("more than one outcome"), "{err}");
}

#[test]
fn a_run_cap_stops_the_run_between_tasks() {
    let mut one = cfg("rsi-cap-1");
    one.tracks = vec![RsiTrack::RsiCode];
    one.arms = vec![AblationArm::FrozenBaseline];
    let tasks = tasks_for(&[RsiTrack::RsiCode], 24, 1);
    let calls = std::sync::atomic::AtomicUsize::new(0);
    let counted = &calls;
    // Each answer costs $1: a $2.50 run stops before the fourth task.
    let exec = GenHarnessExecutor::new(move |_c, t, arm| {
        counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut o = answered(t, arm, true);
        o.usd_cost_micros = Some(1_000_000);
        Ok(o)
    });
    one.caps.max_cost_usd = Some(2.5);
    let err = run_recursive_si(&one, &tasks, &exec).unwrap_err().to_string();
    assert!(err.contains("run budget limit exceeded"), "{err}");
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 3);

    // A route that reports no cost is bounded by the tokens it reports.
    calls.store(0, std::sync::atomic::Ordering::SeqCst);
    let unpriced = GenHarnessExecutor::new(move |_c, t, arm| {
        counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut o = answered(t, arm, true);
        o.usd_cost_micros = None;
        o.tokens = Some(1_000);
        Ok(o)
    });
    one.caps = RunCaps { max_cost_usd: Some(1.0), max_tokens: Some(2_500), max_wall_secs: None };
    let err = run_recursive_si(&one, &tasks, &unpriced).unwrap_err().to_string();
    assert!(err.contains("token limit"), "{err}");
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 3);

    // A task that takes longer than the wall cap stops the run before the next one.
    calls.store(0, std::sync::atomic::Ordering::SeqCst);
    let slow = GenHarnessExecutor::new(move |_c, t, arm| {
        counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        std::thread::sleep(std::time::Duration::from_millis(1100));
        Ok(answered(t, arm, true))
    });
    one.caps = RunCaps { max_cost_usd: None, max_tokens: None, max_wall_secs: Some(1) };
    let err = run_recursive_si(&one, &tasks, &slow).unwrap_err().to_string();
    assert!(err.contains("wall-clock limit"), "{err}");
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
}

#[test]
fn selection_outcomes_never_reach_the_statistics() {
    let c = cfg("rsi-split-1");
    let tasks = tasks_for(&c.tracks, 24, 4);
    // An executor that tunes on what it may choose on: every select task passes, every report task fails.
    let tuned = GenHarnessExecutor::new(|_cfg, task, arm| Ok(answered(task, arm, task.split == Split::Select)));
    let mut report = run_recursive_si(&c, &tasks, &tuned).unwrap();
    assert_eq!(report.outcomes.len(), 6 * 6 * 28, "every task still runs and is sealed");
    for s in &report.summaries {
        assert_eq!(s.wilson_95.total, 24, "only the report items per track are counted");
        assert_eq!(s.wilson_95.passes, 0, "the select items it passed do not lift the score");
    }
    assert!(report.verify_seal().is_ok());

    // Relabelling a select outcome as a report outcome breaks the seal.
    let i = report.outcomes.iter().position(|o| o.split == Split::Select).unwrap();
    report.outcomes[i].split = Split::Report;
    assert!(report.verify_seal().is_err());
}

#[test]
fn a_split_that_shares_an_item_a_family_or_a_prompt_is_refused_before_any_task_runs() {
    let c = cfg("rsi-split-2");
    let one = |id: &str, family: &str, prompt: &str, split| task(id, family, prompt, RsiTrack::RsiCode, split);
    let exec = GenHarnessExecutor::new(|_c, t, arm| Ok(answered(t, arm, true)));
    let refused = |tasks: Vec<RsiTask>| run_recursive_si(&c, &tasks, &exec).unwrap_err().to_string();
    assert!(refused(vec![one("a", "f1", "alpha", Split::Select), one("b", "f2", "alpha", Split::Report)]).contains("repeats a select-side prompt"));
    assert!(refused(vec![one("a", "f1", "alpha", Split::Select), one("a", "f2", "bravo", Split::Report)]).contains("more than one task"));
    assert!(refused(vec![one("a", "f1", "alpha", Split::Select), one("b", "f1", "bravo", Split::Report)]).contains("family that has items on the select side"));
    assert!(refused(vec![one("a", " ", "alpha", Split::Select), one("b", "f2", "bravo", Split::Report)]).contains("names no family"));
    assert!(refused(vec![one("a", "f1", "alpha", Split::Select)]).contains("report side is empty"));
    assert!(run_recursive_si(&c, &[one("a", "f1", "alpha", Split::Select), one("b", "f2", "bravo", Split::Report)], &exec).is_ok());

    // Case, spacing and numbers do not make a different prompt.
    assert!(refused(vec![one("a", "f1", "Solve  the TASK 12", Split::Select), one("b", "f2", "solve the task\n7", Split::Report)]).contains("repeats a select-side prompt"));
    // A reworded copy is a copy: one word changed in a long prompt shares nearly every trigram.
    let long = "write a function that reads a csv file of daily temperatures computes the rolling seven day average and prints the three hottest weeks together with their dates in ascending order of date";
    let reworded = long.replace("hottest", "coldest");
    let near = refused(vec![one("a", "f1", long, Split::Select), one("b", "f2", &reworded, Split::Report)]);
    assert!(near.contains("near duplicate"), "{near}");
    let other = "parse an rfc three three nine nine timestamp into seconds since the epoch and reject any value whose offset is not a whole number of minutes";
    assert!(run_recursive_si(&c, &[one("a", "f1", long, Split::Select), one("b", "f2", other, Split::Report)], &exec).is_ok());
}

/// Arms that agree on every item are not certain to agree on the next: the interval on their
/// difference is not a point (Newcombe's corrected phi; 12 of 24 under both is about 7.58 points each way).
#[test]
fn an_interval_over_arms_that_agree_on_every_item_has_width() {
    let pairs: Vec<(bool, bool)> = std::iter::repeat_n((true, true), 12).chain(std::iter::repeat_n((false, false), 12)).collect();
    let m = super::stats::paired_mcnemar(&pairs);
    assert_eq!((m.baseline_only_b, m.candidate_only_c), (0, 0));
    assert!((m.delta_pp_lower + 7.58).abs() < 0.01 && (m.delta_pp_upper - 7.58).abs() < 0.01, "{} {}", m.delta_pp_lower, m.delta_pp_upper);
}

/// The product of the four margins of 200,000 pairs is past what 64 bits hold.
#[test]
fn an_interval_over_two_hundred_thousand_pairs_is_not_an_overflow() {
    let pairs: Vec<(bool, bool)> = std::iter::repeat_n((true, true), 100_000)
        .chain(std::iter::repeat_n((true, false), 3))
        .chain(std::iter::repeat_n((false, true), 3))
        .chain(std::iter::repeat_n((false, false), 100_000))
        .collect();
    let m = super::stats::paired_mcnemar(&pairs);
    assert!(m.delta_pp_lower < 0.0 && 0.0 < m.delta_pp_upper && m.delta_pp_upper < 1.0, "{} {}", m.delta_pp_lower, m.delta_pp_upper);
}

#[test]
fn canonical_65_split_bounds_and_family_clustering() {
    use std::collections::BTreeSet;
    use super::split::{
        assign, assign_family, partition_items, validate_report_per_mille, Entry, Refused,
        CANONICAL_PRIVATE_REPORT_PER_MILLE, MAX_PRIVATE_REPORT_PER_MILLE,
        MIN_PRIVATE_REPORT_PER_MILLE,
    };

    assert_eq!(CANONICAL_PRIVATE_REPORT_PER_MILLE, 650);
    assert_eq!(MIN_PRIVATE_REPORT_PER_MILLE, 600);
    assert_eq!(MAX_PRIVATE_REPORT_PER_MILLE, 700);

    // Boundaries: 600, 650, 700 accepted; 599 and 701 rejected fail-closed.
    assert!(validate_report_per_mille(600).is_ok());
    assert!(validate_report_per_mille(650).is_ok());
    assert!(validate_report_per_mille(700).is_ok());
    assert_eq!(
        validate_report_per_mille(599).unwrap_err(),
        Refused::ReportPerMilleOutOfBounds {
            report_per_mille: 599,
            min: 600,
            max: 700,
        }
    );
    assert_eq!(
        validate_report_per_mille(701).unwrap_err(),
        Refused::ReportPerMilleOutOfBounds {
            report_per_mille: 701,
            min: 600,
            max: 700,
        }
    );

    // assign_family delegates to exact cross-language SHA-256 bucketing on family_id.
    for fam in ["fam-alpha", "fam-beta", "sei-chem-01", "rsi-code-07"] {
        assert_eq!(
            assign_family(fam, 20270101, 650),
            assign(fam, 20270101, 650)
        );
    }

    // Build 100 distinct families x 2 twins each = 200 items with distinct prompts.
    let words = [
        "argon", "basalt", "cobalt", "diorite", "erbium", "feldspar", "gallium", "hafnium",
        "indium", "jasper", "krypton", "lithium", "mica", "neon", "osmium", "pyrite",
        "quartz", "rhodium", "silica", "talc", "uranium", "vanadium", "wolfram", "xenon",
        "yttrium", "zircon",
    ];
    let mut items = Vec::new();
    for fam_idx in 0..100usize {
        let fam = format!("family-{fam_idx:03}");
        let w0 = words[fam_idx % words.len()];
        let w1 = words[(fam_idx / words.len()) % words.len()];
        for twin in 0..2usize {
            let id = format!("item-{fam_idx:03}-{twin}");
            let twin_tag = if twin == 0 { "primary" } else { "variant" };
            let prompt = format!(
                "Derive the steady state {w0} {w1} response for sample {fam_idx} under {twin_tag} boundary conditions"
            );
            items.push((id, fam.clone(), prompt));
        }
    }

    // Boundary rejections on partition_items itself.
    assert_eq!(
        partition_items(items.clone(), 20270101, 599, |(id, fam, p)| Entry::new(id, fam, p))
            .unwrap_err()
            .code(),
        "report_per_mille_out_of_bounds"
    );
    assert_eq!(
        partition_items(items.clone(), 20270101, 701, |(id, fam, p)| Entry::new(id, fam, p))
            .unwrap_err()
            .code(),
        "report_per_mille_out_of_bounds"
    );

    let part = partition_items(items, 20270101, CANONICAL_PRIVATE_REPORT_PER_MILLE, |(id, fam, p)| {
        Entry::new(id, fam, p)
    })
    .unwrap();

    assert_eq!(part.public_select.len() + part.private_report.len(), 200);
    assert_eq!(part.total_families, 100);
    assert_eq!(
        part.public_select_families + part.private_report_families,
        part.total_families
    );
    // Every family has 2 items and stays strictly on one side -> counts are even and disjoint.
    assert_eq!(part.public_select.len(), part.public_select_families * 2);
    assert_eq!(part.private_report.len(), part.private_report_families * 2);

    let sel_fams: BTreeSet<&str> = part.select_entries.iter().map(|e| e.family.as_str()).collect();
    let rep_fams: BTreeSet<&str> = part.report_entries.iter().map(|e| e.family.as_str()).collect();
    assert!(sel_fams.is_disjoint(&rep_fams), "no family may cross Select and Report");

    // With 100 families at 650/1000, realized private share sits strictly inside [55%, 75%].
    let family_share = part.private_report_families as f64 / part.total_families as f64;
    let item_share = part.private_report.len() as f64 / 200.0;
    assert!(
        (0.55..=0.75).contains(&family_share),
        "expected realized family share in [0.55, 0.75], got {family_share}"
    );
    assert!(
        (0.55..=0.75).contains(&item_share),
        "expected realized item share in [0.55, 0.75], got {item_share}"
    );
}

#[test]
fn sealed_fingerprint_manifest_contains_zero_plaintext_and_exact_hashes() {
    use super::split::{
        build_sealed_fingerprints, normalise, sha256_hex, Entry, CANONICAL_PRIVATE_REPORT_PER_MILLE,
        SEALED_FINGERPRINT_SCHEMA,
    };

    let select_entries = vec![Entry::new(
        "pub-001",
        "fam-pub-1",
        "Compute the Fourier transform of a square wave signal",
    )];
    let secret_prompt_1 = "Secret Quantum Derivation 42 for Lattice Hamiltonian";
    let secret_prompt_2 = "Confidential Catalysis Rate 9001 at Ambient Pressure";
    // A 2-word prompt must enter `private_prompt_sha256s` but add ZERO entries to `private_trigram_sha256s`.
    let secret_short_prompt = "Short Formula";
    let report_entries = vec![
        Entry::new("priv-secret-id-001", "fam-priv-1", secret_prompt_1),
        Entry::new("priv-secret-id-002", "fam-priv-2", secret_prompt_2),
        Entry::new("priv-secret-id-003", "fam-priv-3", secret_short_prompt),
    ];

    let manifest = build_sealed_fingerprints(
        "sei-blind-panel-v1",
        20270101,
        CANONICAL_PRIVATE_REPORT_PER_MILLE,
        &select_entries,
        &report_entries,
        Some(b"public-bytes"),
        Some(b"private-bytes"),
    )
    .unwrap();

    assert_eq!(manifest.schema_version, SEALED_FINGERPRINT_SCHEMA);
    assert_eq!(manifest.index_name, "sei-blind-panel-v1");
    assert_eq!(manifest.split_seed, 20270101);
    assert_eq!(manifest.report_per_mille, 650);
    assert_eq!(manifest.total_items, 4);
    assert_eq!(manifest.public_select_items, 1);
    assert_eq!(manifest.private_report_items, 3);
    assert!((manifest.private_report_share_pct - 75.0).abs() < 1e-9);
    assert_eq!(manifest.total_families, 4);
    assert_eq!(manifest.public_select_families, 1);
    assert_eq!(manifest.private_report_families, 3);
    assert_eq!(manifest.public_select_sha256, sha256_hex(b"public-bytes"));
    assert_eq!(manifest.private_report_sha256, sha256_hex(b"private-bytes"));

    // Exact normalised prompt SHA-256 digests (sorted, deduped).
    let norm1 = normalise(secret_prompt_1);
    let norm2 = normalise(secret_prompt_2);
    let norm3 = normalise(secret_short_prompt);
    assert_eq!(norm1, "secret quantum derivation # for lattice hamiltonian");
    assert_eq!(norm2, "confidential catalysis rate # at ambient pressure");
    assert_eq!(norm3, "short formula");
    let mut expected_prompts = vec![
        sha256_hex(norm1.as_bytes()),
        sha256_hex(norm2.as_bytes()),
        sha256_hex(norm3.as_bytes()),
    ];
    expected_prompts.sort();
    assert_eq!(manifest.private_prompt_sha256s, expected_prompts);

    // Exact 3-word trigram SHA-256 digests (sorted, deduped); 2-word prompt adds ZERO trigrams.
    let expected_trigrams: std::collections::BTreeSet<String> = [
        "secret quantum derivation",
        "quantum derivation #",
        "derivation # for",
        "# for lattice",
        "for lattice hamiltonian",
        "confidential catalysis rate",
        "catalysis rate #",
        "rate # at",
        "# at ambient",
        "at ambient pressure",
    ]
    .into_iter()
    .map(|g| sha256_hex(g.as_bytes()))
    .collect();
    let expected_trigrams_vec: Vec<String> = expected_trigrams.into_iter().collect();
    assert_eq!(manifest.private_trigram_sha256s, expected_trigrams_vec);
    assert!(
        !manifest
            .private_trigram_sha256s
            .contains(&sha256_hex(b"short formula")),
        "<3-word prompt must not appear in private_trigram_sha256s"
    );

    // Exact private item_id SHA-256 digests (sorted, deduped).
    let mut expected_ids = vec![
        sha256_hex(b"priv-secret-id-001"),
        sha256_hex(b"priv-secret-id-002"),
        sha256_hex(b"priv-secret-id-003"),
    ];
    expected_ids.sort();
    assert_eq!(manifest.private_item_ids_sha256, expected_ids);

    // Serialized manifest must contain ZERO plaintext private prompts or private item IDs.
    let serialized = serde_json::to_string_pretty(&manifest).unwrap();
    for forbidden in [
        "Secret Quantum",
        "secret quantum",
        "Hamiltonian",
        "hamiltonian",
        "Confidential Catalysis",
        "catalysis",
        "Short Formula",
        "short formula",
        "priv-secret-id-001",
        "priv-secret-id-002",
        "priv-secret-id-003",
        "fam-priv-1",
        "fam-priv-2",
        "fam-priv-3",
    ] {
        assert!(
            !serialized.contains(forbidden),
            "manifest leaked private substring `{forbidden}`: {serialized}"
        );
    }

    // Roundtrip serde equality.
    let roundtrip: super::split::SealedFingerprintManifest =
        serde_json::from_str(&serialized).unwrap();
    assert_eq!(roundtrip, manifest);
}

#[tokio::test]
async fn cli_split_end_to_end_jsonl_and_rsi_task_json_and_fail_closed() {
    use std::collections::BTreeSet;
    use super::cli::{execute_split, run_argv};
    use super::split::{sha256_hex, SealedFingerprintManifest, SEALED_FINGERPRINT_SCHEMA};

    let tmp = tempfile::tempdir().unwrap();

    // 1) End-to-end JSONL panel split (mirrors sei_blind_panel_v1.jsonl with mixed field names).
    let jsonl_in = tmp.path().join("sei_blind_panel_v1.jsonl");
    let jsonl_pub = tmp.path().join("out/sei_public.jsonl");
    let jsonl_priv = tmp.path().join("out/sei_private.jsonl");
    let jsonl_fp = tmp.path().join("out/sei_fingerprints.json");

    let domains = [
        "electrochemistry", "photonics", "tribology", "geodesy", "mycology",
        "acoustics", "hydrology", "metallurgy", "rheology", "spectroscopy",
        "aerodynamics", "cryogenics", "seismology", "crystallography", "thermodynamics",
        "magnetics", "optics", "kinetics", "fluidics", "polymerics",
    ];
    let mut lines = Vec::new();
    for (i, dom) in domains.iter().enumerate() {
        // Alternate `item_id`/`family_id`/`prompt` and `id`/`family`/`question` schemas.
        for twin in 0..2 {
            let line = if i % 2 == 0 {
                serde_json::json!({
                    "item_id": format!("sei-{i:02}-{twin}"),
                    "family_id": format!("sei-fam-{i:02}"),
                    "prompt": format!("Analyze {dom} equilibrium constant for trial {twin} at kelvin 300"),
                    "rubric": format!("expected-{dom}-{twin}")
                })
            } else {
                serde_json::json!({
                    "id": format!("sei-{i:02}-{twin}"),
                    "family": format!("sei-fam-{i:02}"),
                    "question": format!("Measure {dom} relaxation decay for specimen {twin} at bar 5"),
                    "rubric": format!("expected-{dom}-{twin}")
                })
            };
            lines.push(serde_json::to_string(&line).unwrap());
        }
    }
    std::fs::write(&jsonl_in, format!("{}\n", lines.join("\n"))).unwrap();

    // Invoke via full CLI argv parser (`gen rsi split ...`).
    run_argv(
        &[
            "split".into(),
            "--in".into(),
            jsonl_in.display().to_string(),
            "--out-public".into(),
            jsonl_pub.display().to_string(),
            "--out-private".into(),
            jsonl_priv.display().to_string(),
            "--out-fingerprints".into(),
            jsonl_fp.display().to_string(),
            "--index-name".into(),
            "sei-blind-panel-v1".into(),
            "--seed".into(),
            "20270101".into(),
            "--report-per-mille".into(),
            "650".into(),
        ],
        tmp.path(),
    )
    .await
    .unwrap();

    let pub_bytes = std::fs::read(&jsonl_pub).unwrap();
    let priv_bytes = std::fs::read(&jsonl_priv).unwrap();
    let fp_raw = std::fs::read_to_string(&jsonl_fp).unwrap();
    let fp: SealedFingerprintManifest = serde_json::from_str(&fp_raw).unwrap();

    assert_eq!(fp.schema_version, SEALED_FINGERPRINT_SCHEMA);
    assert_eq!(fp.index_name, "sei-blind-panel-v1");
    assert_eq!(fp.total_items, 40);
    assert_eq!(fp.public_select_items + fp.private_report_items, 40);
    assert_eq!(fp.total_families, 20);
    assert_eq!(fp.public_select_families + fp.private_report_families, 20);
    assert_eq!(fp.public_select_sha256, sha256_hex(&pub_bytes));
    assert_eq!(fp.private_report_sha256, sha256_hex(&priv_bytes));

    let pub_objs: Vec<serde_json::Value> = std::str::from_utf8(&pub_bytes)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let priv_objs: Vec<serde_json::Value> = std::str::from_utf8(&priv_bytes)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(pub_objs.len(), fp.public_select_items);
    assert_eq!(priv_objs.len(), fp.private_report_items);
    assert!(pub_objs.iter().all(|o| o["split"] == "select" && o["sealed"] == false && o["rubric"].is_string()));
    assert!(priv_objs.iter().all(|o| o["split"] == "report" && o["sealed"] == true && o["rubric"].is_string()));

    // Verify no private prompt word or rubric leaks into fingerprint manifest.
    let priv_fams: BTreeSet<String> = priv_objs
        .iter()
        .map(|o| {
            o.get("family_id")
                .or_else(|| o.get("family"))
                .unwrap()
                .as_str()
                .unwrap()
                .to_string()
        })
        .collect();
    let pub_fams: BTreeSet<String> = pub_objs
        .iter()
        .map(|o| {
            o.get("family_id")
                .or_else(|| o.get("family"))
                .unwrap()
                .as_str()
                .unwrap()
                .to_string()
        })
        .collect();
    assert!(priv_fams.is_disjoint(&pub_fams));
    for o in &priv_objs {
        let p = o.get("prompt").or_else(|| o.get("question")).unwrap().as_str().unwrap();
        assert!(!fp_raw.contains(p), "private prompt leaked into fingerprint manifest");
    }

    // 2) End-to-end JSON Vec<RsiTask> split.
    let rsi_in = tmp.path().join("rsi_tasks.json");
    let rsi_pub = tmp.path().join("out/rsi_public.json");
    let rsi_priv = tmp.path().join("out/rsi_private.json");
    let rsi_fp = tmp.path().join("out/rsi_fingerprints.json");

    let mut rsi_tasks = Vec::new();
    for (i, dom) in domains.iter().enumerate() {
        let track = RsiTrack::ALL[i % RsiTrack::ALL.len()];
        rsi_tasks.push(task(
            &format!("rsi-item-{i:02}"),
            &format!("rsi-fam-{i:02}"),
            &format!("Implement a deterministic {dom} solver for benchmark case {i}"),
            track,
            Split::Report,
        ));
    }
    std::fs::write(&rsi_in, serde_json::to_string_pretty(&rsi_tasks).unwrap()).unwrap();

    let rsi_manifest = execute_split(
        &rsi_in,
        &rsi_pub,
        &rsi_priv,
        &rsi_fp,
        None,
        20270101,
        650,
    )
    .unwrap();
    assert_eq!(rsi_manifest.index_name, "rsi_tasks");
    assert_eq!(rsi_manifest.total_items, 20);
    let parsed_pub: Vec<RsiTask> =
        serde_json::from_str(&std::fs::read_to_string(&rsi_pub).unwrap()).unwrap();
    let parsed_priv: Vec<RsiTask> =
        serde_json::from_str(&std::fs::read_to_string(&rsi_priv).unwrap()).unwrap();
    assert_eq!(parsed_pub.len(), rsi_manifest.public_select_items);
    assert_eq!(parsed_priv.len(), rsi_manifest.private_report_items);
    assert!(parsed_pub.iter().all(|t| t.split == Split::Select && !t.sealed));
    assert!(parsed_priv.iter().all(|t| t.split == Split::Report && t.sealed));

    // 3) Fail-closed checks: out-of-range report_per_mille (599, 701) and cross-family prompt leak write NO files.
    let bad_pub = tmp.path().join("bad/pub.json");
    let bad_priv = tmp.path().join("bad/priv.json");
    let bad_fp = tmp.path().join("bad/fp.json");
    assert!(execute_split(&rsi_in, &bad_pub, &bad_priv, &bad_fp, None, 20270101, 599).is_err());
    assert!(execute_split(&rsi_in, &bad_pub, &bad_priv, &bad_fp, None, 20270101, 701).is_err());
    assert!(!bad_pub.exists() && !bad_priv.exists() && !bad_fp.exists());

    // Cross-family exact prompt leak between a Select family and a Report family -> refused fail-closed.
    let leaky_in = tmp.path().join("leaky.jsonl");
    let pub_fam = pub_fams.iter().next().unwrap();
    let priv_fam = priv_fams.iter().next().unwrap();
    let leaky_lines = [
        serde_json::json!({
            "item_id": "leak-a",
            "family_id": pub_fam,
            "prompt": "Compute the exact determinant of matrix 12"
        }),
        serde_json::json!({
            "item_id": "leak-b",
            "family_id": priv_fam,
            "prompt": "compute the exact determinant of matrix 99"
        }),
    ];
    std::fs::write(
        &leaky_in,
        format!("{}\n{}\n", leaky_lines[0], leaky_lines[1]),
    )
    .unwrap();
    let err = format!(
        "{:#}",
        execute_split(&leaky_in, &bad_pub, &bad_priv, &bad_fp, None, 20270101, 650).unwrap_err()
    );
    assert!(
        err.contains("repeats a select-side prompt"),
        "unexpected error: {err}"
    );
    assert!(!bad_pub.exists() && !bad_priv.exists() && !bad_fp.exists());

    // Missing family_id/family in JSONL -> refused fail-closed, no files written.
    let no_fam_in = tmp.path().join("no_family.jsonl");
    std::fs::write(
        &no_fam_in,
        format!(
            "{}\n",
            serde_json::json!({"item_id": "x1", "prompt": "Explain orbital precession"})
        ),
    )
    .unwrap();
    let no_fam_err = format!(
        "{:#}",
        execute_split(&no_fam_in, &bad_pub, &bad_priv, &bad_fp, None, 20270101, 650).unwrap_err()
    );
    assert!(
        no_fam_err.contains("names no family"),
        "unexpected error: {no_fam_err}"
    );
    assert!(!bad_pub.exists() && !bad_priv.exists() && !bad_fp.exists());
}

#[test]
fn split_rejects_realized_share_out_of_bounds_and_empty_id_or_prompt() {
    use super::cli::execute_split;
    use super::split::{
        assign_family, build_sealed_fingerprints, partition_items, Entry, Refused,
        CANONICAL_PRIVATE_REPORT_PER_MILLE,
    };

    // 1) Realized share < 55% (1 public + 1 private = 50%) rejected fail-closed.
    let sel_1 = vec![Entry::new("s1", "fs1", "Evaluate beta decay energy spectrum")];
    let rep_1 = vec![Entry::new("r1", "fr1", "Compute supernova shockwave velocity")];
    assert_eq!(
        build_sealed_fingerprints("tiny", 20270101, 650, &sel_1, &rep_1, None, None).unwrap_err(),
        Refused::RealizedShareOutOfBounds {
            axis: "items",
            private_count: 1,
            total_count: 2,
            min_pct: 55,
            max_pct: 75,
        }
    );

    // 2) Family share OK (2/3 = 66.7%), but item share skewed to 8/9 = 88.9% (> 75%) -> rejected on "items".
    let sel_skew_items = vec![Entry::new("s1", "fs1", "Calibrate interferometer mirror spacing")];
    let rep_skew_items = vec![
        Entry::new("r1", "fr1", "Measure basalt density under uniaxial stress"),
        Entry::new("r2", "fr1", "Determine feldspar cleavage angle in granite"),
        Entry::new("r3", "fr1", "Estimate olivine melting point in mantle"),
        Entry::new("r4", "fr1", "Analyze quartz piezoelectric resonance frequency"),
        Entry::new("r5", "fr2", "Compute cobalt oxidation state in spinel"),
        Entry::new("r6", "fr2", "Derive tungsten carbide lattice constant"),
        Entry::new("r7", "fr2", "Simulate vanadium flow battery voltage curve"),
        Entry::new("r8", "fr2", "Calculate rhodium catalyst turnover frequency"),
    ];
    assert_eq!(
        build_sealed_fingerprints("skew-items", 20270101, 650, &sel_skew_items, &rep_skew_items, None, None)
            .unwrap_err(),
        Refused::RealizedShareOutOfBounds {
            axis: "items",
            private_count: 8,
            total_count: 9,
            min_pct: 55,
            max_pct: 75,
        }
    );

    // 3) Item share OK (4/6 = 66.7%), but family share skewed to 4/5 = 80.0% (> 75%) -> rejected on "families".
    let sel_skew_fams = vec![
        Entry::new("s1", "fs1", "Parse ASN.1 certificate subject extensions"),
        Entry::new("s2", "fs1", "Decode CBOR deterministic map encoding"),
    ];
    let rep_skew_fams = vec![
        Entry::new("r1", "fr1", "Verify elliptic curve point compression"),
        Entry::new("r2", "fr2", "Construct Merkle inclusion proof witness"),
        Entry::new("r3", "fr3", "Benchmark radix tree prefix lookup"),
        Entry::new("r4", "fr4", "Minimize finite automaton state count"),
    ];
    assert_eq!(
        build_sealed_fingerprints("skew-fams", 20270101, 650, &sel_skew_fams, &rep_skew_fams, None, None)
            .unwrap_err(),
        Refused::RealizedShareOutOfBounds {
            axis: "families",
            private_count: 4,
            total_count: 5,
            min_pct: 55,
            max_pct: 75,
        }
    );

    // 4) Skewed panel via `execute_split` (1 select family + 1 report family = 50% share) writes ZERO files.
    let tmp = tempfile::tempdir().unwrap();
    let sel_fam = (0..1000)
        .map(|i| format!("probe-fam-{i}"))
        .find(|f| assign_family(f, 20270101, 650) == Split::Select)
        .unwrap();
    let rep_fam = (0..1000)
        .map(|i| format!("probe-fam-{i}"))
        .find(|f| assign_family(f, 20270101, 650) == Split::Report)
        .unwrap();
    let skewed_in = tmp.path().join("skewed.jsonl");
    let out_pub = tmp.path().join("out/pub.jsonl");
    let out_priv = tmp.path().join("out/priv.jsonl");
    let out_fp = tmp.path().join("out/fp.json");
    std::fs::write(
        &skewed_in,
        format!(
            "{}\n{}\n",
            serde_json::json!({"item_id": "a1", "family_id": sel_fam, "prompt": "Analyze helium superfluid vortex core"}),
            serde_json::json!({"item_id": "b1", "family_id": rep_fam, "prompt": "Model neutron star crust conductivity"}),
        ),
    )
    .unwrap();
    let skewed_err = format!(
        "{:#}",
        execute_split(&skewed_in, &out_pub, &out_priv, &out_fp, None, 20270101, 650).unwrap_err()
    );
    assert!(
        skewed_err.contains("realized private"),
        "expected realized share error, got: {skewed_err}"
    );
    assert!(!out_pub.exists() && !out_priv.exists() && !out_fp.exists());

    // 5) Empty/whitespace `item_id` and `prompt` rejected in `partition_items` and `Vec<RsiTask>` CLI path.
    let empty_id_items = vec![("   ".to_string(), rep_fam.clone(), "Valid prompt text".to_string())];
    assert_eq!(
        partition_items(empty_id_items, 20270101, CANONICAL_PRIVATE_REPORT_PER_MILLE, |(id, f, p)| {
            Entry::new(id, f, p)
        })
        .unwrap_err(),
        Refused::MissingId
    );
    let empty_prompt_items = vec![("item-empty".to_string(), rep_fam.clone(), "  \t\n ".to_string())];
    assert_eq!(
        partition_items(empty_prompt_items, 20270101, CANONICAL_PRIVATE_REPORT_PER_MILLE, |(id, f, p)| {
            Entry::new(id, f, p)
        })
        .unwrap_err(),
        Refused::EmptyPrompt("item-empty".to_string())
    );

    // Reject empty/whitespace item_id and prompt on Vec<RsiTask> via execute_split, writing zero files.
    let bad_id_tasks = vec![
        task("  ", &sel_fam, "Implement bounded ring buffer", RsiTrack::RsiCode, Split::Report),
        task("ok-1", &rep_fam, "Design lock-free work stealing deque", RsiTrack::RsiCode, Split::Report),
    ];
    let bad_id_in = tmp.path().join("bad_id_tasks.json");
    std::fs::write(&bad_id_in, serde_json::to_string_pretty(&bad_id_tasks).unwrap()).unwrap();
    let bad_id_err = format!(
        "{:#}",
        execute_split(&bad_id_in, &out_pub, &out_priv, &out_fp, None, 20270101, 650).unwrap_err()
    );
    assert!(bad_id_err.contains("empty or whitespace-only item_id"), "{bad_id_err}");
    assert!(!out_pub.exists() && !out_priv.exists() && !out_fp.exists());

    let bad_prompt_tasks = vec![
        task("ok-0", &sel_fam, " \n\t ", RsiTrack::RsiCode, Split::Report),
        task("ok-1", &rep_fam, "Design lock-free work stealing deque", RsiTrack::RsiCode, Split::Report),
    ];
    let bad_prompt_in = tmp.path().join("bad_prompt_tasks.json");
    std::fs::write(&bad_prompt_in, serde_json::to_string_pretty(&bad_prompt_tasks).unwrap()).unwrap();
    let bad_prompt_err = format!(
        "{:#}",
        execute_split(&bad_prompt_in, &out_pub, &out_priv, &out_fp, None, 20270101, 650).unwrap_err()
    );
    assert!(bad_prompt_err.contains("empty or whitespace-only prompt"), "{bad_prompt_err}");
    assert!(!out_pub.exists() && !out_priv.exists() && !out_fp.exists());
}

#[test]
fn cli_split_rejects_path_collisions_and_writes_atomically() {
    use super::cli::execute_split;

    let tmp = tempfile::tempdir().unwrap();
    let domains = [
        "electrochemistry", "photonics", "tribology", "geodesy", "mycology",
        "acoustics", "hydrology", "metallurgy", "rheology", "spectroscopy",
        "aerodynamics", "cryogenics", "seismology", "crystallography", "thermodynamics",
        "magnetics", "optics", "kinetics", "fluidics", "polymerics",
    ];
    let input_path = tmp.path().join("panel.jsonl");
    let mut lines = Vec::new();
    for (i, dom) in domains.iter().enumerate() {
        lines.push(
            serde_json::json!({
                "item_id": format!("p-{i:02}"),
                "family_id": format!("pfam-{i:02}"),
                "prompt": format!("Derive canonical {dom} scaling law for regime {i}")
            })
            .to_string(),
        );
    }
    let original_input = format!("{}\n", lines.join("\n"));
    std::fs::write(&input_path, &original_input).unwrap();

    let out_dir = tmp.path().join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let sentinel = "EXISTING-DO-NOT-CLOBBER\n";
    let existing_pub = out_dir.join("pub.jsonl");
    std::fs::write(&existing_pub, sentinel).unwrap();
    let out_priv = out_dir.join("priv.jsonl");
    let out_fp = out_dir.join("fp.json");

    // 1) --out-public == --out-private (even through non-normalized `..` path) fails closed without touching files.
    let same_via_dotdot = out_dir.join("../out/pub.jsonl");
    let err_pub_priv = execute_split(
        &input_path,
        &existing_pub,
        &same_via_dotdot,
        &out_fp,
        None,
        20270101,
        650,
    )
    .unwrap_err()
    .to_string();
    assert!(err_pub_priv.contains("resolve to the same path"), "{err_pub_priv}");
    assert_eq!(std::fs::read_to_string(&existing_pub).unwrap(), sentinel);
    assert!(!out_fp.exists());

    // 2) --out-private == --in fails closed without modifying --in or --out-public.
    let err_priv_in = execute_split(
        &input_path,
        &existing_pub,
        &input_path,
        &out_fp,
        None,
        20270101,
        650,
    )
    .unwrap_err()
    .to_string();
    assert!(err_priv_in.contains("resolve to the same path"), "{err_priv_in}");
    assert_eq!(std::fs::read_to_string(&input_path).unwrap(), original_input);
    assert_eq!(std::fs::read_to_string(&existing_pub).unwrap(), sentinel);
    assert!(!out_fp.exists());

    // 3) Symlink pointing to --in also fails closed without clobbering --in.
    #[cfg(unix)]
    {
        let symlink_to_in = out_dir.join("alias_in.jsonl");
        std::os::unix::fs::symlink(&input_path, &symlink_to_in).unwrap();
        let err_sym = execute_split(
            &input_path,
            &existing_pub,
            &symlink_to_in,
            &out_fp,
            None,
            20270101,
            650,
        )
        .unwrap_err()
        .to_string();
        assert!(err_sym.contains("resolve to the same path"), "{err_sym}");
        assert_eq!(std::fs::read_to_string(&input_path).unwrap(), original_input);
        std::fs::remove_file(&symlink_to_in).unwrap();
    }

    // 4) Distinct paths succeed atomically and leave zero leftover `.tmp.*` sibling files.
    let manifest = execute_split(
        &input_path,
        &existing_pub,
        &out_priv,
        &out_fp,
        Some("atomic-panel"),
        20270101,
        650,
    )
    .unwrap();
    assert_eq!(manifest.total_items, 20);
    let leftover_tmps: Vec<String> = std::fs::read_dir(&out_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| name.contains(".tmp."))
        .collect();
    assert!(leftover_tmps.is_empty(), "found leftover temp files: {leftover_tmps:?}");
}

fn sei_v1_panel_items() -> Vec<(String, String, String, String)> {
    // 5 domains x (4, 6, 5, 6, 4) = 25 families, 2 twins each = 50 items.
    let spec: [(&str, usize); 5] = [
        ("astrophysics", 4),
        ("biochemistry", 6),
        ("condensed_matter", 5),
        ("earth_sciences", 6),
        ("quantum_chemistry", 4),
    ];
    let topics = [
        "spectroscopy", "calorimetry", "interferometry", "diffraction", "chromatography",
        "magnetometry", "rheology", "tribology", "photometry", "voltammetry",
        "thermometry", "seismometry", "gravimetry", "ellipsometry", "polarimetry",
        "fluorometry", "conductometry", "osmometry", "viscometry", "manometry",
        "dilatometry", "nephelometry", "radiometry", "densitometry", "barometry",
    ];
    let mut items = Vec::new();
    let mut fam_seq = 0usize;
    for (domain, n_fams) in spec {
        for f in 0..n_fams {
            let fam_id = format!("sei-{domain}-fam-{f:02}");
            let topic = topics[fam_seq];
            for twin in 0..2usize {
                let item_id = format!("sei-{domain}-{f:02}-{twin}");
                let variant = if twin == 0 { "isothermal" } else { "adiabatic" };
                let prompt = format!(
                    "Evaluate {domain} {topic} observable under {variant} equilibrium for family {fam_seq} trial {twin}"
                );
                items.push((item_id, fam_id.clone(), domain.to_string(), prompt));
            }
            fam_seq += 1;
        }
    }
    assert_eq!(fam_seq, 25);
    assert_eq!(items.len(), 50);
    items
}

#[test]
fn stratified_sei_v1_panel_guarantees_balanced_domain_coverage_and_fingerprints() {
    use std::collections::BTreeSet;
    use super::cli::execute_split;
    use super::split::{
        partition_items_stratified, sha256_hex, Entry, SealedFingerprintManifest,
        CANONICAL_PRIVATE_REPORT_PER_MILLE, SEALED_FINGERPRINT_SCHEMA,
    };

    let items = sei_v1_panel_items();
    let part = partition_items_stratified(
        items.clone(),
        20270101,
        CANONICAL_PRIVATE_REPORT_PER_MILLE,
        |(id, fam, dom, prompt)| (Entry::new(id, fam, prompt), Some(dom.clone())),
    )
    .unwrap();

    assert_eq!(part.total_families, 25);
    assert_eq!(part.public_select.len() + part.private_report.len(), 50);
    assert_eq!(part.strata.len(), 5);

    // Every domain must have >= 1 public family AND >= 3 private families.
    // Specifically for (4, 6, 5, 6, 4) at 650/1000:
    //   n=4 -> 1 pub / 3 priv; n=6 -> 2 pub / 4 priv; n=5 -> 2 pub / 3 priv.
    let expected_counts: [(&str, usize, usize); 5] = [
        ("astrophysics", 1, 3),
        ("biochemistry", 2, 4),
        ("condensed_matter", 2, 3),
        ("earth_sciences", 2, 4),
        ("quantum_chemistry", 1, 3),
    ];
    for (dom, exp_pub, exp_priv) in expected_counts {
        let counts = part.strata.get(dom).expect("domain missing from strata");
        assert!(
            counts.public_select_families >= 1,
            "domain {dom} had 0 public families: {counts:?}"
        );
        assert!(
            counts.private_report_families >= 3,
            "domain {dom} had <3 private families: {counts:?}"
        );
        assert_eq!(counts.public_select_families, exp_pub, "domain {dom}");
        assert_eq!(counts.private_report_families, exp_priv, "domain {dom}");
        assert_eq!(counts.total_families, exp_pub + exp_priv, "domain {dom}");
        assert_eq!(counts.public_select_items, exp_pub * 2, "domain {dom}");
        assert_eq!(counts.private_report_items, exp_priv * 2, "domain {dom}");
        assert_eq!(counts.total_items, (exp_pub + exp_priv) * 2, "domain {dom}");
    }

    // Zero cross-split family overlap.
    let pub_fams: BTreeSet<&str> = part.select_entries.iter().map(|e| e.family.as_str()).collect();
    let priv_fams: BTreeSet<&str> = part.report_entries.iter().map(|e| e.family.as_str()).collect();
    assert!(pub_fams.is_disjoint(&priv_fams));
    assert_eq!(pub_fams.len(), 8);
    assert_eq!(priv_fams.len(), 17);

    // Realized share strictly inside [60%, 70%] on both families and items (17/25 = 68.0%).
    let fam_share_pct = (part.private_report_families as f64 * 100.0) / (part.total_families as f64);
    let item_share_pct = (part.private_report.len() as f64 * 100.0) / 50.0;
    assert!(
        (60.0..=70.0).contains(&fam_share_pct),
        "family share {fam_share_pct:.2}% outside [60%, 70%]"
    );
    assert!(
        (60.0..=70.0).contains(&item_share_pct),
        "item share {item_share_pct:.2}% outside [60%, 70%]"
    );

    // End-to-end JSONL via execute_split exercising sei_domain / domain / track / category fallback.
    let tmp = tempfile::tempdir().unwrap();
    let in_path = tmp.path().join("sei_v1.jsonl");
    let out_pub = tmp.path().join("out/sei_pub.jsonl");
    let out_priv = tmp.path().join("out/sei_priv.jsonl");
    let out_fp = tmp.path().join("out/sei_fp.json");

    let mut lines = Vec::with_capacity(items.len());
    for (idx, (id, fam, dom, prompt)) in items.iter().enumerate() {
        let obj = match idx % 4 {
            0 => serde_json::json!({
                "item_id": id,
                "sei_family_id": fam,
                "sei_domain": dom,
                "prompt": prompt
            }),
            1 => serde_json::json!({
                "item_id": id,
                "family_id": fam,
                "sei_domain": "   ",
                "domain": dom,
                "prompt": prompt
            }),
            2 => serde_json::json!({
                "id": id,
                "family": fam,
                "track": dom,
                "question": prompt
            }),
            _ => serde_json::json!({
                "id": id,
                "family": fam,
                "category": dom,
                "problem": prompt
            }),
        };
        lines.push(obj.to_string());
    }
    std::fs::write(&in_path, format!("{}\n", lines.join("\n"))).unwrap();

    let manifest = execute_split(
        &in_path,
        &out_pub,
        &out_priv,
        &out_fp,
        Some("sei-v1.0"),
        20270101,
        CANONICAL_PRIVATE_REPORT_PER_MILLE,
    )
    .unwrap();

    assert_eq!(manifest.schema_version, SEALED_FINGERPRINT_SCHEMA);
    assert_eq!(manifest.total_items, 50);
    assert_eq!(manifest.total_families, 25);
    assert_eq!(manifest.public_select_families, 8);
    assert_eq!(manifest.private_report_families, 17);
    assert_eq!(manifest.strata, part.strata);

    let pub_bytes = std::fs::read(&out_pub).unwrap();
    let priv_bytes = std::fs::read(&out_priv).unwrap();
    let fp_raw = std::fs::read_to_string(&out_fp).unwrap();
    let fp_disk: SealedFingerprintManifest = serde_json::from_str(&fp_raw).unwrap();
    assert_eq!(fp_disk, manifest);
    assert_eq!(fp_disk.public_select_sha256, sha256_hex(&pub_bytes));
    assert_eq!(fp_disk.private_report_sha256, sha256_hex(&priv_bytes));
    assert!(fp_disk.private_prompt_sha256s.iter().all(|h| h.len() == 64));
    assert!(fp_disk.private_trigram_sha256s.iter().all(|h| h.len() == 64));
    assert!(fp_disk.private_item_ids_sha256.iter().all(|h| h.len() == 64));
    // Zero plaintext private prompts, private item IDs, or private family IDs in manifest JSON.
    for entry in &part.report_entries {
        assert!(!fp_raw.contains(&entry.id), "private item id leaked: {}", entry.id);
        assert!(!fp_raw.contains(&entry.family), "private family leaked: {}", entry.family);
    }
    for (_, _, _, prompt) in &part.private_report {
        assert!(!fp_raw.contains(prompt.as_str()), "private prompt leaked");
    }

    // Also verify Vec<RsiTask> stratification across all 6 canonical RsiTrack values.
    let rsi_in = tmp.path().join("rsi_6tracks.json");
    let rsi_pub = tmp.path().join("out/rsi_6tracks_pub.json");
    let rsi_priv = tmp.path().join("out/rsi_6tracks_priv.json");
    let rsi_fp = tmp.path().join("out/rsi_6tracks_fp.json");
    let mut rsi_tasks = Vec::new();
    for (ti, &track) in RsiTrack::ALL.iter().enumerate() {
        for f in 0..4usize {
            rsi_tasks.push(task(
                &format!("t-{ti}-{f}"),
                &format!("tfam-{ti}-{f}"),
                &format!(
                    "Solve {} benchmark problem {} with deterministic verification step {}",
                    track.as_str(),
                    ["alpha", "beta", "gamma", "delta"][f],
                    ["north", "south", "east", "west", "zenith", "nadir"][ti]
                ),
                track,
                Split::Report,
            ));
        }
    }
    std::fs::write(&rsi_in, serde_json::to_string_pretty(&rsi_tasks).unwrap()).unwrap();
    let rsi_manifest =
        execute_split(&rsi_in, &rsi_pub, &rsi_priv, &rsi_fp, None, 20270101, 650).unwrap();
    assert_eq!(rsi_manifest.strata.len(), 6);
    for track in RsiTrack::ALL {
        let counts = rsi_manifest
            .strata
            .get(track.as_str())
            .expect("track missing from strata");
        assert_eq!(counts.public_select_families, 1);
        assert_eq!(counts.private_report_families, 3);
    }
}

#[test]
fn stratified_split_refuses_family_crossing_strata_fail_closed() {
    use super::cli::execute_split;
    use super::split::{partition_items_stratified, Entry, Refused, CANONICAL_PRIVATE_REPORT_PER_MILLE};

    // 1) Direct refusal when one family_id appears in two different named strata.
    let mut items = sei_v1_panel_items();
    // Corrupt the second twin of family 0 so it claims a different domain.
    items[1].2 = "biochemistry".to_string();
    let err = partition_items_stratified(
        items.clone(),
        20270101,
        CANONICAL_PRIVATE_REPORT_PER_MILLE,
        |(id, fam, dom, prompt)| (Entry::new(id, fam, prompt), Some(dom.clone())),
    )
    .unwrap_err();
    assert_eq!(err.code(), "family_crosses_strata");
    assert_eq!(
        err,
        Refused::FamilyCrossesStrata {
            family: "sei-astrophysics-fam-00".to_string(),
            first_stratum: "astrophysics".to_string(),
            second_stratum: "biochemistry".to_string(),
        }
    );

    // 2) Direct refusal when one family_id mixes a named stratum and None.
    let mixed = vec![
        ("m1".to_string(), "fam-mixed".to_string(), Some("physics".to_string()), "Derive wave dispersion in vacuum".to_string()),
        ("m2".to_string(), "fam-mixed".to_string(), None, "Derive group velocity in waveguide".to_string()),
    ];
    let mixed_err = partition_items_stratified(
        mixed,
        20270101,
        CANONICAL_PRIVATE_REPORT_PER_MILLE,
        |(id, fam, dom, prompt)| (Entry::new(id, fam, prompt), dom.clone()),
    )
    .unwrap_err();
    assert_eq!(mixed_err.code(), "family_crosses_strata");

    // 3) CLI execute_split refuses cross-stratum family fail-closed and writes ZERO files.
    let tmp = tempfile::tempdir().unwrap();
    let bad_in = tmp.path().join("cross_strata.jsonl");
    let out_pub = tmp.path().join("out/pub.jsonl");
    let out_priv = tmp.path().join("out/priv.jsonl");
    let out_fp = tmp.path().join("out/fp.json");
    let lines: Vec<String> = items
        .iter()
        .map(|(id, fam, dom, prompt)| {
            serde_json::json!({
                "item_id": id,
                "family_id": fam,
                "sei_domain": dom,
                "prompt": prompt
            })
            .to_string()
        })
        .collect();
    std::fs::write(&bad_in, format!("{}\n", lines.join("\n"))).unwrap();

    let cli_err = format!(
        "{:#}",
        execute_split(&bad_in, &out_pub, &out_priv, &out_fp, None, 20270101, 650).unwrap_err()
    );
    assert!(
        cli_err.contains("appears in multiple strata"),
        "unexpected error: {cli_err}"
    );
    assert!(!out_pub.exists() && !out_priv.exists() && !out_fp.exists());
}

#[test]
fn stratified_split_is_deterministic_across_repeated_runs() {
    use super::cli::execute_split;
    use super::split::{partition_items_stratified, Entry, CANONICAL_PRIVATE_REPORT_PER_MILLE};

    let items = sei_v1_panel_items();
    let run1 = partition_items_stratified(
        items.clone(),
        20270101,
        CANONICAL_PRIVATE_REPORT_PER_MILLE,
        |(id, fam, dom, prompt)| (Entry::new(id, fam, prompt), Some(dom.clone())),
    )
    .unwrap();
    let run2 = partition_items_stratified(
        items.clone(),
        20270101,
        CANONICAL_PRIVATE_REPORT_PER_MILLE,
        |(id, fam, dom, prompt)| (Entry::new(id, fam, prompt), Some(dom.clone())),
    )
    .unwrap();
    assert_eq!(run1, run2);

    // Different seed still satisfies per-domain balance and [60%, 70%] realized share.
    let other_seed = partition_items_stratified(
        items.clone(),
        99999999,
        CANONICAL_PRIVATE_REPORT_PER_MILLE,
        |(id, fam, dom, prompt)| (Entry::new(id, fam, prompt), Some(dom.clone())),
    )
    .unwrap();
    assert_eq!(other_seed.strata, run1.strata);
    assert_ne!(
        other_seed.public_select, run1.public_select,
        "different seeds should permute family assignments within strata"
    );

    // Byte-for-byte determinism through execute_split.
    let tmp = tempfile::tempdir().unwrap();
    let in_path = tmp.path().join("det.jsonl");
    let lines: Vec<String> = items
        .iter()
        .map(|(id, fam, dom, prompt)| {
            serde_json::json!({
                "item_id": id,
                "family_id": fam,
                "sei_domain": dom,
                "prompt": prompt
            })
            .to_string()
        })
        .collect();
    std::fs::write(&in_path, format!("{}\n", lines.join("\n"))).unwrap();

    let (pub_a, priv_a, fp_a) = (
        tmp.path().join("a/pub.jsonl"),
        tmp.path().join("a/priv.jsonl"),
        tmp.path().join("a/fp.json"),
    );
    let (pub_b, priv_b, fp_b) = (
        tmp.path().join("b/pub.jsonl"),
        tmp.path().join("b/priv.jsonl"),
        tmp.path().join("b/fp.json"),
    );
    let m_a = execute_split(&in_path, &pub_a, &priv_a, &fp_a, Some("det"), 20270101, 650).unwrap();
    let m_b = execute_split(&in_path, &pub_b, &priv_b, &fp_b, Some("det"), 20270101, 650).unwrap();
    assert_eq!(m_a, m_b);
    assert_eq!(std::fs::read(&pub_a).unwrap(), std::fs::read(&pub_b).unwrap());
    assert_eq!(std::fs::read(&priv_a).unwrap(), std::fs::read(&priv_b).unwrap());
    assert_eq!(std::fs::read(&fp_a).unwrap(), std::fs::read(&fp_b).unwrap());
}

#[test]
fn unstratified_and_single_stratum_splits_preserve_backwards_compatibility() {
    use super::cli::execute_split;
    use super::split::{
        assign_family, partition_items, partition_items_stratified, Entry, Split,
        CANONICAL_PRIVATE_REPORT_PER_MILLE,
    };

    let topics = [
        "argon", "basalt", "cobalt", "diorite", "erbium", "feldspar", "gallium", "hafnium",
        "indium", "jasper", "krypton", "lithium", "mica", "neon", "osmium", "pyrite",
        "quartz", "rhodium", "silica", "talc",
    ];
    let items: Vec<(String, String, String)> = topics
        .iter()
        .enumerate()
        .map(|(i, w)| {
            (
                format!("u-{i:02}"),
                format!("ufam-{i:02}"),
                format!("Compute lattice constant for {w} crystal phase {i}"),
            )
        })
        .collect();

    // 1) No stratum: partition_items == partition_items_stratified(..., None) == assign_family.
    let p_plain = partition_items(items.clone(), 20270101, CANONICAL_PRIVATE_REPORT_PER_MILLE, |(id, f, p)| {
        Entry::new(id, f, p)
    })
    .unwrap();
    let p_none = partition_items_stratified(
        items.clone(),
        20270101,
        CANONICAL_PRIVATE_REPORT_PER_MILLE,
        |(id, f, p)| (Entry::new(id, f, p), None),
    )
    .unwrap();
    assert_eq!(p_plain, p_none);
    assert!(p_plain.strata.is_empty());
    for e in &p_plain.select_entries {
        assert_eq!(assign_family(&e.family, 20270101, 650), Split::Select);
    }
    for e in &p_plain.report_entries {
        assert_eq!(assign_family(&e.family, 20270101, 650), Split::Report);
    }

    // 2) Single non-empty stratum (< 2 strata) falls back to assign_family too.
    let p_single = partition_items_stratified(
        items.clone(),
        20270101,
        CANONICAL_PRIVATE_REPORT_PER_MILLE,
        |(id, f, p)| (Entry::new(id, f, p), Some("only_domain".to_string())),
    )
    .unwrap();
    assert_eq!(p_single.public_select, p_plain.public_select);
    assert_eq!(p_single.private_report, p_plain.private_report);
    assert_eq!(p_single.strata.len(), 1);
    assert_eq!(
        p_single.strata["only_domain"].private_report_families,
        p_plain.private_report_families
    );

    // 3) Unstratified JSONL via execute_split omits "strata" key from serialized manifest JSON.
    let tmp = tempfile::tempdir().unwrap();
    let in_path = tmp.path().join("plain.jsonl");
    let out_pub = tmp.path().join("out/pub.jsonl");
    let out_priv = tmp.path().join("out/priv.jsonl");
    let out_fp = tmp.path().join("out/fp.json");
    let lines: Vec<String> = items
        .iter()
        .map(|(id, f, p)| {
            serde_json::json!({"item_id": id, "family_id": f, "prompt": p}).to_string()
        })
        .collect();
    std::fs::write(&in_path, format!("{}\n", lines.join("\n"))).unwrap();
    let manifest = execute_split(&in_path, &out_pub, &out_priv, &out_fp, None, 20270101, 650).unwrap();
    assert!(manifest.strata.is_empty());
    let fp_raw = std::fs::read_to_string(&out_fp).unwrap();
    assert!(
        !fp_raw.contains("\"strata\""),
        "unstratified manifest should omit empty strata field: {fp_raw}"
    );
}

#[test]
fn stratified_split_refuses_mixed_stratification_and_normalizes_whitespace_keys() {
    use super::cli::execute_split;
    use super::split::{
        ensure_disjoint, partition_items_stratified, Entry, Refused,
        CANONICAL_PRIVATE_REPORT_PER_MILLE,
    };

    // 1) Mixed stratified + unstratified items across DIFFERENT families fails closed.
    let mut mixed_items: Vec<(String, String, Option<String>, String)> = sei_v1_panel_items()
        .into_iter()
        .map(|(id, fam, dom, prompt)| (id, fam, Some(dom), prompt))
        .collect();
    // Make an entire separate family unstratified (None and whitespace-only both fail closed).
    mixed_items.push((
        "unstrat-01".to_string(),
        "fam-unstrat".to_string(),
        None,
        "Compute Navier Stokes vorticity decay in cylindrical pipe flow".to_string(),
    ));
    let mixed_err = partition_items_stratified(
        mixed_items.clone(),
        20270101,
        CANONICAL_PRIVATE_REPORT_PER_MILLE,
        |(id, fam, dom, prompt)| (Entry::new(id, fam, prompt), dom.clone()),
    )
    .unwrap_err();
    assert_eq!(mixed_err.code(), "mixed_stratification");
    assert_eq!(
        mixed_err,
        Refused::MixedStratification {
            item_id: "unstrat-01".to_string()
        }
    );

    // Whitespace-only stratum on a separate family also fails closed as mixed stratification.
    let mut ws_mixed_items = mixed_items;
    ws_mixed_items.last_mut().unwrap().2 = Some("  \t ".to_string());
    let ws_mixed_err = partition_items_stratified(
        ws_mixed_items.clone(),
        20270101,
        CANONICAL_PRIVATE_REPORT_PER_MILLE,
        |(id, fam, dom, prompt)| (Entry::new(id, fam, prompt), dom.clone()),
    )
    .unwrap_err();
    assert_eq!(ws_mixed_err.code(), "mixed_stratification");
    assert_eq!(
        ws_mixed_err,
        Refused::MixedStratification {
            item_id: "unstrat-01".to_string()
        }
    );

    // CLI execute_split on mixed stratified+unstratified JSONL refuses fail-closed and writes ZERO files.
    let tmp = tempfile::tempdir().unwrap();
    let mixed_in = tmp.path().join("mixed_strata.jsonl");
    let out_pub = tmp.path().join("out/pub.jsonl");
    let out_priv = tmp.path().join("out/priv.jsonl");
    let out_fp = tmp.path().join("out/fp.json");
    let mixed_lines: Vec<String> = ws_mixed_items
        .iter()
        .map(|(id, fam, dom, prompt)| {
            let mut obj = serde_json::json!({
                "item_id": id,
                "family_id": fam,
                "prompt": prompt
            });
            if let Some(d) = dom {
                obj["sei_domain"] = serde_json::json!(d);
            }
            obj.to_string()
        })
        .collect();
    std::fs::write(&mixed_in, format!("{}\n", mixed_lines.join("\n"))).unwrap();
    let cli_mixed_err = format!(
        "{:#}",
        execute_split(&mixed_in, &out_pub, &out_priv, &out_fp, None, 20270101, 650).unwrap_err()
    );
    assert!(
        cli_mixed_err.contains("mixed stratified and unstratified"),
        "unexpected error: {cli_mixed_err}"
    );
    assert!(!out_pub.exists() && !out_priv.exists() && !out_fp.exists());

    // 2) Whitespace-padded family_id ("fam-01" vs " fam-01 ") across strata fails closed with FamilyCrossesStrata.
    let mut padded_fam_items = sei_v1_panel_items();
    padded_fam_items[1].1 = format!("  {}  ", padded_fam_items[0].1);
    padded_fam_items[1].2 = "biochemistry".to_string();
    let padded_fam_err = partition_items_stratified(
        padded_fam_items,
        20270101,
        CANONICAL_PRIVATE_REPORT_PER_MILLE,
        |(id, fam, dom, prompt)| (Entry::new(id, fam, prompt), Some(dom.clone())),
    )
    .unwrap_err();
    assert_eq!(padded_fam_err.code(), "family_crosses_strata");
    assert_eq!(
        padded_fam_err,
        Refused::FamilyCrossesStrata {
            family: "sei-astrophysics-fam-00".to_string(),
            first_stratum: "astrophysics".to_string(),
            second_stratum: "biochemistry".to_string(),
        }
    );

    // 3) Whitespace-padded item_id ("id-1" vs " id-1 ") fails closed with DuplicateId.
    let mut padded_id_items = sei_v1_panel_items();
    padded_id_items[1].0 = format!(" {} ", padded_id_items[0].0);
    let padded_id_err = partition_items_stratified(
        padded_id_items,
        20270101,
        CANONICAL_PRIVATE_REPORT_PER_MILLE,
        |(id, fam, dom, prompt)| (Entry::new(id, fam, prompt), Some(dom.clone())),
    )
    .unwrap_err();
    assert_eq!(padded_id_err.code(), "duplicate_id");
    assert_eq!(
        padded_id_err,
        Refused::DuplicateId("sei-astrophysics-00-0".to_string())
    );

    // 4) ensure_disjoint also catches whitespace-padded SharedId and SharedFamily.
    let sel_pad = vec![Entry::new(
        "id-1",
        "fam-01",
        "Compute the trace of a Hermitian matrix",
    )];
    let rep_pad_id = vec![Entry::new(
        " id-1 ",
        "fam-02",
        "Measure dielectric breakdown threshold in sapphire",
    )];
    assert_eq!(
        ensure_disjoint(&sel_pad, &rep_pad_id).unwrap_err(),
        Refused::SharedId("id-1".to_string())
    );
    let rep_pad_fam = vec![Entry::new(
        "id-2",
        " fam-01 ",
        "Measure dielectric breakdown threshold in sapphire",
    )];
    assert_eq!(
        ensure_disjoint(&sel_pad, &rep_pad_fam).unwrap_err(),
        Refused::SharedFamily("id-2".to_string())
    );

    // 5) In CLI JSONL extraction, whitespace-only `"sei_family_id": "  "` falls through to `"family_id"`,
    //    and whitespace-only `"item_id": "  "` falls through to `"id"`, with trimmed keys.
    let fallthrough_in = tmp.path().join("fallthrough.jsonl");
    let ft_pub = tmp.path().join("out/ft_pub.jsonl");
    let ft_priv = tmp.path().join("out/ft_priv.jsonl");
    let ft_fp = tmp.path().join("out/ft_fp.json");
    let ft_lines: Vec<String> = sei_v1_panel_items()
        .iter()
        .enumerate()
        .map(|(idx, (id, fam, dom, prompt))| {
            if idx % 2 == 0 {
                serde_json::json!({
                    "item_id": "   ",
                    "id": format!(" {id} "),
                    "sei_family_id": "  ",
                    "family_id": format!(" {fam} "),
                    "sei_domain": dom,
                    "prompt": prompt
                })
            } else {
                serde_json::json!({
                    "item_id": id,
                    "sei_family_id": "",
                    "family_id": "  \t ",
                    "family": fam,
                    "sei_domain": dom,
                    "prompt": prompt
                })
            }
            .to_string()
        })
        .collect();
    std::fs::write(&fallthrough_in, format!("{}\n", ft_lines.join("\n"))).unwrap();

    let ft_manifest = execute_split(
        &fallthrough_in,
        &ft_pub,
        &ft_priv,
        &ft_fp,
        Some("fallthrough-sei"),
        20270101,
        650,
    )
    .unwrap();
    assert_eq!(ft_manifest.total_items, 50);
    assert_eq!(ft_manifest.total_families, 25);
    assert_eq!(ft_manifest.public_select_families, 8);
    assert_eq!(ft_manifest.private_report_families, 17);
    assert_eq!(ft_manifest.strata.len(), 5);
}

// ---------------------------------------------------------------------------
// Fail-closed Per-Domain / Per-Track Non-Regression Gates
// ---------------------------------------------------------------------------

fn domain_report(
    run_id: &str,
    model_id: &str,
    aggregate_pct: Option<f64>,
    tracks: &[(&str, f64)],
    items: Vec<ItemOutcomeRef>,
) -> DomainScoreReport {
    DomainScoreReport {
        schema_version: Some(DOMAIN_SCORE_REPORT_SCHEMA.to_string()),
        run_id: Some(run_id.to_string()),
        model_id: Some(model_id.to_string()),
        aggregate_pct,
        tracks: tracks
            .iter()
            .map(|&(k, v)| (k.to_string(), v))
            .collect(),
        items,
    }
}

#[test]
fn non_regression_gate_fails_closed_when_aggregate_rises_but_specialist_track_regresses() {
    // Aggregate rises +4.0pp (70.0 -> 74.0), yet Engineering Design drops -6.5pp (> 2.0pp limit).
    let incumbent = domain_report(
        "inc-1",
        "zen-incumbent",
        Some(70.0),
        &[
            ("Chemistry", 70.0),
            ("Engineering Design", 70.0),
            ("Mathematics", 70.0),
            ("Software Systems", 70.0),
        ],
        Vec::new(),
    );
    let candidate = domain_report(
        "cand-1",
        "zen-candidate",
        Some(74.0),
        &[
            ("Chemistry", 78.5),          // +8.5pp
            ("Engineering Design", 63.5), // -6.5pp (REGRESSED!)
            ("Mathematics", 76.0),        // +6.0pp
            ("Software Systems", 78.0),   // +8.0pp
        ],
        Vec::new(),
    );

    let verdict = compare_reports(&incumbent, &candidate, NonRegressionGate::default());
    assert!(!verdict.passed, "aggregate gain must NEVER mask a specialist track regression");
    assert_eq!(verdict.schema_version, NON_REGRESSION_GATE_SCHEMA);
    assert_eq!(verdict.max_track_loss_pp, Some(DEFAULT_MAX_TRACK_LOSS_PP));
    assert_eq!(verdict.refusal_reason, Some(GateRefusalReason::TrackRegression));
    assert_eq!(verdict.refusal_code.as_deref(), Some("track_regression"));
    assert!((verdict.aggregate_delta_pp.unwrap() - 4.0).abs() < 1e-9);
    assert!((verdict.min_delta_pp.unwrap() - (-6.5)).abs() < 1e-9);
    assert_eq!(verdict.worst_track.as_deref(), Some("Engineering Design"));

    assert_eq!(verdict.regressed_tracks.len(), 1);
    assert_eq!(verdict.regressed_tracks[0].track, "Engineering Design");
    assert!((verdict.regressed_tracks[0].delta_pp - (-6.5)).abs() < 1e-9);
    assert!(verdict.regressed_tracks[0].regressed);
    assert_eq!(verdict.track_deltas.len(), 4);
    assert!(verdict.require_passed().is_err());

    let detail = verdict.refusal_detail.as_deref().unwrap();
    assert!(detail.contains("Engineering Design"), "{detail}");
    assert!(detail.contains("-6.50pp"), "{detail}");
}

#[test]
fn non_regression_gate_passes_when_aggregate_up_and_all_tracks_within_tolerance() {
    let incumbent = domain_report(
        "inc-2",
        "zen-incumbent",
        None,
        &[
            ("Chemistry", 70.0),
            ("Engineering Design", 70.0),
            ("Mathematics", 70.0),
            ("Software Systems", 70.0),
        ],
        Vec::new(),
    );
    // Engineering Design at exact -2.0pp boundary; all other tracks up -> aggregate +4.0pp.
    let candidate = domain_report(
        "cand-2",
        "zen-candidate",
        None,
        &[
            ("Chemistry", 76.0),          // +6.0pp
            ("Engineering Design", 68.0), // -2.0pp (exact boundary: >= -2.0pp -> PASS)
            ("Mathematics", 76.0),        // +6.0pp
            ("Software Systems", 76.0),   // +6.0pp
        ],
        Vec::new(),
    );

    let verdict = compare_reports(&incumbent, &candidate, NonRegressionGate::default());
    assert!(verdict.passed, "verdict should pass: {verdict:?}");
    assert!(verdict.refusal_reason.is_none());
    assert!(verdict.refusal_code.is_none());
    assert!(verdict.refusal_detail.is_none());
    assert!(verdict.regressed_tracks.is_empty());
    assert!(verdict.missing_tracks.is_empty());
    assert!((verdict.aggregate_delta_pp.unwrap() - 4.0).abs() < 1e-9);
    assert!((verdict.min_delta_pp.unwrap() - (-2.0)).abs() < 1e-9);
    assert_eq!(verdict.worst_track.as_deref(), Some("Engineering Design"));
    assert!(verdict.require_passed().is_ok());

    // Tightening threshold to 0.0pp fails closed on the same -2.0pp drop.
    let strict = compare_reports(&incumbent, &candidate, NonRegressionGate::new(0.0).unwrap());
    assert!(!strict.passed);
    assert_eq!(strict.refusal_reason, Some(GateRefusalReason::TrackRegression));
    assert_eq!(strict.regressed_tracks.len(), 1);
    assert_eq!(strict.regressed_tracks[0].track, "Engineering Design");

    // Stepping just past the 2.0pp boundary (-2.01pp) fails closed under default 2.0pp gate.
    let mut slightly_worse = candidate;
    slightly_worse
        .tracks
        .insert("Engineering Design".to_string(), 67.99);
    let boundary_fail = compare_reports(&incumbent, &slightly_worse, NonRegressionGate::default());
    assert!(!boundary_fail.passed);
    assert_eq!(
        boundary_fail.refusal_reason,
        Some(GateRefusalReason::TrackRegression)
    );
}

#[test]
fn non_regression_gate_fails_closed_on_missing_candidate_track_and_allows_extra_tracks() {
    let incumbent = domain_report(
        "inc-3",
        "zen-incumbent",
        None,
        &[
            ("Chemistry", 70.0),
            ("Engineering Design", 70.0),
            ("Mathematics", 70.0),
        ],
        Vec::new(),
    );
    // Candidate omits Engineering Design while boosting the other two tracks.
    let missing_cand = domain_report(
        "cand-missing",
        "zen-candidate",
        None,
        &[("Chemistry", 85.0), ("Mathematics", 85.0)],
        Vec::new(),
    );

    let verdict = compare_reports(&incumbent, &missing_cand, NonRegressionGate::default());
    assert!(!verdict.passed);
    assert_eq!(
        verdict.refusal_reason,
        Some(GateRefusalReason::MissingCandidateTracks)
    );
    assert_eq!(
        verdict.refusal_code.as_deref(),
        Some("missing_candidate_tracks")
    );
    assert_eq!(verdict.missing_tracks, vec!["Engineering Design".to_string()]);
    assert!(verdict.require_passed().is_err());

    // Candidate keeping all incumbent tracks plus adding a new track passes and records extra track.
    let extra_cand = domain_report(
        "cand-extra",
        "zen-candidate",
        None,
        &[
            ("Chemistry", 72.0),
            ("Engineering Design", 71.0),
            ("Mathematics", 73.0),
            ("Quantum Optics", 65.0),
        ],
        Vec::new(),
    );
    let extra_verdict = compare_reports(&incumbent, &extra_cand, NonRegressionGate::default());
    assert!(extra_verdict.passed);
    assert!(extra_verdict.missing_tracks.is_empty());
    assert_eq!(
        extra_verdict.extra_candidate_tracks,
        vec!["Quantum Optics".to_string()]
    );
}

#[test]
fn non_regression_gate_fails_closed_on_invalid_thresholds_and_invalid_scores() {
    let valid_inc = domain_report("inc-4", "m1", None, &[("RSI-Code", 70.0)], Vec::new());
    let valid_cand = domain_report("cand-4", "m2", None, &[("RSI-Code", 75.0)], Vec::new());

    // Invalid max_track_loss_pp values: NaN, negative, +inf, -inf -> all fail closed.
    for bad in [f64::NAN, -1.0, -0.0001, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            NonRegressionGate::new(bad).is_err(),
            "expected NonRegressionGate::new({bad}) to fail"
        );
        let v = compare_reports(
            &valid_inc,
            &valid_cand,
            NonRegressionGate {
                max_track_loss_pp: bad,
            },
        );
        assert!(!v.passed, "expected fail-closed for max_track_loss_pp={bad}");
        assert_eq!(v.refusal_reason, Some(GateRefusalReason::InvalidThreshold));
        assert_eq!(v.refusal_code.as_deref(), Some("invalid_threshold"));
        // Even for NaN threshold, serialized JSON must round-trip cleanly without NaN errors.
        let serialized = serde_json::to_string(&v).unwrap();
        let roundtrip: NonRegressionVerdict = serde_json::from_str(&serialized).unwrap();
        assert_eq!(roundtrip, v);
    }

    // Empty incumbent tracks -> fail closed.
    let empty_inc = domain_report("inc-empty", "m1", None, &[], Vec::new());
    let empty_v = compare_reports(&empty_inc, &valid_cand, NonRegressionGate::default());
    assert!(!empty_v.passed);
    assert_eq!(
        empty_v.refusal_reason,
        Some(GateRefusalReason::EmptyIncumbentTracks)
    );

    // Non-finite or out-of-range track/aggregate scores on either side -> fail closed.
    for bad_score in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1, 100.1] {
        let bad_inc = domain_report("inc-bad", "m1", None, &[("RSI-Code", bad_score)], Vec::new());
        let v1 = compare_reports(&bad_inc, &valid_cand, NonRegressionGate::default());
        assert!(!v1.passed);
        assert_eq!(v1.refusal_reason, Some(GateRefusalReason::InvalidScore));

        let bad_cand =
            domain_report("cand-bad", "m2", None, &[("RSI-Code", bad_score)], Vec::new());
        let v2 = compare_reports(&valid_inc, &bad_cand, NonRegressionGate::default());
        assert!(!v2.passed);
        assert_eq!(v2.refusal_reason, Some(GateRefusalReason::InvalidScore));

        let bad_agg = domain_report(
            "cand-bad-agg",
            "m2",
            Some(bad_score),
            &[("RSI-Code", 75.0)],
            Vec::new(),
        );
        let v3 = compare_reports(&valid_inc, &bad_agg, NonRegressionGate::default());
        assert!(!v3.passed);
        assert_eq!(v3.refusal_reason, Some(GateRefusalReason::InvalidScore));
    }
}

#[test]
fn paired_item_regression_extraction_returns_exact_ids_only_with_zero_prompt_text() {
    let inc_json = serde_json::json!({
        "schema_version": DOMAIN_SCORE_REPORT_SCHEMA,
        "run_id": "inc-items",
        "model_id": "zen-base",
        "tracks": {
            "Engineering Design": 80.0,
            "Chemistry": 60.0
        },
        "items": [
            {
                "item_id": "eng-01",
                "family_id": "fam-eng-beam",
                "track": "Engineering Design",
                "passed": true,
                "status": "pass"
            },
            {
                "item_id": "eng-02",
                "family_id": "fam-eng-beam",
                "track": "Engineering Design",
                "passed": true
            },
            {
                "item_id": "eng-03",
                "family_id": "fam-eng-truss",
                "track": "Engineering Design",
                "passed": true
            },
            {
                "item_id": "eng-04",
                "family_id": "fam-eng-fluid",
                "track": "Engineering Design",
                "passed": false,
                "outcome": "fail"
            },
            {
                "item_id": "chem-01",
                "family_id": "fam-chem-cat",
                "track": "Chemistry",
                "passed": false
            },
            {
                "item_id": "chem-02",
                "family_id": "fam-chem-eq",
                "track": "Chemistry",
                "passed": true
            }
        ]
    });
    let cand_json = serde_json::json!({
        "schema_version": DOMAIN_SCORE_REPORT_SCHEMA,
        "run_id": "cand-items",
        "model_id": "zen-cand",
        "tracks": {
            "Engineering Design": 50.0,
            "Chemistry": 95.0
        },
        "items": [
            {
                "item_id": "eng-01",
                "family_id": "fam-eng-beam",
                "track": "Engineering Design",
                "passed": false,
                "status": "fail"
            },
            {
                "item_id": "eng-02",
                "family_id": "fam-eng-beam",
                "track": "Engineering Design",
                "passed": true
            },
            {
                "item_id": "eng-03",
                "family_id": "fam-eng-truss",
                "track": "Engineering Design",
                "passed": false
            },
            {
                "item_id": "eng-04",
                "family_id": "fam-eng-fluid",
                "track": "Engineering Design",
                "passed": true,
                "outcome": "pass"
            },
            {
                "item_id": "chem-01",
                "family_id": "fam-chem-cat",
                "track": "Chemistry",
                "passed": true
            },
            {
                "item_id": "chem-02",
                "family_id": "fam-chem-eq",
                "track": "Chemistry",
                "passed": true
            }
        ]
    });

    let inc: DomainScoreReport = serde_json::from_value(inc_json).unwrap();
    let cand: DomainScoreReport = serde_json::from_value(cand_json).unwrap();
    let verdict = compare_reports(&inc, &cand, NonRegressionGate::default());

    // Aggregate rose (+2.5pp: 70.0 -> 72.5), yet Engineering Design dropped -30.0pp -> FAIL-CLOSED.
    assert!(!verdict.passed);
    assert_eq!(verdict.refusal_reason, Some(GateRefusalReason::TrackRegression));
    assert!((verdict.aggregate_delta_pp.unwrap() - 2.5).abs() < 1e-9);

    let reg = verdict
        .item_regressions
        .as_ref()
        .expect("paired item regressions must be extracted");
    assert_eq!(reg.total_paired_items, 6);
    assert_eq!(reg.total_regressed_items, 2);
    assert_eq!(reg.total_improved_items, 2);
    assert_eq!(reg.unpaired_incumbent_items, 0);
    assert_eq!(reg.unpaired_candidate_items, 0);

    let eng = &reg.by_track["Engineering Design"];
    assert_eq!(eng.paired_items, 4);
    assert_eq!(eng.regressed_count, 2);
    assert_eq!(eng.improved_count, 1);
    assert_eq!(eng.both_passed_count, 1);
    assert_eq!(eng.both_failed_count, 0);
    assert_eq!(
        eng.regressed_items,
        vec![
            RegressedItem {
                item_id: "eng-01".to_string(),
                family_id: Some("fam-eng-beam".to_string()),
            },
            RegressedItem {
                item_id: "eng-03".to_string(),
                family_id: Some("fam-eng-truss".to_string()),
            },
        ]
    );
    assert_eq!(
        eng.regressed_families,
        vec!["fam-eng-beam".to_string(), "fam-eng-truss".to_string()]
    );

    let chem = &reg.by_track["Chemistry"];
    assert_eq!(chem.regressed_count, 0);
    assert_eq!(chem.improved_count, 1);
    assert!(chem.regressed_items.is_empty());
    assert!(chem.regressed_families.is_empty());

    // Serialized verdict JSON contains only IDs/counts and never includes a "prompt" key.
    let serialized = serde_json::to_string_pretty(&verdict).unwrap();
    assert!(!serialized.contains("\"prompt\""), "{serialized}");

    // Conflicting family_id across incumbent and candidate fails closed.
    let bad_inc = vec![ItemOutcomeRef::new("x-1", Some("fam-a".into()), "Chemistry", true)];
    let bad_cand = vec![ItemOutcomeRef::new("x-1", Some("fam-b".into()), "Chemistry", false)];
    assert!(extract_item_regressions(&bad_inc, &bad_cand).is_err());

    // Duplicate trimmed item_id within one side fails closed.
    let dup = vec![
        ItemOutcomeRef::new("x-1", Some("fam-a".into()), "Chemistry", true),
        ItemOutcomeRef::new(" x-1 ", Some("fam-a".into()), "Chemistry", false),
    ];
    assert!(extract_item_regressions(&dup, &bad_inc).is_err());
}

#[tokio::test]
async fn cli_rsi_compare_end_to_end_domain_reports_and_sealed_rsi_reports() {
    use super::cli::run_argv;

    let tmp = tempfile::tempdir().unwrap();
    let inc_path = tmp.path().join("incumbent.json");
    let cand_pass_path = tmp.path().join("candidate_pass.json");
    let cand_fail_path = tmp.path().join("candidate_fail.json");
    let out_pass = tmp.path().join("out/verdict_pass.json");
    let out_fail = tmp.path().join("out/verdict_fail.json");
    let out_bad_thresh = tmp.path().join("out/verdict_bad_thresh.json");

    std::fs::write(
        &inc_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "schema_version": DOMAIN_SCORE_REPORT_SCHEMA,
            "run_id": "inc-cli",
            "model_id": "zen-7-base",
            "tracks": {
                "Engineering Design": 70.0,
                "Mathematics": 70.0,
                "Chemistry": 70.0
            },
            "items": [
                {"item_id": "ed-1", "family_id": "f-ed-1", "track": "Engineering Design", "passed": true},
                {"item_id": "ma-1", "family_id": "f-ma-1", "track": "Mathematics", "passed": false}
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        &cand_pass_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "schema_version": DOMAIN_SCORE_REPORT_SCHEMA,
            "run_id": "cand-cli-pass",
            "model_id": "zen-7-good",
            "tracks": {
                "Engineering Design": 68.5,
                "Mathematics": 78.0,
                "Chemistry": 75.5
            },
            "items": [
                {"item_id": "ed-1", "family_id": "f-ed-1", "track": "Engineering Design", "passed": true},
                {"item_id": "ma-1", "family_id": "f-ma-1", "track": "Mathematics", "passed": true}
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        &cand_fail_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "schema_version": DOMAIN_SCORE_REPORT_SCHEMA,
            "run_id": "cand-cli-fail",
            "model_id": "zen-7-regressed",
            "tracks": {
                "Engineering Design": 63.5,
                "Mathematics": 82.0,
                "Chemistry": 78.5
            },
            "items": [
                {"item_id": "ed-1", "family_id": "f-ed-1", "track": "Engineering Design", "passed": false},
                {"item_id": "ma-1", "family_id": "f-ma-1", "track": "Mathematics", "passed": true}
            ]
        }))
        .unwrap(),
    )
    .unwrap();

    // 1) Passing comparison exits Ok(()) and writes passing verdict JSON.
    run_argv(
        &[
            "compare".into(),
            "--incumbent".into(),
            inc_path.display().to_string(),
            "--candidate".into(),
            cand_pass_path.display().to_string(),
            "--max-domain-loss".into(),
            "2.0".into(),
            "--out".into(),
            out_pass.display().to_string(),
            "--json".into(),
        ],
        tmp.path(),
    )
    .await
    .unwrap();
    let pass_verdict: NonRegressionVerdict =
        serde_json::from_str(&std::fs::read_to_string(&out_pass).unwrap()).unwrap();
    assert!(pass_verdict.passed);
    assert!(pass_verdict.regressed_tracks.is_empty());

    // 2) Specialist regression fails with Err (non-zero exit) and writes failing verdict JSON.
    let fail_err = run_argv(
        &[
            "compare".into(),
            "--incumbent".into(),
            inc_path.display().to_string(),
            "--candidate".into(),
            cand_fail_path.display().to_string(),
            "--max-domain-loss".into(),
            "2.0".into(),
            "--out".into(),
            out_fail.display().to_string(),
            "--json".into(),
        ],
        tmp.path(),
    )
    .await
    .unwrap_err();
    assert!(
        fail_err.to_string().contains("track_regression"),
        "unexpected error: {fail_err}"
    );
    let fail_raw = std::fs::read_to_string(&out_fail).unwrap();
    let fail_verdict: NonRegressionVerdict = serde_json::from_str(&fail_raw).unwrap();
    assert!(!fail_verdict.passed);
    assert_eq!(fail_verdict.regressed_tracks.len(), 1);
    assert_eq!(fail_verdict.regressed_tracks[0].track, "Engineering Design");
    let item_reg = fail_verdict.item_regressions.unwrap();
    assert_eq!(item_reg.total_regressed_items, 1);
    assert_eq!(
        item_reg.by_track["Engineering Design"].regressed_items,
        vec![RegressedItem {
            item_id: "ed-1".to_string(),
            family_id: Some("f-ed-1".to_string()),
        }]
    );

    // 3) Negative, -0.0, or NaN --max-domain-loss fails closed and writes NO output file.
    for bad_arg in ["-1.0", "-0.0", "NaN"] {
        let err = run_argv(
            &[
                "compare".into(),
                "--incumbent".into(),
                inc_path.display().to_string(),
                "--candidate".into(),
                cand_pass_path.display().to_string(),
                "--max-domain-loss".into(),
                bad_arg.into(),
                "--out".into(),
                out_bad_thresh.display().to_string(),
            ],
            tmp.path(),
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("max_track_loss_pp"),
            "unexpected error for {bad_arg}: {err}"
        );
        assert!(!out_bad_thresh.exists());
    }

    // 4) --out colliding with --incumbent is refused fail-closed.
    let collide_err = run_argv(
        &[
            "compare".into(),
            "--incumbent".into(),
            inc_path.display().to_string(),
            "--candidate".into(),
            cand_pass_path.display().to_string(),
            "--out".into(),
            inc_path.display().to_string(),
        ],
        tmp.path(),
    )
    .await
    .unwrap_err();
    assert!(
        collide_err.to_string().contains("same path"),
        "unexpected error: {collide_err}"
    );

    // 5) Full cryptographically sealed RecursiveSiReport comparison via CLI (zero secret prompt leakage + tamper refusal).
    let mut rsi_cfg = cfg("rsi-inc-sealed");
    rsi_cfg.tracks = vec![RsiTrack::RsiCode, RsiTrack::RsiScience];
    rsi_cfg.arms = vec![AblationArm::FrozenBaseline];
    let secret_marker = "TOP_SECRET_SEALED_HOLD_OUT_PROMPT_TOKEN";
    let mut tasks = tasks_for(&rsi_cfg.tracks, 20, 2);
    for t in &mut tasks {
        t.prompt = format!("{secret_marker} {}", t.prompt);
    }

    // Incumbent: 16/20 (80%) on RSI-Code, 16/20 (80%) on RSI-Science.
    let inc_exec = GenHarnessExecutor::new(|_c, t, arm| {
        let idx: usize = t.item_id.rsplit('-').next().unwrap().parse().unwrap();
        Ok(answered(t, arm, idx < 16))
    });
    let inc_rsi = run_recursive_si(&rsi_cfg, &tasks, &inc_exec).unwrap();

    // Candidate: 20/20 (100%, +20pp) on RSI-Code, 14/20 (70%, -10pp) on RSI-Science -> agg +5pp, Science regressed!
    let mut cand_rsi_cfg = rsi_cfg.clone();
    cand_rsi_cfg.run_id = "rsi-cand-sealed".into();
    let cand_exec = GenHarnessExecutor::new(|_c, t, arm| {
        let idx: usize = t.item_id.rsplit('-').next().unwrap().parse().unwrap();
        let pass = match t.track {
            RsiTrack::RsiCode => true,
            RsiTrack::RsiScience => idx < 14,
            _ => false,
        };
        Ok(answered(t, arm, pass))
    });
    let mut cand_rsi = run_recursive_si(&cand_rsi_cfg, &tasks, &cand_exec).unwrap();

    let rsi_inc_path = tmp.path().join("rsi_inc.json");
    let rsi_cand_path = tmp.path().join("rsi_cand.json");
    let rsi_out_path = tmp.path().join("out/rsi_verdict.json");
    let rsi_out_arm_path = tmp.path().join("out/rsi_verdict_arm.json");
    std::fs::write(&rsi_inc_path, serde_json::to_string_pretty(&inc_rsi).unwrap()).unwrap();
    std::fs::write(&rsi_cand_path, serde_json::to_string_pretty(&cand_rsi).unwrap()).unwrap();

    // Without --arm, track keys are unconditionally arm-qualified (`frozen_baseline:RSI-Science`).
    let rsi_fail = run_argv(
        &[
            "compare".into(),
            "--incumbent".into(),
            rsi_inc_path.display().to_string(),
            "--candidate".into(),
            rsi_cand_path.display().to_string(),
            "--out".into(),
            rsi_out_path.display().to_string(),
            "--json".into(),
        ],
        tmp.path(),
    )
    .await
    .unwrap_err();
    assert!(rsi_fail.to_string().contains("track_regression"), "{rsi_fail}");
    let rsi_raw = std::fs::read_to_string(&rsi_out_path).unwrap();
    assert!(
        !rsi_raw.contains(secret_marker),
        "RecursiveSiReport verdict leaked private prompt text: {rsi_raw}"
    );
    let rsi_verdict: NonRegressionVerdict = serde_json::from_str(&rsi_raw).unwrap();
    assert!(!rsi_verdict.passed);
    assert!((rsi_verdict.aggregate_delta_pp.unwrap() - 5.0).abs() < 1e-9);
    assert_eq!(rsi_verdict.regressed_tracks.len(), 1);
    assert_eq!(
        rsi_verdict.regressed_tracks[0].track,
        "frozen_baseline:RSI-Science"
    );
    assert!((rsi_verdict.regressed_tracks[0].delta_pp - (-10.0)).abs() < 1e-9);
    let rsi_item_reg = rsi_verdict.item_regressions.unwrap();
    assert_eq!(
        rsi_item_reg.by_track["frozen_baseline:RSI-Science"].regressed_count,
        2
    );
    assert_eq!(
        rsi_item_reg.by_track["frozen_baseline:RSI-Science"]
            .regressed_items
            .iter()
            .map(|r| r.item_id.as_str())
            .collect::<Vec<_>>(),
        vec![
            "frozen_baseline:RSI-Science-14",
            "frozen_baseline:RSI-Science-15",
        ]
    );

    // With explicit `--arm frozen_baseline`, track keys use bare track names (`RSI-Science`).
    let rsi_arm_fail = run_argv(
        &[
            "compare".into(),
            "--incumbent".into(),
            rsi_inc_path.display().to_string(),
            "--candidate".into(),
            rsi_cand_path.display().to_string(),
            "--arm".into(),
            "frozen_baseline".into(),
            "--out".into(),
            rsi_out_arm_path.display().to_string(),
        ],
        tmp.path(),
    )
    .await
    .unwrap_err();
    assert!(rsi_arm_fail.to_string().contains("track_regression"), "{rsi_arm_fail}");
    let rsi_arm_verdict: NonRegressionVerdict =
        serde_json::from_str(&std::fs::read_to_string(&rsi_out_arm_path).unwrap()).unwrap();
    assert_eq!(rsi_arm_verdict.regressed_tracks[0].track, "RSI-Science");
    assert_eq!(
        rsi_arm_verdict.item_regressions.unwrap().by_track["RSI-Science"]
            .regressed_items
            .iter()
            .map(|r| r.item_id.as_str())
            .collect::<Vec<_>>(),
        vec!["RSI-Science-14", "RSI-Science-15"]
    );

    // Tampered RecursiveSiReport seal MUST be rejected fail-closed!
    cand_rsi.outcomes[0].passed = !cand_rsi.outcomes[0].passed;
    let tampered_path = tmp.path().join("rsi_tampered.json");
    std::fs::write(&tampered_path, serde_json::to_string_pretty(&cand_rsi).unwrap()).unwrap();
    let tamper_err = run_argv(
        &[
            "compare".into(),
            "--incumbent".into(),
            rsi_inc_path.display().to_string(),
            "--candidate".into(),
            tampered_path.display().to_string(),
        ],
        tmp.path(),
    )
    .await
    .unwrap_err();
    assert!(
        format!("{tamper_err:#}").contains("anti-tamper seal FAILED"),
        "expected seal verification failure, got: {tamper_err:#}"
    );
}

#[test]
fn recursive_si_report_rejects_tampered_summaries_and_header_mismatch_with_intact_seal() {
    let mut rsi_cfg = cfg("rsi-seal-crosscheck");
    rsi_cfg.tracks = vec![RsiTrack::RsiCode, RsiTrack::RsiScience];
    rsi_cfg.arms = vec![AblationArm::FrozenBaseline];
    let tasks = tasks_for(&rsi_cfg.tracks, 20, 2);
    let exec = GenHarnessExecutor::new(|_c, t, arm| {
        let idx: usize = t.item_id.rsplit('-').next().unwrap().parse().unwrap();
        Ok(answered(t, arm, idx < 15))
    });
    let base = run_recursive_si(&rsi_cfg, &tasks, &exec).unwrap();
    assert!(base.verify_seal().is_ok());

    // 1) Tamper unsealed `summaries[0].wilson_95.rate` while `seal` and `outcomes` remain intact -> FAIL-CLOSED.
    let mut bad_rate = base.clone();
    bad_rate.summaries[0].wilson_95.rate = 0.99;
    assert!(bad_rate.verify_seal().is_ok(), "raw seal alone does not cover summaries");
    let err = DomainScoreReport::from_recursive_si_report(&bad_rate, None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("tampered rate"), "unexpected error: {err}");

    // 2) Tamper unsealed `summaries[0].wilson_95.passes` -> FAIL-CLOSED.
    let mut bad_passes = base.clone();
    bad_passes.summaries[0].wilson_95.passes += 1;
    let err = DomainScoreReport::from_recursive_si_report(&bad_passes, None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("disagrees with sealed outcomes"), "{err}");

    // 3) Drop a summary present in sealed `outcomes` -> FAIL-CLOSED.
    let mut dropped_summary = base.clone();
    dropped_summary.summaries.pop();
    let err = DomainScoreReport::from_recursive_si_report(&dropped_summary, None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("missing summary for sealed outcomes"), "{err}");

    // 4) Tamper top-level `model_id`, `run_id`, `spec_version`, or `sandbox.runtime` vs `seal.*` -> FAIL-CLOSED.
    let mut bad_model = base.clone();
    bad_model.model_id = "forged-model".into();
    assert!(
        DomainScoreReport::from_recursive_si_report(&bad_model, None)
            .unwrap_err()
            .to_string()
            .contains("model_id")
    );

    let mut bad_run = base.clone();
    bad_run.run_id = "forged-run".into();
    assert!(
        DomainScoreReport::from_recursive_si_report(&bad_run, None)
            .unwrap_err()
            .to_string()
            .contains("run_id")
    );

    let mut bad_spec = base.clone();
    bad_spec.spec_version = "RecursiveSI-v99".into();
    assert!(
        DomainScoreReport::from_recursive_si_report(&bad_spec, None)
            .unwrap_err()
            .to_string()
            .contains("spec_version")
    );

    let mut bad_sandbox = base;
    bad_sandbox.sandbox.runtime = "hanzo-vm-firecracker".into();
    assert!(
        DomainScoreReport::from_recursive_si_report(&bad_sandbox, None)
            .unwrap_err()
            .to_string()
            .contains("sandbox.runtime")
    );
}

#[test]
fn recursive_si_report_refuses_cross_arm_comparison_when_arm_is_none() {
    let tasks = tasks_for(&[RsiTrack::RsiCode, RsiTrack::RsiScience], 20, 2);

    let mut inc_cfg = cfg("rsi-inc-baseline");
    inc_cfg.tracks = vec![RsiTrack::RsiCode, RsiTrack::RsiScience];
    inc_cfg.arms = vec![AblationArm::FrozenBaseline];
    let inc_exec = GenHarnessExecutor::new(|_c, t, arm| {
        let idx: usize = t.item_id.rsplit('-').next().unwrap().parse().unwrap();
        Ok(answered(t, arm, idx < 16))
    });
    let inc_report = run_recursive_si(&inc_cfg, &tasks, &inc_exec).unwrap();

    // Candidate ran a DIFFERENT single arm (`harness_evolution`) with higher scores.
    let mut cand_cfg = cfg("rsi-cand-harness");
    cand_cfg.tracks = vec![RsiTrack::RsiCode, RsiTrack::RsiScience];
    cand_cfg.arms = vec![AblationArm::HarnessEvolution];
    let cand_exec = GenHarnessExecutor::new(|_c, t, arm| Ok(answered(t, arm, true)));
    let cand_report = run_recursive_si(&cand_cfg, &tasks, &cand_exec).unwrap();

    // With arm = None, comparing frozen_baseline vs harness_evolution MUST fail closed!
    let verdict = compare_rsi_reports(
        &inc_report,
        &cand_report,
        None,
        NonRegressionGate::default(),
    )
    .unwrap();
    assert!(
        !verdict.passed,
        "single-arm reports from different arms must NEVER be silently compared"
    );
    assert_eq!(
        verdict.refusal_reason,
        Some(GateRefusalReason::MissingCandidateTracks)
    );
    assert_eq!(
        verdict.missing_tracks,
        vec![
            "frozen_baseline:RSI-Code".to_string(),
            "frozen_baseline:RSI-Science".to_string(),
        ]
    );
}

#[test]
fn non_regression_gate_handles_ieee754_boundary_and_rejects_negative_zero() {
    // 1) Exact -2.0pp boundaries that suffer IEEE-754 rounding (`63.4 - 65.4 = -2.000000000000007`
    //    and `(6/50 - 7/50)*100 = -2.000000000000002`) MUST PASS at max_track_loss_pp = 2.0.
    let incumbent = domain_report(
        "inc-ieee",
        "m1",
        None,
        &[
            ("Decimal Boundary", 65.4),
            ("Fraction Boundary", (7.0 / 50.0) * 100.0),
            ("Zero Delta", -0.0),
        ],
        Vec::new(),
    );
    let candidate = domain_report(
        "cand-ieee",
        "m2",
        None,
        &[
            ("Decimal Boundary", 63.4),
            ("Fraction Boundary", (6.0 / 50.0) * 100.0),
            ("Zero Delta", 0.0),
        ],
        Vec::new(),
    );
    let verdict = compare_reports(&incumbent, &candidate, NonRegressionGate::default());
    assert!(
        verdict.passed,
        "IEEE-754 exact -2.0pp boundaries should pass, got: {verdict:?}"
    );
    assert!(verdict.regressed_tracks.is_empty());

    // `-0.0` scores/deltas must be normalized to `+0.0` so `-0.0` never leaks into JSON.
    let zero_td = verdict
        .track_deltas
        .iter()
        .find(|t| t.track == "Zero Delta")
        .unwrap();
    assert!(!zero_td.incumbent_pct.is_sign_negative());
    assert!(!zero_td.delta_pp.is_sign_negative());
    let json_text = serde_json::to_string(&verdict).unwrap();
    assert!(!json_text.contains("-0.0"), "leaked -0.0 in JSON: {json_text}");

    // 2) Negative zero `-0.0` threshold MUST fail closed everywhere.
    assert!(NonRegressionGate::new(-0.0).is_err());
    let neg_zero_verdict = compare_reports(
        &incumbent,
        &candidate,
        NonRegressionGate {
            max_track_loss_pp: -0.0,
        },
    );
    assert!(!neg_zero_verdict.passed);
    assert_eq!(
        neg_zero_verdict.refusal_reason,
        Some(GateRefusalReason::InvalidThreshold)
    );
    assert_eq!(neg_zero_verdict.max_track_loss_pp, None);
}

#[test]
fn paired_item_extraction_refuses_cross_track_moves_omissions_duplicates_and_non_pass_fail() {
    // 1) Duplicate item_id across two DIFFERENT tracks on the same side -> FAIL-CLOSED.
    let cross_dup_inc = vec![
        ItemOutcomeRef::new("shared-id", Some("fam-1".into()), "Chemistry", true),
        ItemOutcomeRef::new("shared-id", Some("fam-1".into()), "Mathematics", true),
    ];
    let ok_cand = vec![ItemOutcomeRef::new(
        "shared-id",
        Some("fam-1".into()),
        "Chemistry",
        true,
    )];
    let err = extract_item_regressions(&cross_dup_inc, &ok_cand)
        .unwrap_err()
        .to_string();
    assert!(err.contains("globally unique"), "{err}");

    // 2) Item moved from track A in incumbent to track B in candidate -> FAIL-CLOSED.
    let moved_inc = vec![ItemOutcomeRef::new(
        "item-1",
        Some("fam-1".into()),
        "Engineering Design",
        true,
    )];
    let moved_cand = vec![ItemOutcomeRef::new(
        "item-1",
        Some("fam-1".into()),
        "Mathematics",
        false,
    )];
    let err = extract_item_regressions(&moved_inc, &moved_cand)
        .unwrap_err()
        .to_string();
    assert!(err.contains("moved tracks"), "{err}");

    // 3) One-sided item omission in either direction -> FAIL-CLOSED.
    let rep_with_items = domain_report(
        "r1",
        "m1",
        None,
        &[("Chemistry", 80.0)],
        vec![ItemOutcomeRef::new("c-1", Some("f-1".into()), "Chemistry", true)],
    );
    let rep_no_items = domain_report("r2", "m2", None, &[("Chemistry", 90.0)], Vec::new());

    let v_cand_omitted = compare_reports(&rep_with_items, &rep_no_items, NonRegressionGate::default());
    assert!(!v_cand_omitted.passed);
    assert_eq!(
        v_cand_omitted.refusal_reason,
        Some(GateRefusalReason::InvalidItemOutcomes)
    );
    assert!(v_cand_omitted
        .refusal_detail
        .as_deref()
        .unwrap()
        .contains("omitted all items"));

    let v_inc_omitted = compare_reports(&rep_no_items, &rep_with_items, NonRegressionGate::default());
    assert!(!v_inc_omitted.passed);
    assert_eq!(
        v_inc_omitted.refusal_reason,
        Some(GateRefusalReason::InvalidItemOutcomes)
    );

    // 4) Candidate omitting a single incumbent item when both carry items -> FAIL-CLOSED with missing item ID.
    let two_items = vec![
        ItemOutcomeRef::new("c-1", Some("f-1".into()), "Chemistry", true),
        ItemOutcomeRef::new("c-2", Some("f-2".into()), "Chemistry", true),
    ];
    let one_item = vec![ItemOutcomeRef::new(
        "c-1",
        Some("f-1".into()),
        "Chemistry",
        true,
    )];
    let err = extract_item_regressions(&two_items, &one_item)
        .unwrap_err()
        .to_string();
    assert!(err.contains("candidate omitted 1 item"), "{err}");
    assert!(err.contains("c-2"), "{err}");

    // 5) Unknown fields (`infra_error`, `host_contention`, `split`, `prompt`) and non-pass/fail
    //    `status`/`outcome` values MUST fail closed at deserialization time.
    for bad_item_json in [
        serde_json::json!({"item_id": "x", "track": "T", "passed": false, "infra_error": "timeout"}),
        serde_json::json!({"item_id": "x", "track": "T", "passed": false, "host_contention": true}),
        serde_json::json!({"item_id": "x", "track": "T", "passed": true, "split": "select"}),
        serde_json::json!({"item_id": "x", "track": "T", "passed": true, "prompt": "SECRET"}),
        serde_json::json!({"item_id": "x", "track": "T", "passed": false, "status": "infra_error"}),
        serde_json::json!({"item_id": "x", "track": "T", "passed": false, "outcome": "timeout"}),
        serde_json::json!({"item_id": "x", "track": "T", "passed": false, "outcome": "abstain"}),
    ] {
        assert!(
            serde_json::from_value::<ItemOutcomeRef>(bad_item_json.clone()).is_err(),
            "expected ItemOutcomeRef to reject fail-closed: {bad_item_json}"
        );
    }

    // 6) Conflicting `passed: true` vs `status: "fail"` fails closed.
    let conflict: ItemOutcomeRef = serde_json::from_value(serde_json::json!({
        "item_id": "x",
        "track": "Chemistry",
        "passed": true,
        "status": "fail"
    }))
    .unwrap();
    let err = extract_item_regressions(&[conflict.clone()], &[conflict])
        .unwrap_err()
        .to_string();
    assert!(err.contains("conflicting passed=true and status=Fail"), "{err}");
}

#[test]
fn cli_load_comparison_report_refuses_stripped_seal_and_foreign_schemas() {
    use super::cli::load_comparison_report;

    let tmp = tempfile::tempdir().unwrap();

    // 1) Stripping `"seal"` from a RecursiveSiReport MUST route to RecursiveSiReport and fail closed
    //    (NEVER fall back to DomainScoreReport, even if `"tracks"` were injected too).
    let mut rsi_cfg = cfg("rsi-strip-seal");
    rsi_cfg.tracks = vec![RsiTrack::RsiCode];
    rsi_cfg.arms = vec![AblationArm::FrozenBaseline];
    let tasks = tasks_for(&rsi_cfg.tracks, 20, 2);
    let exec = GenHarnessExecutor::new(|_c, t, arm| Ok(answered(t, arm, true)));
    let rsi = run_recursive_si(&rsi_cfg, &tasks, &exec).unwrap();

    let mut stripped_val = serde_json::to_value(&rsi).unwrap();
    stripped_val.as_object_mut().unwrap().remove("seal");
    // Even if an attacker injects `"tracks"`, `"summaries"`/`"outcomes"`/`"spec_version"` forces RecursiveSiReport!
    stripped_val
        .as_object_mut()
        .unwrap()
        .insert("tracks".to_string(), serde_json::json!({"RSI-Code": 100.0}));
    let stripped_path = tmp.path().join("stripped_seal.json");
    std::fs::write(&stripped_path, serde_json::to_string_pretty(&stripped_val).unwrap()).unwrap();

    let err = format!(
        "{:#}",
        load_comparison_report(&stripped_path, None).unwrap_err()
    );
    assert!(
        err.contains("missing field `seal`"),
        "expected missing-seal RecursiveSiReport parse failure, got: {err}"
    );

    // 2) Foreign schema (`hanzo-evo-sei-scored/v1`) MUST fail closed so 0.0..=1.0 fractions are never misparsed.
    let foreign_schema_path = tmp.path().join("foreign_schema.json");
    std::fs::write(
        &foreign_schema_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "schema_version": "hanzo-evo-sei-scored/v1",
            "tracks": {
                "Chemistry": 0.72,
                "Mathematics": 0.81
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let foreign_err = format!(
        "{:#}",
        load_comparison_report(&foreign_schema_path, None).unwrap_err()
    );
    assert!(
        foreign_err.contains("unsupported DomainScoreReport schema_version"),
        "expected foreign schema rejection, got: {foreign_err}"
    );

    // 3) Unknown top-level fields on DomainScoreReport (e.g., foreign payload without schema_version) MUST fail closed.
    let unknown_field_path = tmp.path().join("unknown_field.json");
    std::fs::write(
        &unknown_field_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "tracks": {"Chemistry": 0.72},
            "unit": "fraction_0_to_1"
        }))
        .unwrap(),
    )
    .unwrap();
    let unknown_err = format!(
        "{:#}",
        load_comparison_report(&unknown_field_path, None).unwrap_err()
    );
    assert!(
        unknown_err.contains("unknown field `unit`"),
        "expected deny_unknown_fields rejection, got: {unknown_err}"
    );
}
