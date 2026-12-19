use std::collections::BTreeMap;

use super::*;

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

    let eff = compute_efficiency(Some(2.50), Some(0.40), Some(1.00), Some(0.10), 15.0);
    assert!((eff.usd_per_pp.unwrap() - 0.10).abs() < 1e-12);
    assert!((eff.kwh_per_pp.unwrap() - 0.02).abs() < 1e-12);

    let no_gain = compute_efficiency(Some(2.0), Some(0.5), Some(1.0), Some(0.1), 0.0);
    assert!(no_gain.usd_per_pp.is_none());
    assert!(no_gain.kwh_per_pp.is_none());

    // An unknown cost is not a free one.
    let unknown = compute_efficiency(None, Some(0.5), Some(1.0), Some(0.1), 10.0);
    assert!(unknown.usd_per_pp.is_none());
    assert!(unknown.kwh_per_pp.is_some());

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

const CHECKPOINT: &str = "a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1";

fn cfg(run: &str) -> RsiRunConfig {
    RsiRunConfig::full_matrix(run, "engine-model", &CHECKPOINT[..64], "harness-sha")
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
        output_digest: "d".into(),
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
    }
}

/// `n_report` report items and `n_select` select items per track, each its own family.
fn tasks_for(tracks: &[RsiTrack], n_report: usize, n_select: usize) -> Vec<RsiTask> {
    let mut out = Vec::new();
    for &t in tracks {
        for i in 0..n_report + n_select {
            let split = if i < n_report { Split::Report } else { Split::Select };
            let id = format!("{}-{i:02}", t.as_str());
            out.push(task(&id, &format!("fam-{id}"), &format!("prompt {id}"), t, split));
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
        (s.comparison_refused, s.mcnemar_vs_baseline.is_some(), report.per_track_attribution.len())
    };
    let some = |i: usize| i.is_multiple_of(2);
    let more = |i: usize| i.is_multiple_of(2) || i.is_multiple_of(3);
    // 24 items, a baseline that passes some, a different run: labelled (and attribution still needs all six arms).
    assert_eq!(run(24, some, more, false), (None, true, 0));
    // The candidate rows are the baseline rows: a run compared to itself.
    assert_eq!(run(24, some, some, true), (Some("self_paired".to_string()), false, 0));
    // Too few items for an exact test to say anything.
    assert_eq!(run(8, some, more, false).0.as_deref(), Some("too_few_items"));
    // A baseline that passes nothing is a floor, not a model.
    assert_eq!(run(24, |_| false, more, false).0.as_deref(), Some("baseline_zero"));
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
    assert!(refused(vec![one("a", "f1", "p1", Split::Select), one("b", "f2", "p1", Split::Report)]).contains("repeats a select-side prompt"));
    assert!(refused(vec![one("a", "f1", "p1", Split::Select), one("a", "f2", "p2", Split::Report)]).contains("both the select and the report side"));
    assert!(refused(vec![one("a", "f1", "p1", Split::Select), one("b", "f1", "p2", Split::Report)]).contains("family that has items on the select side"));
    assert!(refused(vec![one("a", " ", "p1", Split::Select), one("b", "f2", "p2", Split::Report)]).contains("names no family"));
    assert!(refused(vec![one("a", "f1", "p1", Split::Select)]).contains("report side is empty"));
    assert!(run_recursive_si(&c, &[one("a", "f1", "p1", Split::Select), one("b", "f2", "p2", Split::Report)], &exec).is_ok());
}
