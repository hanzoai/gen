use super::*;
use crate::rsi::{
    analyze_outcomes,
    tests::{answered, task},
    RsiTrack,
};

fn engine(name: &str, sha: &str) -> Engine {
    Engine {
        name: name.into(),
        checkpoint_sha256: sha.repeat(64),
        engine_url: "http://127.0.0.1:36900".into(),
    }
}

fn plan() -> Plan {
    let dimensions = ["science.physics", "math", "economics", "cloud.inference"]
        .into_iter()
        .map(|name| Dimension {
            name: name.into(),
            target_pct: 95.,
            protected: name == "math",
            tasks: vec![
                task(
                    &format!("{name}-select"),
                    "development",
                    "calculate the first derivative",
                    RsiTrack::RsiScience,
                    Split::Select,
                ),
                task(
                    &format!("{name}-report"),
                    "holdout",
                    "evaluate a definite integral",
                    RsiTrack::RsiScience,
                    Split::Report,
                ),
            ],
        })
        .collect();
    Plan {
        run_id: "experiment".into(),
        baseline: engine("base", "a"),
        candidates: vec![engine("edit", "b"), engine("trained", "c")],
        dimensions,
        max_tokens: 10000,
        max_wall_secs: 180,
        max_steps: 8,
    }
}

fn reports(p: &Plan) -> Vec<RecursiveSiReport> {
    p.engines()
        .map(|e| {
            let mut cfg =
                RsiRunConfig::full_matrix(&e.name, "model", &e.checkpoint_sha256, "d".repeat(64));
            cfg.arms = vec![AblationArm::FrozenBaseline];
            let outcomes = p
                .dimensions
                .iter()
                .flat_map(|axis| {
                    axis.tasks.iter().map(move |t| {
                        let passed = match t.split {
                            Split::Report => e.name == "trained",
                            Split::Select => match e.name.as_str() {
                                "edit" => axis.name == "math" || axis.name == "science.physics",
                                "trained" => axis.name != "math",
                                _ => axis.name == "math",
                            },
                        };
                        let mut o = answered(t, AblationArm::FrozenBaseline, passed);
                        o.request_ids = vec![format!("{}-{}", e.name, t.item_id)];
                        o
                    })
                })
                .collect();
            analyze_outcomes(&cfg, outcomes).unwrap()
        })
        .collect()
}

#[test]
fn held_out_winner_cannot_change_selection_or_override_protection() {
    let p = plan();
    p.validate().unwrap();
    let a = archive(&p, reports(&p)).unwrap();
    assert_eq!(a.frontier, ["edit"]);
    assert_eq!(a.candidates[1].protected_regressions, ["math"]);
    assert_eq!(a.candidates[1].held_out["math"].candidate.passes, 1);
    assert!(a.candidates[1].held_out["math"].inconclusive);
    assert!(!a.publishable && !a.trainable);
    assert_eq!(a.qualification_status, "unverified_exploratory");
}

#[test]
fn reject_mismatched_or_replayed_evidence() {
    let p = plan();
    let mut r = reports(&p);
    r[0].outcomes[0].passed ^= true;
    assert!(archive(&p, r).is_err());
    let mut r = reports(&p);
    r.swap(0, 1);
    assert!(archive(&p, r).is_err());
    let mut duplicate = plan();
    duplicate.candidates[0]
        .name
        .clone_from(&duplicate.baseline.name);
    assert!(archive(&duplicate, reports(&duplicate)).is_err());
}

#[test]
fn validate_entire_panel_before_any_engine_call() {
    let mut p = plan();
    p.dimensions[0].tasks[0].family = "holdout".into();
    assert!(p.validate().is_err());
    let mut p = plan();
    p.dimensions[0].name = "science..physics".into();
    assert!(p.validate().is_err());
    let mut p = plan();
    p.candidates[0].checkpoint_sha256 = "A".repeat(64);
    assert!(p.validate().is_err());
    let mut p = plan();
    p.max_tokens = 0;
    assert!(p.validate().is_err());
}

#[test]
fn incomplete_axis_cannot_enter_the_frontier() {
    let p = plan();
    let r = reports(&p);
    let mut missing = r[1].outcomes[0].clone();
    missing.host_contention.invalidated = true;
    let item = &r[0].outcomes[0];
    assert!(measure(&p.dimensions[0], Split::Select, &[(item, &missing)]).is_err());
}

#[test]
fn radar_paginates_and_never_includes_task_text() {
    let mut p = plan();
    for i in 4..10 {
        let mut tasks = p.dimensions[0].tasks.clone();
        for t in &mut tasks {
            t.item_id = format!("{i}-{}", t.item_id);
        }
        p.dimensions.push(Dimension {
            name: format!("math.topic{i}"),
            target_pct: 90.0,
            protected: false,
            tasks,
        });
    }
    for (count, pages) in [(10, 4), (3, 2), (1, 2)] {
        p.dimensions.truncate(count);
        p.validate().unwrap();
        let a = archive(&p, reports(&p)).unwrap();
        let mut svg = Vec::new();
        radar::write(&a, &mut svg).unwrap();
        let s = String::from_utf8(svg).unwrap();
        assert_eq!(s.matches("EXPLORATORY").count(), pages);
        assert_eq!(s.contains("<polygon"), count >= 3);
        assert!(!s.contains("derivative"));
        assert!(!s.contains("integral"));
    }
}

#[tokio::test]
async fn refuses_to_overwrite_an_archive() {
    let existing = tempfile::NamedTempFile::new().unwrap();
    let err = run(plan(), None, existing.path(), None).await.unwrap_err();
    assert!(err.to_string().contains("already exists"));
}
