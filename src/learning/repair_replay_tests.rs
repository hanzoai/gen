use super::*;

// Synthetic tool events only. Tests the attribution of project memory, not model quality.
#[test]
fn repair_memory_replay() {
    let mut positive = 0;
    let mut false_positive = 0;
    let mut recovered = 0;
    let mut leaked = 0;
    for cmd in [
        "cargo test",
        "pytest",
        "go test",
        "npm test",
        "pnpm test",
        "rspec",
        "jest",
        "ctest",
    ] {
        for case in ["same", "other", "unknown", "long"] {
            let tmp = tempfile::tempdir().unwrap();
            let other = tempfile::tempdir().unwrap();
            let pl = ProjectLearning::init(tmp.path(), true).unwrap();
            let mut obs = pl.observer(WeightScope::Project);
            let prefix = if case == "long" {
                "a".repeat(180)
            } else {
                String::new()
            };
            let original = format!("{cmd} {prefix}parser");
            let retry = if matches!(case, "other" | "long") {
                format!("{cmd} {prefix}renderer")
            } else {
                original.clone()
            };
            let mut event = |id: &str, name: &str, input: Value, status: Option<bool>| {
                obs.observe_event(Kind::ToolCall, &json!({"id":id,"name":name,"input":input}));
                let mut log = json!({"type":"tool-result","toolUseId":id,"output":if status == Some(true) {"error: parser failed"} else {"ok"}});
                if let Some(error) = status {
                    log["isError"] = json!(error);
                }
                obs.observe_event(Kind::Log, &log);
            };
            event("fail", "Bash", json!({"command":original}), Some(true));
            event(
                "edit",
                "Edit",
                json!({"file_path":"src/parser.rs"}),
                Some(false),
            );
            event(
                "retry",
                "Bash",
                json!({"command":retry}),
                if case == "unknown" { None } else { Some(false) },
            );
            let remembered = || {
                ProjectLearning::init(tmp.path(), true)
                    .unwrap()
                    .recall_context(None, 16)
                    .unwrap()
                    .unwrap_or_default()
                    .contains("Resolved failure")
            };
            if case == "same" {
                positive += usize::from(remembered());
            } else {
                false_positive += usize::from(remembered());
                event("confirm", "Bash", json!({"command":original}), Some(false));
                recovered += usize::from(remembered());
            }
            leaked += usize::from(
                ProjectLearning::init(other.path(), true)
                    .unwrap()
                    .recall_context(None, 16)
                    .unwrap()
                    .is_some(),
            );
        }
    }
    println!("repair_memory positive={positive}/8 false_positive={false_positive}/24 recovered={recovered}/24 leaked={leaked}/32");
    assert_eq!((positive, false_positive, recovered, leaked), (8, 0, 24, 0));
}

// All modules are queried once, including the most recent ones. The query
// names a subsystem but never supplies the repair path or test command.
#[test]
fn repair_recall_across_sessions() {
    use crate::learning::SessionLearning;
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let pl = ProjectLearning::init(root, true).unwrap();
    let mut obs = pl.observer(WeightScope::Project);
    let modules = [
        "parser",
        "renderer",
        "billing",
        "search",
        "storage",
        "profile",
        "timeline",
        "calendar",
        "transport",
        "gateway",
        "client",
        "scheduler",
        "metadata",
        "ingest",
        "comments",
        "catalog",
        "publisher",
        "inspector",
        "worker",
        "analytics",
        "routing",
        "accounts",
        "scanner",
        "sync",
        "archive",
        "reports",
        "indexer",
        "workspace",
        "sessions",
        "history",
        "planner",
        "exports",
    ];
    assert!(pl.recall_context(None, 24).unwrap().is_none());
    for (i, module) in modules.iter().enumerate() {
        let command = format!("cargo test {module}");
        for (id, name, input, error) in [
            ("before", "Bash", json!({"command":command}), true),
            (
                "edit",
                "Edit",
                json!({"file_path":format!("src/unit{i}.rs")}),
                false,
            ),
            ("after", "Bash", json!({"command":command}), false),
        ] {
            obs.observe_event(Kind::ToolCall, &json!({"id":id,"name":name,"input":input}));
            obs.observe_event(Kind::Log,&json!({"type":"tool-result","toolUseId":id,"isError":error,"output":if error {"error: mismatch"} else {"ok"}}));
        }
    }
    assert_eq!(obs.captured_facts(), 32);
    drop(obs);
    let control = pl.recall_context(None, 24).unwrap().unwrap();
    let mut hits = [[0usize; 2]; 2];
    for (i, module) in modules.iter().enumerate() {
        let query = format!("Investigate a new {module} regression");
        let sl = SessionLearning::activate(root, true, Some(&query)).unwrap();
        for (arm, ctx) in [control.as_str(), sl.context.as_deref().unwrap()]
            .iter()
            .enumerate()
        {
            let target = format!("src/unit{i}.rs");
            let mut ranks = ctx.lines().filter(|line| line.contains("Resolved failure"));
            assert_eq!(ranks.clone().count(), 24);
            hits[arm][0] += usize::from(ranks.clone().next().unwrap().contains(&target));
            hits[arm][1] += usize::from(ranks.any(|line| line.contains(&target)));
        }
    }
    println!(
        "repair_recall n=32 control={:?} task={:?}",
        hits[0], hits[1]
    );
    assert_eq!(hits, [[1, 24], [32, 32]]);
}
