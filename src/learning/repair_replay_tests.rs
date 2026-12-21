use super::*;

// CPU-only paired localization assay. No text from memory is executed.
// Only the index of a fixture file can affect the generated Rust source.
#[test]
fn one_edit_localization() {
    use crate::learning::SessionLearning;

    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let project = ProjectLearning::init(root, true).unwrap();
    let mut obs = project.observer(WeightScope::Project);
    let tasks: Vec<_> = ["invoice", "session", "archive", "upload"]
        .into_iter()
        .flat_map(|a| {
            ["quota", "window", "limit"]
                .into_iter()
                .map(move |b| (a, b))
        })
        .collect();
    let files: Vec<_> = (0..tasks.len()).map(|i| format!("unit{i}.rs")).collect();
    for (i, (a, b)) in tasks.iter().enumerate() {
        let cmd = format!("cargo test {a}_{b}");
        for (id, name, input, failed) in [
            ("red", "Bash", json!({"command":cmd}), true),
            ("fix", "Edit", json!({"file_path": &files[i]}), false),
            ("green", "Bash", json!({"command":cmd}), false),
        ] {
            obs.observe_event(Kind::ToolCall, &json!({"id":id,"name":name,"input":input}));
            obs.observe_event(Kind::Log,&json!({"type":"tool-result","toolUseId":id,"isError":failed,"output":if failed {"error: underflow"} else {"ok"}}));
        }
    }
    assert_eq!(obs.captured_facts(), tasks.len());
    drop(obs);
    let mut suite = String::new();
    for (i, (a, b)) in tasks.iter().enumerate() {
        let query = format!("The {a} {b} boundary should include equality");
        let sl = SessionLearning::activate(root, true, Some(&query)).unwrap();
        let first = sl
            .context
            .as_deref()
            .unwrap()
            .lines()
            .find(|l| l.contains("Resolved failure"))
            .unwrap();
        let selected = files.iter().position(|file| first.contains(file)).unwrap();
        let dir = root.join(format!("case{i}"));
        std::fs::create_dir(&dir).unwrap();
        let source = "pub fn accepts(n:u32, cap:u32)->bool { n < cap }";
        for (j, file) in files.iter().enumerate() {
            let path = dir.join(file);
            std::fs::write(&path, source).unwrap();
            if j == selected {
                std::fs::write(&path, source.replace(" < ", " <= ")).unwrap();
            }
            suite.push_str(&format!("#[path=\"case{i}/{file}\"] mod m{i}_{j};\n"));
        }
        suite.push_str(&format!("#[test] fn check_{i}() {{\n"));
        for j in 0..files.len() {
            suite.push_str(&format!("assert!(m{i}_{j}::accepts(2,3));assert!(!m{i}_{j}::accepts(4,3));assert_eq!(m{i}_{j}::accepts(3,3),{});\n",i==j));
        }
        suite.push_str("}\n");
    }
    std::fs::write(root.join("suite.rs"), suite).unwrap();
    let exe = root.join(format!("checks{}", std::env::consts::EXE_SUFFIX));
    let rustc = crate::exe::find("rustc").unwrap_or_else(|| std::path::PathBuf::from("rustc"));
    let compiled = crate::exe::command(rustc)
        .current_dir(root)
        .args(["--test", "suite.rs", "-o"])
        .arg(&exe)
        .output()
        .unwrap();
    assert!(
        compiled.status.success(),
        "{}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    let result = crate::exe::command(&exe)
        .arg("--test-threads=1")
        .output()
        .unwrap();
    let report = String::from_utf8_lossy(&result.stdout);
    let passed = report
        .lines()
        .filter(|line| line.starts_with("test check_") && line.ends_with(" ... ok"))
        .count();
    println!("localization compiled=12 passed={passed}");
    assert!(result.status.success());
    assert_eq!(passed, 12);
}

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
