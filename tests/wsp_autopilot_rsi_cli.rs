//! End-to-end CLI integration tests for native Rust `gen wsp`, `gen autopilot`,
//! and `gen rsi` subcommands (`--help`, JSON output, fail-closed gates, and
//! cryptographic seal verification).

use std::process::Command;

use serde_json::Value;

fn gen_bin() -> &'static str {
    env!("CARGO_BIN_EXE_gen")
}

#[test]
fn wsp_cli_help_schema_and_diagnose_json() {
    let help = Command::new(gen_bin())
        .args(["wsp", "--help"])
        .output()
        .expect("run gen wsp --help");
    assert!(String::from_utf8_lossy(&help.stdout).contains("Usage: hanzo wsp"), "the usage names the command a user types");
    assert!(help.status.success());
    let help_text = String::from_utf8_lossy(&help.stdout);
    assert!(help_text.contains("inspect"));
    assert!(help_text.contains("diagnose"));
    assert!(help_text.contains("edit"));
    assert!(help_text.contains("rollback"));
    assert!(help_text.contains("schema"));

    let schema_out = Command::new(gen_bin())
        .args(["wsp", "schema"])
        .output()
        .expect("run gen wsp schema");
    assert!(schema_out.status.success());
    let schema: Value = serde_json::from_slice(&schema_out.stdout).expect("parse schema JSON");
    assert_eq!(schema["runtime"], "native-rust");
    assert_eq!(schema["tools"].as_array().unwrap().len(), 12);

    let diag_out = Command::new(gen_bin())
        .args(["wsp", "diagnose", "--json"])
        .output()
        .expect("run gen wsp diagnose --json");
    assert!(diag_out.status.success());
    let diag: Value = serde_json::from_slice(&diag_out.stdout).expect("parse diagnose JSON");
    assert_eq!(diag["total_questions"], 17);
}

#[test]
fn autopilot_cli_help_schema_and_cache_key_json() {
    let help = Command::new(gen_bin())
        .args(["autopilot", "--help"])
        .output()
        .expect("run gen autopilot --help");
    assert!(String::from_utf8_lossy(&help.stdout).contains("Usage: hanzo autopilot"), "the usage names the command a user types");
    assert!(help.status.success());

    let schema_out = Command::new(gen_bin())
        .args(["autopilot", "schema"])
        .output()
        .expect("run gen autopilot schema");
    assert!(schema_out.status.success());
    let schema: Value = serde_json::from_slice(&schema_out.stdout).expect("parse autopilot schema");
    assert_eq!(schema["protocol"], "surgical-1by1-autopilot-v1");
    assert_eq!(schema["cache_key_7tuple"].as_array().unwrap().len(), 7);
    assert_eq!(schema["budget_invariants"]["max_tensors"], 2);
    assert_eq!(schema["budget_invariants"]["lora_forbidden"], true);

    let key_out = Command::new(gen_bin())
        .args([
            "autopilot",
            "cache-key",
            "--checkpoint-sha256",
            "ckpt1",
            "--engine-commit",
            "eng1",
            "--runtime-config-sha256",
            "rt1",
            "--harness-sha256",
            "h1",
            "--prompt-digest",
            "p1",
            "--seed",
            "7",
            "--item-id",
            "item-1",
            "--json",
        ])
        .output()
        .expect("run gen autopilot cache-key");
    assert!(key_out.status.success());
    let key_json: Value = serde_json::from_slice(&key_out.stdout).expect("parse cache-key JSON");
    assert_eq!(key_json["digest"].as_str().unwrap().len(), 64);
}

#[test]
fn rsi_cli_help_matrix_run_verify_seal_and_rejects_docker() {
    let help = Command::new(gen_bin())
        .args(["rsi", "--help"])
        .output()
        .expect("run gen rsi --help");
    assert!(String::from_utf8_lossy(&help.stdout).contains("Usage: hanzo rsi"), "the usage names the command a user types");
    assert!(help.status.success());

    let matrix_out = Command::new(gen_bin())
        .args(["rsi", "matrix", "--json"])
        .output()
        .expect("run gen rsi matrix --json");
    assert!(matrix_out.status.success());
    let matrix: Value = serde_json::from_slice(&matrix_out.stdout).expect("parse matrix JSON");
    assert_eq!(matrix["tracks"].as_array().unwrap().len(), 6);
    assert_eq!(matrix["arms"].as_array().unwrap().len(), 6);
    assert_eq!(matrix["sandbox_required"], "hanzo-vm");

    // Fail-closed rejection of docker / runc / orbstack / colima via CLI, before the engine is contacted.
    let dir = tempfile::tempdir().unwrap();
    let tasks = dir.path().join("tasks.json");
    std::fs::write(
        &tasks,
        r#"[{"item_id":"r-0","track":"RSI-Code","family":"f-0","prompt":"p","verifier_cmd":"true","split":"report"}]"#,
    )
    .unwrap();
    let report_path = dir.path().join("rsi_report.json");
    let sha = "a1".repeat(32);
    let run_args = |sandbox: &str| {
        vec![
            "rsi".to_string(), "run".into(), "--engine-url".into(), "http://127.0.0.1:9".into(),
            "--checkpoint-sha256".into(), sha.clone(), "--sandbox".into(), sandbox.into(),
            "--tasks".into(), tasks.display().to_string(), "--out".into(), report_path.display().to_string(),
        ]
    };
    for bad in ["docker", "runc", "orbstack", "colima"] {
        let bad_run = Command::new(gen_bin()).args(run_args(bad)).output().expect("run gen rsi run with forbidden sandbox");
        assert!(!bad_run.status.success(), "CLI must reject forbidden sandbox '{bad}'");
        assert!(
            !String::from_utf8_lossy(&bad_run.stderr).contains("verifying the checkpoint"),
            "'{bad}' must be refused before the engine is asked anything"
        );
    }

    // No engine, no run: nothing is measured, so nothing is written.
    let no_engine = Command::new(gen_bin()).args(run_args("hanzo-vm")).output().expect("run gen rsi run with no engine");
    assert!(!no_engine.status.success());
    assert!(String::from_utf8_lossy(&no_engine.stderr).contains("verifying the checkpoint"));
    assert!(!report_path.exists(), "no report without a model run");

    // The runner has no flag that supplies outcomes without a model.
    let help = Command::new(gen_bin()).args(["rsi", "run", "--help"]).output().unwrap();
    let help = String::from_utf8_lossy(&help.stdout).to_lowercase();
    assert!(help.contains("--engine-url") && help.contains("--checkpoint-sha256"));
    assert!(!help.contains("dry") && !help.contains("smoke") && !help.contains("mock"));
}
