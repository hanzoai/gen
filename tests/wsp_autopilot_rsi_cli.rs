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

    // Fail-closed rejection of docker / runc / orbstack / colima via CLI.
    for bad in ["docker", "runc", "orbstack", "colima"] {
        let bad_run = Command::new(gen_bin())
            .args(["rsi", "run", "--sandbox", bad, "--json"])
            .output()
            .expect("run gen rsi run with forbidden sandbox");
        assert!(
            !bad_run.status.success(),
            "CLI must reject forbidden sandbox '{bad}'"
        );
    }

    // Valid hanzo-vm run + AntiTamperSeal verification roundtrip.
    let dir = tempfile::tempdir().unwrap();
    let report_path = dir.path().join("rsi_report.json");
    let ok_run = Command::new(gen_bin())
        .args([
            "rsi",
            "run",
            "--run-id",
            "cli-smoke-1",
            "--sandbox",
            "hanzo-vm",
            "--out",
            report_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run gen rsi run --sandbox hanzo-vm");
    assert!(ok_run.status.success());

    let verify = Command::new(gen_bin())
        .args([
            "rsi",
            "verify-seal",
            "--report",
            report_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run gen rsi verify-seal");
    assert!(verify.status.success());
    let vjson: Value = serde_json::from_slice(&verify.stdout).expect("parse verify JSON");
    assert_eq!(vjson["verified"], true);
}
