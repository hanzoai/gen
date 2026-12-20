//! End-to-end CLI integration tests for native Rust `gen wsp` and `gen autopilot`
//! subcommands (`--help`, JSON output, fail-closed gates).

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
