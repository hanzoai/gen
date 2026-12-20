//! End-to-end CLI tests for `gen weights ...` status, secret hygiene, Pending/no-fake-weights
//! behavior, agent scope isolation, and disk budget enforcement.

use std::process::Command;

use hanzo_gen::learning::{
    load_project_config, save_project_config, CompileOptions, ProjectLearning, WeightScope,
};

fn gen_bin() -> &'static str {
    env!("CARGO_BIN_EXE_gen")
}

#[test]
fn gen_weights_cli_status_secret_rejection_pending_and_agent_isolation() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    // 1. Initial read-only status must succeed and not mutate disk.
    let st0 = Command::new(gen_bin())
        .args(["weights", "status"])
        .current_dir(dir)
        .output()
        .expect("run gen weights status");
    assert!(st0.status.success(), "stderr: {}", String::from_utf8_lossy(&st0.stderr));
    let st0_out = String::from_utf8_lossy(&st0.stdout);
    assert!(st0_out.contains("model: zen7"), "{st0_out}");
    assert!(st0_out.contains("upload_weights=false"), "{st0_out}");
    assert!(st0_out.contains("exclude_secrets=true"), "{st0_out}");
    assert!(!dir.join(".hanzo").exists(), "status must stay read-only");

    // 2. Reject secret-bearing fact on CLI without echoing raw secret.
    let bad = Command::new(gen_bin())
        .args(["weights", "learn", "Use sk-live-secret1234567890abcdef in prod"])
        .current_dir(dir)
        .output()
        .expect("run gen weights learn with secret");
    assert!(!bad.status.success(), "secret fact must fail");
    let bad_err = String::from_utf8_lossy(&bad.stderr);
    assert!(
        !bad_err.contains("sk-live-secret1234567890abcdef"),
        "must not echo secret: {bad_err}"
    );

    // 3. Learn verified project fact -> compile without compiler yields Pending & ZERO weight files.
    let l1 = Command::new(gen_bin())
        .args(["weights", "learn", "Zen 7 requires real compiled delta artifacts"])
        .current_dir(dir)
        .output()
        .expect("run gen weights learn");
    assert!(l1.status.success(), "stderr: {}", String::from_utf8_lossy(&l1.stderr));
    assert!(dir.join(".hanzo/.gitignore").is_file());
    assert!(dir.join(".hanzo/memory/facts.jsonl").is_file());

    let c1 = Command::new(gen_bin())
        .args([
            "weights",
            "compile",
            "--compiler-bin",
            "/nonexistent/zen7_semantic_compiler",
            "--json",
        ])
        .current_dir(dir)
        .output()
        .expect("run gen weights compile");
    assert!(c1.status.success(), "stderr: {}", String::from_utf8_lossy(&c1.stderr));
    let rev1_json: serde_json::Value = serde_json::from_slice(&c1.stdout).unwrap();
    let rev1 = rev1_json["rev"].as_str().unwrap().to_string();
    assert_eq!(rev1_json["status"].as_str(), Some("pending"));
    assert_eq!(
        rev1_json["pending_reason"].as_str(),
        Some("compiler_unavailable")
    );
    assert!(rev1_json["artifacts"].is_null());

    // 4. Status and history clearly display `pending`.
    let st1 = Command::new(gen_bin())
        .args(["weights", "status"])
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(st1.status.success());
    let st1_out = String::from_utf8_lossy(&st1.stdout);
    assert!(st1_out.contains("1 pending"), "{st1_out}");

    let hist = Command::new(gen_bin())
        .args(["weights", "history"])
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(hist.status.success());
    let hist_out = String::from_utf8_lossy(&hist.stdout);
    assert!(
        hist_out.contains(&rev1) && hist_out.contains("status=pending"),
        "{hist_out}"
    );

    // 5. Eval on Pending fails (non-zero exit with outcome=pending); promote fails closed!
    let e1 = Command::new(gen_bin())
        .args(["weights", "eval", "--rev", &rev1])
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(!e1.status.success(), "eval on pending revision must not pass");
    let e1_err = String::from_utf8_lossy(&e1.stderr);
    assert!(e1_err.contains("outcome=pending"));
    assert!(e1_err.contains("local, unverified"), "a local score says so: {e1_err}");

    let p1 = Command::new(gen_bin())
        .args(["weights", "promote", "--rev", &rev1, "--force"])
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(!p1.status.success(), "promote on pending revision must fail closed");

    // 6. Per-agent scope isolation via `--agent architect` stays separate from project scope.
    assert!(Command::new(gen_bin())
        .args([
            "weights",
            "learn",
            "Architect prefers modular crate boundaries",
            "--agent",
            "architect",
        ])
        .current_dir(dir)
        .status()
        .unwrap()
        .success());
    let ca = Command::new(gen_bin())
        .args([
            "weights",
            "compile",
            "--agent",
            "architect",
            "--compiler-bin",
            "/nonexistent/zen7_semantic_compiler",
        ])
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(ca.status.success(), "stderr: {}", String::from_utf8_lossy(&ca.stderr));
    assert!(String::from_utf8_lossy(&ca.stdout).contains("PENDING"));
    assert!(dir
        .join(".hanzo/weights/agents/architect/manifest.toml")
        .is_file());
}

#[tokio::test]
async fn compile_enforces_max_weights_mb_budget() {
    let tmp = tempfile::tempdir().unwrap();
    let pl = ProjectLearning::init(tmp.path(), true).unwrap();
    pl.learn("Budget test fact", WeightScope::Project, vec![]).unwrap();

    // Create a 2 MiB dummy file inside `.hanzo/weights/` and set `max_weights_mb = 1`.
    let weights_dir = tmp.path().join(".hanzo/weights");
    std::fs::write(weights_dir.join("existing.bin"), vec![0u8; 2 * 1024 * 1024]).unwrap();

    let mut cfg = load_project_config(tmp.path()).unwrap();
    cfg.learning.budget.max_weights_mb = 1;
    save_project_config(tmp.path(), &cfg).unwrap();

    let pl_tight = ProjectLearning::open(tmp.path()).unwrap();
    let err = pl_tight
        .compile(CompileOptions::default())
        .await
        .expect_err("compile must refuse when disk budget is exceeded");
    assert!(format!("{err:#}").contains("weights budget exceeded"), "{err:#}");
}
