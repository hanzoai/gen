//! End-to-end integration tests for `gen weights ...` CLI & budget enforcement.

use std::process::Command;

use hanzo_gen::learning::{
    load_project_config, save_project_config, CompileOptions, ProjectLearning, WeightScope,
    KNOWLEDGE_SAFETENSORS_FILE, PROJECT_HMEM_FILE, SKILLS_SAFETENSORS_FILE,
};

fn gen_bin() -> &'static str {
    env!("CARGO_BIN_EXE_gen")
}

#[test]
fn gen_weights_cli_end_to_end_lifecycle_and_agent_isolation() {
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

    // 2. Reject secret-bearing fact on CLI.
    let bad = Command::new(gen_bin())
        .args(["weights", "learn", "Use sk-live-secret1234567890abcdef in prod"])
        .current_dir(dir)
        .output()
        .expect("run gen weights learn with secret");
    assert!(!bad.status.success(), "secret fact must fail");
    let bad_err = String::from_utf8_lossy(&bad.stderr);
    assert!(!bad_err.contains("sk-live-secret1234567890abcdef"), "must not echo secret: {bad_err}");

    // 3. Learn verified project fact 1 -> compile rev1.
    let l1 = Command::new(gen_bin())
        .args(["weights", "learn", "Zen 7 uses deterministic Safetensors deltas"])
        .current_dir(dir)
        .output()
        .expect("run gen weights learn");
    assert!(l1.status.success(), "stderr: {}", String::from_utf8_lossy(&l1.stderr));
    assert!(dir.join(".hanzo/.gitignore").is_file());
    assert!(dir.join(".hanzo/memory/facts.jsonl").is_file());

    let c1 = Command::new(gen_bin())
        .args(["weights", "compile", "--json"])
        .current_dir(dir)
        .output()
        .expect("run gen weights compile");
    assert!(c1.status.success(), "stderr: {}", String::from_utf8_lossy(&c1.stderr));
    let rev1_json: serde_json::Value = serde_json::from_slice(&c1.stdout).unwrap();
    let rev1 = rev1_json["rev"].as_str().unwrap().to_string();

    // 4. Promote before eval is blocked.
    let blocked = Command::new(gen_bin())
        .args(["weights", "promote", "--rev", &rev1])
        .current_dir(dir)
        .output()
        .expect("run blocked promote");
    assert!(!blocked.status.success(), "unverified promote must fail");

    // 5. Eval -> promote rev1.
    let e1 = Command::new(gen_bin())
        .args(["weights", "eval", "--rev", &rev1])
        .current_dir(dir)
        .output()
        .expect("run eval rev1");
    assert!(e1.status.success(), "stderr: {}", String::from_utf8_lossy(&e1.stderr));
    assert!(String::from_utf8_lossy(&e1.stdout).contains("PASS"));

    let p1 = Command::new(gen_bin())
        .args(["weights", "promote", "--rev", &rev1])
        .current_dir(dir)
        .output()
        .expect("run promote rev1");
    assert!(p1.status.success(), "stderr: {}", String::from_utf8_lossy(&p1.stderr));

    let cur = dir.join(".hanzo/weights/current");
    let rev1_hmem = std::fs::read(cur.join(PROJECT_HMEM_FILE)).unwrap();
    let rev1_know = std::fs::read(cur.join(KNOWLEDGE_SAFETENSORS_FILE)).unwrap();
    let rev1_skil = std::fs::read(cur.join(SKILLS_SAFETENSORS_FILE)).unwrap();

    // 6. Learn fact 2 -> compile rev2 -> eval -> promote -> history -> rollback to rev1.
    let l2 = Command::new(gen_bin())
        .args(["weights", "learn", "Always verify receipts before promotion"])
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(l2.status.success());

    let c2 = Command::new(gen_bin())
        .args(["weights", "compile", "--json"])
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(c2.status.success());
    let rev2_json: serde_json::Value = serde_json::from_slice(&c2.stdout).unwrap();
    let rev2 = rev2_json["rev"].as_str().unwrap().to_string();
    assert_ne!(rev1, rev2);

    assert!(Command::new(gen_bin()).args(["weights", "eval", "--rev", &rev2]).current_dir(dir).status().unwrap().success());
    assert!(Command::new(gen_bin()).args(["weights", "promote", "--rev", &rev2]).current_dir(dir).status().unwrap().success());
    assert_ne!(std::fs::read(cur.join(PROJECT_HMEM_FILE)).unwrap(), rev1_hmem);

    let hist = Command::new(gen_bin())
        .args(["weights", "history"])
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(hist.status.success());
    let hist_out = String::from_utf8_lossy(&hist.stdout);
    assert!(hist_out.contains(&rev1) && hist_out.contains(&rev2), "{hist_out}");

    let rb = Command::new(gen_bin())
        .args(["weights", "rollback"])
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(rb.status.success(), "stderr: {}", String::from_utf8_lossy(&rb.stderr));
    assert_eq!(std::fs::read(cur.join(PROJECT_HMEM_FILE)).unwrap(), rev1_hmem);
    assert_eq!(std::fs::read(cur.join(KNOWLEDGE_SAFETENSORS_FILE)).unwrap(), rev1_know);
    assert_eq!(std::fs::read(cur.join(SKILLS_SAFETENSORS_FILE)).unwrap(), rev1_skil);

    // 7. Per-agent scope isolation via `--agent architect`.
    assert!(Command::new(gen_bin())
        .args(["weights", "learn", "Architect prefers modular crate boundaries", "--agent", "architect"])
        .current_dir(dir)
        .status()
        .unwrap()
        .success());
    assert!(Command::new(gen_bin())
        .args(["weights", "compile", "--agent", "architect"])
        .current_dir(dir)
        .status()
        .unwrap()
        .success());
    assert!(Command::new(gen_bin())
        .args(["weights", "eval", "--agent", "architect"])
        .current_dir(dir)
        .status()
        .unwrap()
        .success());
    assert!(Command::new(gen_bin())
        .args(["weights", "promote", "--agent", "architect"])
        .current_dir(dir)
        .status()
        .unwrap()
        .success());
    assert!(dir.join(".hanzo/weights/agents/architect/current/project.hmem").is_file());
    // Shared project current remains byte-exact rev1.
    assert_eq!(std::fs::read(cur.join(PROJECT_HMEM_FILE)).unwrap(), rev1_hmem);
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
