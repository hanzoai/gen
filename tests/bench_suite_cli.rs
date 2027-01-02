//! End-to-end CLI integration tests for `gen bench {code, reward, stats, sync}`.

use std::process::Command;

use serde_json::{json, Value};

fn gen_bin() -> &'static str {
    env!("CARGO_BIN_EXE_gen")
}

fn hanzo_bench_bin() -> &'static str {
    env!("CARGO_BIN_EXE_hanzo-bench")
}

#[test]
fn hanzo_bench_binary_help_version_and_bench_compat() {
    let ver = Command::new(hanzo_bench_bin())
        .arg("--version")
        .output()
        .expect("run hanzo-bench --version");
    assert!(ver.status.success(), "{}", String::from_utf8_lossy(&ver.stderr));
    let ver_txt = String::from_utf8_lossy(&ver.stdout);
    assert!(ver_txt.starts_with("hanzo-bench "), "{ver_txt}");

    let top_help = Command::new(hanzo_bench_bin())
        .arg("--help")
        .output()
        .expect("run hanzo-bench --help");
    assert!(top_help.status.success(), "{}", String::from_utf8_lossy(&top_help.stderr));
    let top_txt = String::from_utf8_lossy(&top_help.stdout);
    assert!(top_txt.contains("hanzo-bench"), "{top_txt}");
    assert!(top_txt.contains("hanzo-bench bench ..."), "{top_txt}");

    let bench_help = Command::new(hanzo_bench_bin())
        .args(["bench", "--help"])
        .output()
        .expect("run hanzo-bench bench --help");
    assert!(bench_help.status.success(), "{}", String::from_utf8_lossy(&bench_help.stderr));
    let bench_txt = String::from_utf8_lossy(&bench_help.stdout);
    assert!(bench_txt.contains("Usage: hanzo-bench bench"), "{bench_txt}");
    assert!(bench_txt.contains("code"), "{bench_txt}");
    assert!(bench_txt.contains("stats"), "{bench_txt}");

    let gen_mc = Command::new(gen_bin())
        .args(["bench", "stats", "--new-only", "15", "--old-only", "2"])
        .output()
        .expect("run gen bench stats");
    let hb_mc = Command::new(hanzo_bench_bin())
        .args(["bench", "stats", "--new-only", "15", "--old-only", "2"])
        .output()
        .expect("run hanzo-bench bench stats");
    assert!(gen_mc.status.success());
    assert!(hb_mc.status.success(), "{}", String::from_utf8_lossy(&hb_mc.stderr));
    assert_eq!(gen_mc.stdout, hb_mc.stdout);
}

#[test]
fn bench_cli_help_lists_all_four_subcommands() {
    let out = Command::new(gen_bin())
        .args(["bench", "--help"])
        .output()
        .expect("run gen bench --help");
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("code"), "{text}");
    assert!(text.contains("reward"), "{text}");
    assert!(text.contains("export-rlvr"), "{text}");
    assert!(text.contains("stats"), "{text}");
    assert!(text.contains("sync"), "{text}");
}

#[test]
fn bench_stats_cli_wilson_and_mcnemar_exact() {
    // 1. Exact McNemar(15, 2) == 0.002349853515625
    let mc = Command::new(gen_bin())
        .args(["bench", "stats", "--new-only", "15", "--old-only", "2"])
        .output()
        .expect("run gen bench stats mcnemar");
    assert!(mc.status.success(), "{}", String::from_utf8_lossy(&mc.stderr));
    let v: Value = serde_json::from_slice(&mc.stdout).expect("parse mcnemar json");
    let p = v["p_value"].as_f64().unwrap();
    assert!((p - 0.002_349_853_515_625).abs() < 1e-12, "got {p}");
    assert_eq!(v["significant_01"], true);

    // 2. Exact Wilson CI(50, 100)
    let w = Command::new(gen_bin())
        .args(["bench", "stats", "--passed", "50", "--total", "100"])
        .output()
        .expect("run gen bench stats wilson");
    assert!(w.status.success(), "{}", String::from_utf8_lossy(&w.stderr));
    let wv: Value = serde_json::from_slice(&w.stdout).expect("parse wilson json");
    assert!((wv["rate"].as_f64().unwrap() - 0.5).abs() < 1e-12);
    assert!(wv["lower"].as_f64().unwrap() > 0.40 && wv["upper"].as_f64().unwrap() < 0.60);
}

#[test]
fn bench_reward_cli_scores_parallel_rollouts_and_normalizes_grpo_advantages() {
    let dir = tempfile::tempdir().unwrap();
    let in_path = dir.path().join("rollouts.jsonl");
    let out_path = dir.path().join("scored.jsonl");
    let sum_path = dir.path().join("summary.json");

    let rows = [
        json!({
            "prompt_id": "p1",
            "prompt": "Read two integers and print their sum.",
            "group_id": "g1",
            "candidate_id": "c_pass",
            "candidate_code": "a, b = map(int, input().split())\nprint(a + b)",
            "public_tests": [{"input": "1 2\n", "output": "3\n"}],
            "hidden_tests": [{"input": "10 25\n", "output": "35\n"}],
            "tle_ms": 1000,
            "forbid_imports": ["os"]
        }),
        json!({
            "prompt_id": "p1",
            "group_id": "g1",
            "candidate_id": "c_pub",
            "candidate_code": "print(3)",
            "public_tests": [{"input": "1 2\n", "output": "3\n"}],
            "hidden_tests": [{"input": "10 25\n", "output": "35\n"}],
            "tle_ms": 1000,
            "forbid_imports": ["os"]
        }),
        json!({
            "prompt_id": "p1",
            "group_id": "g1",
            "candidate_id": "c_wrong",
            "candidate_code": "print(0)",
            "public_tests": [{"input": "1 2\n", "output": "3\n"}],
            "hidden_tests": [{"input": "10 25\n", "output": "35\n"}],
            "tle_ms": 1000,
            "forbid_imports": ["os"]
        }),
        json!({
            "prompt_id": "p1",
            "group_id": "g1",
            "candidate_id": "c_forbid",
            "candidate_code": "import os\nprint(3)",
            "public_tests": [{"input": "1 2\n", "output": "3\n"}],
            "hidden_tests": [{"input": "10 25\n", "output": "35\n"}],
            "tle_ms": 1000,
            "forbid_imports": ["os"]
        }),
    ];
    let body = rows
        .iter()
        .map(|r| r.to_string())
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&in_path, body).unwrap();

    let out = Command::new(gen_bin())
        .args([
            "bench",
            "reward",
            "--input",
            in_path.to_str().unwrap(),
            "--out-jsonl",
            out_path.to_str().unwrap(),
            "--summary-json",
            sum_path.to_str().unwrap(),
        ])
        .output()
        .expect("run gen bench reward");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));

    let summary: Value = serde_json::from_slice(&out.stdout).expect("parse reward summary");
    assert_eq!(summary["total_rollouts"], 4);
    assert_eq!(summary["groups"], 1);
    assert!(summary["rollouts_per_sec"].as_f64().unwrap() > 0.0);
    assert_eq!(summary["output_jsonl_sha256"].as_str().unwrap().len(), 64);

    let scored_text = std::fs::read_to_string(&out_path).unwrap();
    let scored: Vec<Value> = scored_text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(scored.len(), 4);
    assert_eq!(scored[0]["prompt"], "Read two integers and print their sum.");
    assert_eq!(
        scored[0]["completion"],
        "a, b = map(int, input().split())\nprint(a + b)"
    );
    assert_eq!(scored[0]["reward"], 1.0);
    assert_eq!(scored[1]["reward"], 0.25);
    assert_eq!(scored[2]["reward"], 0.0);
    assert_eq!(scored[3]["reward"], -0.5);

    let adv_sum: f64 = scored
        .iter()
        .map(|r| r["advantage"].as_f64().unwrap())
        .sum();
    assert!(adv_sum.abs() < 1e-10, "GRPO advantage sum must be ~0, got {adv_sum}");
}

#[test]
fn bench_export_rlvr_cli_expands_multiturn_and_decontaminates() {
    let dir = tempfile::tempdir().unwrap();
    let trace_dir = dir.path().join("traces");
    std::fs::create_dir_all(&trace_dir).unwrap();
    let results_path = dir.path().join("results.jsonl");
    let eval_path = dir.path().join("eval.csv");
    let out_path = dir.path().join("rlvr_out.jsonl");

    std::fs::write(
        &eval_path,
        "id,question\nleaked,\"What is the secret benchmark prompt?\"\n",
    )
    .unwrap();

    std::fs::write(
        trace_dir.join("tb_task_1.trace.json"),
        json!({
            "task_id": "tb_task_1",
            "passed": true,
            "messages": [
                {"role": "user", "content": "Inspect and fix test_math.py"},
                {"role": "assistant", "content": "Running pytest first.", "tool_calls": [{"id": "c1", "name": "bash", "arguments": "{\"cmd\":\"pytest\"}"}]},
                {"role": "tool", "content": "1 failed"},
                {"role": "assistant", "content": "Fixed bug and verified tests pass."}
            ]
        })
        .to_string(),
    )
    .unwrap();

    let rows = [
        json!({"task_id": "tb_task_1", "checkpoint": "tbench-science-v4", "passed": true}),
        json!({"task_id": "omni_abstain", "question": "Unknown obscure fact?", "prediction": "I don't know.", "abstained": true, "passed": false}),
        json!({"task_id": "omni_leaked", "question": "  what is the   secret benchmark prompt? ", "prediction": "42", "passed": true, "abstained": false}),
    ];
    std::fs::write(
        &results_path,
        rows.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("\n"),
    )
    .unwrap();

    let out = Command::new(gen_bin())
        .args([
            "bench",
            "export-rlvr",
            "--results",
            results_path.to_str().unwrap(),
            "--trace-dir",
            trace_dir.to_str().unwrap(),
            "--out",
            out_path.to_str().unwrap(),
            "--decontaminate-eval",
            eval_path.to_str().unwrap(),
        ])
        .output()
        .expect("run gen bench export-rlvr");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));

    let summary: Value = serde_json::from_slice(&out.stdout).expect("parse export-rlvr summary");
    assert_eq!(summary["exported_rows"], 3);
    assert_eq!(summary["multi_turn_expanded_rows"], 2);
    assert_eq!(summary["dropped_decontaminated"], 1);
    assert_eq!(summary["output_jsonl_sha256"].as_str().unwrap().len(), 64);

    let out_rows: Vec<Value> = std::fs::read_to_string(&out_path)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(out_rows.len(), 3);
    assert_eq!(out_rows[0]["messages"].as_array().unwrap().len(), 2);
    assert_eq!(out_rows[1]["messages"].as_array().unwrap().len(), 4);
    assert_eq!(out_rows[0]["reward"], 1.0);
    assert_eq!(out_rows[1]["reward"], 1.0);
    assert_eq!(out_rows[2]["reward"], 0.25);
}

#[test]
fn bench_code_dry_run_validates_dataset_resume_and_baseline_mcnemar() {
    let dir = tempfile::tempdir().unwrap();
    let ds_path = dir.path().join("dataset.jsonl");
    let resume_path = dir.path().join("resume.jsonl");
    let base_path = dir.path().join("baseline.jsonl");
    let out_path = dir.path().join("out.jsonl");
    let sum_path = dir.path().join("summary.json");

    let ds = [
        json!({
            "id": "prob-easy-1",
            "difficulty": "easy",
            "problem": "Add two integers.",
            "public_tests": [{"input": "1 2\n", "output": "3\n"}],
            "private_tests": [{"input": "100 200\n", "output": "300\n"}]
        }),
        json!({
            "id": "prob-hard-2",
            "difficulty": "hard",
            "problem": "Compute shortest path.",
            "public_tests": [{"input": "2 1\n1 2\n", "output": "1\n"}],
            "private_tests": [{"input": "3 2\n1 2\n2 3\n", "output": "2\n"}]
        }),
    ];
    std::fs::write(
        &ds_path,
        ds.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("\n"),
    )
    .unwrap();

    // Pre-populate prob-easy-1 as already completed in resume JSONL
    std::fs::write(
        &resume_path,
        format!(
            "{}\n",
            json!({
                "id": "prob-easy-1",
                "difficulty": "easy",
                "passed": true,
                "public_passed": 1,
                "public_total": 1,
                "private_passed": 1,
                "private_total": 1,
                "prompt_tokens": 400,
                "completion_tokens": 120,
                "reasoning_tokens": 50,
                "total_tokens": 520,
                "api_calls": 1,
                "wall_ms": 300,
                "estimated_cost_usd": 0.001,
                "winning_branch": "dp",
                "grade_detail": "ok",
                "dry_run": false
            })
        ),
    )
    .unwrap();

    // Baseline failed both
    std::fs::write(
        &base_path,
        format!(
            "{}\n{}\n",
            json!({"id": "prob-easy-1", "passed": false, "total_tokens": 900, "wall_ms": 800}),
            json!({"id": "prob-hard-2", "passed": false, "total_tokens": 1200, "wall_ms": 1100})
        ),
    )
    .unwrap();

    let out = Command::new(gen_bin())
        .args([
            "bench",
            "code",
            "--dataset",
            ds_path.to_str().unwrap(),
            "--out-jsonl",
            out_path.to_str().unwrap(),
            "--resume-jsonl",
            resume_path.to_str().unwrap(),
            "--baseline-jsonl",
            base_path.to_str().unwrap(),
            "--summary-json",
            sum_path.to_str().unwrap(),
            "--dry-run",
        ])
        .output()
        .expect("run gen bench code --dry-run");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));

    let summary: Value = serde_json::from_slice(&out.stdout).expect("parse bench code summary");
    assert_eq!(summary["dry_run"], true);
    assert_eq!(summary["zero_leakage_verified"], true);
    assert_eq!(summary["total_problems"], 2);
    assert_eq!(summary["resumed_problems"], 1);
    assert_eq!(summary["newly_evaluated"], 1);
    assert_eq!(summary["passed"], 1);
    assert_eq!(summary["baseline_comparison"]["new_only"], 1);
    assert_eq!(summary["baseline_comparison"]["old_only"], 0);
    assert_eq!(summary["summary_sha256"].as_str().unwrap().len(), 64);
    assert_eq!(summary["results_jsonl_sha256"].as_str().unwrap().len(), 64);
}

#[test]
fn bench_sync_dry_run_emits_deterministic_sha256_receipt() {
    let dir = tempfile::tempdir().unwrap();
    let art = dir.path().join("bench_results.jsonl");
    let sum = dir.path().join("bench_summary.json");
    let receipt = dir.path().join("receipt.json");
    std::fs::write(&art, "{\"id\":\"t1\",\"passed\":true}\n").unwrap();
    std::fs::write(&sum, "{\"passed\":1,\"total\":1}\n").unwrap();

    let run_once = || {
        Command::new(gen_bin())
            .args([
                "bench",
                "sync",
                "--artifact",
                art.to_str().unwrap(),
                "--summary",
                sum.to_str().unwrap(),
                "--run-id",
                "bench-cli-test-001",
                "--tag",
                "rust-native",
                "--dry-run",
                "--out-receipt",
                receipt.to_str().unwrap(),
            ])
            .output()
            .expect("run gen bench sync --dry-run")
    };

    let r1 = run_once();
    assert!(r1.status.success(), "{}", String::from_utf8_lossy(&r1.stderr));
    let r2 = run_once();
    assert!(r2.status.success(), "{}", String::from_utf8_lossy(&r2.stderr));

    let j1: Value = serde_json::from_slice(&r1.stdout).unwrap();
    let j2: Value = serde_json::from_slice(&r2.stdout).unwrap();
    assert_eq!(j1["dry_run"], true);
    assert_eq!(j1["uploaded"], false);
    assert_eq!(j1["artifact_sha256"].as_str().unwrap().len(), 64);
    assert_eq!(j1["summary_sha256"].as_str().unwrap().len(), 64);
    assert_eq!(j1["receipt_sha256"], j2["receipt_sha256"]);
    assert!(receipt.is_file());
}
