//! End-to-end CLI integration tests for `gen bench {code, reward, stats, sync}`.

use std::process::Command;

use serde_json::{json, Value};

fn gen_bin() -> &'static str {
    env!("CARGO_BIN_EXE_gen")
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

    let rows = vec![
        json!({
            "prompt_id": "p1",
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
fn bench_code_dry_run_validates_dataset_resume_and_baseline_mcnemar() {
    let dir = tempfile::tempdir().unwrap();
    let ds_path = dir.path().join("dataset.jsonl");
    let resume_path = dir.path().join("resume.jsonl");
    let base_path = dir.path().join("baseline.jsonl");
    let out_path = dir.path().join("out.jsonl");
    let sum_path = dir.path().join("summary.json");

    let ds = vec![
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

/// Serve the same chat completion to every request on a loopback port; returns the base URL.
fn serve_program(code: &'static str) -> String {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut stream = stream;
            let mut buf = vec![0u8; 1 << 16];
            let mut seen = 0;
            // Read until the request body is complete.
            loop {
                let n = stream.read(&mut buf[seen..]).unwrap_or(0);
                if n == 0 {
                    break;
                }
                seen += n;
                let head = String::from_utf8_lossy(&buf[..seen]).to_string();
                if let Some(at) = head.find("\r\n\r\n") {
                    let want = head[..at]
                        .lines()
                        .find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap()))
                        .unwrap_or(0);
                    if seen >= at + 4 + want {
                        break;
                    }
                }
            }
            let body = json!({
                "model": "stub",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": format!("```python\n{code}\n```")}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10}
            })
            .to_string();
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
        }
    });
    url
}

fn verdict_run(dir: &std::path::Path, base_url: &str, only: &str, extra: &[&str]) -> std::process::Output {
    let ds = dir.join("d.jsonl");
    let rows = [
        json!({"id": "adds", "problem": "Add.", "public_tests": [{"input": "1 2\n", "output": "3\n"}],
               "private_tests": [{"input": "4 5\n", "output": "9\n"}]}),
        json!({"id": "mults", "problem": "Multiply.", "public_tests": [{"input": "1 2\n", "output": "2\n"}],
               "private_tests": [{"input": "4 5\n", "output": "20\n"}]}),
    ];
    std::fs::write(&ds, rows.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("\n")).unwrap();
    Command::new(gen_bin())
        .args(["bench", "code", "--dataset", ds.to_str().unwrap(), "--out-jsonl"])
        .arg(dir.join("out.jsonl"))
        .args(["--only", only, "--base-url", base_url, "--parallel", "1", "--max-rounds", "1", "--verdict"])
        .args(extra)
        .output()
        .expect("run gen bench code --verdict")
}

#[test]
fn bench_code_verdict_exits_zero_on_pass_one_on_fail_two_on_error() {
    let dir = tempfile::tempdir().unwrap();
    let url = serve_program("a, b = map(int, input().split())\nprint(a + b)");
    // The stub always adds: `adds` passes, `mults` fails.
    let pass = verdict_run(dir.path(), &url, "adds", &[]);
    assert_eq!(pass.status.code(), Some(0), "{}", String::from_utf8_lossy(&pass.stderr));
    let fail = verdict_run(dir.path(), &url, "mults", &[]);
    assert_eq!(fail.status.code(), Some(1), "{}", String::from_utf8_lossy(&fail.stderr));
    let both = verdict_run(dir.path(), &url, "adds,mults", &[]);
    assert_eq!(both.status.code(), Some(1));
    // Without the flag a failed problem is still a clean exit.
    let plain = Command::new(gen_bin())
        .args(["bench", "code", "--dataset"])
        .arg(dir.path().join("d.jsonl"))
        .arg("--out-jsonl")
        .arg(dir.path().join("plain.jsonl"))
        .args(["--only", "mults", "--base-url", &url, "--parallel", "1", "--max-rounds", "1"])
        .output()
        .unwrap();
    assert_eq!(plain.status.code(), Some(0));
    // Errors: an unknown id, a missing dataset, a bad flag, an endpoint nobody listens on.
    assert_eq!(verdict_run(dir.path(), &url, "nope", &[]).status.code(), Some(2));
    assert_eq!(verdict_run(dir.path(), &url, "adds", &["--bogus"]).status.code(), Some(2));
    let missing = Command::new(gen_bin())
        .args(["bench", "code", "--dataset", "/nonexistent/d.jsonl", "--out-jsonl"])
        .arg(dir.path().join("m.jsonl"))
        .arg("--verdict")
        .output()
        .unwrap();
    assert_eq!(missing.status.code(), Some(2));
    let dead = verdict_run(dir.path(), "http://127.0.0.1:9", "adds", &[]);
    assert_eq!(dead.status.code(), Some(2), "{}", String::from_utf8_lossy(&dead.stderr));
}
