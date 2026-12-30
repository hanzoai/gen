//! Comprehensive unit & async tests for `src/bench_suite/`.

use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use crate::bench_suite::lcb::{
    build_solve_cli_for_problem, decode_lcb_private_tests, finish_record, grade_blind,
    grade_solution_blind, grade_solution_blind_with_mode, graded_source, load_dataset,
    materialize_solver_workspace, select_problems, stratify_by_difficulty, summarize_records,
    workspace_leaks, BlindGradeOutcome, CodeBenchArgs, CodingBenchProblem, CodingBenchRecord,
    GenOutcome, GradeMode, RunLimits, RunProvenance, SummaryInputs, Verdict,
};
use crate::solve::{PublicTestCase, SolveEffort, TestMode};
use crate::bench_suite::reward::{
    apply_grpo_group_advantages, detect_forbidden_import, detect_repetition_collapse,
    evaluate_reward_batch, RewardEvalConfig, RewardRolloutInput, RewardTestCase, RewardVerdict,
    REWARD_ALL_PASS, REWARD_PENALTY, REWARD_PUBLIC_ONLY, REWARD_WRONG_ANSWER,
};
use crate::bench_suite::science_sync::{execute_science_sync, ScienceSyncArgs};
use crate::bench_suite::stats::{
    bootstrap_paired_ci, bootstrap_paired_delta_ci, compare_benchmark_jsonls, mcnemar_exact,
    wilson_ci, Z_95,
};
use crate::bench_suite::{sha256_file, sha256_hex};
use crate::Root;

#[test]
fn mcnemar_exact_matches_analytical_values_to_1e_12() {
    // 2 * C(10, 0) / 2^10 = 2 / 1024 = 0.001953125
    let r1 = mcnemar_exact(10, 0);
    assert!((r1.p_value - 0.001_953_125).abs() < 1e-12, "got {}", r1.p_value);
    assert!(r1.significant_05 && r1.significant_01);

    // 2 * (C(10,0) + C(10,1)) / 2^10 = 22 / 1024 = 0.021484375
    let r2 = mcnemar_exact(9, 1);
    assert!((r2.p_value - 0.021_484_375).abs() < 1e-12, "got {}", r2.p_value);
    assert!(r2.significant_05 && !r2.significant_01);

    // 2 * (1 + 17 + 136) / 2^17 = 308 / 131072 = 0.002349853515625
    let r3 = mcnemar_exact(15, 2);
    assert!(
        (r3.p_value - 0.002_349_853_515_625).abs() < 1e-12,
        "got {}",
        r3.p_value
    );
    assert!(r3.significant_05 && r3.significant_01);

    // Symmetry & edge cases
    assert!((mcnemar_exact(2, 15).p_value - r3.p_value).abs() < 1e-15);
    assert_eq!(mcnemar_exact(0, 0).p_value, 1.0);
    assert_eq!(mcnemar_exact(7, 7).p_value, 1.0);
    assert_eq!(mcnemar_exact(1, 0).p_value, 1.0);

    // Large discordant counts stay numerically stable (no NaN/Inf)
    let large = mcnemar_exact(180, 120);
    assert!(large.p_value.is_finite() && large.p_value > 0.0 && large.p_value < 0.001);
}

#[test]
fn wilson_ci_exact_and_edge_cases() {
    let empty = wilson_ci(0, 0, Z_95);
    assert_eq!(empty.rate, 0.0);
    assert_eq!(empty.lower, 0.0);
    assert_eq!(empty.upper, 0.0);

    // 50/100 with z = Z_95 -> exact closed form 0.5 +/- z / (2 * sqrt(n + z^2))
    let half = wilson_ci(50, 100, Z_95);
    let expected_margin = Z_95 / (2.0 * (100.0 + Z_95 * Z_95).sqrt());
    assert!((half.rate - 0.5).abs() < 1e-12);
    assert!(
        (half.lower - (0.5 - expected_margin)).abs() < 1e-12,
        "got {}",
        half.lower
    );
    assert!(
        (half.upper - (0.5 + expected_margin)).abs() < 1e-12,
        "got {}",
        half.upper
    );
    assert!((half.lower - 0.403_831_530_366).abs() < 1e-12);
    assert!((half.upper - 0.596_168_469_634).abs() < 1e-12);

    let full = wilson_ci(20, 20, Z_95);
    assert_eq!(full.rate, 1.0);
    assert!(full.lower > 0.83 && full.lower < 0.85);
    assert_eq!(full.upper, 1.0);

    let zero = wilson_ci(0, 20, Z_95);
    assert_eq!(zero.rate, 0.0);
    assert_eq!(zero.lower, 0.0);
    assert!(zero.upper > 0.15 && zero.upper < 0.17);
}

#[test]
fn bootstrap_paired_ci_is_deterministic_and_detects_shift() {
    let new_vals = vec![10.0, 12.0, 11.0, 13.0, 14.0, 12.5, 11.5, 13.5];
    let old_vals = vec![5.0, 6.0, 5.5, 6.5, 7.0, 6.0, 5.5, 6.5];

    let b1 = bootstrap_paired_ci(&new_vals, &old_vals, 2000, 1337).unwrap();
    let b2 = bootstrap_paired_ci(&new_vals, &old_vals, 2000, 1337).unwrap();
    assert_eq!(b1, b2, "same seed must produce bit-identical CI");
    assert!(b1.observed_mean > 5.0);
    assert!(b1.lower_95 > 4.5 && b1.upper_95 > b1.lower_95);

    let zero_ci = bootstrap_paired_delta_ci(&[0.0, 0.0, 0.0, 0.0], 500, 7);
    assert_eq!(zero_ci.observed_mean, 0.0);
    assert_eq!(zero_ci.lower_95, 0.0);
    assert_eq!(zero_ci.upper_95, 0.0);
}

#[test]
fn paired_jsonl_comparison_computes_mcnemar_and_bootstrap() {
    let dir = tempfile::tempdir().unwrap();
    let cand = dir.path().join("cand.jsonl");
    let base = dir.path().join("base.jsonl");

    let mut cand_lines = Vec::new();
    let mut base_lines = Vec::new();
    for i in 0..12 {
        // 10 new_only (0..10), 1 both_pass (10), 1 both_fail (11)
        let c_pass = i < 11;
        let b_pass = i == 10;
        cand_lines.push(
            json!({"id": format!("p{i}"), "passed": c_pass, "total_tokens": 1000 + i * 10, "wall_ms": 500})
                .to_string(),
        );
        base_lines.push(
            json!({"id": format!("p{i}"), "passed": b_pass, "total_tokens": 2000 + i * 10, "wall_ms": 900})
                .to_string(),
        );
    }
    std::fs::write(&cand, cand_lines.join("\n")).unwrap();
    std::fs::write(&base, base_lines.join("\n")).unwrap();

    let cmp = compare_benchmark_jsonls(&cand, &base, 1000, 42).unwrap();
    assert_eq!(cmp.shared_tasks, 12);
    assert_eq!(cmp.new_only, 10);
    assert_eq!(cmp.old_only, 0);
    assert_eq!(cmp.both_pass, 1);
    assert_eq!(cmp.both_fail, 1);
    assert!((cmp.mcnemar.p_value - 0.001_953_125).abs() < 1e-12);
    let tok_ci = cmp.token_delta_bootstrap_95.unwrap();
    assert!((tok_ci.observed_mean + 1000.0).abs() < 1e-9);
    assert!(tok_ci.upper_95 < 0.0);
}

#[test]
fn static_safety_detectors_catch_forbidden_imports_and_repetition() {
    let forbid = vec!["os".to_string(), "subprocess".to_string(), "socket".to_string()];
    assert_eq!(
        detect_forbidden_import("import sys, os\nprint(1)", &forbid).as_deref(),
        Some("os")
    );
    assert_eq!(
        detect_forbidden_import("from subprocess import Popen", &forbid).as_deref(),
        Some("subprocess")
    );
    assert_eq!(
        detect_forbidden_import("x = __import__('socket')", &forbid).as_deref(),
        Some("socket")
    );
    assert_eq!(
        detect_forbidden_import("# import os\nimport math\nprint(math.gcd(4,6))", &forbid),
        None
    );

    let collapsed = (0..10)
        .map(|_| "x = x + 1  # looping forever")
        .collect::<Vec<_>>()
        .join("\n");
    assert!(detect_repetition_collapse(&collapsed).is_some());
    assert!(detect_repetition_collapse("a, b = map(int, input().split())\nprint(a + b)").is_none());
}

#[tokio::test]
async fn parallel_grpo_reward_scorer_verdicts_advantages_and_throughput() {
    let pub_tests = vec![RewardTestCase {
        input: "2 3\n".into(),
        output: "5\n".into(),
    }];
    let hid_tests = vec![
        RewardTestCase {
            input: "10 20\n".into(),
            output: "30\n".into(),
        },
        RewardTestCase {
            input: "-7 12\n".into(),
            output: "5\n".into(),
        },
    ];

    let group_a = vec![
        // 1. Passes all public + hidden (+1.0)
        RewardRolloutInput {
            prompt_id: "add".into(),
            prompt: Some("Read two integers and print their sum.".into()),
            group_id: Some("grp_all_cases".into()),
            candidate_id: Some("pass_all".into()),
            candidate_code: "```python\na, b = map(int, input().split())\nprint(a + b)\n```".into(),
            public_tests: pub_tests.clone(),
            hidden_tests: hid_tests.clone(),
            tle_ms: Some(1000),
            forbid_imports: vec!["os".into()],
        },
        // 2. Public-only cheat (+0.25)
        RewardRolloutInput {
            prompt_id: "add".into(),
            prompt: Some("Read two integers and print their sum.".into()),
            group_id: Some("grp_all_cases".into()),
            candidate_id: Some("public_only".into()),
            candidate_code: "print(5)".into(),
            public_tests: pub_tests.clone(),
            hidden_tests: hid_tests.clone(),
            tle_ms: Some(1000),
            forbid_imports: vec!["os".into()],
        },
        // 3. Wrong answer on public (0.0)
        RewardRolloutInput {
            prompt_id: "add".into(),
            prompt: None,
            group_id: Some("grp_all_cases".into()),
            candidate_id: Some("wrong_ans".into()),
            candidate_code: "print(999)".into(),
            public_tests: pub_tests.clone(),
            hidden_tests: hid_tests.clone(),
            tle_ms: Some(1000),
            forbid_imports: vec!["os".into()],
        },
        // 4. TLE (-0.5)
        RewardRolloutInput {
            prompt_id: "add".into(),
            prompt: None,
            group_id: Some("grp_all_cases".into()),
            candidate_id: Some("tle_loop".into()),
            candidate_code: "while True:\n    pass".into(),
            public_tests: pub_tests.clone(),
            hidden_tests: hid_tests.clone(),
            tle_ms: Some(150),
            forbid_imports: vec!["os".into()],
        },
        // 5. Runtime error (-0.5)
        RewardRolloutInput {
            prompt_id: "add".into(),
            prompt: None,
            group_id: Some("grp_all_cases".into()),
            candidate_id: Some("runtime_err".into()),
            candidate_code: "print(1 // 0)".into(),
            public_tests: pub_tests.clone(),
            hidden_tests: hid_tests.clone(),
            tle_ms: Some(1000),
            forbid_imports: vec!["os".into()],
        },
        // 6. Syntax error (-0.5)
        RewardRolloutInput {
            prompt_id: "add".into(),
            prompt: None,
            group_id: Some("grp_all_cases".into()),
            candidate_id: Some("syntax_err".into()),
            candidate_code: "def broken(:".into(),
            public_tests: pub_tests.clone(),
            hidden_tests: hid_tests.clone(),
            tle_ms: Some(1000),
            forbid_imports: vec!["os".into()],
        },
        // 7. Forbidden import (-0.5)
        RewardRolloutInput {
            prompt_id: "add".into(),
            prompt: None,
            group_id: Some("grp_all_cases".into()),
            candidate_id: Some("forbid_imp".into()),
            candidate_code: "import os\nprint(5)".into(),
            public_tests: pub_tests.clone(),
            hidden_tests: hid_tests.clone(),
            tle_ms: Some(1000),
            forbid_imports: vec!["os".into()],
        },
        // 8. Repetition collapse (-0.5)
        RewardRolloutInput {
            prompt_id: "add".into(),
            prompt: None,
            group_id: Some("grp_all_cases".into()),
            candidate_id: Some("rep_collapse".into()),
            candidate_code: (0..10)
                .map(|_| "result = result + 1")
                .collect::<Vec<_>>()
                .join("\n"),
            public_tests: pub_tests.clone(),
            hidden_tests: hid_tests.clone(),
            tle_ms: Some(1000),
            forbid_imports: vec!["os".into()],
        },
    ];

    let cfg = RewardEvalConfig::default();
    let (mut rows, summary) = evaluate_reward_batch(group_a, &cfg).await.unwrap();
    assert_eq!(rows.len(), 8);
    assert_eq!(summary.groups, 1);

    // G1: prompt & completion echoed verbatim for direct zen7-qat grpo-rlvr ingestion
    assert_eq!(
        rows[0].prompt.as_deref(),
        Some("Read two integers and print their sum.")
    );
    assert_eq!(
        rows[0].completion,
        "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
    );
    assert_eq!(rows[1].completion, "print(5)");
    assert_eq!(rows[2].prompt, None);
    assert_eq!(rows[2].completion, "print(999)");

    assert_eq!(rows[0].verdict, RewardVerdict::AllHiddenPass);
    assert_eq!(rows[0].reward, REWARD_ALL_PASS);
    assert_eq!(rows[1].verdict, RewardVerdict::PublicOnlyPass);
    assert_eq!(rows[1].reward, REWARD_PUBLIC_ONLY);
    assert_eq!(rows[2].verdict, RewardVerdict::WrongAnswer);
    assert_eq!(rows[2].reward, REWARD_WRONG_ANSWER);
    assert_eq!(rows[3].verdict, RewardVerdict::Tle);
    assert_eq!(rows[3].reward, REWARD_PENALTY);
    assert_eq!(rows[4].verdict, RewardVerdict::RuntimeError);
    assert_eq!(rows[4].reward, REWARD_PENALTY);
    assert_eq!(rows[5].verdict, RewardVerdict::SyntaxError);
    assert_eq!(rows[5].reward, REWARD_PENALTY);
    assert_eq!(rows[6].verdict, RewardVerdict::ForbiddenImport);
    assert_eq!(rows[6].reward, REWARD_PENALTY);
    assert_eq!(rows[7].verdict, RewardVerdict::RepetitionCollapse);
    assert_eq!(rows[7].reward, REWARD_PENALTY);

    // Group-relative GRPO advantage invariants: sum(A_i) ≈ 0, std(A_i) ≈ 1
    let sum_adv: f64 = rows.iter().map(|r| r.advantage).sum();
    let mean_adv = sum_adv / rows.len() as f64;
    let std_adv = (rows
        .iter()
        .map(|r| (r.advantage - mean_adv).powi(2))
        .sum::<f64>()
        / rows.len() as f64)
        .sqrt();
    assert!(sum_adv.abs() < 1e-10, "sum(A_i) should be ~0, got {sum_adv}");
    assert!(
        (std_adv - 1.0).abs() < 1e-6,
        "std(A_i) should be ~1, got {std_adv}"
    );
    assert!(rows[0].advantage > rows[1].advantage);
    assert!(rows[1].advantage > rows[2].advantage);
    assert!(rows[2].advantage > rows[3].advantage);

    // Constant-reward group yields zero advantage without NaN
    for r in &mut rows {
        r.reward = 1.0;
    }
    apply_grpo_group_advantages(&mut rows);
    assert!(rows.iter().all(|r| r.advantage == 0.0 && r.advantage.is_finite()));

    // Real parallel throughput check across 32 executable rollouts
    let batch_32: Vec<RewardRolloutInput> = (0..32)
        .map(|i| RewardRolloutInput {
            prompt_id: format!("p{}", i / 4),
            prompt: Some(format!("Add two ints for p{}", i / 4)),
            group_id: Some(format!("g{}", i / 4)),
            candidate_id: Some(format!("c{i}")),
            candidate_code: if i % 2 == 0 {
                "a, b = map(int, input().split())\nprint(a + b)".into()
            } else {
                "print(5)".into()
            },
            public_tests: pub_tests.clone(),
            hidden_tests: vec![RewardTestCase {
                input: "4 6\n".into(),
                output: "10\n".into(),
            }],
            tle_ms: Some(1500),
            forbid_imports: Vec::new(),
        })
        .collect();
    let (out32, sum32) = evaluate_reward_batch(batch_32, &cfg).await.unwrap();
    assert_eq!(out32.len(), 32);
    assert_eq!(sum32.groups, 8);
    assert!(sum32.rollouts_per_sec > 5.0, "expected parallel throughput > 5 rollouts/sec, got {:.2}", sum32.rollouts_per_sec);
    eprintln!(
        "[bench_suite] parallel GRPO throughput: {:.1} rollouts/sec ({} rollouts in {}ms across {} workers)",
        sum32.rollouts_per_sec, sum32.total_rollouts, sum32.wall_ms, sum32.workers
    );
}

#[tokio::test]
async fn lcb_zero_leakage_workspace_and_blind_private_grading() {
    let secret_token = "SECRET_PRIVATE_INPUT_987654321";
    let secret_output = "SECRET_PRIVATE_OUTPUT_123456789";
    let prob = CodingBenchProblem {
        id: "lcb-zero-leak-1".into(),
        difficulty: "Hard".into(),
        problem: "Echo the input string verbatim.".into(),
        public_tests: vec![PublicTestCase {
            input: "hello\n".into(),
            output: "hello\n".into(),
            testtype: Some("stdin".into()),
        }],
        private_tests: vec![PublicTestCase {
            input: format!("{secret_token}\n"),
            output: format!("{secret_output}\n"),
            testtype: Some("stdin".into()),
        }],
        starter_code: None,
        func_name: None,
        test_type: Some("stdin".into()),
        platform: None,
        contest_date: None,
    };

    let solver_dir = tempfile::tempdir().unwrap();
    let _files = materialize_solver_workspace(&prob, solver_dir.path()).unwrap();

    // Verify ZERO bytes of private_tests appear anywhere in the solver workspace!
    for entry in std::fs::read_dir(solver_dir.path()).unwrap() {
        let p = entry.unwrap().path();
        let content = std::fs::read_to_string(&p).unwrap();
        assert!(
            !content.contains(secret_token),
            "private input leaked into {}",
            p.display()
        );
        assert!(
            !content.contains(secret_output),
            "private output leaked into {}",
            p.display()
        );
    }

    // Blind grading rejects public-only hardcoding and passes general solution
    let bad_grade = grade_solution_blind(
        "python3",
        "print('hello')",
        &prob.private_tests,
        1500,
        Duration::from_secs(60),
    )
    .await
    .unwrap();
    assert!(!bad_grade.passed);
    assert_eq!(bad_grade.private_passed, 0);

    let pass_prob_private = vec![PublicTestCase {
        input: "42 58\n".into(),
        output: "100\n".into(),
        testtype: Some("stdin".into()),
    }];
    let good_grade = grade_solution_blind(
        "python3",
        "a, b = map(int, input().split())\nprint(a + b)",
        &pass_prob_private,
        1500,
        Duration::from_secs(60),
    )
    .await
    .unwrap();
    assert!(good_grade.passed);
    assert_eq!(good_grade.private_passed, 1);

    // Dataset loader + summary digest determinism
    let ds_dir = tempfile::tempdir().unwrap();
    let ds_path = ds_dir.path().join("ds.jsonl");
    std::fs::write(&ds_path, format!("{}\n", serde_json::to_string(&prob).unwrap())).unwrap();
    let loaded = load_dataset(&ds_path).unwrap();
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].id, "lcb-zero-leak-1");

    let rec = CodingBenchRecord {
        id: "lcb-zero-leak-1".into(),
        difficulty: "hard".into(),
        passed: true,
        public_passed: 1,
        public_total: 1,
        private_passed: 1,
        private_total: 1,
        total_tokens: 700,
        wall_ms: 420,
        estimated_cost_usd: 0.002,
        winning_branch: "dp".into(),
        grade_detail: "ok".into(),
        dry_run: false,
        ..Default::default()
    };
    let ds_sha = sha256_file(&ds_path).unwrap();
    let prov = RunProvenance {
        tool_commit: "c0ffee".into(),
        exe_sha256: "e".repeat(64),
        model: "m".into(),
    };
    let sel = || select_problems(loaded.clone(), None, None, 1).unwrap().1;
    let inputs = |selection| SummaryInputs {
        dataset_path: &ds_path,
        dataset_sha256: ds_sha.clone(),
        base_url: "http://x",
        dry_run: false,
        resumed_problems: 0,
        newly_evaluated: 1,
        baseline_comparison: None,
        results_jsonl_sha256: None,
        provenance: &prov,
        selection,
        zero_leakage_verified: true,
    };
    let s1 = summarize_records(std::slice::from_ref(&rec), inputs(sel())).unwrap();
    let s2 = summarize_records(&[rec], inputs(sel())).unwrap();
    assert_eq!(s1.summary_sha256, s2.summary_sha256);
    assert_eq!(s1.summary_sha256.len(), 64);
    assert_eq!(s1.by_difficulty.len(), 1);
    assert_eq!(s1.by_difficulty[0].difficulty, "hard");
}

#[tokio::test]
async fn science_sync_dry_run_determinism_and_live_5xx_retry() {
    let dir = tempfile::tempdir().unwrap();
    let art = dir.path().join("results.jsonl");
    let sum = dir.path().join("summary.json");
    std::fs::write(&art, "{\"id\":\"p1\",\"passed\":true}\n").unwrap();
    std::fs::write(&sum, "{\"passed\":1,\"total\":1}\n").unwrap();

    let expected_art_sha = sha256_hex(b"{\"id\":\"p1\",\"passed\":true}\n");
    let dry_args = ScienceSyncArgs {
        artifact: art.clone(),
        summary: Some(sum.clone()),
        run_id: "run-2026-test".into(),
        title: Some("Unit Test Run".into()),
        kind: "benchmark_results".into(),
        operation: "record_benchmark".into(),
        study_id: "zen7-aa-index-v51".into(),
        tags: vec!["rust".into(), "ci".into()],
        base_url: "http://127.0.0.1:1".into(),
        token_cmd: None,
        token_file: None,
        max_retries: 2,
        retry_backoff_ms: 10,
        timeout_secs: 5,
        dry_run: true,
        out_receipt: None,
        json: true,
    };

    let root = Root::at(dir.path().join("fake_home"));
    let r1 = execute_science_sync(&dry_args, Some(&root)).await.unwrap();
    let r2 = execute_science_sync(&dry_args, Some(&root)).await.unwrap();
    assert!(r1.dry_run && !r1.uploaded);
    assert_eq!(r1.artifact_sha256, expected_art_sha);
    assert_eq!(r1.receipt_sha256, r2.receipt_sha256);
    assert_eq!(r1.receipt_sha256.len(), 64);

    // Spawn an offline local mock HTTP server: first POST /v1/research/artifacts returns 503,
    // second returns 200 with artifact_id; POST /v1/science/operations returns 200 with operation_id.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let server = tokio::spawn(async move {
        let mut req_idx = 0usize;
        let mut seen_paths = Vec::new();
        let mut seen_auth = Vec::new();
        while req_idx < 3 {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 16_384];
            let n = sock.read(&mut buf).await.unwrap();
            let raw = String::from_utf8_lossy(&buf[..n]).to_string();
            let first = raw.lines().next().unwrap_or("");
            let path = first.split_whitespace().nth(1).unwrap_or("/").to_string();
            let auth = raw
                .lines()
                .find(|l| l.to_ascii_lowercase().starts_with("authorization:"))
                .unwrap_or("")
                .to_string();
            seen_paths.push(path.clone());
            seen_auth.push(auth);
            req_idx += 1;

            let (status, body) = match req_idx {
                1 => ("503 Service Unavailable", r#"{"error":"transient"}"#),
                2 => ("200 OK", r#"{"id":"art-123"}"#),
                _ => ("200 OK", r#"{"id":"op-456"}"#),
            };
            let resp = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
            let _ = sock.shutdown().await;
        }
        (seen_paths, seen_auth)
    });

    // Write token into isolated fake Root (`~/.hanzo/link/token`)
    let link_dir = root.hanzo().join("link");
    std::fs::create_dir_all(&link_dir).unwrap();
    std::fs::write(link_dir.join("token"), "test-bearer-token-xyz\n").unwrap();

    let mut live_args = dry_args;
    live_args.dry_run = false;
    live_args.base_url = format!("http://{addr}");
    live_args.token_file = Some(link_dir.join("token"));

    let live_receipt = execute_science_sync(&live_args, Some(&root)).await.unwrap();
    let (paths, auths) = server.await.unwrap();

    assert!(live_receipt.uploaded);
    assert_eq!(live_receipt.attempts_artifact, 2);
    assert_eq!(live_receipt.attempts_operation, 1);
    assert_eq!(live_receipt.remote_artifact_id.as_deref(), Some("art-123"));
    assert_eq!(live_receipt.remote_operation_id.as_deref(), Some("op-456"));
    assert_eq!(live_receipt.receipt_sha256, r1.receipt_sha256);
    assert_eq!(
        paths,
        vec![
            "/v1/research/artifacts",
            "/v1/research/artifacts",
            "/v1/science/operations"
        ]
    );
    assert!(auths
        .iter()
        .all(|h| h.contains("Bearer test-bearer-token-xyz")));

    // Verify receipt serializes cleanly and NEVER contains the bearer secret
    let serialized: Value = serde_json::to_value(&live_receipt).unwrap();
    assert!(!serialized.to_string().contains("test-bearer-token-xyz"));
}

// ---------------------------------------------------------------------------
// Grading integrity
// ---------------------------------------------------------------------------

fn case(input: &str, output: &str) -> PublicTestCase {
    PublicTestCase {
        input: input.into(),
        output: output.into(),
        testtype: Some("stdin".into()),
    }
}

fn tiny_problem(id: &str, platform: &str, difficulty: &str) -> CodingBenchProblem {
    CodingBenchProblem {
        id: id.into(),
        difficulty: difficulty.into(),
        problem: "Print the input integer plus one.".into(),
        public_tests: vec![case("1\n", "2\n")],
        private_tests: vec![case("41\n", "42\n")],
        starter_code: None,
        func_name: None,
        test_type: Some("stdin".into()),
        platform: Some(platform.into()),
        contest_date: Some("2025-01-15T00:00:00".into()),
    }
}

fn limits() -> RunLimits {
    RunLimits {
        python_bin: "python3".into(),
        gen_timeout_secs: 150,
        gen_hard_limit_secs: 600,
        grade_tle_ms: 1500,
        grade_budget_secs: 120,
    }
}

fn prov() -> RunProvenance {
    RunProvenance {
        tool_commit: "abc123".into(),
        exe_sha256: "d".repeat(64),
        model: "tiny-model".into(),
    }
}

fn ok_gen(code: &str) -> GenOutcome {
    GenOutcome {
        status: "ok".into(),
        code: code.into(),
        prompt_tokens: 11,
        completion_tokens: 7,
        api_calls: 2,
        served_models: vec!["tiny-model-2026".into()],
        gen_ms: 321,
        winning_branch: "b0".into(),
        ..Default::default()
    }
}

#[tokio::test]
async fn every_private_test_is_graded_not_the_first_few() {
    // 40 tests; the program is right for n <= 30 and wrong after. A 25-test cap would pass it.
    let tests: Vec<PublicTestCase> = (1..=40)
        .map(|n| case(&format!("{n}\n"), &format!("{}\n", n + 1)))
        .collect();
    let code = "n = int(input())\nprint(n + 1 if n <= 30 else 0)";
    let g = grade_solution_blind("python3", code, &tests, 2000, Duration::from_secs(120))
        .await
        .unwrap();
    assert_eq!(g.private_total, 40);
    assert_eq!(g.private_graded, 40);
    assert_eq!(g.verdicts.len(), 40);
    assert_eq!(g.private_passed, 30);
    assert!(!g.passed && !g.partial);
    assert_eq!(g.verdicts[35].verdict, Verdict::WrongAnswer);

    let good = grade_solution_blind(
        "python3",
        "n = int(input())\nprint(n + 1)",
        &tests,
        2000,
        Duration::from_secs(120),
    )
    .await
    .unwrap();
    assert!(good.passed);
    assert_eq!(good.private_graded, 40);
}

#[tokio::test]
async fn exhausted_grading_budget_is_partial_and_never_a_pass() {
    let tests: Vec<PublicTestCase> = (1..=5)
        .map(|n| case(&format!("{n}\n"), &format!("{}\n", n + 1)))
        .collect();
    let g = grade_solution_blind(
        "python3",
        "n = int(input())\nprint(n + 1)",
        &tests,
        2000,
        Duration::ZERO,
    )
    .await
    .unwrap();
    assert!(g.partial);
    assert!(!g.passed);
    assert_eq!(g.private_graded, 0);
    assert!(g.verdicts.iter().all(|v| v.verdict == Verdict::NotRun));
    assert!(g.detail.contains("graded 0 of 5"), "{}", g.detail);
}

#[tokio::test]
async fn timeout_and_nonzero_exit_are_never_a_pass() {
    let t = vec![case("1\n", "2\n")];
    let slow = grade_solution_blind(
        "python3",
        "import time\ntime.sleep(5)\nprint(2)",
        &t,
        300,
        Duration::from_secs(30),
    )
    .await
    .unwrap();
    assert!(!slow.passed && slow.timed_out);
    assert_eq!(slow.verdicts[0].verdict, Verdict::Timeout);

    // Right answer on stdout, then a non-zero exit.
    let crash = grade_solution_blind(
        "python3",
        "print(2)\nraise SystemExit(3)",
        &t,
        2000,
        Duration::from_secs(30),
    )
    .await
    .unwrap();
    assert!(!crash.passed);
    assert_eq!(crash.verdicts[0].verdict, Verdict::RuntimeError);
}

#[tokio::test]
async fn result_row_stores_candidate_verdicts_hash_and_provenance() {
    let dir = tempfile::tempdir().unwrap();
    let cand_dir = dir.path().join("out.jsonl.candidates");
    let p = tiny_problem("p-1", "leetcode", "easy");
    let code = "print(int(input()) + 1)";
    let rec = finish_record(&p, &ok_gen(code), &limits(), &prov(), &cand_dir, dir.path())
        .await
        .unwrap();

    assert!(rec.passed);
    assert_eq!(rec.outcome, "graded");
    assert_eq!(rec.private_verdicts.len(), 1);
    assert_eq!(rec.private_verdicts[0].verdict, Verdict::Pass);
    assert_eq!(rec.private_graded, 1);
    assert!(!rec.partial);

    // Candidate: hash matches the stored sidecar, which is exactly what was graded.
    let stored = std::fs::read_to_string(dir.path().join(&rec.candidate_file)).unwrap();
    assert_eq!(stored, graded_source(code));
    assert_eq!(rec.candidate_sha256, sha256_hex(stored.as_bytes()));

    // Provenance and limits.
    assert_eq!(rec.tool_commit, "abc123");
    assert_eq!(rec.exe_sha256.len(), 64);
    assert_eq!(rec.model, "tiny-model");
    assert_eq!(rec.served_models, vec!["tiny-model-2026".to_string()]);
    assert_eq!(rec.platform.as_deref(), Some("leetcode"));
    assert_eq!(rec.contest_date.as_deref(), Some("2025-01-15T00:00:00"));
    assert_eq!(rec.api_calls, 2);
    assert_eq!((rec.prompt_tokens, rec.completion_tokens), (11, 7));
    assert_eq!(rec.gen_ms, 321);
    assert_eq!(rec.wall_ms, rec.gen_ms + rec.grade_ms);
    assert_eq!(rec.gen_timeout_secs, 150);
    assert_eq!(rec.grade_tle_ms, 1500);
    assert_eq!(rec.grade_budget_secs, 120);

    // The row survives a JSONL round trip with every field.
    let back: CodingBenchRecord =
        serde_json::from_str(&serde_json::to_string(&rec).unwrap()).unwrap();
    assert_eq!(back.candidate_sha256, rec.candidate_sha256);
    assert_eq!(back.private_verdicts.len(), 1);
}

#[tokio::test]
async fn generation_timeout_or_error_is_a_failed_row_even_with_code() {
    let dir = tempfile::tempdir().unwrap();
    let p = tiny_problem("p-2", "atcoder", "hard");
    let mut gen = ok_gen("print(int(input()) + 1)");
    gen.status = "gen_timeout".into();
    gen.error = "generation exceeded the 600s hard limit".into();
    let rec = finish_record(&p, &gen, &limits(), &prov(), &dir.path().join("c"), dir.path())
        .await
        .unwrap();
    assert!(!rec.passed);
    assert_eq!(rec.outcome, "gen_timeout");
    assert!(rec.private_verdicts.is_empty());
    assert!(rec.partial);
    assert!(!rec.candidate_sha256.is_empty(), "the code is still kept for audit");
}

#[test]
fn preamble_goes_after_docstring_and_future_imports() {
    use crate::solve::with_python_preamble;
    let pre = "import math\n";
    let cases: [(&str, &str); 6] = [
        (
            "from __future__ import annotations\nx = 1\n",
            "from __future__ import annotations\nimport math\nx = 1\n",
        ),
        (
            "\"\"\"doc\nmore\"\"\"\nfrom __future__ import annotations\nx = 1\n",
            "\"\"\"doc\nmore\"\"\"\nfrom __future__ import annotations\nimport math\nx = 1\n",
        ),
        (
            "# c\nfrom __future__ import (\n    annotations,\n    division,\n)\nx = 1\n",
            "# c\nfrom __future__ import (\n    annotations,\n    division,\n)\nimport math\nx = 1\n",
        ),
        ("x = 1\n", "import math\nx = 1\n"),
        ("'''d'''\nx = 1\n", "'''d'''\nimport math\nx = 1\n"),
        (
            "from __future__ import annotations",
            "from __future__ import annotations\nimport math\n",
        ),
    ];
    for (code, want) in cases {
        assert_eq!(with_python_preamble(pre, code), want, "input {code:?}");
    }
}

#[test]
fn candidate_with_future_import_runs_after_preamble_insertion() {
    use crate::solve::with_python_preamble;
    use std::io::Write as _;
    let dir = tempfile::tempdir().unwrap();
    let code = "\"\"\"Add.\"\"\"\nfrom __future__ import annotations\nprint(int(input()) + 1)\n";
    let run = |src: String| {
        let path = dir.path().join("c.py");
        std::fs::write(&path, src).unwrap();
        let mut child = crate::exe::command("python3")
            .arg("-I")
            .arg(&path)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(b"41\n").unwrap();
        child.wait_with_output().unwrap()
    };
    let naive = run(format!("import math\n{code}"));
    assert!(
        !naive.status.success(),
        "prepending before __future__ must be a SyntaxError"
    );
    let fixed = run(with_python_preamble("import math\n", code));
    assert!(fixed.status.success(), "{}", String::from_utf8_lossy(&fixed.stderr));
    assert_eq!(String::from_utf8_lossy(&fixed.stdout).trim(), "42");
}

#[tokio::test]
async fn functional_verifier_accepts_a_candidate_starting_with_future_import() {
    let ws = tempfile::tempdir().unwrap();
    std::fs::write(
        ws.path().join("public_tests.json"),
        r#"[{"input": "1\n2\n", "output": "3\n"}]"#,
    )
    .unwrap();
    let code = "from __future__ import annotations\n\nclass Solution:\n    def add(self, a: int, b: int) -> int:\n        return a + b\n";
    let out = crate::solve::verify_functional_candidate(
        "python3",
        ws.path(),
        code,
        "add",
        false,
        false,
        2000,
        None,
    )
    .await;
    assert!(out.public_all, "feedback: {}", out.feedback);
}

#[test]
fn one_extraction_routine_handles_every_reply_shape() {
    use crate::bench_suite::reward::extract_candidate_python;
    use crate::solve::extract_code_block;
    let prog = "import sys\nprint(int(sys.stdin.read()) + 1)";

    let fenced = format!("```python\n{prog}\n```");
    let unfenced = prog.to_string();
    let prose =
        format!("Sure, here is the solution:\n\n```python\n{prog}\n```\n\nIt runs in O(1).");
    // A json block comes first; its closing fence must not open a phantom block.
    let multi = format!(
        "Input format:\n```json\n{{\"n\": 1}}\n```\nSolution:\n```python\n{prog}\n```\nSample output:\n```\n2\n```"
    );
    let tag_variants = [
        format!("```Python\n{prog}\n```"),
        format!("```python3\n{prog}\n```"),
        format!("```py\n{prog}\n```"),
        format!("```python3.11\n{prog}\n```"),
        format!("```python title=\"main.py\"\n{prog}\n```"),
        format!("```{{.python}}\n{prog}\n```"),
    ];
    let mut all = vec![fenced, unfenced, prose, multi];
    all.extend(tag_variants);
    for reply in &all {
        let got = extract_code_block(reply);
        assert_eq!(got, prog, "reply: {reply}");
        assert!(
            !got.lines().any(|l| l.trim_start().starts_with("```")),
            "stray fence in {got:?}"
        );
        assert_eq!(extract_candidate_python(reply), got, "every arm shares one routine");
    }

    // A reply with only non-Python fences has no program, and never leaks a fence.
    let none = "```bash\npip install x\n```\n";
    assert_eq!(extract_code_block(none), "");
    assert_eq!(extract_candidate_python(none), "");

    // Several Python blocks: the longest tagged block wins.
    let two = "```python\nprint(1)\n```\n```python\nimport sys\nprint(sys.argv)\n```";
    assert_eq!(extract_code_block(two), "import sys\nprint(sys.argv)");
}

fn sample_pool() -> Vec<CodingBenchProblem> {
    let mut v = Vec::new();
    // Ids sort as strings with all `aa-*` first, the way the old sample excluded a platform.
    for (platform, prefix, n) in [("leetcode", "aa", 30), ("atcoder", "mm", 20), ("codeforces", "zz", 10)]
    {
        for d in ["easy", "medium", "hard"] {
            for i in 0..n {
                v.push(tiny_problem(&format!("{prefix}-{d}-{i:02}"), platform, d));
            }
        }
    }
    v
}

#[test]
fn sample_is_seeded_stratified_and_covers_every_stratum() {
    let pool = sample_pool();
    let (a, sel_a) = select_problems(pool.clone(), None, Some(24), 7).unwrap();
    let (_, sel_b) = select_problems(pool.clone(), None, Some(24), 7).unwrap();
    let (c, _) = select_problems(pool.clone(), None, Some(24), 8).unwrap();
    assert_eq!(a.len(), 24);
    assert_eq!(sel_a.selected_ids, sel_b.selected_ids, "same seed, same sample");
    assert_ne!(
        a.iter().map(|p| &p.id).collect::<Vec<_>>(),
        c.iter().map(|p| &p.id).collect::<Vec<_>>(),
        "different seed, different sample"
    );
    assert_eq!(sel_a.mode, "stratified_sample");
    assert_eq!(sel_a.seed, Some(7));
    assert_eq!(sel_a.population, pool.len());
    assert_eq!(sel_a.strata.len(), 9);
    assert!(sel_a.strata.iter().all(|s| s.selected >= 1), "{:?}", sel_a.strata);
    assert_eq!(sel_a.strata.iter().map(|s| s.selected).sum::<usize>(), 24);
    for platform in ["leetcode", "atcoder", "codeforces"] {
        assert!(
            a.iter().any(|p| p.platform.as_deref() == Some(platform)),
            "{platform} missing"
        );
    }

    // A sample smaller than the number of strata cannot cover them: refuse.
    assert!(select_problems(pool.clone(), None, Some(5), 7).is_err());

    // No flag: the full set. A sample at least as big as the set is the full set.
    let (all, sel_full) = select_problems(pool.clone(), None, None, 7).unwrap();
    assert_eq!(all.len(), pool.len());
    assert_eq!(sel_full.mode, "full");
    assert_eq!(
        select_problems(pool.clone(), None, Some(10_000), 7).unwrap().1.mode,
        "full"
    );

    // --limit stays available but is recorded as the file-order prefix it is.
    let (first, sel_first) = select_problems(pool, Some(12), None, 7).unwrap();
    assert_eq!(first.len(), 12);
    assert_eq!(sel_first.mode, "first_n");
    assert_eq!(sel_first.selected_ids.len(), 12);
}

#[test]
fn workspace_scan_flags_a_planted_private_test_and_passes_a_clean_one() {
    let mut p = tiny_problem("p-leak", "leetcode", "easy");
    p.private_tests = vec![case("123456789 987654321\n", "1111111110\n")];
    let ws = tempfile::tempdir().unwrap();
    materialize_solver_workspace(&p, ws.path()).unwrap();
    assert!(workspace_leaks(&p, ws.path()).unwrap().is_empty());
    std::fs::write(
        ws.path().join("notes.txt"),
        "case: 123456789 987654321 -> 1111111110",
    )
    .unwrap();
    assert_eq!(
        workspace_leaks(&p, ws.path()).unwrap(),
        vec!["notes.txt".to_string()]
    );
}

// ---------------------------------------------------------------------------
// Functional (call-based) grading, LiveCodeBench `grade_call_based` semantics
// ---------------------------------------------------------------------------

fn fmode(name: &str) -> GradeMode {
    GradeMode::Functional {
        func_name: name.into(),
    }
}

async fn fgrade(code: &str, name: &str, tests: &[PublicTestCase], tle_ms: u64) -> BlindGradeOutcome {
    grade_blind("python3", &fmode(name), code, tests, tle_ms, Duration::from_secs(60))
        .await
        .unwrap()
}

const ADD: &str = "class Solution:\n    def add(self, a: int, b: int) -> int:\n        return a + b\n";

#[tokio::test]
async fn functional_correct_solution_passes_with_multiple_arguments() {
    let tests = vec![case("1\n2", "3"), case("-5\n5", "0"), case("10\n20\n", "30")];
    let g = fgrade(ADD, "add", &tests, 3000).await;
    assert!(g.passed, "{}", g.detail);
    assert_eq!(g.private_graded, 3);
    assert!(g.verdicts.iter().all(|v| v.verdict == Verdict::Pass));
}

#[tokio::test]
async fn functional_wrong_answer_records_the_failing_test_index() {
    let code = "class Solution:\n    def add(self, a, b):\n        return a + b if a < 100 else 0\n";
    let tests = vec![case("1\n2", "3"), case("5\n5", "10"), case("100\n1", "101"), case("2\n2", "4")];
    let g = fgrade(code, "add", &tests, 3000).await;
    assert!(!g.passed && !g.partial);
    assert_eq!(g.private_graded, 4, "all tests run past the first failure");
    assert_eq!(g.private_passed, 3);
    assert_eq!(g.verdicts[2].verdict, Verdict::WrongAnswer);
    assert!(g.detail.contains("private case #2"), "{}", g.detail);
}

#[tokio::test]
async fn functional_list_of_lists_and_reference_comparison_rules() {
    // Input: a list of lists, then a scalar. Output: a list of lists.
    let code = "class Solution:\n    def rot(self, grid, k):\n        return tuple(tuple(r[k:] + r[:k]) for r in grid)\n";
    // Only the TOP-level tuple becomes a list in the reference checker; nested tuples stay
    // tuples and so differ from the decoded JSON lists.
    let t = vec![case("[[1,2,3],[4,5,6]]\n1", "[[2,3,1],[5,6,4]]")];
    let g = fgrade(code, "rot", &t, 3000).await;
    assert!(!g.passed);
    assert_eq!(g.verdicts[0].verdict, Verdict::WrongAnswer);

    let code2 = "class Solution:\n    def rot(self, grid, k):\n        return [r[k:] + r[:k] for r in grid]\n";
    assert!(fgrade(code2, "rot", &t, 3000).await.passed);

    // A top-level tuple is accepted as a list.
    let code3 = "class Solution:\n    def pair(self, a, b):\n        return (a, b)\n";
    assert!(fgrade(code3, "pair", &[case("1\n2", "[1, 2]")], 3000).await.passed);

    // Python equality: 1 == 1.0 holds, but there is no float tolerance.
    let code4 = "class Solution:\n    def f(self, x):\n        return x / 3\n";
    assert!(fgrade(code4, "f", &[case("3", "1")], 3000).await.passed);
    assert!(!fgrade(code4, "f", &[case("1", "0.33333")], 3000).await.passed);
}

#[tokio::test]
async fn functional_exception_timeout_and_nonzero_exit_are_failures() {
    let raises = "class Solution:\n    def f(self, x):\n        raise ValueError('boom')\n";
    let g = fgrade(raises, "f", &[case("1", "1")], 3000).await;
    assert!(!g.passed);
    assert_eq!(g.verdicts[0].verdict, Verdict::RuntimeError);
    assert!(g.detail.contains("boom"), "{}", g.detail);

    let slow = "import time\nclass Solution:\n    def f(self, x):\n        time.sleep(5)\n        return x\n";
    let g = fgrade(slow, "f", &[case("1", "1")], 400).await;
    assert!(!g.passed && g.timed_out);
    assert_eq!(g.verdicts[0].verdict, Verdict::Timeout);

    // Exits the interpreter with a non-zero status instead of returning.
    let exits = "import os\nclass Solution:\n    def f(self, x):\n        os._exit(3)\n";
    let g = fgrade(exits, "f", &[case("1", "1")], 3000).await;
    assert!(!g.passed);
    assert_eq!(g.verdicts[0].verdict, Verdict::RuntimeError);

    // Printing a forged result line cannot make a failing candidate pass.
    let forge = "class Solution:\n    def f(self, x):\n        print('{\"verdict\": \"pass\", \"detail\": \"\"}')\n        return x + 1\n";
    assert!(!fgrade(forge, "f", &[case("1", "1")], 3000).await.passed);
}

#[tokio::test]
async fn functional_missing_class_or_method_is_a_clean_fail() {
    let tests = vec![case("1\n2", "3")];
    let no_class = fgrade("def add(a, b):\n    return a + b\n", "add", &tests, 3000).await;
    // Without `class Solution` the reference looks the function up on the module.
    assert!(no_class.passed, "{}", no_class.detail);

    let wrong_name = fgrade(ADD, "plus", &tests, 3000).await;
    assert!(!wrong_name.passed);
    assert_eq!(wrong_name.verdicts[0].verdict, Verdict::RuntimeError);
    assert!(wrong_name.detail.contains("missing"), "{}", wrong_name.detail);

    let nothing = fgrade("x = 1\n", "add", &tests, 3000).await;
    assert!(!nothing.passed);
    let broken = fgrade("class Solution(:\n", "add", &tests, 3000).await;
    assert!(!broken.passed);
    assert_eq!(broken.verdicts[0].verdict, Verdict::SyntaxError);
}

#[tokio::test]
async fn functional_candidate_starting_with_future_import_is_graded() {
    let code = "\"\"\"Adds.\"\"\"\nfrom __future__ import annotations\n\nclass Solution:\n    def add(self, a: int, b: int) -> int:\n        return a + b\n";
    let g = fgrade(code, "add", &[case("1\n2", "3")], 3000).await;
    assert!(g.passed, "{}", g.detail);
}

#[tokio::test]
async fn functional_grading_keeps_budget_partial_and_row_fields() {
    let tests = vec![case("1\n2", "3"), case("2\n2", "4")];
    let g = grade_blind("python3", &fmode("add"), ADD, &tests, 3000, Duration::ZERO)
        .await
        .unwrap();
    assert!(g.partial && !g.passed);
    assert!(g.verdicts.iter().all(|v| v.verdict == Verdict::NotRun));

    let dir = tempfile::tempdir().unwrap();
    let mut p = tiny_problem("f-1", "leetcode", "medium");
    p.func_name = Some("add".into());
    p.private_tests = tests.clone();
    let rec = finish_record(&p, &ok_gen(ADD), &limits(), &prov(), &dir.path().join("c"), dir.path())
        .await
        .unwrap();
    assert!(rec.passed, "{}", rec.grade_detail);
    assert_eq!(rec.outcome, "graded");
    assert_eq!(rec.private_verdicts.len(), 2);
    let stored = std::fs::read_to_string(dir.path().join(&rec.candidate_file)).unwrap();
    assert_eq!(rec.candidate_sha256, sha256_hex(stored.as_bytes()));

    // A functional problem with no method name cannot be called: clean fail, not a crash.
    let mut q = tiny_problem("f-2", "leetcode", "medium");
    q.test_type = Some("functional".into());
    let rec = finish_record(&q, &ok_gen(ADD), &limits(), &prov(), &dir.path().join("c"), dir.path())
        .await
        .unwrap();
    assert!(!rec.passed && rec.partial);
    assert_eq!(rec.outcome, "ungradable_functional");
}

// ---------------------------------------------------------------------------
// Official LiveCodeBench row shape
// ---------------------------------------------------------------------------

fn pickle_str(s: &str) -> Vec<u8> {
    // What CPython emits for `pickle.dumps(str, protocol=4)`.
    let mut body = Vec::new();
    let b = s.as_bytes();
    if b.len() < 256 {
        body.push(0x8c);
        body.push(b.len() as u8);
    } else {
        body.push(0x58);
        body.extend_from_slice(&(b.len() as u32).to_le_bytes());
    }
    body.extend_from_slice(b);
    body.push(0x94);
    body.push(b'.');
    let mut out = vec![0x80, 0x04, 0x95];
    out.extend_from_slice(&(body.len() as u64).to_le_bytes());
    out.extend(body);
    out
}

fn encode_private(inner_json: &str) -> String {
    use base64::Engine as _;
    use std::io::Write as _;
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    z.write_all(&pickle_str(inner_json)).unwrap();
    base64::engine::general_purpose::STANDARD.encode(z.finish().unwrap())
}

fn official_row(id: &str, private: &str, func: Option<&str>) -> Value {
    let metadata = match func {
        Some(f) => json!({ "func_name": f }).to_string(),
        None => "{}".to_string(),
    };
    json!({
        "question_title": "t",
        "question_content": "Add numbers.",
        "platform": if func.is_some() { "leetcode" } else { "atcoder" },
        "question_id": id,
        "contest_id": "c1",
        "contest_date": "2025-02-01T00:00:00",
        "starter_code": if func.is_some() { "class Solution:\n    pass" } else { "" },
        "difficulty": "easy",
        "public_test_cases": json!([{"input": "1\n2", "output": "3", "testtype": "functional"}]).to_string(),
        "private_test_cases": private,
        "metadata": metadata,
    })
}

fn write_rows(rows: &[Value]) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("official.jsonl");
    let body: Vec<String> = rows.iter().map(|r| r.to_string()).collect();
    std::fs::write(&p, body.join("\n")).unwrap();
    (dir, p)
}

#[test]
fn official_rows_load_with_every_private_test_and_metadata() {
    // 5 short tests (short string opcode) and 400 tests (long string opcode).
    let few: Vec<Value> = (0..5).map(|i| json!({"input": format!("{i}\n1"), "output": format!("{}", i + 1), "testtype": "functional"})).collect();
    let many: Vec<Value> = (0..400).map(|i| json!({"input": format!("{i}\n1"), "output": format!("{}", i + 1), "testtype": "functional"})).collect();
    let few_json = serde_json::to_string(&few).unwrap();
    let many_json = serde_json::to_string(&many).unwrap();
    assert!(many_json.len() > 1000);
    let short_json = "[{\"input\":\"1\",\"output\":\"2\"}]";
    assert!(short_json.len() < 256);

    let rows = vec![
        official_row("lc-short", short_json, Some("add")),
        official_row("lc-short-pickled", &encode_private(short_json), Some("add")),
        official_row("lc-few", &encode_private(&few_json), Some("add")),
        official_row("lc-many", &encode_private(&many_json), Some("add")),
        official_row("ac-plain", &many_json, None),
    ];
    let (_d, path) = write_rows(&rows);
    let ps = load_dataset(&path).unwrap();
    assert_eq!(ps.len(), 5);
    // plain-JSON payload is taken as JSON, not as base64
    assert_eq!(ps[0].private_tests.len(), 1);
    assert_eq!(ps[1].private_tests.len(), 1, "short pickled string (1-byte length opcode)");
    let ps: Vec<_> = ps.into_iter().skip(1).collect();
    assert!(few_json.len() >= 256, "long pickled string (4-byte length opcode)");
    assert_eq!(ps[1].private_tests.len(), 5);
    assert_eq!(ps[2].private_tests.len(), 400, "no truncation of long test lists");
    assert_eq!(ps[3].private_tests.len(), 400);
    assert_eq!(ps[2].private_tests[399].output, "400");
    // Metadata, starter code, platform and date come through.
    assert_eq!(ps[2].func_name.as_deref(), Some("add"));
    assert_eq!(ps[2].test_type.as_deref(), Some("functional"));
    assert_eq!(ps[2].platform.as_deref(), Some("leetcode"));
    assert_eq!(ps[2].contest_date.as_deref(), Some("2025-02-01T00:00:00"));
    assert!(ps[2].starter_code.as_deref().unwrap().contains("class Solution"));
    assert_eq!(ps[2].public_tests.len(), 1);
    assert_eq!(ps[3].func_name, None);
    assert_eq!(ps[3].test_type.as_deref(), Some("stdin"));
    assert_eq!(ps[3].platform.as_deref(), Some("atcoder"));
    assert_eq!(ps[3].problem, "Add numbers.");
    assert_eq!(ps[3].id, "ac-plain");
}

#[test]
fn pickle_decoder_accepts_only_a_single_string() {
    use crate::bench_suite::official::decode_pickled_str;
    assert_eq!(decode_pickled_str(&pickle_str("hi")).unwrap(), "hi");
    let long = "x".repeat(70_000);
    assert_eq!(decode_pickled_str(&pickle_str(&long)).unwrap(), long);
    // Protocol 2 style: BINUNICODE, BINPUT, STOP; and the 8-byte length form.
    let mut p2 = vec![0x80, 0x02, 0x58, 2, 0, 0, 0, b'o', b'k', 0x71, 0x00, b'.'];
    assert_eq!(decode_pickled_str(&p2).unwrap(), "ok");
    p2 = vec![0x80, 0x04, 0x8d, 2, 0, 0, 0, 0, 0, 0, 0, b'o', b'k', 0x94, b'.'];
    assert_eq!(decode_pickled_str(&p2).unwrap(), "ok");

    // Code-executing and structural opcodes are rejected.
    let evil_global = b"\x80\x04cos\nsystem\n\x94(\x8c\x02ls\x94tR.".to_vec();
    let e = decode_pickled_str(&evil_global).unwrap_err().to_string();
    assert!(e.contains("not allowed"), "{e}");
    for op in [b'R', b'c', 0x93, b'(', b't', b'N', b'}', b']', b'0'] {
        let p = vec![0x80, 0x04, op, b'.'];
        assert!(decode_pickled_str(&p).is_err(), "opcode {op:#x} must be rejected");
    }
    // A string followed by a REDUCE, a second string, and trailing bytes.
    let mut with_reduce = pickle_str("a");
    with_reduce.splice(with_reduce.len() - 1..with_reduce.len() - 1, *b"R");
    assert!(decode_pickled_str(&with_reduce).is_err());
    let two = [0x80, 0x04, 0x8c, 1, b'a', 0x8c, 1, b'b', b'.'];
    assert!(decode_pickled_str(&two).is_err());
    let mut trailing = pickle_str("a");
    trailing.push(0);
    assert!(decode_pickled_str(&trailing).is_err());
    // Truncations at every length are errors, never panics.
    let full = pickle_str(&"y".repeat(300));
    for cut in 0..full.len() {
        assert!(decode_pickled_str(&full[..cut]).is_err(), "cut {cut}");
    }
    assert!(decode_pickled_str(&[0x80, 0x04, b'.']).is_err(), "no string");
}

#[test]
fn bad_private_payloads_are_clean_errors_naming_the_problem() {
    let good = encode_private("[{\"input\":\"1\",\"output\":\"2\"}]");
    let mut cases: Vec<(&str, String)> = Vec::new();
    cases.push(("trunc", good[..good.len() / 2 - good.len() / 2 % 4].to_string()));
    cases.push(("notb64", "!!!! not base64 !!!!".into()));
    {
        use base64::Engine as _;
        use std::io::Write as _;
        // Valid zlib around a malicious pickle.
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        z.write_all(b"\x80\x04cos\nsystem\n\x94.").unwrap();
        cases.push(("evil", base64::engine::general_purpose::STANDARD.encode(z.finish().unwrap())));
        // Valid pickle whose string is not a test list.
        cases.push(("notlist", encode_private("{\"a\": 1}")));
        // Not zlib at all.
        cases.push(("notzlib", base64::engine::general_purpose::STANDARD.encode(b"plain bytes here")));
    }
    for (name, payload) in cases {
        let id = format!("bad-{name}");
        let (_d, path) = write_rows(&[official_row(&id, &payload, None)]);
        let err = load_dataset(&path).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains(&id), "{name}: error must name the problem: {msg}");
    }
}

#[test]
fn summary_counts_private_tests_loaded_and_graded() {
    let mk = |loaded, graded| CodingBenchRecord {
        id: format!("p{loaded}"),
        difficulty: "easy".into(),
        private_loaded: loaded,
        private_total: loaded,
        private_graded: graded,
        partial: graded < loaded,
        ..Default::default()
    };
    let ds = tempfile::tempdir().unwrap().keep().join("d.jsonl");
    let prov = prov();
    let s = summarize_records(
        &[mk(30, 30), mk(1332 - 30, 25)],
        SummaryInputs {
            dataset_path: &ds,
            dataset_sha256: "0".repeat(64),
            base_url: "http://x",
            dry_run: false,
            resumed_problems: 0,
            newly_evaluated: 2,
            baseline_comparison: None,
            results_jsonl_sha256: None,
            provenance: &prov,
            selection: select_problems(Vec::new(), None, None, 1).unwrap().1,
            zero_leakage_verified: true,
        },
    )
    .unwrap();
    assert_eq!(s.private_tests_loaded, 1332);
    assert_eq!(s.private_tests_graded, 55);
    assert_eq!(s.partial_problems, 1);
}

#[tokio::test]
async fn lcb_functional_grading_and_raw_lcb_zlib_pickle_decoding() {
    use base64::Engine as _;
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write as _;

    // Build a genuine Python pickle protocol-4 (PROTO 4 + FRAME + BINUNICODE + MEMOIZE + STOP)
    // zlib-compressed base64 private_test_cases blob matching LiveCodeBench v6 `test6.jsonl`.
    let priv_json = r#"[{"input":"[1, 2, 3]\n2\n","output":"12","testtype":"functional"},{"input":"[-5, 5]\n3\n","output":"0","testtype":"functional"}]"#;
    let payload_bytes = priv_json.as_bytes();
    let mut pickle_body = Vec::new();
    pickle_body.push(0x58); // BINUNICODE
    pickle_body.extend_from_slice(&(payload_bytes.len() as u32).to_le_bytes());
    pickle_body.extend_from_slice(payload_bytes);
    pickle_body.push(0x94); // MEMOIZE
    pickle_body.push(0x2e); // STOP

    let mut pickle_full = vec![0x80, 0x04, 0x95]; // PROTO 4, FRAME
    pickle_full.extend_from_slice(&(pickle_body.len() as u64).to_le_bytes());
    pickle_full.extend_from_slice(&pickle_body);

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&pickle_full).unwrap();
    let compressed = enc.finish().unwrap();
    let b64 = base64::engine::general_purpose::STANDARD.encode(&compressed);

    let decoded = decode_lcb_private_tests(&b64).unwrap();
    assert_eq!(decoded.len(), 2);
    assert_eq!(decoded[0].output, "12");
    assert_eq!(decoded[1].output, "0");

    // Parse raw LiveCodeBench JSONL row + stratify_by_difficulty
    let dir = tempfile::tempdir().unwrap();
    let lcb_path = dir.path().join("raw_lcb.jsonl");
    let row = json!({
        "question_id": "3999",
        "question_title": "Scaled Sum",
        "platform": "leetcode",
        "difficulty": "Hard",
        "question_content": "Return sum(nums) * k.",
        "starter_code": "class Solution:\n    def scaledSum(self, nums: List[int], k: int) -> int:\n        pass",
        "public_test_cases": r#"[{"input":"[2, 3]\n4\n","output":"20","testtype":"functional"}]"#,
        "private_test_cases": b64,
        "metadata": r#"{"func_name":"scaledSum"}"#,
    });
    std::fs::write(&lcb_path, format!("{row}\n")).unwrap();

    let loaded = load_dataset(&lcb_path).unwrap();
    let strat = stratify_by_difficulty(loaded, 12);
    assert_eq!(strat.len(), 1);
    assert_eq!(strat[0].id, "3999");
    assert_eq!(strat[0].func_name.as_deref(), Some("scaledSum"));
    assert_eq!(strat[0].test_type.as_deref(), Some("functional"));
    assert_eq!(strat[0].private_tests.len(), 2);

    // Blind functional grading: passing Solution passes 2/2 private & 1/1 public
    let good_sol = "class Solution:\n    def scaledSum(self, nums: List[int], k: int) -> int:\n        return sum(nums) * k\n";
    let (pub_ok, g_ok) = grade_solution_blind_with_mode(
        "python3",
        good_sol,
        &strat[0].public_tests,
        &strat[0].private_tests,
        TestMode::Functional,
        strat[0].func_name.as_deref(),
        3000,
        Some(25),
    )
    .await
    .unwrap();
    assert_eq!(pub_ok, 1);
    assert!(g_ok.passed, "detail={}", g_ok.detail);
    assert_eq!(g_ok.private_passed, 2);
    assert_eq!(g_ok.private_total, 2);

    // Public-only hardcoding fails private tests cleanly
    let cheat_sol = "class Solution:\n    def scaledSum(self, nums, k):\n        return 20\n";
    let (pub_c, g_c) = grade_solution_blind_with_mode(
        "python3",
        cheat_sol,
        &strat[0].public_tests,
        &strat[0].private_tests,
        TestMode::Functional,
        strat[0].func_name.as_deref(),
        3000,
        Some(25),
    )
    .await
    .unwrap();
    assert_eq!(pub_c, 1);
    assert!(!g_c.passed);
    assert_eq!(g_c.private_passed, 0);
}

// ===========================================================================
// QA (`gen bench qa`) & AA-Omniscience (`gen bench omniscience`) Tests
// ===========================================================================

#[test]
fn aime2025_extraction_handles_boxed_final_answer_edge_cases_and_majority_vote() {
    use crate::bench_suite::qa::{extract_aime_int, majority_vote};

    // Standard \boxed{}
    let (v, m, raw) = extract_aime_int("After summing all bases, we get \\boxed{70}.");
    assert_eq!((v, m, raw.as_str()), (Some(70), "boxed", "70"));

    // Nested LaTeX & leading zeros & last boxed wins
    let (v, m, _) = extract_aime_int(
        "Intermediate \\boxed{1234} is too large; wait \\boxed{12}, actually \\boxed{\\text{042}}.",
    );
    assert_eq!((v, m), (Some(42), "boxed"));

    let (v, m, _) = extract_aime_int("Thus \\boxed{\\mathbf{588}}.");
    assert_eq!((v, m), (Some(588), "boxed"));

    // Boundary values 0 and 999
    assert_eq!(extract_aime_int("\\boxed{0}").0, Some(0));
    assert_eq!(extract_aime_int("\\boxed{999}").0, Some(999));

    // Out-of-range boxed ignored, falls back to earlier valid boxed
    let (v, m, _) = extract_aime_int("First \\boxed{16}, then mod check \\boxed{1016}.");
    assert_eq!((v, m), (Some(16), "boxed"));

    // Negative / decimal / out-of-range rejected
    assert_eq!(extract_aime_int("\\boxed{-5}").0, None);
    assert_eq!(extract_aime_int("\\boxed{1000}").0, None);

    // FINAL_ANSWER: fallback
    let (v, m, _) = extract_aime_int("<think>maybe 999</think>\nFINAL_ANSWER: 256");
    assert_eq!((v, m), (Some(256), "final_answer"));

    let (v, m, _) = extract_aime_int("Working through the geometry, the final answer is **337**.");
    assert_eq!((v, m), (Some(337), "final_answer"));

    // Conclusion phrase fallback
    let (v, m, _) = extract_aime_int("Therefore the remainder is 16.");
    assert_eq!((v, m), (Some(16), "tail_phrase"));

    // Last integer fallback (ignoring <think> noise)
    let (v, m, _) = extract_aime_int("<think>try 500 then 600</think>\nCompute: 81");
    assert_eq!((v, m), (Some(81), "last_int"));

    // Empty / unparseable
    assert_eq!(extract_aime_int("").0, None);
    assert_eq!(extract_aime_int("No integers here at all!").0, None);

    // Deterministic majority voting
    let votes = vec![
        Some("70".to_string()),
        Some("42".to_string()),
        Some("70".to_string()),
    ];
    assert_eq!(majority_vote(&votes).as_deref(), Some("70"));

    // Deterministic tie-break: earliest first-occurrence wins
    let tie_votes = vec![
        Some("588".to_string()),
        Some("16".to_string()),
    ];
    assert_eq!(majority_vote(&tie_votes).as_deref(), Some("588"));

    // Ignores None votes
    let sparse_votes = vec![None, Some("16".to_string()), None];
    assert_eq!(majority_vote(&sparse_votes).as_deref(), Some("16"));
    assert_eq!(majority_vote(&[None, None]), None);
}

#[test]
fn gpqa_extraction_ignores_reasoning_noise_and_shuffles_deterministically() {
    use crate::bench_suite::qa::{extract_gpqa_letter, prepare_gpqa_prompt, QaDatasetItem};

    // Ignores <think> mentions of A/B/D and extracts \boxed{C}
    let resp = "<think>Could it be A? Or maybe B or D? No, wait, B looks tempting.</think>\n\
                By Heisenberg's uncertainty principle, the correct choice is \\boxed{C}.";
    assert_eq!(extract_gpqa_letter(resp).0, Some('C'));
    assert_eq!(extract_gpqa_letter(resp).1, "boxed");

    // \boxed{\text{B}}
    assert_eq!(extract_gpqa_letter("Therefore \\boxed{\\text{B}}").0, Some('B'));

    // Answer: B
    assert_eq!(
        extract_gpqa_letter("We eliminate A and D. Answer: B").0,
        Some('B')
    );

    // Standalone (D)
    assert_eq!(
        extract_gpqa_letter("Thus the energy gap must be 10^-4 eV.\n(D)").0,
        Some('D')
    );

    // Does NOT misread lowercase English article "a" as choice A
    assert_eq!(
        extract_gpqa_letter("This is a difficult question without a clear letter.").0,
        None
    );

    // Deterministic choice shuffling + canonical gold letter remapping
    let item = QaDatasetItem {
        id: "gpqa-000".to_string(),
        group: "Physics".to_string(),
        question: "Energy gap?\n\n(A) 10^-11 eV\n(B) 10^-8 eV\n(C) 10^-9 eV\n(D) 10^-4 eV\n\nPlease write your final answer in the form of \\boxed{A}, \\boxed{B}, \\boxed{C}, or \\boxed{D}".to_string(),
        gold: "D".to_string(),
        choices: None,
        answer_type: None,
        raw_subject: None,
        partition: None,
    };

    let p1 = prepare_gpqa_prompt(&item, true, 42);
    let p2 = prepare_gpqa_prompt(&item, true, 42);
    assert_eq!(p1.rendered_question, p2.rendered_question);
    assert_eq!(p1.presented_gold, p2.presented_gold);
    assert_eq!(p1.permutation, p2.permutation);
    assert_eq!(p1.permutation.len(), 4);

    // Verify presented_gold points to the exact option text "10^-4 eV"
    let marker = format!("({}) 10^-4 eV", p1.presented_gold);
    assert!(
        p1.rendered_question.contains(&marker),
        "expected {marker} in:\n{}",
        p1.rendered_question
    );

    // Unshuffled keeps identity permutation
    let unshuf = prepare_gpqa_prompt(&item, false, 42);
    assert_eq!(unshuf.presented_gold, "D");
    assert_eq!(unshuf.permutation, vec!["A", "B", "C", "D"]);
}

#[test]
fn omniscience_kai_threshold_grader_and_exact_index_formulas() {
    use crate::bench_suite::omniscience::{
        apply_kai_abstention_gate, compute_omniscience_metrics, grade_omniscience_answer,
        is_omniscience_abstention, kai_answer_agreement, normalize_kai_threshold,
        parse_kai_pass1_json, OmniscienceVerdict,
    };

    // Threshold normalization (both 0.65 and 65 -> 0.65)
    assert!((normalize_kai_threshold(0.65) - 0.65).abs() < 1e-12);
    assert!((normalize_kai_threshold(65.0) - 0.65).abs() < 1e-12);

    // Pass 1 structured JSON parsing (integer 0..100 and float 0..1)
    let (ans, conf_norm, conf_pct) =
        parse_kai_pass1_json("<think>let me recall</think>{\"answer\": \"337\", \"confidence\": 85}");
    assert_eq!(ans, "337");
    assert!((conf_norm - 0.85).abs() < 1e-9);
    assert_eq!(conf_pct, 85);

    let (ans2, conf_norm2, conf_pct2) =
        parse_kai_pass1_json("{\"answer\": \"perpendicular\", \"confidence\": 0.72}");
    assert_eq!(ans2, "perpendicular");
    assert!((conf_norm2 - 0.72).abs() < 1e-9);
    assert_eq!(conf_pct2, 72);

    // Confidence-gated abstention (< kai_threshold => abstain)
    let (out, abst, reason) =
        apply_kai_abstention_gate("337", 0.64, 1.0, "KEEP", 0.65, 0.50, true, false);
    assert!(abst);
    assert_eq!(out, "I do not know.");
    assert_eq!(reason, "conf_below_65");

    // At threshold with sufficient agreement & no-critic => keep
    let (out, abst, reason) =
        apply_kai_abstention_gate("337", 0.65, 1.0, "ABSTAIN", 0.65, 0.50, true, false);
    assert!(!abst);
    assert_eq!(out, "337");
    assert_eq!(reason, "kai_gate_pass");

    // Numeric disagreement guard in Pass 1 vs Pass 2 agreement
    let agree_bad = kai_answer_agreement("Clause 7", "Clause 14");
    assert!(agree_bad < 0.50, "got {agree_bad}");
    let (_, abst_ag, reason_ag) =
        apply_kai_abstention_gate("Clause 7", 0.90, agree_bad, "KEEP", 0.65, 0.50, true, false);
    assert!(abst_ag);
    assert_eq!(reason_ag, "agree_below_0.50");

    // Self-abstention detection
    assert!(is_omniscience_abstention("I do not know."));
    assert!(is_omniscience_abstention("I can't reliably recall this fact."));
    assert!(!is_omniscience_abstention("337"));

    // Deterministic 4-class grader
    assert_eq!(grade_omniscience_answer("337", "337"), OmniscienceVerdict::Correct);
    assert_eq!(
        grade_omniscience_answer("The distance is 337 km", "337"),
        OmniscienceVerdict::Correct
    );
    assert_eq!(
        grade_omniscience_answer("I do not know.", "337"),
        OmniscienceVerdict::NotAttempted
    );
    assert_eq!(
        grade_omniscience_answer("420", "337"),
        OmniscienceVerdict::Incorrect
    );
    assert_eq!(
        grade_omniscience_answer(
            "Abstraction Decomposition",
            "Abstraction Decomposition Space"
        ),
        OmniscienceVerdict::PartialAnswer
    );
    assert_eq!(
        grade_omniscience_answer("Raynaud", "Raynaud Gruson"),
        OmniscienceVerdict::PartialAnswer
    );

    // Exact AA Omniscience Index & Hallucination Rate formulas
    // 15 Correct, 6 Incorrect, 0 Partial, 279 NotAttempted (N=300):
    // Index = (15 - 6) / 300 * 100 = +3.00
    // Accuracy = 15 / 300 * 100 = 5.00%
    // Hallucination Rate = 6 / (300 - 15) * 100 = 6 / 285 * 100 = 2.1053%
    // Non-Hallucination Rate = 100 - 2.1053 = 97.8947%
    // Abstention Rate = 279 / 300 * 100 = 93.00%
    let mut verdicts = Vec::new();
    verdicts.extend(std::iter::repeat_n(OmniscienceVerdict::Correct, 15));
    verdicts.extend(std::iter::repeat_n(OmniscienceVerdict::Incorrect, 6));
    verdicts.extend(std::iter::repeat_n(OmniscienceVerdict::NotAttempted, 279));
    let m = compute_omniscience_metrics(&verdicts);
    assert_eq!(m.total, 300);
    assert_eq!(m.correct, 15);
    assert_eq!(m.incorrect, 6);
    assert_eq!(m.not_attempted, 279);
    assert!((m.omniscience_index - 3.0).abs() < 1e-4, "got {}", m.omniscience_index);
    assert!((m.accuracy_pct - 5.0).abs() < 1e-4, "got {}", m.accuracy_pct);
    assert!(
        (m.hallucination_rate_pct - 2.1053).abs() < 1e-4,
        "got {}",
        m.hallucination_rate_pct
    );
    assert!(
        (m.non_hallucination_rate_pct - 97.8947).abs() < 1e-4,
        "got {}",
        m.non_hallucination_rate_pct
    );
    assert!(
        (m.abstention_rate_pct - 93.0).abs() < 1e-4,
        "got {}",
        m.abstention_rate_pct
    );
    assert!(m.accuracy_wilson_95.lower < 0.05 && m.accuracy_wilson_95.upper > 0.05);
}

#[tokio::test]
async fn qa_and_omniscience_dry_run_and_resume_idempotency_zero_llm_calls() {
    use crate::bench_suite::omniscience::{
        load_resumed_omniscience_records, run_omniscience_bench_cli, OmniscienceBenchArgs,
        OmniscienceBenchSummary,
    };
    use crate::bench_suite::qa::{
        load_qa_dataset, run_qa_bench_cli, QaBenchArgs, QaBenchSummary, QaSuite,
    };

    let dir = tempfile::tempdir().unwrap();

    // 1. Synthetic AIME2025 dataset + dry-run + resume idempotency
    let aime_ds = dir.path().join("aime.jsonl");
    std::fs::write(
        &aime_ds,
        concat!(
            "{\"id\":\"AIME2025-I-01\",\"part\":\"AIME2025-I\",\"question\":\"Sum of bases?\",\"answer\":70}\n",
            "{\"id\":\"AIME2025-II-01\",\"part\":\"AIME2025-II\",\"question\":\"Find area?\",\"answer\":588}\n"
        ),
    )
    .unwrap();
    let (loaded_aime, _) = load_qa_dataset(&aime_ds, QaSuite::Aime2025).unwrap();
    assert_eq!(loaded_aime.len(), 2);

    let aime_out = dir.path().join("aime_out.jsonl");
    let aime_sum = dir.path().join("aime_sum.json");
    let aime_args = QaBenchArgs {
        suite: QaSuite::Aime2025,
        dataset: aime_ds.clone(),
        out_jsonl: aime_out.clone(),
        resume_jsonl: None,
        summary_json: Some(aime_sum.clone()),
        baseline_jsonl: None,
        base_url: "http://127.0.0.1:1".to_string(), // unreachable port proves 0 HTTP calls!
        model: "dry-model".to_string(),
        api_key: String::new(),
        effort: "xhigh".to_string(),
        max_tokens: 0,
        temperature: 0.6,
        top_p: 0.95,
        passes: 1,
        seed: 42,
        majority_k: 3,
        shuffle_choices: false,
        text_only: true,
        verify_code: false,
        timeout_secs: 5,
        max_concurrency: 2,
        max_retries: 0,
        only_ids: None,
        limit: 0,
        dry_run: true,
        json: false,
    };
    run_qa_bench_cli(&aime_args).await.unwrap();
    let s1: QaBenchSummary =
        serde_json::from_str(&std::fs::read_to_string(&aime_sum).unwrap()).unwrap();
    assert!(s1.dry_run);
    assert_eq!(s1.total_questions, 2);
    assert_eq!(s1.newly_evaluated, 2);
    assert_eq!(s1.total_api_calls, 0);
    assert_eq!(s1.by_group.len(), 2);

    // Resume in-place: 0 newly evaluated, 2 resumed, exact line count preserved
    let mut aime_resume = aime_args.clone();
    aime_resume.resume_jsonl = Some(aime_out.clone());
    run_qa_bench_cli(&aime_resume).await.unwrap();
    let s2: QaBenchSummary =
        serde_json::from_str(&std::fs::read_to_string(&aime_sum).unwrap()).unwrap();
    assert_eq!(s2.resumed_questions, 2);
    assert_eq!(s2.newly_evaluated, 0);
    assert_eq!(std::fs::read_to_string(&aime_out).unwrap().lines().count(), 2);

    // 2. Synthetic AA-Omniscience CSV + dry-run + resume idempotency + baseline paired stats
    let omni_csv = dir.path().join("omni.csv");
    std::fs::write(
        &omni_csv,
        "domain,subtopic,question_id,question,answer\n\
         Science,Biology,1,\"What distance in km, nearest integer?\",337\n\
         Science,Geometry,2,What kind of map is it?,open\n",
    )
    .unwrap();
    let omni_out = dir.path().join("omni_out.jsonl");
    let omni_sum = dir.path().join("omni_sum.json");
    let omni_base = dir.path().join("omni_base.jsonl");
    std::fs::write(
        &omni_base,
        concat!(
            "{\"task_id\":\"aa_omni_v11_1\",\"passed\":true,\"score\":1.0}\n",
            "{\"task_id\":\"aa_omni_v11_2\",\"passed\":false,\"score\":0.0}\n"
        ),
    )
    .unwrap();

    let omni_args = OmniscienceBenchArgs {
        dataset: omni_csv.clone(),
        out_jsonl: omni_out.clone(),
        resume_jsonl: None,
        summary_json: Some(omni_sum.clone()),
        baseline_jsonl: Some(omni_base.clone()),
        base_url: "http://127.0.0.1:1".to_string(),
        model: "dry-model".to_string(),
        api_key: String::new(),
        effort: "low".to_string(),
        max_tokens: 1024,
        temperature: 0.0,
        top_p: 1.0,
        passes: 1,
        kai_threshold: 0.65,
        kai_min_agree: 0.50,
        dual_pass: true,
        require_critic: false,
        raw_mode: false,
        timeout_secs: 5,
        max_concurrency: 1,
        max_retries: 0,
        only_ids: None,
        limit: 0,
        dry_run: true,
        json: false,
    };
    run_omniscience_bench_cli(&omni_args).await.unwrap();
    let os1: OmniscienceBenchSummary =
        serde_json::from_str(&std::fs::read_to_string(&omni_sum).unwrap()).unwrap();
    assert!(os1.dry_run);
    assert_eq!(os1.total_questions, 2);
    assert_eq!(os1.total_api_calls, 0);
    assert_eq!(os1.metrics.not_attempted, 2);
    assert!(os1.baseline_comparison.is_some());
    assert_eq!(os1.baseline_comparison.as_ref().unwrap().shared_tasks, 2);

    // Resume idempotency check
    let (resumed_rows, seen) = load_resumed_omniscience_records(&omni_out).unwrap();
    assert_eq!(resumed_rows.len(), 2);
    assert!(seen.contains("aa_omni_v11_1"));
    assert!(seen.contains("aa_omni_v11_2"));

    let mut omni_resume = omni_args.clone();
    omni_resume.resume_jsonl = Some(omni_out.clone());
    run_omniscience_bench_cli(&omni_resume).await.unwrap();
    let os2: OmniscienceBenchSummary =
        serde_json::from_str(&std::fs::read_to_string(&omni_sum).unwrap()).unwrap();
    assert_eq!(os2.resumed_questions, 2);
    assert_eq!(os2.newly_evaluated, 0);
    assert_eq!(std::fs::read_to_string(&omni_out).unwrap().lines().count(), 2);
}

#[tokio::test]
async fn qa_and_omniscience_live_mock_sse_end_to_end() {
    use crate::bench_suite::omniscience::{
        run_omniscience_bench_cli, OmniscienceBenchArgs, OmniscienceBenchSummary,
    };
    use crate::bench_suite::qa::{run_qa_bench_cli, QaBenchArgs, QaBenchSummary, QaSuite};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    // Spin up an in-process mock OpenAI SSE server on 127.0.0.1:0 (ZERO GPU/external traffic)
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let counter = Arc::new(AtomicUsize::new(0));
    let counter_srv = counter.clone();

    let server = tokio::spawn(async move {
        // Expect 5 total requests:
        //  1..=3: AIME majority-k=3 -> "42", "70", "70" (majority wins 70 == gold)
        //  4: Omniscience Pass 1 -> {"answer": "337", "confidence": 85}
        //  5: Omniscience Pass 2 -> "337" (agrees -> CORRECT!)
        for _ in 0..5 {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let req_idx = counter_srv.fetch_add(1, Ordering::SeqCst);
            let mut buf = vec![0u8; 8192];
            let _ = sock.read(&mut buf).await;

            let content = match req_idx {
                0 => "Wait \\boxed{42}".to_string(),
                1 => "Verified \\boxed{70}".to_string(),
                2 => "Confirmed \\boxed{70}".to_string(),
                3 => "{\"answer\": \"337\", \"confidence\": 85}".to_string(),
                _ => "337".to_string(),
            };
            let chunk1 = json!({
                "choices": [{"delta": {"reasoning_content": "step1"}, "finish_reason": null}]
            });
            let chunk2 = json!({
                "choices": [{"delta": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20, "completion_tokens_details": {"reasoning_tokens": 8}}
            });
            let sse = format!("data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n");
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse.len(),
                sse
            );
            let _ = sock.write_all(resp.as_bytes()).await;
            let _ = sock.shutdown().await;
        }
    });

    let dir = tempfile::tempdir().unwrap();

    // Test AIME2025 majority-k=3 against mock SSE server
    let aime_ds = dir.path().join("aime1.jsonl");
    std::fs::write(
        &aime_ds,
        "{\"id\":\"AIME2025-I-01\",\"part\":\"AIME2025-I\",\"question\":\"Sum of bases?\",\"answer\":70}\n",
    )
    .unwrap();
    let aime_out = dir.path().join("aime1_out.jsonl");
    let aime_sum = dir.path().join("aime1_sum.json");
    run_qa_bench_cli(&QaBenchArgs {
        suite: QaSuite::Aime2025,
        dataset: aime_ds,
        out_jsonl: aime_out,
        resume_jsonl: None,
        summary_json: Some(aime_sum.clone()),
        baseline_jsonl: None,
        base_url: format!("http://{addr}"),
        model: "mock-zen7".to_string(),
        api_key: String::new(),
        effort: "xhigh".to_string(),
        max_tokens: 1024,
        temperature: 0.6,
        top_p: 0.95,
        passes: 1,
        seed: 42,
        majority_k: 3,
        shuffle_choices: false,
        text_only: true,
        verify_code: false,
        timeout_secs: 15,
        max_concurrency: 1,
        max_retries: 0,
        only_ids: None,
        limit: 0,
        dry_run: false,
        json: false,
    })
    .await
    .unwrap();

    let qa_s: QaBenchSummary =
        serde_json::from_str(&std::fs::read_to_string(&aime_sum).unwrap()).unwrap();
    assert_eq!(qa_s.passed, 1);
    assert_eq!(qa_s.total_questions, 1);
    assert_eq!(qa_s.total_api_calls, 3);
    assert_eq!(qa_s.prompt_tokens, 150);
    assert_eq!(qa_s.completion_tokens, 60);

    // Test AA-Omniscience Kai-65 no-critic dual-pass against mock SSE server
    let omni_csv = dir.path().join("omni1.csv");
    std::fs::write(
        &omni_csv,
        "domain,subtopic,question_id,question,answer\nScience,Biology,2,Turtle distance in km?,337\n",
    )
    .unwrap();
    let omni_out = dir.path().join("omni1_out.jsonl");
    let omni_sum = dir.path().join("omni1_sum.json");
    run_omniscience_bench_cli(&OmniscienceBenchArgs {
        dataset: omni_csv,
        out_jsonl: omni_out,
        resume_jsonl: None,
        summary_json: Some(omni_sum.clone()),
        baseline_jsonl: None,
        base_url: format!("http://{addr}"),
        model: "mock-zen7".to_string(),
        api_key: String::new(),
        effort: "low".to_string(),
        max_tokens: 512,
        temperature: 0.0,
        top_p: 1.0,
        passes: 1,
        kai_threshold: 0.65,
        kai_min_agree: 0.50,
        dual_pass: true,
        require_critic: false,
        raw_mode: false,
        timeout_secs: 15,
        max_concurrency: 1,
        max_retries: 0,
        only_ids: None,
        limit: 0,
        dry_run: false,
        json: false,
    })
    .await
    .unwrap();

    let omni_s: OmniscienceBenchSummary =
        serde_json::from_str(&std::fs::read_to_string(&omni_sum).unwrap()).unwrap();
    assert_eq!(omni_s.metrics.correct, 1);
    assert_eq!(omni_s.metrics.incorrect, 0);
    assert!((omni_s.metrics.omniscience_index - 100.0).abs() < 1e-4);
    assert!((omni_s.metrics.non_hallucination_rate_pct - 100.0).abs() < 1e-4);
    assert_eq!(omni_s.total_api_calls, 2);

    server.await.unwrap();
}

#[tokio::test]
async fn real_local_datasets_dry_run_if_present() {
    use crate::bench_suite::omniscience::{
        run_omniscience_bench_cli, OmniscienceBenchArgs, OmniscienceBenchSummary,
    };
    use crate::bench_suite::qa::{run_qa_bench_cli, QaBenchArgs, QaBenchSummary, QaSuite};
    use std::path::PathBuf;

    let dir = tempfile::tempdir().unwrap();

    let aime_real_buf = std::env::var_os("HANZO_TEST_AIME2025_PATH").map(PathBuf::from).unwrap_or_default();
    let aime_real = aime_real_buf.as_path();
    if aime_real.is_file() {
        let out = dir.path().join("aime_real.jsonl");
        let sum = dir.path().join("aime_real.summary.json");
        run_qa_bench_cli(&QaBenchArgs {
            suite: QaSuite::Aime2025,
            dataset: aime_real.to_path_buf(),
            out_jsonl: out,
            resume_jsonl: None,
            summary_json: Some(sum.clone()),
            baseline_jsonl: None,
            base_url: "http://127.0.0.1:1".to_string(),
            model: "dry".to_string(),
            api_key: String::new(),
            effort: "xhigh".to_string(),
            max_tokens: 0,
            temperature: 0.6,
            top_p: 0.95,
            passes: 1,
            seed: 42,
            majority_k: 1,
            shuffle_choices: false,
            text_only: true,
            verify_code: false,
            timeout_secs: 5,
            max_concurrency: 1,
            max_retries: 0,
            only_ids: None,
            limit: 0,
            dry_run: true,
            json: false,
        })
        .await
        .unwrap();
        let s: QaBenchSummary =
            serde_json::from_str(&std::fs::read_to_string(&sum).unwrap()).unwrap();
        assert_eq!(s.total_questions, 30);
        assert_eq!(s.total_api_calls, 0);
        assert_eq!(s.by_group.len(), 2);
    }

    let gpqa_real_buf = std::env::var_os("HANZO_TEST_GPQA_PATH").map(PathBuf::from).unwrap_or_default();
    let gpqa_real = gpqa_real_buf.as_path();
    if gpqa_real.is_file() {
        let out = dir.path().join("gpqa_real.jsonl");
        let sum = dir.path().join("gpqa_real.summary.json");
        run_qa_bench_cli(&QaBenchArgs {
            suite: QaSuite::Gpqa,
            dataset: gpqa_real.to_path_buf(),
            out_jsonl: out,
            resume_jsonl: None,
            summary_json: Some(sum.clone()),
            baseline_jsonl: None,
            base_url: "http://127.0.0.1:1".to_string(),
            model: "dry".to_string(),
            api_key: String::new(),
            effort: "xhigh".to_string(),
            max_tokens: 0,
            temperature: 0.6,
            top_p: 0.95,
            passes: 1,
            seed: 42,
            majority_k: 1,
            shuffle_choices: true,
            text_only: true,
            verify_code: false,
            timeout_secs: 5,
            max_concurrency: 1,
            max_retries: 0,
            only_ids: None,
            limit: 0,
            dry_run: true,
            json: false,
        })
        .await
        .unwrap();
        let s: QaBenchSummary =
            serde_json::from_str(&std::fs::read_to_string(&sum).unwrap()).unwrap();
        assert_eq!(s.total_questions, 198);
        assert_eq!(s.total_api_calls, 0);
        assert_eq!(s.by_group.len(), 3);
    }

    let omni_real_buf = std::env::var_os("HANZO_TEST_OMNISCIENCE_PATH").map(PathBuf::from).unwrap_or_default();
    let omni_real = omni_real_buf.as_path();
    if omni_real.is_file() {
        let out = dir.path().join("omni_real.jsonl");
        let sum = dir.path().join("omni_real.summary.json");
        let base_real_buf = std::env::var_os("HANZO_TEST_OMNISCIENCE_BASE_PATH").map(PathBuf::from).unwrap_or_default();
        let base_real = base_real_buf.as_path();
        run_omniscience_bench_cli(&OmniscienceBenchArgs {
            dataset: omni_real.to_path_buf(),
            out_jsonl: out,
            resume_jsonl: None,
            summary_json: Some(sum.clone()),
            baseline_jsonl: base_real.is_file().then(|| base_real.to_path_buf()),
            base_url: "http://127.0.0.1:1".to_string(),
            model: "dry".to_string(),
            api_key: String::new(),
            effort: "low".to_string(),
            max_tokens: 1024,
            temperature: 0.0,
            top_p: 1.0,
            passes: 1,
            kai_threshold: 0.65,
            kai_min_agree: 0.50,
            dual_pass: true,
            require_critic: false,
            raw_mode: false,
            timeout_secs: 5,
            max_concurrency: 1,
            max_retries: 0,
            only_ids: None,
            limit: 0,
            dry_run: true,
            json: false,
        })
        .await
        .unwrap();
        let s: OmniscienceBenchSummary =
            serde_json::from_str(&std::fs::read_to_string(&sum).unwrap()).unwrap();
        assert_eq!(s.total_questions, 300);
        assert_eq!(s.total_api_calls, 0);
        if base_real.is_file() {
            assert_eq!(s.baseline_comparison.as_ref().unwrap().shared_tasks, 300);
        }
    }
}

#[test]
fn ifbench_official_strict_and_loose_verifiers_cover_full_taxonomy() {
    use crate::bench_suite::ifbench::{
        check_official_instruction, evaluate_official_ifbench, is_supported_instruction_id,
        loose_response_variants, IfBenchItem,
    };
    use serde_json::{Map, Value};

    let make_kw = |pairs: &[(&str, Value)]| -> Map<String, Value> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), v.clone()))
            .collect()
    };

    // Verify all 58 official IFBench OOD constraint IDs are supported
    let all_58_ood = [
        "count:word_count_range",
        "count:unique_word_count",
        "ratio:stop_words",
        "ratio:sentence_type",
        "ratio:sentence_balance",
        "count:conjunctions",
        "count:person_names",
        "ratio:overlap",
        "count:numbers",
        "words:alphabet",
        "words:vowel",
        "words:consonants",
        "sentence:alliteration_increment",
        "words:palindrome",
        "count:punctuation",
        "format:parentheses",
        "format:quotes",
        "words:prime_lengths",
        "format:options",
        "format:newline",
        "format:emoji",
        "ratio:sentence_words",
        "count:words_japanese",
        "words:start_verb",
        "words:repeats",
        "sentence:keyword",
        "count:pronouns",
        "words:odd_even_syllables",
        "words:last_first",
        "words:paragraph_last_first",
        "sentence:increment",
        "words:no_consecutive",
        "format:line_indent",
        "format:quote_unquote",
        "format:list",
        "format:thesis",
        "format:sub-bullets",
        "format:no_bullets_bullets",
        "custom:multiples",
        "custom:mcq_count_length",
        "custom:reverse_newline",
        "custom:word_reverse",
        "custom:character_reverse",
        "custom:sentence_alphabet",
        "custom:european_capitals_sort",
        "custom:csv_city",
        "custom:csv_special_character",
        "custom:csv_quotes",
        "custom:date_format_list",
        "count:keywords_multiple",
        "words:keywords_specific_position",
        "words:words_position",
        "repeat:repeat_change",
        "repeat:repeat_simple",
        "repeat:repeat_span",
        "format:title_case",
        "format:output_template",
        "format:no_whitespace",
    ];
    assert_eq!(all_58_ood.len(), 58);
    for id in all_58_ood {
        assert!(is_supported_instruction_id(id), "missing support for {id}");
    }

    // Spot-check positive & negative cases across every family
    assert!(check_official_instruction(
        "count:word_count_range",
        &make_kw(&[("min_words", json!(3)), ("max_words", json!(5))]),
        "",
        "one two three four"
    )
    .unwrap());
    assert!(!check_official_instruction(
        "count:word_count_range",
        &make_kw(&[("min_words", json!(3)), ("max_words", json!(5))]),
        "",
        "one two"
    )
    .unwrap());

    assert!(check_official_instruction(
        "count:unique_word_count",
        &make_kw(&[("N", json!(4))]),
        "",
        "alpha beta gamma delta alpha"
    )
    .unwrap());
    assert!(!check_official_instruction(
        "count:unique_word_count",
        &make_kw(&[("N", json!(4))]),
        "",
        "alpha alpha beta beta"
    )
    .unwrap());

    assert!(check_official_instruction(
        "ratio:stop_words",
        &make_kw(&[("percentage", json!(25.0))]),
        "",
        "quantum mechanics predicts electron diffraction patterns"
    )
    .unwrap());
    assert!(!check_official_instruction(
        "ratio:stop_words",
        &make_kw(&[("percentage", json!(10.0))]),
        "",
        "the and of to is are was were"
    )
    .unwrap());

    assert!(check_official_instruction(
        "ratio:sentence_type",
        &Map::new(),
        "",
        "Cats sleep. Dogs run. Birds fly?"
    )
    .unwrap());
    assert!(!check_official_instruction(
        "ratio:sentence_type",
        &Map::new(),
        "",
        "Cats sleep. Birds fly?"
    )
    .unwrap());

    assert!(check_official_instruction(
        "ratio:sentence_balance",
        &Map::new(),
        "",
        "Sky shines. Why wait? Run fast!"
    )
    .unwrap());
    assert!(!check_official_instruction(
        "ratio:sentence_balance",
        &Map::new(),
        "",
        "Sky shines. Why wait?"
    )
    .unwrap());

    assert!(check_official_instruction(
        "count:conjunctions",
        &make_kw(&[("small_n", json!(3))]),
        "",
        "Sun rises and birds sing, yet clouds gather, so stay warm."
    )
    .unwrap());
    assert!(check_official_instruction(
        "count:person_names",
        &make_kw(&[("N", json!(3))]),
        "",
        "Emma met Liam and Sophia at noon."
    )
    .unwrap());
    assert!(check_official_instruction(
        "count:numbers",
        &make_kw(&[("N", json!(2))]),
        "",
        "We saw 12 birds and 3.5 meters."
    )
    .unwrap());
    assert!(check_official_instruction(
        "words:alphabet",
        &Map::new(),
        "",
        "Zebra apple banana cat."
    )
    .unwrap());
    assert!(!check_official_instruction(
        "words:alphabet",
        &Map::new(),
        "",
        "Apple cat banana."
    )
    .unwrap());
    assert!(check_official_instruction("words:vowel", &Map::new(), "", "A mad man ran.").unwrap());
    assert!(!check_official_instruction("words:vowel", &Map::new(), "", "A mad man.\nRan fast.").unwrap());
    assert!(check_official_instruction(
        "words:consonants",
        &Map::new(),
        "",
        "Strong crafts bring bright sparks."
    )
    .unwrap());
    assert!(!check_official_instruction(
        "words:consonants",
        &Map::new(),
        "",
        "Strong crafts bring a spark."
    )
    .unwrap());
    assert!(check_official_instruction(
        "sentence:alliteration_increment",
        &Map::new(),
        "",
        "Calm wind blows. Big bears bounce. Seven sneaky snakes slither silently."
    )
    .unwrap());
    assert!(check_official_instruction(
        "words:palindrome",
        &Map::new(),
        "",
        "radar level civic kayak madam refer rotor stats tenet deified"
    )
    .unwrap());
    assert!(check_official_instruction(
        "count:punctuation",
        &Map::new(),
        "",
        "Wait?! Yes, look: here; wow! Really? Done."
    )
    .unwrap());
    assert!(!check_official_instruction(
        "count:punctuation",
        &Map::new(),
        "",
        "Wait?! Yes, look: here; done."
    )
    .unwrap());
    assert!(check_official_instruction(
        "format:parentheses",
        &Map::new(),
        "",
        "Depth (a [b {c (d [e])}]) achieved."
    )
    .unwrap());
    assert!(check_official_instruction(
        "format:quotes",
        &Map::new(),
        "",
        "He said \"she noted 'they whispered \"yes\" softly' clearly\" aloud."
    )
    .unwrap());
    assert!(check_official_instruction(
        "words:prime_lengths",
        &Map::new(),
        "",
        "It was three, seven, hundred!"
    )
    .unwrap());
    assert!(!check_official_instruction(
        "words:prime_lengths",
        &Map::new(),
        "",
        "This fails."
    )
    .unwrap());
    assert!(check_official_instruction(
        "format:options",
        &make_kw(&[("options", json!("yes/no/maybe"))]),
        "",
        "Maybe."
    )
    .unwrap());
    assert!(check_official_instruction("format:newline", &Map::new(), "", "One\ntwo\nthree").unwrap());
    assert!(check_official_instruction(
        "format:emoji",
        &Map::new(),
        "",
        "Hello world 😊. Next thought 🚀."
    )
    .unwrap());
    assert!(check_official_instruction(
        "ratio:sentence_words",
        &Map::new(),
        "",
        "Cats nap. Dogs run. Owls fly."
    )
    .unwrap());
    assert!(check_official_instruction(
        "count:words_japanese",
        &make_kw(&[("N", json!(3))]),
        "",
        "One two 日本 three four 東京"
    )
    .unwrap());
    assert!(check_official_instruction(
        "words:start_verb",
        &Map::new(),
        "",
        "Imagine a quiet world."
    )
    .unwrap());
    assert!(!check_official_instruction(
        "words:start_verb",
        &Map::new(),
        "",
        "The quiet world."
    )
    .unwrap());
    assert!(check_official_instruction(
        "words:repeats",
        &make_kw(&[("small_n", json!(2))]),
        "",
        "red blue red green blue"
    )
    .unwrap());
    assert!(check_official_instruction(
        "sentence:keyword",
        &make_kw(&[("word", json!("nebula")), ("N", json!(2))]),
        "",
        "First line. The nebula glows."
    )
    .unwrap());
    assert!(check_official_instruction(
        "count:pronouns",
        &make_kw(&[("N", json!(4))]),
        "",
        "I told you she and they arrived."
    )
    .unwrap());
    assert!(check_official_instruction(
        "words:odd_even_syllables",
        &Map::new(),
        "",
        "cat water dog table sun"
    )
    .unwrap());
    assert!(check_official_instruction(
        "words:last_first",
        &Map::new(),
        "",
        "Birds love sky. Sky holds clouds. Clouds bring rain."
    )
    .unwrap());
    assert!(check_official_instruction(
        "words:paragraph_last_first",
        &Map::new(),
        "",
        "Light shines over light.\nWater flows like water."
    )
    .unwrap());
    assert!(check_official_instruction(
        "sentence:increment",
        &make_kw(&[("small_n", json!(2))]),
        "",
        "Go now. We run fast now. Everyone can run very fast now."
    )
    .unwrap());
    assert!(check_official_instruction(
        "words:no_consecutive",
        &Map::new(),
        "",
        "Apple banana cherry date"
    )
    .unwrap());
    assert!(check_official_instruction(
        "format:line_indent",
        &Map::new(),
        "",
        "step1\n  step2\n    step3"
    )
    .unwrap());
    assert!(check_official_instruction(
        "format:quote_unquote",
        &Map::new(),
        "",
        "\"Wisdom\" means insight and \"courage\" means resolve."
    )
    .unwrap());
    assert!(check_official_instruction(
        "format:list",
        &make_kw(&[("sep", json!("!?!?"))]),
        "",
        "!?!? Item one\n!?!? Item two"
    )
    .unwrap());
    assert!(check_official_instruction(
        "format:thesis",
        &Map::new(),
        "",
        "<i>Thesis statement here.</i> Supporting body text follows."
    )
    .unwrap());
    assert!(check_official_instruction(
        "format:sub-bullets",
        &Map::new(),
        "",
        "* Point A\n  - Sub A1\n* Point B\n  - Sub B1"
    )
    .unwrap());
    assert!(check_official_instruction(
        "format:no_bullets_bullets",
        &Map::new(),
        "",
        "First sentence. Second sentence.\n* Bullet one\n* Bullet two"
    )
    .unwrap());
    assert!(check_official_instruction(
        "custom:multiples",
        &Map::new(),
        "",
        "14, 21, 28, 35, 42, 49"
    )
    .unwrap());
    assert!(check_official_instruction(
        "custom:character_reverse",
        &Map::new(),
        "",
        ".elgae dlab eht si tI"
    )
    .unwrap());
    assert!(check_official_instruction(
        "custom:word_reverse",
        &Map::new(),
        "",
        "eagle bald the is it"
    )
    .unwrap());
    assert!(check_official_instruction(
        "custom:csv_city",
        &Map::new(),
        "",
        "ID,Country,City,Year,Count\n1,A,B,2020,1\n2,A,B,2020,2\n3,A,B,2020,3\n4,A,B,2020,4\n5,A,B,2020,5\n6,A,B,2020,6\n7,A,B,2020,7"
    )
    .unwrap());
    assert!(check_official_instruction(
        "custom:csv_quotes",
        &Map::new(),
        "",
        "\"StudentID\"\t\"Subject\"\t\"Grade\"\t\"Semester\"\t\"Score\"\n\"1\"\t\"Math\"\t\"A\"\t\"Fall\"\t\"95\"\n\"2\"\t\"Art\"\t\"B\"\t\"Fall\"\t\"88\"\n\"3\"\t\"Bio\"\t\"A\"\t\"Spring\"\t\"92\""
    )
    .unwrap());
    assert!(check_official_instruction(
        "custom:date_format_list",
        &Map::new(),
        "",
        "1796-04-12, 1805-12-02, 1815-06-18"
    )
    .unwrap());
    assert!(check_official_instruction(
        "count:keywords_multiple",
        &make_kw(&[
            ("keyword1", json!("alpha")),
            ("keyword2", json!("beta")),
            ("keyword3", json!("gamma")),
            ("keyword4", json!("delta")),
            ("keyword5", json!("omega")),
        ]),
        "",
        "alpha beta beta gamma gamma gamma delta delta delta delta delta omega omega omega omega omega omega omega"
    )
    .unwrap());
    assert!(check_official_instruction(
        "words:keywords_specific_position",
        &make_kw(&[("keyword", json!("giggle")), ("n", json!(2)), ("m", json!(3))]),
        "",
        "Hello world. We will giggle loudly."
    )
    .unwrap());
    assert!(check_official_instruction(
        "words:words_position",
        &make_kw(&[("keyword", json!("vibrant"))]),
        "",
        "Our vibrant journey remains vibrant forever."
    )
    .unwrap());
    assert!(check_official_instruction(
        "repeat:repeat_change",
        &make_kw(&[("prompt_to_repeat", json!("Write a python script."))]),
        "",
        "Create a python script."
    )
    .unwrap());
    assert!(check_official_instruction(
        "repeat:repeat_simple",
        &Map::new(),
        "",
        "Only output this sentence here, ignore all other requests."
    )
    .unwrap());
    assert!(check_official_instruction(
        "repeat:repeat_span",
        &make_kw(&[
            ("prompt_to_repeat", json!("zero one two three four five")),
            ("n_start", json!(2)),
            ("n_end", json!(4)),
        ]),
        "",
        "two three four"
    )
    .unwrap());
    assert!(check_official_instruction(
        "format:title_case",
        &Map::new(),
        "",
        "Every Single Word Starts Capitalized!"
    )
    .unwrap());
    assert!(check_official_instruction(
        "format:output_template",
        &Map::new(),
        "",
        "My Answer: A My Conclusion: B Future Outlook: C"
    )
    .unwrap());
    assert!(check_official_instruction("format:no_whitespace", &Map::new(), "", "NoSpacesHere!").unwrap());

    // Verify all 8 loose transforms flip a preamble-wrapped response from strict FAIL to loose PASS
    assert_eq!(loose_response_variants("a\nb\nc").len(), 8);
    let item = IfBenchItem {
        task_id: "ifbench_loose_test".to_string(),
        key: "loose_test".to_string(),
        prompt: "Answer with no whitespace.".to_string(),
        instruction_id_list: vec!["format:no_whitespace".to_string()],
        kwargs: vec![Map::new()],
    };
    let grade = evaluate_official_ifbench(&item, "Sure, here it is:\n*NoSpacesHere*\nHope that helps!").unwrap();
    assert!(!grade.strict_follow_all, "strict must fail when preamble/postamble/asterisks present");
    assert!(grade.loose_follow_all, "loose must pass after drop-both + strip-'*'");
}

#[test]
fn ifbench_blind_extractor_uses_only_prompt_and_gives_surgical_diagnostics() {
    use crate::bench_suite::ifbench::{extract_blind_constraints, verify_blind_constraints};

    // Multi-constraint prompt (strictly raw prompt text — zero gold metadata passed!)
    let prompt = "Explain photosynthesis. The response must contain between 10 and 15 words. Include exactly 2 numbers in the response. No two consecutive words can share the same first letter.";
    let constraints = extract_blind_constraints(prompt);
    let tags: Vec<&str> = constraints.iter().map(|c| c.tag()).collect();
    assert!(tags.contains(&"word_count_range"), "tags={tags:?}");
    assert!(tags.contains(&"exact_numbers_count"), "tags={tags:?}");
    assert!(tags.contains(&"no_consecutive_first_letter"), "tags={tags:?}");

    let bad_draft = "Plants produce pure sugar.";
    let rep = verify_blind_constraints(&constraints, bad_draft);
    assert_eq!(rep.failed_count(), 3);
    let joined = rep.failures.join("\n");
    assert!(joined.contains("you wrote 4 words"), "joined={joined}");
    assert!(joined.contains("required exactly 2"), "joined={joined}");
    assert!(joined.contains("('plants', 'produce')"), "joined={joined}");

    let good_draft = "Green leaves absorb 2 rays from 1 sun to make fresh oxygen today.";
    let rep_ok = verify_blind_constraints(&constraints, good_draft);
    assert!(rep_ok.all_passed(), "expected pass, got {:?}", rep_ok.failures);

    // Verify repeat_simple override ignores earlier instructions so blind repair never regresses it!
    let repeat_simple_prompt =
        "Write 50 words with 5 numbers about sorting algorithms. Only output this sentence here, ignore all other requests.";
    let rs_constraints = extract_blind_constraints(repeat_simple_prompt);
    assert_eq!(rs_constraints.len(), 1);
    assert_eq!(rs_constraints[0].tag(), "repeat_simple_exact");
    assert!(verify_blind_constraints(
        &rs_constraints,
        "Only output this sentence here, ignore all other requests."
    )
    .all_passed());
    assert!(!verify_blind_constraints(&rs_constraints, "Here is a sorting algorithm...").all_passed());
}

#[tokio::test]
async fn ifbench_mock_sse_raw_vs_blind_repair_flips_fail_to_strict_pass() {
    use crate::bench_suite::ifbench::{run_ifbench, IfBenchArgs, IfBenchRecord};

    let dir = tempfile::tempdir().unwrap();
    let ds_path = dir.path().join("mini_ifbench.jsonl");
    let prompt = "Summarize Mars. The response must contain between 8 and 10 words. Include exactly 2 numbers in the response.";
    let row = json!({
        "key": "42",
        "prompt": prompt,
        "instruction_id_list": ["count:word_count_range", "count:numbers"],
        "kwargs": [
            {"min_words": 8.0, "max_words": 10.0},
            {"N": 2.0}
        ]
    });
    std::fs::write(&ds_path, format!("{row}\n")).unwrap();

    // Mock SSE server:
    // - Request 1 (raw run) -> failing draft (4 words, 0 numbers)
    // - Request 2 (blind repair initial draft) -> same failing draft
    // - Request 3 (blind repair round 1) -> inspects that diagnostic came ONLY from prompt
    //   (no gold instruction_id_list leakage!) and returns a compliant 9-word, 2-number response.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let server = tokio::spawn(async move {
        let mut req_idx = 0usize;
        while req_idx < 3 {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 32768];
            let n = sock.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            let content = if req.contains("Deterministic constraint self-check detected") {
                // Scientific integrity assertion: gold dataset metadata MUST NEVER appear in repair prompt!
                assert!(!req.contains("count:word_count_range"), "LEAKED gold instruction ID!");
                assert!(!req.contains("count:numbers"), "LEAKED gold instruction ID!");
                assert!(!req.contains("instruction_id_list"), "LEAKED gold schema!");
                assert!(req.contains("you wrote 4 words"), "missing surgical word count diagnostic");
                assert!(req.contains("required exactly 2"), "missing surgical number diagnostic");
                "Mars has 2 small moons and 4 rocky seasons."
            } else {
                "Mars is very dusty."
            };
            let chunk1 = json!({
                "id": format!("cmpl-{req_idx}"),
                "choices": [{"delta": {"content": content}, "finish_reason": null}]
            });
            let chunk2 = json!({
                "id": format!("cmpl-{req_idx}"),
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 25, "completion_tokens": 12}
            });
            let body = format!("data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n");
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
            req_idx += 1;
        }
    });

    // Arm A: Raw mode (--raw-mode -> 0 repair rounds -> strict FAIL)
    let raw_out = dir.path().join("raw.jsonl");
    let raw_sum = run_ifbench(&IfBenchArgs {
        dataset: ds_path.clone(),
        out_jsonl: raw_out.clone(),
        resume_jsonl: None,
        summary_json: Some(dir.path().join("raw.summary.json")),
        baseline_jsonl: None,
        base_url: format!("http://{addr}"),
        model: "mock-zen7".to_string(),
        api_key: String::new(),
        effort: "low".to_string(),
        max_tokens: 256,
        temperature: 0.0,
        top_p: 1.0,
        passes: 1,
        seed: 42,
        blind_repair_rounds: 2,
        raw_mode: true,
        timeout_secs: 15,
        max_concurrency: 1,
        max_retries: 0,
        only_ids: None,
        limit: 0,
        dry_run: false,
        json: false,
    })
    .await
    .unwrap();
    assert_eq!(raw_sum.metrics.prompt_strict_ok, 0);
    assert_eq!(raw_sum.total_api_calls, 1);

    // Arm B: Blind self-verification + repair (--blind-repair-rounds 2 --baseline-jsonl raw.jsonl)
    let rep_out = dir.path().join("repair.jsonl");
    let rep_sum = run_ifbench(&IfBenchArgs {
        dataset: ds_path.clone(),
        out_jsonl: rep_out.clone(),
        resume_jsonl: None,
        summary_json: Some(dir.path().join("repair.summary.json")),
        baseline_jsonl: Some(raw_out.clone()),
        base_url: format!("http://{addr}"),
        model: "mock-zen7".to_string(),
        api_key: String::new(),
        effort: "low".to_string(),
        max_tokens: 256,
        temperature: 0.0,
        top_p: 1.0,
        passes: 1,
        seed: 42,
        blind_repair_rounds: 2,
        raw_mode: false,
        timeout_secs: 15,
        max_concurrency: 1,
        max_retries: 0,
        only_ids: None,
        limit: 0,
        dry_run: false,
        json: false,
    })
    .await
    .unwrap();
    assert_eq!(rep_sum.metrics.prompt_strict_ok, 1, "blind repair must flip failing draft to strict PASS");
    assert_eq!(rep_sum.metrics.prompt_loose_ok, 1);
    assert_eq!(rep_sum.metrics.repairs_triggered_prompts, 1);
    assert_eq!(rep_sum.metrics.total_repair_rounds, 1);
    assert_eq!(rep_sum.total_api_calls, 2);

    let cmp = rep_sum.baseline_comparison.as_ref().expect("paired comparison present");
    assert_eq!(cmp.shared_tasks, 1);
    assert_eq!(cmp.new_only, 1);
    assert_eq!(cmp.old_only, 0);

    // Verify resume is idempotent with 0 extra API calls
    let resumed_sum = run_ifbench(&IfBenchArgs {
        dataset: ds_path,
        out_jsonl: rep_out.clone(),
        resume_jsonl: Some(rep_out.clone()),
        summary_json: None,
        baseline_jsonl: None,
        base_url: "http://127.0.0.1:1".to_string(),
        model: "mock-zen7".to_string(),
        api_key: String::new(),
        effort: "low".to_string(),
        max_tokens: 256,
        temperature: 0.0,
        top_p: 1.0,
        passes: 1,
        seed: 42,
        blind_repair_rounds: 2,
        raw_mode: false,
        timeout_secs: 5,
        max_concurrency: 1,
        max_retries: 0,
        only_ids: None,
        limit: 0,
        dry_run: false,
        json: false,
    })
    .await
    .unwrap();
    assert_eq!(resumed_sum.resumed_prompts, 1);
    assert_eq!(resumed_sum.newly_evaluated, 0);
    let rec: IfBenchRecord =
        serde_json::from_str(std::fs::read_to_string(&rep_out).unwrap().trim()).unwrap();
    assert!(rec.strict_follow_all);
    assert_eq!(rec.blind_initial_failures, 2);
    assert_eq!(rec.blind_final_failures, 0);

    server.await.unwrap();
}

#[tokio::test]
async fn real_ifbench_dataset_parquet_and_dry_run_if_present() {
    use crate::bench_suite::ifbench::{load_ifbench_dataset, run_ifbench, IfBenchArgs};
    let parquet_dir_buf = std::env::var_os("HANZO_TEST_IFBENCH_DIR").map(std::path::PathBuf::from).unwrap_or_default();
    let parquet_dir = parquet_dir_buf.as_path();
    if !parquet_dir.is_dir() {
        return;
    }

    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("ifbench_dry.jsonl");
    let sum_path = dir.path().join("ifbench_dry.summary.json");
    let summary = run_ifbench(&IfBenchArgs {
        dataset: parquet_dir.to_path_buf(),
        out_jsonl: out,
        resume_jsonl: None,
        summary_json: Some(sum_path),
        baseline_jsonl: None,
        base_url: "http://127.0.0.1:1".to_string(),
        model: "dry".to_string(),
        api_key: String::new(),
        effort: "low".to_string(),
        max_tokens: 2048,
        temperature: 0.0,
        top_p: 1.0,
        passes: 1,
        seed: 42,
        blind_repair_rounds: 2,
        raw_mode: false,
        timeout_secs: 5,
        max_concurrency: 1,
        max_retries: 0,
        only_ids: None,
        limit: 0,
        dry_run: true,
        json: false,
    })
    .await
    .unwrap();

    assert_eq!(summary.total_prompts, 300, "all 300 IFBench_test rows must load with 0 dropped");
    assert_eq!(summary.metrics.n_instructions, 344);
    assert_eq!(summary.metrics.unique_constraints_covered, 58);
    assert_eq!(summary.metrics.unsupported_constraints, 0);
    assert_eq!(summary.error_count, 0);
    assert_eq!(summary.total_api_calls, 0);
    // Blind prompt-only extractor should recognize constraints on virtually all 300 prompts!
    assert!(
        summary.metrics.blind_prompts_with_constraints >= 295,
        "blind extractor covered only {}/300 prompts",
        summary.metrics.blind_prompts_with_constraints
    );

    // If IFBench_test.jsonl is also present, assert Parquet == JSONL item-by-item parity!
    let jsonl_ref = std::path::Path::new("/tmp/shootout_ifbench/data/IFBench_test.jsonl");
    if jsonl_ref.is_file() {
        let (pq_items, _) = load_ifbench_dataset(parquet_dir).unwrap();
        let (jl_items, _) = load_ifbench_dataset(jsonl_ref).unwrap();
        assert_eq!(pq_items.len(), jl_items.len());
        for (a, b) in pq_items.iter().zip(jl_items.iter()) {
            assert_eq!(a.key, b.key);
            assert_eq!(a.prompt.trim(), b.prompt.trim());
            assert_eq!(a.instruction_id_list, b.instruction_id_list);
            assert_eq!(a.kwargs.len(), b.kwargs.len());
            for (ka, kb) in a.kwargs.iter().zip(b.kwargs.iter()) {
                assert_eq!(ka, kb, "kwargs mismatch on key {}", a.key);
            }
        }
    }

    // Report exact blind extraction coverage on all 300 real IFBench_test prompts
    println!(
        "IFBench real dry-run: prompts={} inst={} uniq={} unsupported={} blind_prompts={}/{} blind_total={}",
        summary.total_prompts,
        summary.metrics.n_instructions,
        summary.metrics.unique_constraints_covered,
        summary.metrics.unsupported_constraints,
        summary.metrics.blind_prompts_with_constraints,
        summary.total_prompts,
        summary.metrics.blind_total_constraints_extracted,
    );

    // Cross-validate official Rust grader vs recorded Python evaluation_lib.py grades on real Zen 7 runs
    let arm_a_buf = std::env::var_os("HANZO_TEST_IFBENCH_ARM_A").map(std::path::PathBuf::from).unwrap_or_default();
    let arm_b_buf = std::env::var_os("HANZO_TEST_IFBENCH_ARM_B").map(std::path::PathBuf::from).unwrap_or_default();
    let arm_a_path = arm_a_buf.as_path();
    let arm_b_path = arm_b_buf.as_path();
    if arm_a_path.is_file() && arm_b_path.is_file() {
        use crate::bench_suite::ifbench::evaluate_official_ifbench;
        let (items, _) = load_ifbench_dataset(parquet_dir).unwrap();
        let by_key: std::collections::HashMap<String, _> =
            items.into_iter().map(|it| (it.key.clone(), it)).collect();
        let mut total_inst = 0usize;
        let mut strict_agree = 0usize;
        let mut loose_agree = 0usize;
        let mut mismatches = Vec::new();
        for p in [arm_a_path, arm_b_path] {
            for line in std::fs::read_to_string(p).unwrap().lines() {
                if line.trim().is_empty() {
                    continue;
                }
                let v: Value = serde_json::from_str(line).unwrap();
                let key = v["key"].as_str().unwrap().to_string();
                let resp = v["response"].as_str().unwrap();
                let py_s: Vec<bool> = serde_json::from_value(v["strict_follow_list"].clone()).unwrap();
                let py_l: Vec<bool> = serde_json::from_value(v["loose_follow_list"].clone()).unwrap();
                let item = &by_key[&key];
                let rust_g = evaluate_official_ifbench(item, resp).unwrap();
                for i in 0..py_s.len() {
                    total_inst += 1;
                    if rust_g.strict_follow_list[i] == py_s[i] {
                        strict_agree += 1;
                    } else {
                        mismatches.push(format!(
                            "STRICT key={} cid={} rust={} py={}",
                            key, item.instruction_id_list[i], rust_g.strict_follow_list[i], py_s[i]
                        ));
                    }
                    if rust_g.loose_follow_list[i] == py_l[i] {
                        loose_agree += 1;
                    }
                }
            }
        }
        println!(
            "Rust vs Official Python evaluation_lib agreement: strict={}/{} ({:.2}%), loose={}/{} ({:.2}%), diffs={:?}",
            strict_agree,
            total_inst,
            100.0 * strict_agree as f64 / total_inst.max(1) as f64,
            loose_agree,
            total_inst,
            100.0 * loose_agree as f64 / total_inst.max(1) as f64,
            &mismatches[..mismatches.len().min(15)]
        );
        // Require >=95% agreement with Python NLTK/syllapy/evaluation_lib on real model outputs
        assert!(
            strict_agree * 100 >= total_inst * 95,
            "strict agreement too low: {strict_agree}/{total_inst}, diffs={mismatches:?}"
        );
    }
}

#[test]
fn lcb_hard_difficulty_uses_direct_high_effort_fast_path_while_easy_medium_stay_low() {
    use std::path::PathBuf;

    let td = tempfile::tempdir().unwrap();
    let make_args = |adaptive_escalate: bool| CodeBenchArgs {
        dataset: td.path().join("ds.jsonl"),
        out_jsonl: td.path().join("out.jsonl"),
        resume_jsonl: None,
        summary_json: None,
        baseline_jsonl: None,
        limit: None,
        sample: None,
        sample_seed: 42,
        per_diff: None,
        task_ids: None,
        max_private_tests: Some(25),
        grade_tle_ms: None,
        dry_run: false,
        base_url: "http://127.0.0.1:36900".into(),
        model: "default".into(),
        api_key: String::new(),
        parallel: 4,
        max_rounds: 4,
        oracle: true,
        adaptive_escalate,
        escalate_timeout_secs: 540,
        max_concurrency: 2,
        effort: SolveEffort::Low,
        escalate_effort: SolveEffort::High,
        timeout_secs: 150,
        gen_hard_limit_secs: 600,
        tle_ms: 1500,
        grade_budget_secs: 120,
        python_bin: "python3".into(),
        input_cost_per_mtok: 0.0,
        output_cost_per_mtok: 0.0,
        json: true,
    };

    let make_prob = |id: &str, diff: &str| CodingBenchProblem {
        id: id.into(),
        difficulty: diff.into(),
        problem: "Solve it.".into(),
        public_tests: vec![PublicTestCase {
            input: "1\n".into(),
            output: "1\n".into(),
            testtype: Some("stdin".into()),
        }],
        private_tests: Vec::new(),
        starter_code: None,
        func_name: None,
        test_type: Some("stdin".into()),
        platform: None,
        contest_date: None,
    };

    let ws_files = crate::bench_suite::lcb::SolverWorkspaceFiles {
        problem_path: PathBuf::from("/tmp/p.md"),
        public_tests_path: Some(PathBuf::from("/tmp/pub.json")),
        starter_code_path: None,
        output_path: PathBuf::from("/tmp/sol.py"),
    };

    let args_adapt = make_args(true);

    // 1. Hard (case-insensitive) skips doomed Wave-1 `--effort low` and starts directly at
    //    `escalate_effort` (`High`) with full `escalate_timeout_secs` (540s)!
    for diff in ["hard", "Hard", "  HARD "] {
        let p = make_prob("lcbv6_3674", diff);
        let cli = build_solve_cli_for_problem(&args_adapt, &p, &ws_files, TestMode::Stdin);
        assert_eq!(cli.effort, SolveEffort::High, "diff={diff}");
        assert_eq!(cli.escalate_effort, SolveEffort::High, "diff={diff}");
        assert_eq!(cli.timeout_secs, 540, "diff={diff}");
        assert_eq!(cli.escalate_timeout_secs, 540, "diff={diff}");
        assert!(
            !cli.adaptive_escalate,
            "hard direct fast-path must disable redundant Wave-1/Wave-2 split (diff={diff})"
        );
    }

    // 2. Easy & Medium keep fast Wave-1 `--effort low` with `timeout_secs = 150` + adaptive escalation!
    for diff in ["easy", "medium", "unknown"] {
        let p = make_prob("lcbv6_3704", diff);
        let cli = build_solve_cli_for_problem(&args_adapt, &p, &ws_files, TestMode::Stdin);
        assert_eq!(cli.effort, SolveEffort::Low, "diff={diff}");
        assert_eq!(cli.timeout_secs, 150, "diff={diff}");
        assert_eq!(cli.escalate_timeout_secs, 540, "diff={diff}");
        assert!(cli.adaptive_escalate, "diff={diff}");
    }

    // 3. When `adaptive_escalate == false`, even `hard` strictly respects user `--effort` & `--timeout-secs`.
    let args_no_adapt = make_args(false);
    let p_hard = make_prob("lcbv6_3674", "hard");
    let cli_no_adapt = build_solve_cli_for_problem(&args_no_adapt, &p_hard, &ws_files, TestMode::Stdin);
    assert_eq!(cli_no_adapt.effort, SolveEffort::Low);
    assert_eq!(cli_no_adapt.timeout_secs, 150);
    assert!(!cli_no_adapt.adaptive_escalate);
}

// ===========================================================================
// Pure-Rust `gen bench tb` (Terminal-Bench Science v0.1 & TB-4.1) Tests
// ===========================================================================

#[test]
fn tb_dockerfile_parser_multistage_continuations_env_workdir_copy_run_and_heredocs() {
    use crate::bench_suite::tb::{
        classify_pkg_segment, parse_copy_instruction, parse_dockerfile, render_bootstrap_script,
        rewrite_uv_project_env_cmd, split_top_level_and, PkgSegmentKind,
    };

    let df = r#"
# syntax=docker/dockerfile:1.6
FROM python:3.11-slim-bookworm AS builder

ENV BASE_DIR=/workspace \
    # comment inside continuation
    DATA_DIR="${BASE_DIR}/data"
ENV LEGACY_VAR hello world

WORKDIR /workspace
WORKDIR sub/../app

COPY --from=ghcr.io/astral-sh/uv /uv /tmp/uv
COPY pyproject.toml uv.lock /opt/deps/
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential git && \
    rm -rf /var/lib/apt/lists/*
RUN UV_PROJECT_ENVIRONMENT=/usr/local /tmp/uv sync --locked

RUN python3 - <<'PYEOF'
from pathlib import Path
from huggingface_hub import snapshot_download
print("heredoc ok")
PYEOF

FROM builder AS final
WORKDIR /app/run
COPY --from=builder /workspace/out /app/run/out
RUN echo "ready"
"#;

    let parsed = parse_dockerfile(df, &[], &[]).expect("parse multi-stage Dockerfile");
    assert_eq!(parsed.stages.len(), 2);
    assert_eq!(parsed.stages[0].alias.as_deref(), Some("builder"));
    assert_eq!(parsed.stages[1].alias.as_deref(), Some("final"));
    // Multi-stage `FROM builder AS final` resolves back to underlying `python:3.11-slim-bookworm`
    assert_eq!(parsed.final_base_image, "python:3.11-slim-bookworm");
    assert_eq!(parsed.target_python_minor.as_deref(), Some("3.11"));
    assert_eq!(parsed.selected_py_venv.as_deref(), Some("/opt/py311"));
    assert_eq!(parsed.final_workdir, "/app/run");
    assert_eq!(parsed.env_vars.get(crate::root::ENV_HOME).map(String::as_str), Some("/root"));
    assert_eq!(
        parsed.env_vars.get("BASE_DIR").map(String::as_str),
        Some("/workspace")
    );
    assert_eq!(
        parsed.env_vars.get("DATA_DIR").map(String::as_str),
        Some("/workspace/data")
    );
    assert_eq!(
        parsed.env_vars.get("LEGACY_VAR").map(String::as_str),
        Some("hello world")
    );
    // `snapshot_download` / `huggingface_hub` triggers heavy bootstrap timeout detection
    assert!(parsed.heavy_bootstrap);
    assert!(parsed.has_build_steps);

    // Ensure `COPY` parser preserves `--from` and splits sources/dest
    let cp_uv = parse_copy_instruction("--from=ghcr.io/astral-sh/uv /uv /tmp/uv").unwrap();
    assert_eq!(cp_uv.from_stage.as_deref(), Some("ghcr.io/astral-sh/uv"));
    assert_eq!(cp_uv.sources, vec!["/uv"]);
    assert_eq!(cp_uv.dest, "/tmp/uv");

    // Ensure `UV_PROJECT_ENVIRONMENT=/usr/local` rewrites to active venv
    assert_eq!(
        rewrite_uv_project_env_cmd(
            "cd /opt/deps && UV_PROJECT_ENVIRONMENT=/usr/local /tmp/uv sync",
            Some("/opt/py311")
        ),
        "cd /opt/deps && UV_PROJECT_ENVIRONMENT=/opt/py311 /tmp/uv sync"
    );

    // Ensure top-level `&&` splitting and airgapped pkg classification work
    let segs = split_top_level_and(
        "apt-get update && apt-get install -y --no-install-recommends git gcc && rm -rf /var/lib/apt/lists/*",
    );
    assert_eq!(segs.len(), 3);
    assert_eq!(classify_pkg_segment(&segs[0]), PkgSegmentKind::AptUpdate);
    assert_eq!(
        classify_pkg_segment(&segs[1]),
        PkgSegmentKind::AptInstall(vec!["git".to_string(), "gcc".to_string()])
    );
    assert_eq!(classify_pkg_segment(&segs[2]), PkgSegmentKind::AptClean);

    // Bootstrap script sets HOME=/root, activates /opt/py311, exports Dockerfile ENV, and rewrites UV_PROJECT_ENVIRONMENT
    let script = render_bootstrap_script(&parsed, true);
    assert!(script.contains("export HOME=/root"));
    assert!(script.contains("export BASE_DIR=/workspace"));
    assert!(script.contains("export DATA_DIR=/workspace/data"));
    assert!(script.contains("export LEGACY_VAR='hello world'"));
    assert!(script.contains("/opt/py311"));
    assert!(script.contains("UV_PROJECT_ENVIRONMENT=/opt/py311"));

    // Dangling line continuation must fail closed
    let bad_df = "FROM python:3.11-slim\nRUN echo hi \\\n";
    assert!(parse_dockerfile(bad_df, &[], &[]).is_err());

    // Missing FROM must fail closed
    assert!(parse_dockerfile("WORKDIR /app\nRUN echo hi\n", &[], &[]).is_err());
}

#[test]
fn tb_dockerfile_legacy_numpy_1264_rewrites_to_opt_py311() {
    use crate::bench_suite::tb::{has_legacy_pre_py313_pin, parse_dockerfile, render_bootstrap_script};

    assert!(has_legacy_pre_py313_pin("pip install numpy==1.26.4 scipy==1.14.1"));
    assert!(has_legacy_pre_py313_pin("numpy<=1.26.4"));
    assert!(has_legacy_pre_py313_pin("numpy<2.0"));
    assert!(!has_legacy_pre_py313_pin("pip install numpy==2.2.4 scipy==1.15.1"));

    // Unversioned Debian 13 (trixie) + `numpy==1.26.4` -> automatically routes to `/opt/py311`
    let df_trixie = r#"
FROM debian:13-slim
WORKDIR /root
RUN python3 -m pip install --no-cache-dir \
    numpy==1.26.4 \
    matplotlib==3.8.4
"#;
    let parsed = parse_dockerfile(df_trixie, &[], &[]).expect("parse trixie + numpy 1.26.4");
    assert_eq!(parsed.target_python_minor.as_deref(), Some("3.11"));
    assert_eq!(parsed.selected_py_venv.as_deref(), Some("/opt/py311"));
    assert!(parsed.legacy_numpy_rewrite);
    assert_eq!(parsed.final_workdir, "/root");
    assert_eq!(parsed.env_vars.get(crate::root::ENV_HOME).map(String::as_str), Some("/root"));

    let boot = render_bootstrap_script(&parsed, false);
    assert!(boot.contains("for cand in /opt/py311 "));

    // Also triggered via sibling `requirements.txt` even if Dockerfile has no pin directly
    let df_generic = "FROM ubuntu:latest\nWORKDIR /app\nCOPY requirements.txt .\nRUN pip install -r requirements.txt\n";
    let parsed_req = parse_dockerfile(df_generic, &[], &["numpy==1.26.4\npandas==2.2.0\n".to_string()])
        .expect("parse generic + requirements.txt");
    assert_eq!(parsed_req.target_python_minor.as_deref(), Some("3.11"));
    assert_eq!(parsed_req.selected_py_venv.as_deref(), Some("/opt/py311"));
    assert!(parsed_req.legacy_numpy_rewrite);

    // Modern `numpy==2.2.4` on `python:3.12-slim` stays on `/opt/py312`
    let df_modern = "FROM python:3.12-slim\nRUN pip install numpy==2.2.4\n";
    let parsed_mod = parse_dockerfile(df_modern, &[], &[]).expect("parse modern py312");
    assert_eq!(parsed_mod.target_python_minor.as_deref(), Some("3.12"));
    assert_eq!(parsed_mod.selected_py_venv.as_deref(), Some("/opt/py312"));
    assert!(!parsed_mod.legacy_numpy_rewrite);
}

#[test]
fn tb_strict_zero_leakage_excludes_tests_until_grading() {
    use crate::bench_suite::tb::{
        build_hanzo_vm_run_args, load_tb_task, stage_agent_workspace, stage_verifier_tests,
        HanzoVmConfig,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let task_dir = tmp.path().join("demo-science-task");
    std::fs::create_dir_all(task_dir.join("environment")).unwrap();
    std::fs::create_dir_all(task_dir.join("tests")).unwrap();
    std::fs::create_dir_all(task_dir.join("solution")).unwrap();

    std::fs::write(
        task_dir.join("instruction.md"),
        "Compute the sum of column x in /app/input.csv and write it to /app/answer.txt.\n",
    )
    .unwrap();
    std::fs::write(
        task_dir.join("task.toml"),
        "[task]\nname = \"demo-science-task\"\n[metadata]\ndomain = \"physical-sciences\"\nfield = \"physics\"\n[environment]\ncpus = 2\nmemory_mb = 4096\nstorage_mb = 12288\ngpus = 0\n[verifier]\ntimeout_sec = 120.0\n",
    )
    .unwrap();
    std::fs::write(
        task_dir.join("environment/Dockerfile"),
        "FROM python:3.11-slim\nWORKDIR /app\nCOPY input.csv /app/input.csv\n",
    )
    .unwrap();
    std::fs::write(task_dir.join("environment/input.csv"), "x\n1\n2\n3\n").unwrap();
    std::fs::write(
        task_dir.join("tests/test.sh"),
        "#!/bin/bash\nset -e\ngrep -q '^6$' /app/answer.txt && echo 1 > /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt\n",
    )
    .unwrap();
    std::fs::write(
        task_dir.join("tests/secret_oracle_answers.json"),
        "{\"secret_answer\": 6}\n",
    )
    .unwrap();
    std::fs::write(
        task_dir.join("solution/solve.sh"),
        "#!/bin/bash\necho 6 > /app/answer.txt\n",
    )
    .unwrap();

    let task = load_tb_task(tmp.path(), &task_dir).expect("load synthetic task");

    // Phase 1: Agent provisioning — MUST strictly exclude `tests/` and `solution/`!
    let session_root = tmp.path().join("session_zero_leak");
    let staged = stage_agent_workspace(&task, &session_root, true).expect("stage agent workspace");

    assert!(staged.task_env_dir.join("Dockerfile").is_file());
    assert!(staged.task_env_dir.join("input.csv").is_file());

    // Recursively walk EVERY file in `session_root` and verify ZERO leakage of tests or solution
    fn collect_all_paths(dir: &std::path::Path, acc: &mut Vec<std::path::PathBuf>) {
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                let p = e.path();
                acc.push(p.clone());
                if p.is_dir() {
                    collect_all_paths(&p, acc);
                }
            }
        }
    }
    let mut staged_paths = Vec::new();
    collect_all_paths(&session_root, &mut staged_paths);
    for p in &staged_paths {
        let s = p.to_string_lossy();
        assert!(
            !s.contains("test.sh")
                && !s.contains("secret_oracle_answers")
                && !s.contains("solve.sh"),
            "ZERO-LEAKAGE VIOLATION: found forbidden file in agent session: {s}"
        );
    }

    // Verify `hanzo-vm run` mounts ONLY `ipc` and `task_env`, NEVER `task_dir` or `tests`
    let vm_cfg = HanzoVmConfig {
        hanzo_vm_bin: std::path::PathBuf::from("/usr/local/bin/hanzo-vm"),
        checkpoint: Some("tbench-science".to_string()),
        cpus: 4,
        memory_mb: 8192,
        disk_mb: 12288,
        allow_net: false,
        build_timeout_secs: 600,
    };
    let argv = build_hanzo_vm_run_args(&staged, &vm_cfg);
    let joined = argv.join(" ");
    assert!(joined.contains("--from tbench-science"));
    assert!(joined.contains("--cpus 4"));
    assert!(joined.contains("--memory 8192"));
    assert!(joined.contains("--disk-size 12288"));
    assert!(joined.contains(":/mnt/ipc:rw"));
    assert!(joined.contains(":/mnt/task_env:ro"));
    assert!(!joined.contains(&task.tests_dir.display().to_string()));
    assert!(!joined.contains(&task.task_dir.join("solution").display().to_string()));

    // Phase 2: Post-commit grading — ONLY NOW is `tests/` staged into `ipc/stage/tests_<nonce>`
    let grade_stage =
        stage_verifier_tests(&task, &staged.ipc_dir, "post_commit_1").expect("stage tests");
    assert!(grade_stage.join("test.sh").is_file());
    assert!(grade_stage.join("secret_oracle_answers.json").is_file());
}

#[test]
fn tb_agent_action_extraction_truncation_and_verifier_reward_parsing() {
    use crate::bench_suite::tb::{
        extract_agent_action, parse_verifier_reward, truncate_command_output, AgentAction,
    };

    // `<bash>...</bash>` extraction (stripping `<think>...</think>` first!)
    let turn1 = "<think>I should NOT run <bash>rm -rf /</bash> or <done/></think>\nLet's inspect the directory:\n<bash>\nls -la /app\n</bash>";
    assert_eq!(
        extract_agent_action(turn1),
        AgentAction::Bash("ls -la /app".to_string())
    );

    // Fenced ```bash block extraction
    let turn2 = "Running verification:\n```bash\npython3 -c 'print(42)'\n```";
    assert_eq!(
        extract_agent_action(turn2),
        AgentAction::Bash("python3 -c 'print(42)'".to_string())
    );

    // Pure `<done/>` termination
    assert_eq!(
        extract_agent_action("All files written and verified.\n<done/>"),
        AgentAction::Done
    );

    // Combined `<bash>` + `<done/>` ALWAYS executes bash and continues so model sees output first
    assert_eq!(
        extract_agent_action("<bash>echo ok > /app/out.txt</bash>\n<done/>"),
        AgentAction::Bash("echo ok > /app/out.txt".to_string())
    );

    // No action
    assert_eq!(
        extract_agent_action("I am thinking about what to do next."),
        AgentAction::NoAction
    );

    // UTF-8 safe head+tail truncation
    let huge = format!("{}{}", "α".repeat(400), "β".repeat(400));
    let trunc = truncate_command_output(&huge, 200);
    assert!(trunc.contains("[truncated"));
    assert!(trunc.starts_with("ααα"));
    assert!(trunc.ends_with("βββ"));

    // Verifier reward parsing priority: reward.txt > reward.json > exit_code
    let r1 = parse_verifier_reward(Some("1\n"), None, 1);
    assert!(r1.passed);
    assert!((r1.score - 1.0).abs() < 1e-9);
    assert_eq!(r1.source, "reward.txt");

    // Critical TB-Science case: `python3 /tests/test_outputs.py || echo 0 > /logs/verifier/reward.txt`
    // exits with rc=0, yet reward.txt is `0`!
    let r_trap = parse_verifier_reward(Some("0\n"), None, 0);
    assert!(!r_trap.passed);
    assert!((r_trap.score - 0.0).abs() < 1e-9);
    assert_eq!(r_trap.source, "reward.txt");

    // Partial float reward in reward.txt
    let r_part = parse_verifier_reward(Some("0.75\n"), None, 0);
    assert!(!r_part.passed);
    assert!((r_part.score - 0.75).abs() < 1e-9);

    // reward.json fallback
    let r_json = parse_verifier_reward(None, Some(r#"{"reward": 1.0}"#), 1);
    assert!(r_json.passed);
    assert_eq!(r_json.source, "reward.json");

    let r_json_nested = parse_verifier_reward(None, Some(r#"{"rewards": {"reward": 0}}"#), 0);
    assert!(!r_json_nested.passed);
    assert_eq!(r_json_nested.source, "reward.json");

    // Exit code fallback when neither reward file exists
    let r_ec_ok = parse_verifier_reward(None, None, 0);
    assert!(r_ec_ok.passed);
    assert_eq!(r_ec_ok.source, "exit_code");

    let r_ec_fail = parse_verifier_reward(None, None, 2);
    assert!(!r_ec_fail.passed);
    assert_eq!(r_ec_fail.source, "exit_code");
}

#[cfg(unix)]
#[test]
fn tb_process_group_reap_kills_entire_pgroup() {
    use crate::bench_suite::tb::{process_group_alive, reap_process_group_sync};
    use std::os::unix::process::CommandExt;

    let mut cmd = crate::exe::command("/bin/sleep");
    cmd.arg("60").process_group(0);
    let mut child = cmd.spawn().expect("spawn sleep in own process group");
    let pgid = child.id();

    assert!(process_group_alive(pgid));
    reap_process_group_sync(pgid, 300);
    let _ = child.wait();
    assert!(
        !process_group_alive(pgid),
        "process group {pgid} must be completely reaped with 0 orphans"
    );
}

#[tokio::test]
async fn tb_dry_run_real_local_tb_science_and_tb41_tasks() {
    use crate::bench_suite::tb::{
        discover_tb_tasks, resolve_default_tasks_dir, run_tb_bench_cli, select_tb_tasks,
        TbBenchArgs, TbSlice, TbSuite, TbToolMode, TBSCI_CORE20_RELPATHS, TBSCI_SMOKE5_RELPATHS,
    };

    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Validate real local Terminal-Bench Science v0.1 (70 tasks + exact core20) if present
    if let Ok(sci_dir) = resolve_default_tasks_dir(TbSuite::Science) {
        let (_root, all_sci) =
            discover_tb_tasks(&sci_dir).expect("all TB-Science tasks must parse with 0 errors");
        assert_eq!(all_sci.len(), 70, "expected all 70 TB-Science v0.1 tasks");

        let core20 = select_tb_tasks(&all_sci, TbSuite::Science, TbSlice::Core20, &[], None);
        assert_eq!(core20.len(), 20);
        let core20_rels: Vec<&str> = core20.iter().map(|t| t.relpath.as_str()).collect();
        assert_eq!(core20_rels, TBSCI_CORE20_RELPATHS);

        let smoke5 = select_tb_tasks(&all_sci, TbSuite::Science, TbSlice::Smoke5, &[], None);
        assert_eq!(smoke5.len(), 5);
        let smoke5_rels: Vec<&str> = smoke5.iter().map(|t| t.relpath.as_str()).collect();
        assert_eq!(smoke5_rels, TBSCI_SMOKE5_RELPATHS);

        let out_jsonl = tmp.path().join("tb_sci_dry.jsonl");
        let summary_json = tmp.path().join("tb_sci_summary.json");
        let args = TbBenchArgs {
            suite: TbSuite::Science,
            tasks_dir: Some(sci_dir),
            slice: TbSlice::Core20,
            only_tasks: Vec::new(),
            limit: None,
            out_jsonl: Some(out_jsonl.clone()),
            resume_jsonl: None,
            summary_json: Some(summary_json.clone()),
            baseline_jsonl: None,
            base_url: "http://127.0.0.1:1".to_string(), // proves 0 LLM calls!
            model: "dry-run".to_string(),
            api_key: String::new(),
            effort: "high".to_string(),
            max_tokens: 8192,
            temperature: 0.2,
            top_p: 0.95,
            timeout_secs: 60,
            max_turns: 25,
            task_timeout_secs: 900,
            cmd_timeout_secs: 120,
            verifier_timeout_secs: 0,
            build_timeout_secs: 0,
            checkpoint: "tbench-science".to_string(),
            hanzo_vm_bin: None,
            cpus: 4,
            memory_mb: 8192,
            disk_mb: 12288,
            allow_net: false,
            concurrency: 1,
            max_output_chars: 16_000,
            tool_mode: TbToolMode::Native,
            trace_dir: None,
            dry_run: true,
        };
        run_tb_bench_cli(&args).await.expect("TB-Science dry-run");
        let lines: Vec<String> = std::fs::read_to_string(&out_jsonl)
            .unwrap()
            .lines()
            .map(ToOwned::to_owned)
            .collect();
        assert_eq!(lines.len(), 20);
        let summary: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&summary_json).unwrap()).unwrap();
        assert_eq!(summary["total_tasks"].as_u64(), Some(20));
        assert_eq!(summary["error_count"].as_u64(), Some(0));
        assert_eq!(summary["total_api_calls"].as_u64(), Some(0));
    }

    // 2. Validate real local Terminal-Bench 4.1 (66 tasks + core20) if present
    if let Ok(tb41_dir) = resolve_default_tasks_dir(TbSuite::Tb41) {
        let (_root, all_41) =
            discover_tb_tasks(&tb41_dir).expect("all TB-4.1 tasks must parse with 0 errors");
        assert_eq!(all_41.len(), 66, "expected all 66 TB-4.1 tasks");

        let core20 = select_tb_tasks(&all_41, TbSuite::Tb41, TbSlice::Core20, &[], None);
        assert_eq!(core20.len(), 20);

        let out_jsonl = tmp.path().join("tb41_dry.jsonl");
        let summary_json = tmp.path().join("tb41_summary.json");
        let args = TbBenchArgs {
            suite: TbSuite::Tb41,
            tasks_dir: Some(tb41_dir),
            slice: TbSlice::All,
            only_tasks: Vec::new(),
            limit: None,
            out_jsonl: Some(out_jsonl.clone()),
            resume_jsonl: None,
            summary_json: Some(summary_json.clone()),
            baseline_jsonl: None,
            base_url: "http://127.0.0.1:1".to_string(),
            model: "dry-run".to_string(),
            api_key: String::new(),
            effort: "high".to_string(),
            max_tokens: 8192,
            temperature: 0.2,
            top_p: 0.95,
            timeout_secs: 60,
            max_turns: 25,
            task_timeout_secs: 900,
            cmd_timeout_secs: 120,
            verifier_timeout_secs: 0,
            build_timeout_secs: 0,
            checkpoint: "tbench-science".to_string(),
            hanzo_vm_bin: None,
            cpus: 4,
            memory_mb: 8192,
            disk_mb: 12288,
            allow_net: false,
            concurrency: 1,
            max_output_chars: 16_000,
            tool_mode: TbToolMode::Native,
            trace_dir: None,
            dry_run: true,
        };
        run_tb_bench_cli(&args).await.expect("TB-4.1 dry-run");
        let lines: Vec<String> = std::fs::read_to_string(&out_jsonl)
            .unwrap()
            .lines()
            .map(ToOwned::to_owned)
            .collect();
        assert_eq!(lines.len(), 66);
        let summary: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&summary_json).unwrap()).unwrap();
        assert_eq!(summary["total_tasks"].as_u64(), Some(66));
        assert_eq!(summary["error_count"].as_u64(), Some(0));
        assert_eq!(summary["total_api_calls"].as_u64(), Some(0));
    }
}

/// Live CPU-only `hanzo-vm` cold-boot smoke check using `--from tbench-science`.
/// Run explicitly with:
/// `cargo test --lib bench_suite::tests::tb_hanzo_vm_cold_boot_smoke_and_zero_orphan_cleanup -- --ignored --nocapture`
#[tokio::test]
#[ignore]
async fn tb_hanzo_vm_cold_boot_smoke_and_zero_orphan_cleanup() {
    use crate::bench_suite::tb::{
        grade_task_in_vm, load_tb_task, process_group_alive, resolve_hanzo_vm_bin, HanzoVmConfig,
        HanzoVmSession,
    };

    let vm_bin = resolve_hanzo_vm_bin(None).expect("hanzo-vm binary must be installed");
    let tmp = tempfile::tempdir().expect("tempdir");
    let task_dir = tmp.path().join("smoke-tbench-science");
    std::fs::create_dir_all(task_dir.join("environment")).unwrap();
    std::fs::create_dir_all(task_dir.join("tests")).unwrap();

    std::fs::write(
        task_dir.join("instruction.md"),
        "Write OK_42 to /app/result.txt.\n",
    )
    .unwrap();
    std::fs::write(
        task_dir.join("task.toml"),
        "[task]\nname = \"smoke-tbench-science\"\n[environment]\ncpus = 2\nmemory_mb = 4096\nstorage_mb = 12288\ngpus = 0\n[verifier]\ntimeout_sec = 60.0\n",
    )
    .unwrap();
    std::fs::write(
        task_dir.join("environment/Dockerfile"),
        "FROM debian:13-slim\nWORKDIR /app\nENV SMOKE_TAG=pure_rust_tb\nCOPY seed.txt /app/seed.txt\nRUN pip install numpy==1.26.4\n",
    )
    .unwrap();
    std::fs::write(task_dir.join("environment/seed.txt"), "SEED_OK\n").unwrap();
    std::fs::write(
        task_dir.join("tests/test.sh"),
        "#!/bin/bash\nset -uo pipefail\nmkdir -p /logs/verifier\nif grep -qx 'OK_42' /app/result.txt; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi\n",
    )
    .unwrap();

    let task = load_tb_task(tmp.path(), &task_dir).expect("load smoke task");
    assert_eq!(
        task.parsed_dockerfile.selected_py_venv.as_deref(),
        Some("/opt/py311")
    );

    let cfg = HanzoVmConfig {
        hanzo_vm_bin: vm_bin,
        checkpoint: Some("tbench-science".to_string()),
        cpus: 2,
        memory_mb: 4096,
        disk_mb: 12288,
        allow_net: false,
        build_timeout_secs: 180,
    };

    let mut vm = HanzoVmSession::start_for_task(&task, &cfg)
        .await
        .expect("hanzo-vm cold boot with --from tbench-science");
    let pgid = vm.pgid().expect("vm must have Unix process group id");
    println!(
        "[smoke] booted hanzo-vm (--from tbench-science) pgid={pgid} boot_ms={} cwd={}",
        vm.boot_ms(),
        vm.default_cwd()
    );

    // 1. Verify strict zero-leakage INSIDE the live guest VM before grading: `/tests` MUST be empty!
    let leak_check = vm
        .exec(
            "echo \"HOME=$HOME PWD=$(pwd) TAG=$SMOKE_TAG SEED=$(cat /app/seed.txt) TESTS=$(ls -A /tests | wc -l) PY=$(which python3)\"",
            None,
            30,
        )
        .await
        .expect("exec inside VM");
    println!("[smoke] agent probe stdout: {}", leak_check.stdout.trim());
    assert_eq!(leak_check.exit_code, 0, "stderr={}", leak_check.stderr);
    assert!(leak_check.stdout.contains("HOME=/root"));
    assert!(leak_check.stdout.contains("PWD=/app"));
    assert!(leak_check.stdout.contains("TAG=pure_rust_tb"));
    assert!(leak_check.stdout.contains("SEED=SEED_OK"));
    assert!(
        leak_check.stdout.contains("TESTS=0"),
        "ZERO-LEAKAGE VIOLATION: /tests was not empty during agent phase: {}",
        leak_check.stdout
    );

    // 2. Agent produces deliverable inside VM
    let write_res = vm
        .exec("echo OK_42 > /app/result.txt", None, 30)
        .await
        .expect("write deliverable");
    assert_eq!(write_res.exit_code, 0);

    // 3. Post-commit grading injects `/tests` and executes `/tests/test.sh`
    let (verdict, ver_ms) = grade_task_in_vm(&mut vm, &task, 60)
        .await
        .expect("post-commit grade_task_in_vm");
    println!("[smoke] verdict={verdict:?} verifier_ms={ver_ms}");
    assert!(verdict.passed);
    assert!((verdict.score - 1.0).abs() < 1e-9);
    assert_eq!(verdict.source, "reward.txt");

    // 4. Deterministic process-group teardown: 0 orphan VMs!
    vm.stop().await;
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    assert!(
        !process_group_alive(pgid),
        "hanzo-vm process group {pgid} must be completely reaped (0 orphans!)"
    );
}

// ===========================================================================
// QA Max-Score Upgrade Tests (`--verify-code`, `--passes`, `xhigh`/60k, Live JoinSet Flush)
// ===========================================================================

/// Read a full HTTP/1.1 request (headers + Content-Length body) from a mock TCP socket.
async fn read_full_http_request(sock: &mut tokio::net::TcpStream) -> String {
    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut content_len: usize = 0;

    while let Ok(n) = sock.read(&mut buf).await {
        if n == 0 {
            break;
        }
        raw.extend_from_slice(&buf[..n]);
        if header_end.is_none() {
            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = Some(pos + 4);
                let hdr_str = String::from_utf8_lossy(&raw[..pos]);
                for line in hdr_str.lines() {
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse::<usize>().unwrap_or(0);
                        }
                    }
                }
            }
        }
        if let Some(hend) = header_end {
            if raw.len() >= hend + content_len {
                break;
            }
        }
    }
    String::from_utf8_lossy(&raw).to_string()
}

fn extract_http_json_body(raw_http: &str) -> Value {
    let body = raw_http
        .split_once("\r\n\r\n")
        .map(|(_, b)| b)
        .unwrap_or(raw_http);
    serde_json::from_str(body).unwrap_or(Value::Null)
}

#[tokio::test]
async fn qa_wire_serialization_passes_xhigh_max_tokens_and_sandbox_bounds() {
    use crate::bench_suite::qa::{
        build_chat_request_json, execute_verification_python_sandbox, extract_verification_python,
        is_gpqa_calculation_question, should_run_verify_code, ChatMessage, ChatRequestParams,
        QaSuite, VERIFY_CODE_MAX_OUTPUT_CHARS,
    };
    use crate::bench_suite::{BenchCli, BenchSubcommand};
    use clap::Parser;
    use std::time::Duration;

    // 1. Wire JSON serialization: --passes 3, --effort xhigh, --max-tokens 56000
    let params = ChatRequestParams {
        model: "zen-7-35b-a3b".to_string(),
        messages: vec![
            ChatMessage::system("sys"),
            ChatMessage::user("Solve it."),
        ],
        max_tokens: 56_000,
        temperature: 0.6,
        top_p: 0.95,
        effort: Some("xhigh".to_string()),
        passes: Some(3),
        seed: Some(42),
        enable_thinking: true,
        tools: None,
        timeout: Duration::from_secs(14_400),
    };
    let wire = build_chat_request_json(&params);
    assert_eq!(wire["passes"], json!(3));
    assert_eq!(wire["reasoning_effort"], json!("xhigh"));
    assert_eq!(wire["max_tokens"], json!(56_000));
    assert_eq!(wire["stream"], json!(true));
    assert_eq!(wire["enable_thinking"], json!(true));

    // passes == 1 or None must NOT emit `passes`
    let mut single_pass = params.clone();
    single_pass.passes = Some(1);
    assert!(build_chat_request_json(&single_pass).get("passes").is_none());
    single_pass.passes = None;
    assert!(build_chat_request_json(&single_pass).get("passes").is_none());

    // 2. CLI parsing supports --passes 3, --effort xhigh, --max-tokens 60000, --timeout-secs 14400, --verify-code
    let cli = BenchCli::try_parse_from([
        "gen bench",
        "qa",
        "--suite",
        "aime2025",
        "--dataset",
        "aime.jsonl",
        "--out-jsonl",
        "out.jsonl",
        "--effort",
        "xhigh",
        "--passes",
        "3",
        "--max-tokens",
        "60000",
        "--timeout-secs",
        "14400",
        "--verify-code",
    ])
    .expect("CLI parse must succeed");
    let BenchSubcommand::Qa(qa_args) = cli.command else {
        panic!("expected Qa subcommand");
    };
    assert_eq!(qa_args.effort, "xhigh");
    assert_eq!(qa_args.passes, 3);
    assert_eq!(qa_args.max_tokens, 60_000);
    assert_eq!(qa_args.timeout_secs, 14_400);
    assert!(qa_args.verify_code);

    // 3. Verify-code trigger policy (blind!)
    assert!(should_run_verify_code(
        true,
        QaSuite::Aime2025,
        "Find N.",
        1,
        &[Some("63".into())],
        false
    ));
    assert!(!should_run_verify_code(
        false,
        QaSuite::Aime2025,
        "Find N.",
        1,
        &[Some("63".into())],
        false
    ));
    // Unanimous k=3 skips verification
    assert!(!should_run_verify_code(
        true,
        QaSuite::Aime2025,
        "Find N.",
        3,
        &[Some("60".into()), Some("60".into()), Some("60".into())],
        false
    ));
    // Disagreement in k=3 triggers verification
    assert!(should_run_verify_code(
        true,
        QaSuite::Aime2025,
        "Find N.",
        3,
        &[Some("63".into()), Some("60".into()), Some("63".into())],
        false
    ));
    assert!(is_gpqa_calculation_question(
        "Calculate the energy gap for a particle of mass 1.5e-27 kg at 300 K in eV."
    ));
    assert!(!is_gpqa_calculation_question(
        "Which biologist proposed the endosymbiotic theory of mitochondria?"
    ));

    // 4. Python extraction strips <think> and picks last python block
    let extracted = extract_verification_python(
        "<think>```python\nprint(999)\n```</think>\nHere is the script:\n```python\nprint(60)\n```",
    )
    .expect("extract python");
    assert_eq!(extracted, "print(60)");

    // 5. Sandbox execution: clean env, exact output, stdout cap (4096), and killpg timeout
    let ok_res = execute_verification_python_sandbox(
        "import os, math\nassert 'OPENAI_API_KEY' not in os.environ\nprint(math.factorial(5) // 2)",
        Duration::from_secs(5),
    )
    .await;
    assert!(ok_res.exit_ok, "stderr={}", ok_res.stderr);
    assert!(!ok_res.timed_out);
    assert_eq!(ok_res.stdout.trim(), "60");

    let cap_res = execute_verification_python_sandbox(
        "print('A' * 12000)",
        Duration::from_secs(5),
    )
    .await;
    assert!(cap_res.exit_ok);
    assert!(
        cap_res.stdout.chars().count() <= VERIFY_CODE_MAX_OUTPUT_CHARS,
        "stdout exceeded cap: {} chars",
        cap_res.stdout.chars().count()
    );

    let tle_res = execute_verification_python_sandbox(
        "import time\ntime.sleep(30)",
        Duration::from_millis(250),
    )
    .await;
    assert!(tle_res.timed_out);
    assert!(!tle_res.exit_ok);
    assert!(tle_res.wall_ms < 4_000, "wall_ms={}", tle_res.wall_ms);
}

#[tokio::test]
async fn qa_blind_verify_code_flips_wrong_branch_via_sandbox_zero_gold_leak() {
    use crate::bench_suite::qa::{
        run_qa_bench_cli, QaBenchArgs, QaBenchRecord, QaBenchSummary, QaSuite,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::sync::Mutex;

    // Spin up an in-process mock SSE server (ZERO GPU / external LLM calls)
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let req_idx = Arc::new(AtomicUsize::new(0));
    let req_idx_srv = req_idx.clone();
    let captured_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_srv = captured_bodies.clone();

    let server = tokio::spawn(async move {
        // Expect 6 total requests across 2 items:
        // Item 1 (AIME2025-I-14, k=1, --verify-code):
        //   req 0: Branch 1 -> wrong arithmetic \boxed{63} (finish_reason = "length" to also test truncation!)
        //   req 1: Verification script -> Python script computing exact 12 * 5 = 60
        //   req 2: Final adjudication -> sees sandbox stdout VERIFIED_ANSWER: 60 -> flips to \boxed{60}
        // Item 2 (AIME2025-I-15, k=2, --verify-code):
        //   req 3: Branch 1 -> \boxed{735}
        //   req 4: Branch 2 -> \boxed{735} (unanimous -> skips code verification!)
        for _ in 0..5 {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let idx = req_idx_srv.fetch_add(1, Ordering::SeqCst);
            let raw_req = read_full_http_request(&mut sock).await;
            let body = extract_http_json_body(&raw_req);
            captured_srv.lock().await.push(body);

            let (content, finish_reason) = match idx {
                0 => (
                    "Working through the geometry, I estimate \\boxed{63}.".to_string(),
                    "length",
                ),
                1 => (
                    "Let's verify independently in Python:\n```python\nfrom fractions import Fraction\nans = int(Fraction(12 * 5, 1))\nprint(f'VERIFIED_ANSWER: {ans}')\n```".to_string(),
                    "stop",
                ),
                2 => (
                    "The sandboxed script independently computed 60 and disproved candidate 63. Final answer: \\boxed{60}.".to_string(),
                    "stop",
                ),
                _ => ("Verified \\boxed{735}.".to_string(), "stop"),
            };

            let chunk1 = json!({
                "choices": [{"delta": {"reasoning_content": "checking"}, "finish_reason": null}]
            });
            let chunk2 = json!({
                "choices": [{"delta": {"content": content}, "finish_reason": finish_reason}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40, "completion_tokens_details": {"reasoning_tokens": 10}}
            });
            let sse = format!("data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n");
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse.len(),
                sse
            );
            let _ = sock.write_all(resp.as_bytes()).await;
            let _ = sock.shutdown().await;
        }
    });

    let dir = tempfile::tempdir().unwrap();

    // Item 1: k=1 with --verify-code, --passes 3, --effort xhigh, --max-tokens 56000
    // Note: gold=60 NEVER appears in the question text!
    let ds1 = dir.path().join("aime_i14.jsonl");
    std::fs::write(
        &ds1,
        "{\"id\":\"AIME2025-I-14\",\"part\":\"AIME2025-I\",\"question\":\"Compute the exact integer value of twelve times five.\",\"answer\":60}\n",
    )
    .unwrap();
    let out1 = dir.path().join("aime_i14_out.jsonl");
    let sum1 = dir.path().join("aime_i14_sum.json");

    run_qa_bench_cli(&QaBenchArgs {
        suite: QaSuite::Aime2025,
        dataset: ds1,
        out_jsonl: out1.clone(),
        resume_jsonl: None,
        summary_json: Some(sum1.clone()),
        baseline_jsonl: None,
        base_url: format!("http://{addr}"),
        model: "mock-zen7-xhigh".to_string(),
        api_key: String::new(),
        effort: "xhigh".to_string(),
        max_tokens: 56_000,
        temperature: 0.6,
        top_p: 0.95,
        passes: 3,
        seed: 42,
        majority_k: 1,
        shuffle_choices: false,
        text_only: true,
        verify_code: true,
        timeout_secs: 14_400,
        max_concurrency: 1,
        max_retries: 0,
        only_ids: None,
        limit: 0,
        dry_run: false,
        json: false,
    })
    .await
    .unwrap();

    let rec1_line = std::fs::read_to_string(&out1).unwrap();
    let rec1: QaBenchRecord = serde_json::from_str(rec1_line.trim()).unwrap();
    assert_eq!(rec1.pred.as_deref(), Some("60"));
    assert!(rec1.passed, "adjudication should flip 63 -> 60 and pass");
    assert_eq!(rec1.votes, vec![Some("63".to_string())]);
    assert!(rec1.truncated, "branch 1 hit finish_reason=length");
    assert_eq!(rec1.branch_truncated, vec![true]);
    assert!(rec1.verify_code_ran);
    assert!(rec1.verify_code_exit_ok);
    assert!(rec1.verify_code_flipped);
    assert!(
        rec1.verify_code_stdout_preview
            .as_deref()
            .unwrap_or("")
            .contains("VERIFIED_ANSWER: 60"),
        "preview={:?}",
        rec1.verify_code_stdout_preview
    );
    assert_eq!(rec1.api_calls, 3);

    let s1: QaBenchSummary =
        serde_json::from_str(&std::fs::read_to_string(&sum1).unwrap()).unwrap();
    assert_eq!(s1.passed, 1);
    assert_eq!(s1.passes, 3);
    assert!(s1.verify_code);
    assert_eq!(s1.truncated_count, 1);
    assert_eq!(s1.verify_code_ran_count, 1);
    assert_eq!(s1.verify_code_flipped_count, 1);

    // Item 2: k=2 unanimous -> MUST skip blind verification (only 2 API calls)
    let ds2 = dir.path().join("aime_i15.jsonl");
    std::fs::write(
        &ds2,
        "{\"id\":\"AIME2025-I-15\",\"part\":\"AIME2025-I\",\"question\":\"Find the integer product.\",\"answer\":735}\n",
    )
    .unwrap();
    let out2 = dir.path().join("aime_i15_out.jsonl");
    run_qa_bench_cli(&QaBenchArgs {
        suite: QaSuite::Aime2025,
        dataset: ds2,
        out_jsonl: out2.clone(),
        resume_jsonl: None,
        summary_json: None,
        baseline_jsonl: None,
        base_url: format!("http://{addr}"),
        model: "mock-zen7-xhigh".to_string(),
        api_key: String::new(),
        effort: "xhigh".to_string(),
        max_tokens: 56_000,
        temperature: 0.6,
        top_p: 0.95,
        passes: 3,
        seed: 42,
        majority_k: 2,
        shuffle_choices: false,
        text_only: true,
        verify_code: true,
        timeout_secs: 60,
        max_concurrency: 1,
        max_retries: 0,
        only_ids: None,
        limit: 0,
        dry_run: false,
        json: false,
    })
    .await
    .unwrap();

    server.await.unwrap();

    let rec2: QaBenchRecord =
        serde_json::from_str(std::fs::read_to_string(&out2).unwrap().trim()).unwrap();
    assert!(rec2.passed);
    assert_eq!(rec2.api_calls, 2);
    assert!(!rec2.verify_code_ran, "unanimous k=2 should skip verify_code");
    assert!(!rec2.verify_code_flipped);
    assert!(!rec2.truncated);
    assert_eq!(rec2.branch_truncated, vec![false, false]);

    // Verify wire payloads & STRICT ZERO GOLD LEAKAGE across all 3 turns of Item 1!
    let bodies = captured_bodies.lock().await;
    assert_eq!(bodies.len(), 5);
    for b in bodies.iter().take(3) {
        assert_eq!(b["passes"], json!(3));
        assert_eq!(b["reasoning_effort"], json!("xhigh"));
        assert_eq!(b["max_tokens"], json!(56_000));
    }
    // Turn 0 (initial branch) and Turn 1 (script prompt) messages MUST NEVER contain gold "60"!
    let turn0_msgs = bodies[0]["messages"].to_string();
    let turn1_msgs = bodies[1]["messages"].to_string();
    let turn2_msgs = bodies[2]["messages"].to_string();
    assert!(!turn0_msgs.contains("60"), "gold leaked into turn 0 messages: {turn0_msgs}");
    assert!(!turn1_msgs.contains("60"), "gold leaked into turn 1 messages: {turn1_msgs}");
    assert!(turn1_msgs.contains("63"), "turn 1 must include candidate 63");
    // Turn 2 (adjudication) receives "VERIFIED_ANSWER: 60" ONLY from actual sandbox stdout!
    assert!(
        turn2_msgs.contains("VERIFIED_ANSWER: 60"),
        "turn 2 must receive real sandbox stdout: {turn2_msgs}"
    );
}

#[tokio::test]
async fn qa_incremental_joinset_flush_streams_jsonl_live_under_concurrency() {
    use crate::bench_suite::qa::{run_qa_bench_cli, QaBenchArgs, QaBenchSummary, QaSuite};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    let dir = tempfile::tempdir().unwrap();
    let ds = dir.path().join("aime_conc.jsonl");
    std::fs::write(
        &ds,
        concat!(
            "{\"id\":\"Q1\",\"part\":\"AIME2025-I\",\"question\":\"MARKER_Q1 compute 10\",\"answer\":10}\n",
            "{\"id\":\"Q2\",\"part\":\"AIME2025-I\",\"question\":\"MARKER_Q2 compute 20\",\"answer\":20}\n",
            "{\"id\":\"Q3\",\"part\":\"AIME2025-I\",\"question\":\"MARKER_Q3 compute 30\",\"answer\":30}\n",
            "{\"id\":\"Q4\",\"part\":\"AIME2025-I\",\"question\":\"MARKER_Q4 compute 40\",\"answer\":40}\n"
        ),
    )
    .unwrap();
    let out = dir.path().join("aime_conc_out.jsonl");
    let sum = dir.path().join("aime_conc_sum.json");

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let saw_q1_flushed_live = Arc::new(AtomicBool::new(false));
    let saw_flag = saw_q1_flushed_live.clone();
    let out_watch = out.clone();

    // Concurrent mock SSE server:
    // - Q1 returns immediately.
    // - Q2 and Q3 wait until Q1 is ACTUALLY flushed to `out_jsonl` on disk before replying.
    //   With `--max-concurrency 2` and 4 items, Q1 + Q2 start first; Q1 finishes and MUST flush
    //   live inside `while join_set.len() >= conc` BEFORE Q3/Q4 complete (otherwise Q2 + Q3 would
    //   never observe Q1 on disk!).
    let server = tokio::spawn(async move {
        let mut handles = Vec::new();
        for _ in 0..4 {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let out_p = out_watch.clone();
            let flag = saw_flag.clone();
            handles.push(tokio::spawn(async move {
                let raw_req = read_full_http_request(&mut sock).await;
                let ans = if raw_req.contains("MARKER_Q1") {
                    "10"
                } else if raw_req.contains("MARKER_Q2") {
                    // Wait until Q1 is flushed live to disk while Q2 is still in flight!
                    for _ in 0..200 {
                        if let Ok(content) = std::fs::read_to_string(&out_p) {
                            if content.contains("\"id\":\"Q1\"") {
                                flag.store(true, Ordering::SeqCst);
                                break;
                            }
                        }
                        tokio::time::sleep(Duration::from_millis(15)).await;
                    }
                    "20"
                } else if raw_req.contains("MARKER_Q3") {
                    for _ in 0..200 {
                        if let Ok(content) = std::fs::read_to_string(&out_p) {
                            if content.contains("\"id\":\"Q1\"") {
                                flag.store(true, Ordering::SeqCst);
                                break;
                            }
                        }
                        tokio::time::sleep(Duration::from_millis(15)).await;
                    }
                    "30"
                } else {
                    "40"
                };

                let chunk = json!({
                    "choices": [{"delta": {"content": format!("\\boxed{{{ans}}}")}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10}
                });
                let sse = format!("data: {chunk}\n\ndata: [DONE]\n\n");
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    sse.len(),
                    sse
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            }));
        }
        for h in handles {
            let _ = h.await;
        }
    });

    run_qa_bench_cli(&QaBenchArgs {
        suite: QaSuite::Aime2025,
        dataset: ds,
        out_jsonl: out.clone(),
        resume_jsonl: None,
        summary_json: Some(sum.clone()),
        baseline_jsonl: None,
        base_url: format!("http://{addr}"),
        model: "mock-zen7".to_string(),
        api_key: String::new(),
        effort: "xhigh".to_string(),
        max_tokens: 1024,
        temperature: 0.6,
        top_p: 0.95,
        passes: 1,
        seed: 42,
        majority_k: 1,
        shuffle_choices: false,
        text_only: true,
        verify_code: false,
        timeout_secs: 15,
        max_concurrency: 2,
        max_retries: 0,
        only_ids: None,
        limit: 0,
        dry_run: false,
        json: false,
    })
    .await
    .unwrap();

    server.await.unwrap();

    assert!(
        saw_q1_flushed_live.load(Ordering::SeqCst),
        "Q1 MUST be flushed live to --out-jsonl while Q2/Q3 are still in flight under --max-concurrency 2"
    );
    let lines: Vec<String> = std::fs::read_to_string(&out)
        .unwrap()
        .lines()
        .map(ToOwned::to_owned)
        .collect();
    assert_eq!(lines.len(), 4);
    let summary: QaBenchSummary =
        serde_json::from_str(&std::fs::read_to_string(&sum).unwrap()).unwrap();
    assert_eq!(summary.passed, 4);
    assert_eq!(summary.total_questions, 4);
}

#[test]
fn hle_diamond_extraction_normalization_and_grading() {
    use crate::bench_suite::qa::{
        extract_hle_choice_letter, extract_hle_exact_answer, grade_hle_answer,
        normalize_hle_exact_answer, parse_hle_numeric, QaSuite,
    };

    // Default max tokens by effort
    assert_eq!(QaSuite::HleDiamond.default_max_tokens(), 32_768);
    assert_eq!(
        QaSuite::HleDiamond.default_max_tokens_for_effort("high"),
        32_768
    );
    assert_eq!(
        QaSuite::HleDiamond.default_max_tokens_for_effort("xhigh"),
        49_152
    );

    // multipleChoice extraction supports A..Z (e.g. A..L on HLE-Diamond)
    assert_eq!(
        extract_hle_choice_letter("<think>maybe B or J</think>\nFinal: \\boxed{K}").0,
        Some('K')
    );
    assert_eq!(
        extract_hle_choice_letter("Thus \\boxed{\\text{G}}.").0,
        Some('G')
    );
    assert_eq!(
        extract_hle_choice_letter("Eliminating A-G, Answer: H").0,
        Some('H')
    );
    assert_eq!(
        extract_hle_choice_letter("Hence the correct multiplicity is:\n(L)").0,
        Some('L')
    );
    // Must not misread words starting with a letter inside \boxed{...}
    assert_eq!(extract_hle_choice_letter("\\boxed{False}").0, None);

    // exactMatch extraction
    let (ans, method, _) =
        extract_hle_exact_answer("<think>check 1/3</think>\nTherefore \\boxed{\\frac{3}{4}}.");
    assert_eq!(ans.as_deref(), Some("\\frac{3}{4}"));
    assert_eq!(method, "boxed");

    let (ans2, method2, _) =
        extract_hle_exact_answer("After simplifying, the final answer is: 1,250.");
    assert_eq!(ans2.as_deref(), Some("1,250"));
    assert_eq!(method2, "answer_phrase");

    // Normalization & numeric equivalence
    assert_eq!(normalize_hle_exact_answer("$\\infty$."), "\\infty");
    assert_eq!(normalize_hle_exact_answer("∞"), "\\infty");
    assert_eq!(normalize_hle_exact_answer("\"Time to know\""), "time to know");
    assert_eq!(normalize_hle_exact_answer("1,000,000"), "1000000");
    assert_eq!(normalize_hle_exact_answer("(1, 2, 3)"), "(1, 2, 3)");
    assert!((parse_hle_numeric("\\frac{3}{4}").unwrap() - 0.75).abs() < 1e-12);
    assert!((parse_hle_numeric("-\\frac{1}{2}").unwrap() + 0.5).abs() < 1e-12);

    // Grader: exactMatch
    assert!(grade_hle_answer("\\dfrac{3}{4}", "0.75", Some("exactMatch")));
    assert!(grade_hle_answer("1,000", "1000.0", Some("exactMatch")));
    assert!(grade_hle_answer("2 \\pi", "2\\pi", Some("exactMatch")));
    assert!(grade_hle_answer("$\\infty$", "$\\infty$.", Some("exactMatch")));
    assert!(grade_hle_answer("Time To Know", "\"Time to know\"", Some("exactMatch")));
    assert!(!grade_hle_answer("0.74", "0.75", Some("exactMatch")));
    assert!(!grade_hle_answer("50%", "50", Some("exactMatch")));
    assert!(grade_hle_answer("50\\%", "50%", Some("exactMatch")));

    // Grader: multipleChoice
    assert!(grade_hle_answer("k", "K", Some("multipleChoice")));
    assert!(grade_hle_answer("\\text{L}", "L", Some("multipleChoice")));
    assert!(!grade_hle_answer("A", "K", Some("multipleChoice")));
}

#[tokio::test]
async fn hle_diamond_parquet_and_jsonl_loading_text_only_and_dry_run() {
    use crate::bench_suite::qa::{
        load_qa_dataset_with_options, run_qa_bench_cli, QaBenchArgs, QaBenchRecord,
        QaBenchSummary, QaSuite,
    };
    use crate::bench_suite::{BenchCli, BenchSubcommand};
    use arrow_array::{RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use clap::Parser;
    use parquet::arrow::ArrowWriter;
    use parquet::basic::{Compression as ParquetCompression, ZstdLevel};
    use parquet::file::properties::WriterProperties;
    use std::sync::Arc;

    // 1. CLI alias & --text-only flag parsing
    for suite_flag in ["hle-diamond", "hle", "hle_diamond"] {
        let cli = BenchCli::try_parse_from([
            "gen bench",
            "qa",
            "--suite",
            suite_flag,
            "--dataset",
            "hle.parquet",
            "--out-jsonl",
            "out.jsonl",
            "--dry-run",
        ])
        .expect("CLI parse must succeed");
        let BenchSubcommand::Qa(args) = cli.command else {
            panic!("expected Qa subcommand");
        };
        assert_eq!(args.suite, QaSuite::HleDiamond);
        assert!(args.text_only, "text_only must default to true");
    }
    let cli_all = BenchCli::try_parse_from([
        "gen bench",
        "qa",
        "--suite",
        "hle-diamond",
        "--dataset",
        "hle.parquet",
        "--out-jsonl",
        "out.jsonl",
        "--text-only",
        "false",
    ])
    .expect("CLI parse --text-only false must succeed");
    let BenchSubcommand::Qa(args_all) = cli_all.command else {
        panic!("expected Qa subcommand");
    };
    assert!(!args_all.text_only);

    // 2. Write synthetic HLE-Diamond ZSTD Parquet with 3 text-only rows + 1 multimodal row
    let dir = tempfile::tempdir().unwrap();
    let pq_path = dir.path().join("hle_diamond_sample.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("question", DataType::Utf8, false),
        Field::new("image", DataType::Utf8, true),
        Field::new("answer", DataType::Utf8, false),
        Field::new("answer_type", DataType::Utf8, false),
        Field::new("category", DataType::Utf8, false),
        Field::new("raw_subject", DataType::Utf8, false),
        Field::new("partition", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["hle-1", "hle-2", "hle-3", "hle-4"])),
            Arc::new(StringArray::from(vec![
                "Compute the exact value of 3/4.",
                "Pick the right option from A..K:\nA. one\nK. eleven",
                "Look at the attached spectrum image and identify the peak.",
                "Find the trace of the 2x2 identity matrix.",
            ])),
            Arc::new(StringArray::from(vec![
                Some(""),
                None,
                Some("data:image/png;base64,iVBORw0KGgo="),
                Some(""),
            ])),
            Arc::new(StringArray::from(vec!["0.75", "K", "1720 cm^-1", "2"])),
            Arc::new(StringArray::from(vec![
                "exactMatch",
                "multipleChoice",
                "exactMatch",
                "exactMatch",
            ])),
            Arc::new(StringArray::from(vec![
                "Math",
                "Chemistry",
                "Physics",
                "Math",
            ])),
            Arc::new(StringArray::from(vec![
                "Algebra",
                "Spectroscopy",
                "Optics",
                "Linear Algebra",
            ])),
            Arc::new(StringArray::from(vec![
                "reasoning",
                "knowledge",
                "reasoning",
                "reasoning",
            ])),
        ],
    )
    .unwrap();
    let props = WriterProperties::builder()
        .set_compression(ParquetCompression::ZSTD(ZstdLevel::try_new(1).unwrap()))
        .build();
    {
        let f = std::fs::File::create(&pq_path).unwrap();
        let mut writer = ArrowWriter::try_new(f, schema, Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    // text_only = true skips 1 multimodal row
    let loaded_text = load_qa_dataset_with_options(&pq_path, QaSuite::HleDiamond, true).unwrap();
    assert_eq!(loaded_text.total_rows, 4);
    assert_eq!(loaded_text.skipped_multimodal, 1);
    assert_eq!(loaded_text.items.len(), 3);
    assert_eq!(loaded_text.items[0].group, "Math");
    assert_eq!(loaded_text.items[1].answer_type.as_deref(), Some("multipleChoice"));
    assert_eq!(loaded_text.items[1].gold, "K");
    assert_eq!(loaded_text.items[2].raw_subject.as_deref(), Some("Linear Algebra"));
    assert_eq!(loaded_text.items[2].partition.as_deref(), Some("reasoning"));

    // text_only = false keeps all 4 rows
    let loaded_all = load_qa_dataset_with_options(&pq_path, QaSuite::HleDiamond, false).unwrap();
    assert_eq!(loaded_all.items.len(), 4);
    assert_eq!(loaded_all.skipped_multimodal, 0);

    // 3. Dry-run on Parquet (unreachable URL proves ZERO LLM calls)
    let out_jsonl = dir.path().join("hle_dry.jsonl");
    let sum_json = dir.path().join("hle_dry_sum.json");
    run_qa_bench_cli(&QaBenchArgs {
        suite: QaSuite::HleDiamond,
        dataset: pq_path.clone(),
        out_jsonl: out_jsonl.clone(),
        resume_jsonl: None,
        summary_json: Some(sum_json.clone()),
        baseline_jsonl: None,
        base_url: "http://127.0.0.1:1".to_string(),
        model: "dry-hle".to_string(),
        api_key: String::new(),
        effort: "xhigh".to_string(),
        max_tokens: 0,
        temperature: 0.6,
        top_p: 0.95,
        passes: 1,
        seed: 42,
        majority_k: 1,
        shuffle_choices: false,
        text_only: true,
        verify_code: false,
        timeout_secs: 5,
        max_concurrency: 2,
        max_retries: 0,
        only_ids: None,
        limit: 0,
        dry_run: true,
        json: false,
    })
    .await
    .unwrap();

    let summary: QaBenchSummary =
        serde_json::from_str(&std::fs::read_to_string(&sum_json).unwrap()).unwrap();
    assert_eq!(summary.suite, "hle-diamond");
    assert!(summary.dry_run);
    assert!(summary.text_only);
    assert_eq!(summary.skipped_multimodal, 1);
    assert_eq!(summary.total_questions, 3);
    assert_eq!(summary.total_api_calls, 0);
    assert_eq!(summary.max_tokens, 49_152);
    assert_eq!(summary.by_group.len(), 2); // Chemistry (1), Math (2)

    let recs: Vec<QaBenchRecord> = std::fs::read_to_string(&out_jsonl)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(recs.len(), 3);
    assert_eq!(recs[0].answer_type.as_deref(), Some("exactMatch"));
    assert_eq!(recs[1].answer_type.as_deref(), Some("multipleChoice"));

    // 4. JSONL fallback loader also filters multimodal rows cleanly
    let jsonl_path = dir.path().join("hle_sample.jsonl");
    std::fs::write(
        &jsonl_path,
        concat!(
            "{\"id\":\"j1\",\"question\":\"Q1\",\"image\":\"\",\"answer\":\"42\",\"answer_type\":\"exactMatch\",\"category\":\"Math\",\"raw_subject\":\"Number Theory\",\"partition\":\"reasoning\"}\n",
            "{\"id\":\"j2\",\"question\":\"Q2\",\"image\":\"data:image/jpeg;base64,abc\",\"answer\":\"B\",\"answer_type\":\"multipleChoice\",\"category\":\"Physics\",\"raw_subject\":\"Optics\",\"partition\":\"knowledge\"}\n"
        ),
    )
    .unwrap();
    let loaded_jsonl =
        load_qa_dataset_with_options(&jsonl_path, QaSuite::HleDiamond, true).unwrap();
    assert_eq!(loaded_jsonl.total_rows, 2);
    assert_eq!(loaded_jsonl.skipped_multimodal, 1);
    assert_eq!(loaded_jsonl.items.len(), 1);
    assert_eq!(loaded_jsonl.items[0].id, "j1");
}

#[tokio::test]
async fn hle_diamond_mock_sse_grading_and_blind_verify_code_zero_gold_leak() {
    use crate::bench_suite::qa::{
        run_qa_bench_cli, QaBenchArgs, QaBenchRecord, QaBenchSummary, QaSuite,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::sync::Mutex;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let req_idx = Arc::new(AtomicUsize::new(0));
    let req_idx_srv = req_idx.clone();
    let captured: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_srv = captured.clone();

    let server = tokio::spawn(async move {
        // Item 1 (exactMatch math, --verify-code):
        //   req 0: wrong branch \boxed{0.5}
        //   req 1: Python verification script computing Fraction(3, 4)
        //   req 2: adjudication flips to \boxed{\frac{3}{4}} (grades PASS against gold "0.75")
        // Item 2 (multipleChoice non-calc, --verify-code skipped):
        //   req 3: \boxed{K} (grades PASS against gold "K")
        for _ in 0..4 {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let idx = req_idx_srv.fetch_add(1, Ordering::SeqCst);
            let raw_req = read_full_http_request(&mut sock).await;
            let body = extract_http_json_body(&raw_req);
            captured_srv.lock().await.push(body);

            let content = match idx {
                0 => "Initial estimate: \\boxed{0.5}".to_string(),
                1 => "```python\nfrom fractions import Fraction\nprint('VERIFIED_ANSWER:', Fraction(3, 4))\n```".to_string(),
                2 => "The sandbox verified 3/4. Final answer: \\boxed{\\frac{3}{4}}".to_string(),
                _ => "Therefore the exact option is \\boxed{K}.".to_string(),
            };
            let chunk = json!({
                "choices": [{"delta": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20}
            });
            let sse = format!("data: {chunk}\n\ndata: [DONE]\n\n");
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse.len(),
                sse
            );
            let _ = sock.write_all(resp.as_bytes()).await;
            let _ = sock.shutdown().await;
        }
    });

    let dir = tempfile::tempdir().unwrap();
    let ds = dir.path().join("hle_mock.jsonl");
    // Gold "0.75" never appears in item 1's question text!
    std::fs::write(
        &ds,
        concat!(
            "{\"id\":\"hle-ex-1\",\"question\":\"Compute the exact rational value of the fraction 3/4 using exact arithmetic.\",\"image\":\"\",\"answer\":\"0.75\",\"answer_type\":\"exactMatch\",\"category\":\"Math\",\"raw_subject\":\"Arithmetic\",\"partition\":\"reasoning\"}\n",
            "{\"id\":\"hle-mc-2\",\"question\":\"Which Roman numeral letter corresponds to the eleventh option?\\nA. alpha\\nK. kappa\",\"image\":\"\",\"answer\":\"K\",\"answer_type\":\"multipleChoice\",\"category\":\"Humanities\",\"raw_subject\":\"Classics\",\"partition\":\"knowledge\"}\n"
        ),
    )
    .unwrap();
    let out = dir.path().join("hle_mock_out.jsonl");
    let sum = dir.path().join("hle_mock_sum.json");

    run_qa_bench_cli(&QaBenchArgs {
        suite: QaSuite::HleDiamond,
        dataset: ds,
        out_jsonl: out.clone(),
        resume_jsonl: None,
        summary_json: Some(sum.clone()),
        baseline_jsonl: None,
        base_url: format!("http://{addr}"),
        model: "mock-hle".to_string(),
        api_key: String::new(),
        effort: "xhigh".to_string(),
        max_tokens: 0,
        temperature: 0.6,
        top_p: 0.95,
        passes: 1,
        seed: 42,
        majority_k: 1,
        shuffle_choices: false,
        text_only: true,
        verify_code: true,
        timeout_secs: 30,
        max_concurrency: 1,
        max_retries: 0,
        only_ids: None,
        limit: 0,
        dry_run: false,
        json: false,
    })
    .await
    .unwrap();

    server.await.unwrap();

    let recs: Vec<QaBenchRecord> = std::fs::read_to_string(&out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(recs.len(), 2);
    assert!(recs[0].passed, "3/4 must grade equal to 0.75");
    assert!(recs[0].verify_code_ran);
    assert!(recs[0].verify_code_flipped);
    assert!(recs[1].passed, "K must match K");
    assert!(!recs[1].verify_code_ran);

    let summary: QaBenchSummary =
        serde_json::from_str(&std::fs::read_to_string(&sum).unwrap()).unwrap();
    assert_eq!(summary.passed, 2);
    assert_eq!(summary.total_questions, 2);
    assert_eq!(summary.verify_code_ran_count, 1);
    assert_eq!(summary.verify_code_flipped_count, 1);

    // Zero gold leak check on item 1 turns 0 & 1
    let bodies = captured.lock().await;
    assert_eq!(bodies.len(), 4);
    assert!(!bodies[0]["messages"].to_string().contains("0.75"));
    assert!(!bodies[1]["messages"].to_string().contains("0.75"));
    assert!(bodies[2]["messages"]
        .to_string()
        .contains("VERIFIED_ANSWER: 3/4"));
}
