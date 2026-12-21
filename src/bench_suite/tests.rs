//! Comprehensive unit & async tests for `src/bench_suite/`.

use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use crate::bench_suite::lcb::{
    finish_record, grade_blind, grade_solution_blind, BlindGradeOutcome, GradeMode, graded_source, load_dataset, materialize_solver_workspace,
    select_problems, summarize_records, verdict_status, workspace_leaks, CodingBenchProblem, CodingBenchRecord,
    GenOutcome, RunLimits, RunProvenance, SummaryInputs, Verdict,
};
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
use crate::solve::PublicTestCase;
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
    let s1 = summarize_records(&[rec.clone()], inputs(sel())).unwrap();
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
    with_reduce.splice(with_reduce.len() - 1..with_reduce.len() - 1, [b'R']);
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

#[test]
fn verdict_status_separates_a_failed_problem_from_a_broken_generation() {
    let row = |passed: bool, outcome: &str| CodingBenchRecord {
        passed,
        outcome: outcome.into(),
        served_models: vec!["m".into()],
        ..Default::default()
    };
    assert_eq!(verdict_status(&[]), 0);
    assert_eq!(verdict_status(&[row(true, "graded"), row(true, "graded")]), 0);
    assert_eq!(verdict_status(&[row(true, "graded"), row(false, "graded")]), 1);
    assert_eq!(verdict_status(&[row(false, "gen_timeout")]), 1);
    assert_eq!(verdict_status(&[row(false, "graded"), row(false, "gen_error")]), 2);
    // No code, no tokens, no model echoed back: the endpoint never answered.
    let silent = CodingBenchRecord { outcome: "graded".into(), ..Default::default() };
    assert_eq!(verdict_status(&[silent]), 2);
    let answered = CodingBenchRecord { outcome: "graded".into(), served_models: vec!["m".into()], ..Default::default() };
    assert_eq!(verdict_status(&[answered]), 1);
}
