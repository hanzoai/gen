//! Comprehensive unit & async tests for `src/bench_suite/`.

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use crate::bench_suite::lcb::{
    decode_lcb_private_tests, grade_solution_blind, grade_solution_blind_with_mode, load_dataset,
    materialize_solver_workspace, stratify_by_difficulty, summarize_records, CodingBenchProblem,
    CodingBenchRecord,
};
use crate::solve::{PublicTestCase, TestMode};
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
        prompt_tokens: 500,
        completion_tokens: 200,
        reasoning_tokens: 100,
        total_tokens: 700,
        api_calls: 2,
        wall_ms: 420,
        estimated_cost_usd: 0.002,
        winning_branch: "dp".into(),
        grade_detail: "ok".into(),
        dry_run: false,
        ..Default::default()
    };
    let ds_sha = sha256_file(&ds_path).unwrap();
    let s1 = summarize_records(&[rec.clone()], &ds_path, ds_sha.clone(), "m", "http://x", false, 0, 1, None, None).unwrap();
    let s2 = summarize_records(&[rec], &ds_path, ds_sha, "m", "http://x", false, 0, 1, None, None).unwrap();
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
    assert_eq!(strat[0].id, "lcbv6_3999");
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
