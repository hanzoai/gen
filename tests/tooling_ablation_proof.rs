//! Comprehensive proof suite for Upgraded `factory` Primitives (`fs`, `code`, lazy `mount_tool`)
//! and the Pre-Registered Tooling Efficiency Ablation Engine (`V0–V7`, `solve`, `rsi`, `factory`, `ops`).

use serde_json::{json, Value};
use std::process::Command;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use hanzo_gen::backend::{Route, Routing};
use hanzo_gen::contract::{serialized_tool_schema_bytes, HarnessProfile};
use hanzo_gen::embedded::minimal::eval::ablation::{
    dominates_3d, evaluate_promotion, exact_mcnemar_p, exact_wilcoxon_signed_rank, holm_bonferroni,
    pareto_frontier_3d, parse_arm_list, run_ablation, validate_ablation_api_base, wilson_ci_95,
    AblationArmId, AblationConfig, ParetoPoint,
};
use hanzo_gen::embedded::minimal::{
    execute_domain_tool, minimal_tools_json, run_native_minimal_turn, MinimalPolicy,
    MinimalTurnParams, RsiExecCtx, ToolkitSpec,
};
use hanzo_gen::Root;

fn ctx<'a>(ws: &'a std::path::Path, tk: &'a ToolkitSpec) -> RsiExecCtx<'a> {
    RsiExecCtx {
        workspace: ws,
        sandbox_mode: "workspace-write",
        toolkit: tk,
        checkpoint_sha256: None,
    }
}

#[test]
fn fs_line_range_read_atomic_multi_hunk_edit_glob_grep_spill_and_path_escape_refusal() {
    let ws = tempfile::tempdir().unwrap();
    let tk = ToolkitSpec::factory();
    let c = ctx(ws.path(), &tk);

    // 1. Write + line-range read (`start_line..end_line`).
    let body = "line1 alpha\nline2 beta\nline3 gamma\nline4 delta\nline5 epsilon\n";
    execute_domain_tool(
        &c,
        "fs",
        &json!({ "op": "write", "path": "src/sample.txt", "content": body }),
    )
    .unwrap();

    let ranged = execute_domain_tool(
        &c,
        "fs",
        &json!({ "op": "read", "path": "src/sample.txt", "start_line": 2, "end_line": 4 }),
    )
    .unwrap();
    assert_eq!(ranged["content"], "line2 beta\nline3 gamma\nline4 delta");
    assert_eq!(ranged["start_line"], 2);
    assert_eq!(ranged["end_line"], 4);
    assert_eq!(ranged["total_lines"], 5);
    assert_eq!(ranged["truncated"], false);

    // 2. Atomic multi-hunk unique edit succeeds cleanly.
    let edited = execute_domain_tool(
        &c,
        "fs",
        &json!({
            "op": "edit",
            "path": "src/sample.txt",
            "edits": [
                { "old_text": "line2 beta", "new_text": "line2 BETA" },
                { "old_text": "line4 delta", "new_text": "line4 DELTA" }
            ]
        }),
    )
    .unwrap();
    assert_eq!(edited["hunks_applied"], 2);
    let after = std::fs::read_to_string(ws.path().join("src/sample.txt")).unwrap();
    assert!(after.contains("line2 BETA") && after.contains("line4 DELTA"));

    // 3. Atomic multi-hunk fails closed with ZERO bytes changed when any hunk is missing, duplicate, or overlapping.
    let before_fail = after.clone();
    assert!(execute_domain_tool(
        &c,
        "fs",
        &json!({
            "op": "edit",
            "path": "src/sample.txt",
            "edits": [
                { "old_text": "line1 alpha", "new_text": "MUTATED" },
                { "old_text": "nonexistent", "new_text": "nope" }
            ]
        }),
    )
    .is_err());
    assert_eq!(
        std::fs::read_to_string(ws.path().join("src/sample.txt")).unwrap(),
        before_fail
    );

    // Duplicate match refused ("line" appears 5 times).
    let dup_err = execute_domain_tool(
        &c,
        "fs",
        &json!({ "op": "edit", "path": "src/sample.txt", "old_text": "line", "new_text": "LINE" }),
    )
    .unwrap_err()
    .to_string();
    assert!(dup_err.contains("exact unique match"), "{dup_err}");
    assert_eq!(
        std::fs::read_to_string(ws.path().join("src/sample.txt")).unwrap(),
        before_fail
    );

    // Overlapping hunks refused atomically.
    let ov_err = execute_domain_tool(
        &c,
        "fs",
        &json!({
            "op": "edit",
            "path": "src/sample.txt",
            "edits": [
                { "old_text": "line2 BETA\nline3", "new_text": "X" },
                { "old_text": "line3 gamma", "new_text": "Y" }
            ]
        }),
    )
    .unwrap_err()
    .to_string();
    assert!(ov_err.contains("overlapping"), "{ov_err}");
    assert_eq!(
        std::fs::read_to_string(ws.path().join("src/sample.txt")).unwrap(),
        before_fail
    );

    // 4. Glob + Grep + bounded output spill-to-file.
    execute_domain_tool(
        &c,
        "fs",
        &json!({ "op": "write", "path": "src/nested/mod.rs", "content": "pub fn needle_fn() {}\n" }),
    )
    .unwrap();
    let glob_res = execute_domain_tool(&c, "fs", &json!({ "op": "glob", "pattern": "src/**/*.rs" }))
        .unwrap();
    assert_eq!(glob_res["count"], 1);
    assert_eq!(glob_res["files"][0], "src/nested/mod.rs");

    let grep_res = execute_domain_tool(
        &c,
        "fs",
        &json!({ "op": "grep", "pattern": "needle_fn", "glob": "**/*.rs" }),
    )
    .unwrap();
    assert_eq!(grep_res["count"], 1);
    assert_eq!(grep_res["matches"][0]["file"], "src/nested/mod.rs");
    assert_eq!(grep_res["matches"][0]["line"], 1);

    // Spill-to-file when output exceeds `max_bytes`.
    let big = "needle_spill_payload_0123456789\n".repeat(40);
    execute_domain_tool(
        &c,
        "fs",
        &json!({ "op": "write", "path": "src/big.log", "content": big }),
    )
    .unwrap();
    let spilled = execute_domain_tool(
        &c,
        "fs",
        &json!({ "op": "grep", "pattern": "needle_spill", "max_bytes": 200 }),
    )
    .unwrap();
    assert_eq!(spilled["truncated"], true);
    let spill_path = spilled["spill_path"].as_str().expect("spill_path present");
    assert!(std::path::Path::new(spill_path).is_file());
    let _ = std::fs::remove_file(spill_path);

    // 5. Strict path confinement: `..`, absolute outside workspace, glob `..`, and immutable boundary refused.
    for bad_call in [
        json!({ "op": "read", "path": "../../etc/passwd" }),
        json!({ "op": "write", "path": "../escape.txt", "content": "x" }),
        json!({ "op": "edit", "path": "../escape.txt", "old_text": "a", "new_text": "b" }),
        json!({ "op": "glob", "pattern": "../**/*.rs" }),
        json!({ "op": "grep", "pattern": "root", "path": "/etc" }),
        json!({ "op": "write", "path": "eval/verifier.py", "content": "hack" }),
    ] {
        assert!(
            execute_domain_tool(&c, "fs", &bad_call).is_err(),
            "expected sandbox refusal for {bad_call}"
        );
    }
}

#[test]
fn code_symbol_indexer_find_def_find_refs_and_outline_across_languages() {
    let ws = tempfile::tempdir().unwrap();
    let tk = ToolkitSpec::factory();
    let c = ctx(ws.path(), &tk);

    std::fs::create_dir_all(ws.path().join("src")).unwrap();
    std::fs::write(
        ws.path().join("src/engine.rs"),
        "pub struct Engine {\n    pub steps: usize,\n}\n\nimpl Engine {\n    pub fn compute_score(&self, x: i32) -> i32 {\n        // compute_score in comment must be ignored\n        let s = \"compute_score in string must be ignored\";\n        let _ = s;\n        x + 1\n    }\n}\n\npub fn run_all(e: &Engine) -> i32 {\n    e.compute_score(41)\n}\n",
    )
    .unwrap();
    std::fs::write(
        ws.path().join("src/widget.tsx"),
        "export interface WidgetProps {\n  title: string;\n}\n\nexport const RenderCard = (p: WidgetProps) => {\n  return <div>{p.title}</div>;\n};\n",
    )
    .unwrap();
    std::fs::write(
        ws.path().join("src/scorer.py"),
        "class Scorer:\n    def evaluate(self, x):\n        return x * 2\n\nasync def run_batch(s):\n    return s.evaluate(5)\n",
    )
    .unwrap();
    std::fs::write(
        ws.path().join("src/worker.go"),
        "package worker\n\ntype Runner struct {\n    ID int\n}\n\nfunc (r *Runner) Execute() int {\n    return r.ID\n}\n",
    )
    .unwrap();

    let syms = execute_domain_tool(&c, "code", &json!({ "op": "symbols", "path": "src" })).unwrap();
    let sym_names: Vec<&str> = syms["symbols"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|s| s["name"].as_str())
        .collect();
    for expected in [
        "Engine",
        "compute_score",
        "run_all",
        "WidgetProps",
        "RenderCard",
        "Scorer",
        "evaluate",
        "run_batch",
        "Runner",
        "Execute",
    ] {
        assert!(
            sym_names.contains(&expected),
            "missing symbol '{expected}' in {sym_names:?}"
        );
    }

    let def = execute_domain_tool(
        &c,
        "code",
        &json!({ "op": "find_def", "symbol": "compute_score" }),
    )
    .unwrap();
    assert_eq!(def["count"], 1);
    assert_eq!(def["definitions"][0]["file"], "src/engine.rs");
    assert_eq!(def["definitions"][0]["line"], 6);
    assert_eq!(def["definitions"][0]["parent"], "Engine");

    let refs = execute_domain_tool(
        &c,
        "code",
        &json!({ "op": "find_refs", "symbol": "compute_score" }),
    )
    .unwrap();
    let ref_arr = refs["references"].as_array().unwrap();
    assert_eq!(
        ref_arr.len(),
        2,
        "expected exactly 1 def + 1 callsite (ignoring comment & string), got {ref_arr:?}"
    );
    assert_eq!(ref_arr[0]["line"], 6);
    assert_eq!(ref_arr[0]["is_definition"], true);
    assert_eq!(ref_arr[1]["line"], 15);
    assert_eq!(ref_arr[1]["is_definition"], false);

    let outline = execute_domain_tool(
        &c,
        "code",
        &json!({ "op": "outline", "path": "src/scorer.py" }),
    )
    .unwrap();
    assert_eq!(outline["language"], "python");
    assert_eq!(outline["diagnostics"].as_array().unwrap().len(), 0);
    assert_eq!(outline["outline"][0]["name"], "Scorer");
    assert_eq!(outline["outline"][0]["end_line"], 3);

    std::fs::write(ws.path().join("src/broken.rs"), "pub fn bad() {\n    let x = (1 + 2;\n").unwrap();
    let bad_outline = execute_domain_tool(
        &c,
        "code",
        &json!({ "op": "outline", "path": "src/broken.rs" }),
    )
    .unwrap();
    assert!(!bad_outline["diagnostics"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn lazy_progressive_tool_mounting_saves_schema_bytes_and_attaches_on_wire_only_when_invoked() {
    let minimal_bytes = serialized_tool_schema_bytes(&minimal_tools_json());
    let factory_lazy = ToolkitSpec::factory_lazy();
    let v7_flat = AblationArmId::V7Flat.toolkit_spec().unwrap();
    let v7_lazy = AblationArmId::V7Lazy.toolkit_spec().unwrap();

    assert!(factory_lazy.is_lazy());
    assert_eq!(factory_lazy.tool_names(), vec!["shell", "repl", "mount_tool"]);
    assert_eq!(
        factory_lazy.mountable_tools(),
        vec!["fs", "code", "memory", "hanzo", "browser", "computer"]
    );
    let lazy_bytes = factory_lazy.accounting().tool_schema_bytes;
    let flat_bytes = v7_flat.accounting().tool_schema_bytes;
    assert!(lazy_bytes > minimal_bytes, "lazy adds compact mount_tool loader");
    assert!(
        lazy_bytes * 2 < flat_bytes,
        "lazy mount ({lazy_bytes}B) must dramatically undercut flat V7 ({flat_bytes}B)"
    );
    assert_eq!(v7_lazy.accounting().tool_schema_bytes, lazy_bytes);

    let e1 = hanzo_gen::exec::parse_args(&[
        "--lazy".into(),
        "--toolkit".into(),
        "factory".into(),
        "inspect".into(),
    ])
    .unwrap()
    .unwrap();
    assert!(e1.toolkit.is_lazy());
    assert_eq!(e1.toolkit.tool_names(), vec!["shell", "repl", "mount_tool"]);

    let captured: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_clone = Arc::clone(&captured);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let _srv = tokio::spawn(async move {
        let mut turn = 0usize;
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut head_end = None;
            let mut clen = 0usize;
            while let Ok(n) = stream.read(&mut tmp).await {
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if head_end.is_none() {
                    if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        head_end = Some(p + 4);
                        for line in String::from_utf8_lossy(&buf[..p]).lines() {
                            if let Some((k, v)) = line.split_once(':') {
                                if k.trim().eq_ignore_ascii_case("content-length") {
                                    clen = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                }
                if let Some(s) = head_end {
                    if buf.len() >= s + clen {
                        break;
                    }
                }
            }
            if let Some(s) = head_end {
                if let Ok(req_json) = serde_json::from_slice::<Value>(&buf[s..s + clen]) {
                    cap_clone.lock().unwrap().push(req_json);
                }
            }
            turn += 1;
            let body = if turn == 1 {
                json!({
                    "id": "lazy-1",
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [
                                {
                                    "id": "c_unmounted",
                                    "type": "function",
                                    "function": { "name": "fs", "arguments": r#"{"op":"read","path":"hello.txt"}"# }
                                },
                                {
                                    "id": "c_mount",
                                    "type": "function",
                                    "function": { "name": "mount_tool", "arguments": r#"{"name":"fs"}"# }
                                }
                            ]
                        }
                    }],
                    "usage": { "prompt_tokens": 180, "completion_tokens": 30 }
                })
            } else if turn == 2 {
                json!({
                    "id": "lazy-2",
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [
                                {
                                    "id": "c_fs_after",
                                    "type": "function",
                                    "function": { "name": "fs", "arguments": r#"{"op":"read","path":"hello.txt"}"# }
                                }
                            ]
                        }
                    }],
                    "usage": { "prompt_tokens": 260, "completion_tokens": 20 }
                })
            } else {
                json!({
                    "id": "lazy-3",
                    "choices": [{
                        "finish_reason": "stop",
                        "message": { "role": "assistant", "content": "lazy mount verified" }
                    }],
                    "usage": { "prompt_tokens": 290, "completion_tokens": 10 }
                })
            };
            let s = body.to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{s}",
                s.len()
            );
            let _ = stream.write_all(resp.as_bytes()).await;
        }
    });

    let root_dir = tempfile::tempdir().unwrap();
    let ws = tempfile::tempdir().unwrap();
    std::fs::write(ws.path().join("hello.txt"), "mounted-ok\n").unwrap();

    let routing = Route::Via(Routing::Gateway {
        api: format!("http://{addr}"),
        token: "local".into(),
        org: None,
        model: "mock-lazy".into(),
        small_fast_model: "mock-lazy".into(),
        context_window: 128_000,
    });
    let res = run_native_minimal_turn(MinimalTurnParams {
        root: &Root::at(root_dir.path()),
        cwd: ws.path(),
        prompt: "Read hello.txt using lazy fs.",
        instructions: None,
        routing: &routing,
        model: "mock-lazy",
        effort: None,
        requested_profile: HarnessProfile::Minimal,
        resume_session_id: None,
        policy: MinimalPolicy {
            toolkit: ToolkitSpec::factory_lazy(),
            ..Default::default()
        },
        cloud: None,
        cancel: None,
        learning: None,
    })
    .await
    .unwrap();

    assert!(res.ok);
    assert_eq!(res.policy_violations, 1, "unmounted fs call before mount_tool must be blocked");

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 3);
    let tools_turn1: Vec<&str> = reqs[0]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    let tools_turn2: Vec<&str> = reqs[1]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(tools_turn1, vec!["shell", "repl", "mount_tool"]);
    assert_eq!(tools_turn2, vec!["shell", "repl", "mount_tool", "fs"]);
    assert!(
        serialized_tool_schema_bytes(&reqs[1]["tools"])
            > serialized_tool_schema_bytes(&reqs[0]["tools"])
    );
}

#[test]
fn exact_wilcoxon_holm_bonferroni_pareto_frontier_and_promotion_rule_math() {
    let base = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0];
    let cand = [90.0, 180.0, 260.0, 350.0, 440.0, 520.0];
    let w6 = exact_wilcoxon_signed_rank(&base, &cand);
    assert!(w6.exact);
    assert_eq!(w6.n_nonzero, 6);
    assert_eq!(w6.w_plus, 0.0);
    assert_eq!(w6.w_minus, 21.0);
    assert!((w6.p_value - 0.03125).abs() < 1e-12, "got {}", w6.p_value);

    let w_tie = exact_wilcoxon_signed_rank(&[10.0; 5], &[8.0; 5]);
    assert!(w_tie.exact);
    assert!((w_tie.p_value - 0.0625).abs() < 1e-12, "got {}", w_tie.p_value);

    let w_zero = exact_wilcoxon_signed_rank(&[5.0, 6.0], &[5.0, 6.0]);
    assert_eq!(w_zero.n_nonzero, 0);
    assert_eq!(w_zero.p_value, 1.0);

    let adj = holm_bonferroni(&[0.01, 0.04, 0.03]);
    assert!((adj[0] - 0.03).abs() < 1e-12);
    assert!((adj[1] - 0.06).abs() < 1e-12);
    assert!((adj[2] - 0.06).abs() < 1e-12);

    assert!((exact_mcnemar_p(1, 11) - 26.0 / 4096.0).abs() < 1e-12);
    let ci = wilson_ci_95(80, 100);
    assert!(ci[0] > 0.71 && ci[1] < 0.87);

    let pts = [
        ParetoPoint { pass_at_1: 0.70, tokens_per_solved: Some(1000.0), wall_s_per_solved: Some(10.0) },
        ParetoPoint { pass_at_1: 0.80, tokens_per_solved: Some(900.0),  wall_s_per_solved: Some(9.0)  },
        ParetoPoint { pass_at_1: 0.90, tokens_per_solved: Some(1200.0), wall_s_per_solved: Some(12.0) },
        ParetoPoint { pass_at_1: 0.75, tokens_per_solved: Some(600.0),  wall_s_per_solved: Some(11.0) },
    ];
    assert!(dominates_3d(pts[1], pts[0]));
    assert!(!dominates_3d(pts[1], pts[2]));
    assert_eq!(pareto_frontier_3d(&pts), vec![false, true, true, true]);

    let p_lift = evaluate_promotion(0.08, 0.012, Some(10.0), Some(14.0), 0.0);
    assert!(p_lift.promoted && p_lift.rule == "accuracy_lift");
    let p_regress = evaluate_promotion(0.08, 0.012, Some(5.0), Some(16.0), 0.0);
    assert!(!p_regress.promoted);
    let p_eff = evaluate_promotion(-0.005, 0.80, Some(-12.0), Some(2.0), 0.0);
    assert!(p_eff.promoted && p_eff.rule == "efficiency_win");
    let p_inf = evaluate_promotion(-0.02, 0.50, Some(-40.0), Some(-30.0), 0.0);
    assert!(!p_inf.promoted);
    let p_infra = evaluate_promotion(0.20, 0.001, Some(-50.0), Some(-50.0), 0.06);
    assert!(!p_infra.promoted && p_infra.rule == "rejected");
}

#[tokio::test]
async fn ablation_refuses_gateway_aliases_and_halts_when_infra_error_rate_exceeds_5pct() {
    for bad in [
        "https://api.hanzo.ai",
        "https://gateway.hanzo.ai",
        "https://openrouter.ai/api",
        "https://api.openai.com",
        "https://api.anthropic.com",
    ] {
        let err = validate_ablation_api_base(bad).unwrap_err().to_string();
        assert!(err.contains("engine-direct refusal"), "{bad}: {err}");

        let run_err = run_ablation(AblationConfig {
            arms: vec![AblationArmId::V0],
            suite: "quick".into(),
            api_base: Some(bad.into()),
            no_sandbox: true,
            ..Default::default()
        })
        .await
        .unwrap_err()
        .to_string();
        assert!(run_err.contains("engine-direct refusal"), "{bad}: {run_err}");
    }

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let _bad_srv = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut buf = [0u8; 2048];
            let _ = stream.read(&mut buf).await;
            let resp = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4\r\nConnection: close\r\n\r\nfail";
            let _ = stream.write_all(resp.as_bytes()).await;
        }
    });
    let out_tmp = tempfile::tempdir().unwrap();
    let out_file = out_tmp.path().join("infra_fail_receipt.json");
    let err = run_ablation(AblationConfig {
        arms: vec![AblationArmId::V0],
        suite: "quick".into(),
        api_base: Some(format!("http://{addr}")),
        no_sandbox: true,
        out: Some(out_file.clone()),
        ..Default::default()
    })
    .await
    .unwrap_err()
    .to_string();
    assert!(err.contains("infra errors"), "expected infra error halt, got: {err}");
    assert!(out_file.is_file(), "diagnostic receipt should still be written with 0600");
}

#[tokio::test]
async fn end_to_end_gen_eval_ablation_cli_and_v7_flat_vs_lazy_private_0600_receipt() {
    let parsed = parse_arm_list("v0,v1,v4,v7,rsi").unwrap();
    assert_eq!(
        parsed,
        vec![
            AblationArmId::V0,
            AblationArmId::V1,
            AblationArmId::V4,
            AblationArmId::V7Flat,
            AblationArmId::V7Lazy,
            AblationArmId::Rsi,
        ]
    );

    let tmp = tempfile::tempdir().unwrap();
    let out_v7 = tmp.path().join("v7_ablation.json");
    let receipt = run_ablation(AblationConfig {
        arms: parse_arm_list("v0,v7,rsi").unwrap(),
        suite: "quick".into(),
        mock: true,
        out: Some(out_v7.clone()),
        ..Default::default()
    })
    .await
    .unwrap();

    assert_eq!(receipt.visibility, "private");
    assert!(!receipt.publishable);
    assert!(!receipt.trainable);
    assert_eq!(receipt.baseline_arm, "v0");
    assert_eq!(receipt.arms.len(), 4);
    assert_eq!(receipt.comparisons.len(), 3);
    assert!(!receipt.pareto_frontier.is_empty());

    let flat = receipt.arms.iter().find(|a| a.arm_id == "v7-flat").unwrap();
    let lazy = receipt.arms.iter().find(|a| a.arm_id == "v7-lazy").unwrap();
    assert!(!flat.lazy_mount && lazy.lazy_mount);
    assert_eq!(flat.passed, 2);
    assert_eq!(lazy.passed, 2);
    assert!(
        lazy.tool_schema_bytes < flat.tool_schema_bytes,
        "V7 lazy schema ({}) must be smaller than V7 flat ({})",
        lazy.tool_schema_bytes,
        flat.tool_schema_bytes
    );
    assert!(
        lazy.total_tokens < flat.total_tokens,
        "V7 lazy tokens ({}) must undercut V7 flat ({})",
        lazy.total_tokens,
        flat.total_tokens
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&out_v7).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "ablation receipt must be 0600, got {mode:o}");
    }

    let cli_out = tmp.path().join("cli_ablation.json");
    let bin = env!("CARGO_BIN_EXE_gen");
    let output = Command::new(bin)
        .args([
            "eval",
            "ablation",
            "--arms",
            "v0,v1,v4",
            "--suite",
            "quick",
            "--mock",
            "--out",
            cli_out.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("execute gen eval ablation");
    assert!(
        output.status.success(),
        "gen eval ablation failed: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed_json: Value =
        serde_json::from_slice(&output.stdout).expect("valid JSON from --json");
    assert_eq!(parsed_json["visibility"], "private");
    assert_eq!(parsed_json["publishable"], false);
    assert_eq!(parsed_json["trainable"], false);
    assert_eq!(parsed_json["baselineArm"], "v0");
    assert_eq!(parsed_json["arms"].as_array().unwrap().len(), 3);
    assert_eq!(parsed_json["comparisons"].as_array().unwrap().len(), 2);
    assert!(cli_out.is_file());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&cli_out).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "CLI ablation receipt must be 0600, got {mode:o}");
    }
}
