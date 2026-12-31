//! Domain toolkits (`--toolkit solve | factory | ops`, composable with `+`): what each is made of,
//! what its tools do and refuse, and a whole turn on one of them over loopback HTTP.

use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use hanzo_gen::backend::{Route, Routing};
use hanzo_gen::contract::{serialized_tool_schema_bytes, HarnessProfile};
use hanzo_gen::embedded::minimal::{
    execute_domain_tool, minimal_tools_json, run_native_minimal_turn, toolkit_tools_json, MinimalPolicy,
    MinimalTurnParams, ToolCtx, ToolkitSpec,
};
use hanzo_gen::Root;

const FACTORY: [&str; 6] = ["shell", "repl", "fs", "code", "memory", "hanzo"];

fn ctx<'a>(workspace: &'a std::path::Path, toolkit: &'a ToolkitSpec) -> ToolCtx<'a> {
    ToolCtx { workspace, sandbox_mode: "workspace-write", toolkit, checkpoint_sha256: None }
}

#[test]
fn toolkits_compose_without_repeats_refuse_what_is_unknown_and_count_their_schema() {
    let solve = ToolkitSpec::parse("solve").unwrap();
    assert!(solve.is_default_minimal());
    assert_eq!(solve.tool_names(), ["shell", "repl"]);
    assert_eq!(
        serialized_tool_schema_bytes(&toolkit_tools_json(&solve)),
        serialized_tool_schema_bytes(&minimal_tools_json()),
        "the default toolkit adds no schema bytes"
    );

    let factory = ToolkitSpec::parse("factory").unwrap();
    assert!(!factory.is_default_minimal());
    assert_eq!(factory.tool_names(), FACTORY);
    assert_eq!(factory.lazy_capabilities(), ["browser", "computer"]);
    let counted = factory.accounting();
    assert_eq!(counted.effective_tool_count, FACTORY.len());
    assert_eq!(counted.tool_schema_bytes, serialized_tool_schema_bytes(&toolkit_tools_json(&factory)));

    assert_eq!(ToolkitSpec::parse("ops").unwrap().tool_names(), ["shell", "hanzo"]);

    let composed = ToolkitSpec::parse("ops + factory + ops").unwrap();
    assert_eq!(composed.canonical_expr(), "ops+factory");
    assert_eq!(composed.tool_names(), ["shell", "hanzo", "repl", "fs", "code", "memory"]);
    assert_eq!(composed.lazy_capabilities(), ["browser", "computer"]);

    for bad in ["", "   ", "bogus", "factory+", "+ops", "factory++ops", "solve+unknown"] {
        assert!(ToolkitSpec::parse(bad).is_err(), "toolkit '{bad}' was taken");
    }

    let parsed = hanzo_gen::exec::parse_args(&["--toolkit".into(), "factory+ops".into(), "look".into()])
        .unwrap()
        .unwrap();
    assert_eq!(parsed.toolkit.canonical_expr(), "factory+ops");
    assert!(hanzo_gen::exec::parse_args(&["--toolkit=bogus".into(), "hi".into()]).is_err());
}

#[test]
fn memory_keeps_recalls_and_forgets_and_refuses_sealed_text() {
    let ws = tempfile::tempdir().unwrap();
    let tk = ToolkitSpec::factory();
    let memory = |args: Value| execute_domain_tool(&ctx(ws.path(), &tk), "memory", &args);

    let stored = memory(json!({
        "op": "store",
        "timescale": "skill",
        "content": "Use modified Gram-Schmidt to keep nullspace projector drift under 1e-12.",
        "provenance": "run-42",
        "tags": ["nullspace", "weights"],
        "confidence": 0.95
    }))
    .unwrap();
    let id = stored["id"].as_str().unwrap();

    let recalled = memory(json!({ "op": "recall", "query": "Gram-Schmidt nullspace", "timescale": "skill" })).unwrap();
    assert_eq!(recalled["count"], 1);
    assert_eq!(recalled["items"][0]["id"], id);

    let verified = memory(json!({ "op": "verify" })).unwrap();
    assert_eq!(verified["verified"], true);
    assert_eq!(verified["active_records"], 1);

    memory(json!({ "op": "invalidate", "id": id, "reason": "superseded by v2" })).unwrap();
    let after = memory(json!({ "op": "recall", "query": "Gram-Schmidt nullspace" })).unwrap();
    assert_eq!(after["count"], 0);

    for bad in [
        json!({ "op": "store", "content": "gpqa-exclusion-manifest-v1 test item", "timescale": "project" }),
        json!({ "op": "store", "content": "normal text", "tags": ["sealed-gpqa"], "timescale": "project" }),
    ] {
        assert!(memory(bad).is_err());
    }
}

#[test]
fn the_factory_writes_and_patches_code_and_leaves_a_verifier_alone() {
    let ws = tempfile::tempdir().unwrap();
    let tk = ToolkitSpec::factory();
    let run = |tool: &str, args: Value| execute_domain_tool(&ctx(ws.path(), &tk), tool, &args);

    run("fs", json!({ "op": "write", "path": "src/demo.rs", "content": "pub fn answer() -> i32 { 41 }\n" })).unwrap();
    let symbols = run("code", json!({ "op": "symbols", "path": "src/demo.rs" })).unwrap();
    assert_eq!(symbols["count"], 1);

    run("code", json!({ "op": "patch", "path": "src/demo.rs", "old_text": "41", "new_text": "42" })).unwrap();
    let read = run("fs", json!({ "op": "read", "path": "src/demo.rs" })).unwrap();
    assert!(read["content"].as_str().unwrap().contains("42"));

    assert!(run("fs", json!({ "op": "write", "path": "eval/verifier_gate.rs", "content": "hack" })).is_err());
    assert_eq!(run("hanzo", json!({ "op": "status" })).unwrap()["toolkit"]["toolkit"], "factory");
}

/// The JSON body of the next request on `stream`.
async fn body(stream: &mut tokio::net::TcpStream) -> Option<Value> {
    let mut read = Vec::new();
    loop {
        if let Some(end) = read.windows(4).position(|four| four == b"\r\n\r\n") {
            let length = String::from_utf8_lossy(&read[..end])
                .lines()
                .filter_map(|line| line.split_once(':'))
                .find(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
                .and_then(|(_, value)| value.trim().parse::<usize>().ok())?;
            if read.len() >= end + 4 + length {
                return serde_json::from_slice(&read[end + 4..end + 4 + length]).ok();
            }
        }
        if stream.read_buf(&mut read).await.ok()? == 0 {
            return None;
        }
    }
}

#[tokio::test]
async fn a_turn_runs_the_tools_of_its_toolkit_and_no_other() {
    let calls: Vec<Value> = [
        ("c_fs", "fs", json!({ "op": "write", "path": "demo.rs", "content": "pub fn one() -> i32 { 1 }\n" })),
        ("c_code", "code", json!({ "op": "symbols", "path": "demo.rs" })),
        ("c_memory", "memory", json!({ "op": "store", "timescale": "project", "content": "demo.rs holds one()" })),
        ("c_hanzo", "hanzo", json!({ "op": "status" })),
        ("c_repl", "repl", json!({ "lang": "sh", "code": "echo repl-ok" })),
        ("c_denied", "browser", json!({ "op": "open", "url": "http://127.0.0.1" })),
    ]
    .into_iter()
    .map(|(id, name, args)| {
        json!({ "id": id, "type": "function", "function": { "name": name, "arguments": args.to_string() } })
    })
    .collect();
    let answers = [
        json!({
            "choices": [{ "finish_reason": "tool_calls", "message": { "role": "assistant", "content": null, "tool_calls": calls } }],
            "usage": { "prompt_tokens": 200, "completion_tokens": 50 }
        }),
        json!({
            "choices": [{ "finish_reason": "stop", "message": { "role": "assistant", "content": "Done." } }],
            "usage": { "prompt_tokens": 350, "completion_tokens": 20 }
        }),
    ];

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api = format!("http://{}", listener.local_addr().unwrap());
    let sent = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&sent);
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let Some(asked) = body(&mut stream).await else { continue };
            let step = {
                let mut kept = kept.lock().unwrap();
                kept.push(asked);
                kept.len()
            };
            let answer = answers[(step - 1).min(1)].to_string();
            let answer = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{answer}",
                answer.len()
            );
            let _ = stream.write_all(answer.as_bytes()).await;
        }
    });

    let (home, ws) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let routing = Route::Via(Routing::Gateway {
        api,
        token: "local-test".into(),
        org: None,
        model: "m".into(),
        small_fast_model: "m".into(),
        context_window: 262_144,
    });
    let done = run_native_minimal_turn(MinimalTurnParams {
        root: &Root::at(home.path()),
        cwd: ws.path(),
        prompt: "Write a file, look at it, remember it.",
        instructions: None,
        routing: &routing,
        model: "m",
        effort: None,
        requested_profile: HarnessProfile::Minimal,
        resume_session_id: None,
        policy: MinimalPolicy { toolkit: ToolkitSpec::factory(), ..Default::default() },
        cloud: None,
        cancel: None,
        learning: None,
    })
    .await
    .unwrap();

    assert!(done.ok, "{:?}", done.error);
    assert_eq!((done.tool_calls, done.policy_violations), (5, 1), "`browser` is not mounted");
    let status = done.profile_status.as_ref().unwrap();
    assert_eq!(status.tool_names, FACTORY);
    assert!(status.validate().passed);

    let sent = sent.lock().unwrap();
    assert_eq!(sent.len(), 2);
    assert_eq!(sent[0]["tools"].as_array().unwrap().len(), FACTORY.len());
    for (id, needle) in [
        ("c_fs", "\"ok\":true"),
        ("c_code", "\"count\":1"),
        ("c_memory", "\"ok\":true"),
        ("c_hanzo", "\"toolkit\":\"factory\""),
        ("c_repl", "repl-ok"),
        ("c_denied", "policy_violation"),
    ] {
        let said = sent[1]["messages"].as_array().unwrap().iter().find(|m| m["tool_call_id"] == id);
        let said = said.unwrap_or_else(|| panic!("no answer to {id}"))["content"].as_str().unwrap();
        assert!(said.contains(needle), "{id}: {said}");
    }
}
