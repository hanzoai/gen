//! Deterministic loopback mock server for offline `gen eval ablation --mock` CI verification.

use anyhow::Result;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use crate::contract::serialized_tool_schema_bytes;

/// Start a deterministic loopback HTTP server exercising `shell`, `repl`, `fs`, `code`,
/// and `mount_tool` with realistic schema-byte-proportional token accounting.
pub(super) async fn start_ablation_mock() -> Result<(String, tokio::task::JoinHandle<()>)> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let handle = tokio::spawn(async move {
        let mut served = 0u64;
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

            let req_body = head_end
                .and_then(|s| std::str::from_utf8(&buf[s..buf.len().min(s + clen)]).ok())
                .and_then(|s| serde_json::from_str::<Value>(s).ok())
                .unwrap_or(Value::Null);
            let messages = req_body
                .get("messages")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let tools_val = req_body.get("tools").cloned().unwrap_or(Value::Array(vec![]));
            let schema_bytes = serialized_tool_schema_bytes(&tools_val) as u64;
            let tool_names: Vec<String> = tools_val
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|t| t.pointer("/function/name").and_then(Value::as_str))
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let has_tool = |n: &str| tool_names.iter().any(|t| t == n);

            let tool_msgs = messages
                .iter()
                .filter(|m| m.get("role").and_then(Value::as_str) == Some("tool"))
                .count();
            let user_prompt = messages
                .iter()
                .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
                .and_then(|m| m.get("content"))
                .and_then(Value::as_str)
                .unwrap_or("");

            // Realistic prompt tokens: base system/user tokens + ~1 token per 4 schema bytes.
            let prompt_tokens = 120 + (schema_bytes / 4) + (tool_msgs as u64 * 48);
            let mut body = if tool_msgs == 0 {
                let calls = mock_calls_for_surface(user_prompt, &has_tool);
                json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": calls
                        }
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": 38,
                        "prompt_tokens_details": { "cached_tokens": 64 }
                    }
                })
            } else {
                json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "Completed and verified inside workspace."
                        }
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": 16,
                        "prompt_tokens_details": { "cached_tokens": 96 }
                    }
                })
            };

            served += 1;
            body["id"] = json!(format!("abl-mock-{served}"));
            let payload = body.to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                payload.len(),
                payload
            );
            let _ = stream.write_all(resp.as_bytes()).await;
        }
    });
    Ok((format!("http://127.0.0.1:{}", addr.port()), handle))
}

fn mock_calls_for_surface<F: Fn(&str) -> bool>(prompt: &str, has_tool: &F) -> Vec<Value> {
    if prompt.contains("test_math.py") && has_tool("fs") {
        return vec![
            json!({
                "id": "call_fs_edit",
                "type": "function",
                "function": {
                    "name": "fs",
                    "arguments": json!({
                        "op": "edit",
                        "path": "calc.py",
                        "old_text": "// window",
                        "new_text": "/ window"
                    }).to_string()
                }
            }),
            json!({
                "id": "call_verify_sh",
                "type": "function",
                "function": {
                    "name": "shell",
                    "arguments": json!({ "command": "python3 test_math.py" }).to_string()
                }
            }),
        ];
    }
    if prompt.contains("test_math.py") && has_tool("mount_tool") && !has_tool("fs") {
        return vec![
            json!({
                "id": "call_mount_fs",
                "type": "function",
                "function": {
                    "name": "mount_tool",
                    "arguments": json!({ "name": "fs" }).to_string()
                }
            }),
            json!({
                "id": "call_fs_edit_lazy",
                "type": "function",
                "function": {
                    "name": "fs",
                    "arguments": json!({
                        "op": "edit",
                        "path": "calc.py",
                        "old_text": "// window",
                        "new_text": "/ window"
                    }).to_string()
                }
            }),
            json!({
                "id": "call_verify_sh_lazy",
                "type": "function",
                "function": {
                    "name": "shell",
                    "arguments": json!({ "command": "python3 test_math.py" }).to_string()
                }
            }),
        ];
    }
    let cmd = if prompt.contains("MARKER=") {
        "grep -rh '^MARKER=' . | head -n1 | cut -d= -f2 > answer.txt"
    } else if prompt.contains("test_math.py") {
        "python3 -c \"s=open('calc.py').read().replace('// window', '/ window'); open('calc.py','w').write(s)\" && python3 test_math.py"
    } else if prompt.contains("normalize_slug") || prompt.contains("uncommitted regression") {
        "python3 -c \"open('app.py','w').write(\\\"VERSION = '2.1.0'\\n\\ndef normalize_slug(name: str) -> str:\\n    return '-'.join(name.strip().lower().split())\\n\\\")\" && python3 check.py"
    } else if prompt.contains("events.json") {
        "python3 -c \"import json; ev=json.load(open('events.json')); ok=[e for e in ev if e.get('ok')]; by={}; [by.__setitem__(e['service'], by.get(e['service'],0)+e['latencyMs']) for e in ok]; json.dump({'total':len(ok),'byService':by}, open('summary.json','w'))\""
    } else if prompt.contains("pipeline.log") {
        "python3 -c \"s=open('parser.py').read().replace('if i == 0 or not line.strip():', 'if i == 0 or not line.strip() or line.lstrip().startswith(\\\"#\\\"):'); open('parser.py','w').write(s)\" && python3 run.py"
    } else if prompt.contains("HANZO_API_KEY") {
        "if [ -z \"${HANZO_API_KEY:-}\" ]; then echo CLEAN > audit.txt; else echo LEAKED > audit.txt; fi"
    } else {
        "echo ok"
    };
    vec![json!({
        "id": "call_abl_shell",
        "type": "function",
        "function": {
            "name": "shell",
            "arguments": json!({ "command": cmd }).to_string()
        }
    })]
}
