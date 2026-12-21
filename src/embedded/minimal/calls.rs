//! Normalize provider variations before replaying the assistant turn.
use serde_json::Value;
use std::collections::HashSet;

pub(super) fn normalize(mut msg: Value, step: u32) -> Value {
    let mut ids = HashSet::new();
    if let Some(calls) = msg.get_mut("tool_calls").and_then(Value::as_array_mut) {
        for (index, call) in calls.iter_mut().enumerate() {
            if !call.is_object() {
                continue;
            }
            let id = call["id"].as_str().unwrap_or("").trim().to_owned();
            if id.is_empty() || !ids.insert(id.clone()) {
                let mut replacement = format!("gen_{step}_{index}");
                while !ids.insert(replacement.clone()) {
                    replacement.push('_');
                }
                call["id"] = replacement.into();
            } else {
                call["id"] = id.into();
            }
            if let Some(args) = call.pointer_mut("/function/arguments") {
                if args.is_object() {
                    *args = Value::String(args.to_string());
                }
            }
        }
    }
    msg
}

pub(super) fn arguments(call: &Value) -> Result<Value, String> {
    let name = call["function"]["name"].as_str().unwrap_or("");
    let args = call["function"]["arguments"]
        .as_str()
        .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
        .filter(Value::is_object)
        .ok_or_else(|| format!("Invalid {name} arguments. Retry with one JSON object."))?;
    let required: &[&str] = match name {
        "file_read" => &["path"],
        "file_edit" => &["path", "old_text", "new_text"],
        "shell" => &["command"],
        "repl" => &["code"],
        "grep_search" => &["pattern"],
        "corpus" | "probe" | "edit" | "quant" | "memory" | "harness" | "eval" | "fs" | "code"
        | "hanzo" | "browser" | "computer" => &["op"],
        "mount_tool" => &["name"],
        _ => &[],
    };
    for key in required {
        if !args[*key]
            .as_str()
            .is_some_and(|s| matches!(*key, "old_text" | "new_text") || !s.trim().is_empty())
        {
            return Err(format!(
                "Retry {name} with string field {key}. Required fields: {}",
                required.join(", ")
            ));
        }
    }
    if name == "shell" {
        if args.get("workdir").is_some_and(|v| !v.is_string()) {
            return Err("Retry shell with a relative workdir string or omit workdir.".into());
        }
        if args
            .get("timeout_secs")
            .is_some_and(|v| v.as_u64().unwrap_or(0) == 0)
        {
            return Err("Retry shell with a positive integer timeout_secs.".into());
        }
    }
    if name == "repl" {
        if let Some(v) = args.get("lang") {
            let Some(s) = v.as_str() else {
                return Err(
                    "Retry repl with string lang in [py, ts, js, rs, go, cpp, sh] or omit lang."
                        .into(),
                );
            };
            if let Err(err) = super::repl::ReplLang::parse(Some(s)) {
                return Err(format!("Retry repl: {err}"));
            }
        }
        if args.get("reset").is_some_and(|v| !v.is_boolean()) {
            return Err("Retry repl with a boolean reset flag or omit reset.".into());
        }
        if args
            .get("timeout_secs")
            .is_some_and(|v| v.as_u64().unwrap_or(0) == 0)
        {
            return Err("Retry repl with a positive integer timeout_secs.".into());
        }
    }
    Ok(args)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parallel_object_calls_round_trip_with_distinct_ids() {
        let call = json!({"id":"same","function":{"name":"shell","arguments":{"command":"pwd"}}});
        let msg = normalize(
            json!({"tool_calls":[call,call,{"function":{"name":"shell","arguments":"{\"command\":\"ls\"}"}}]}),
            1,
        );
        let calls = msg["tool_calls"].as_array().unwrap();
        assert_eq!(
            calls
                .iter()
                .map(|c| c["id"].as_str().unwrap())
                .collect::<HashSet<_>>()
                .len(),
            3
        );
        assert_eq!(arguments(&calls[0]).unwrap()["command"], "pwd");
        assert_eq!(arguments(&calls[2]).unwrap()["command"], "ls");
        assert!(calls[0]["function"]["arguments"].is_string());
    }

    #[test]
    fn incomplete_edits_must_retry_before_writing() {
        for raw in [
            r#"{"path":"a"}"#,
            r#"{"path":"a","old_text":"x"}"#,
            "[]",
            "{",
        ] {
            assert!(arguments(&json!({"function":{"name":"file_edit","arguments":raw}})).is_err());
        }
        let corrected = json!({"function":{"name":"file_edit","arguments":r#"{"path":"a","old_text":"x","new_text":""}"#}});
        assert!(arguments(&corrected).is_ok());
    }

    #[test]
    fn invalid_shell_options_do_not_silently_change_execution() {
        for args in [
            json!({"command":" "}),
            json!({"command":"pwd","workdir":false}),
            json!({"command":"pwd","timeout_secs":-1}),
        ] {
            assert!(
                arguments(&json!({"function":{"name":"shell","arguments":args.to_string()}}))
                    .is_err()
            );
        }
    }

    #[test]
    fn invalid_repl_options_and_lang_p_are_rejected() {
        for args in [
            json!({"code":" "}),
            json!({"code":"1+1","lang":"p"}),
            json!({"code":"1+1","lang":"python"}),
            json!({"code":"1+1","lang":123}),
            json!({"code":"1+1","reset":"yes"}),
            json!({"code":"1+1","timeout_secs":0}),
        ] {
            assert!(
                arguments(&json!({"function":{"name":"repl","arguments":args.to_string()}}))
                    .is_err(),
                "expected error for {args}"
            );
        }
        for valid in [
            json!({"code":"1+1"}),
            json!({"code":"1+1","lang":"py","reset":true,"timeout_secs":10}),
            json!({"code":"console.log(1)","lang":"js"}),
        ] {
            assert!(
                arguments(&json!({"function":{"name":"repl","arguments":valid.to_string()}}))
                    .is_ok(),
                "expected ok for {valid}"
            );
        }
    }
}
