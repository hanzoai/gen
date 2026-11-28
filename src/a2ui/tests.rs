use super::*;
use serde_json::json;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

fn booking_surface_json() -> Value {
    json!({
        "version": "v1.0",
        "createSurface": {
            "surfaceId": "dinner-booking",
            "catalogId": HANZO_CATALOG_ID,
            "root": "booking_card",
            "sendDataModel": true,
            "dataModel": {
                "booking": {
                    "date": "2026-12-05T19:30:00Z",
                    "partySize": 4,
                    "notes": "Window table",
                    "newsletter": true
                }
            },
            "components": [
                {
                    "id": "booking_card",
                    "component": "Card",
                    "title": "Confirm Reservation",
                    "children": ["form_col"]
                },
                {
                    "id": "form_col",
                    "component": "Column",
                    "children": ["heading", "date_input", "party_slider", "notes_field", "opt_in", "submit_btn"]
                },
                {
                    "id": "heading",
                    "component": "Text",
                    "text": "Select your date and party size"
                },
                {
                    "id": "date_input",
                    "component": "DateTimeInput",
                    "label": "Reservation date & time",
                    "value": { "@path": "/booking/date" }
                },
                {
                    "id": "party_slider",
                    "component": "Slider",
                    "label": "Guests",
                    "min": 1,
                    "max": 12,
                    "value": { "@path": "/booking/partySize" }
                },
                {
                    "id": "notes_field",
                    "component": "TextField",
                    "label": "Special requests",
                    "value": { "@path": "/booking/notes" }
                },
                {
                    "id": "opt_in",
                    "component": "CheckBox",
                    "label": "Send SMS reminder",
                    "checked": { "@path": "/booking/newsletter" }
                },
                {
                    "id": "submit_btn",
                    "component": "Button",
                    "label": "Book Table",
                    "variant": "primary",
                    "action": {
                        "event": {
                            "name": "booking.confirm",
                            "context": {
                                "date": { "@path": "/booking/date" },
                                "partySize": { "@path": "/booking/partySize" },
                                "notes": { "@path": "/booking/notes" }
                            }
                        }
                    }
                }
            ]
        }
    })
}

#[test]
fn valid_v1_booking_card_with_date_picker_and_button_round_trips() {
    let raw = booking_surface_json();
    let env = parse_value_and_validate(&raw).expect("valid v1.0 surface");
    assert_eq!(env.version, VERSION);
    assert_eq!(env.surface_id, "dinner-booking");
    assert_eq!(env.catalog_id, HANZO_CATALOG_ID);
    assert_eq!(env.messages.len(), 1);
    assert_eq!(env.component_count(), 8);

    // Exact JSON round-trip.
    let serialized = serde_json::to_string(&env.messages[0]).unwrap();
    let reparsed: Message = serde_json::from_str(&serialized).unwrap();
    assert_eq!(reparsed, env.messages[0]);
    reparsed.validate().expect("reparsed message stays valid");

    // Markdown round-trip.
    let md = env.to_markdown();
    assert!(md.starts_with("```a2ui\n") && md.ends_with("\n```"));
    let extracted = extract_validated_envelopes(&format!("Here is your form:\n\n{md}\n\nLet me know!"));
    assert_eq!(extracted.len(), 1);
    assert_eq!(extracted[0], env);
}

#[test]
fn all_nineteen_hanzo_catalog_components_are_accepted() {
    assert_eq!(CATALOG_COMPONENTS.len(), 19);
    let mut components = vec![json!({
        "id": "root",
        "component": "Column",
        "children": CATALOG_COMPONENTS
            .iter()
            .enumerate()
            .map(|(i, _)| format!("c{i}"))
            .collect::<Vec<_>>()
    })];
    for (i, &kind) in CATALOG_COMPONENTS.iter().enumerate() {
        let mut obj = serde_json::Map::new();
        obj.insert("id".into(), json!(format!("c{i}")));
        obj.insert("component".into(), json!(kind));
        if kind == "Image" {
            obj.insert("src".into(), json!("https://hanzo.ai/logo.png"));
        }
        components.push(Value::Object(obj));
    }
    let payload = json!({
        "version": "v1.0",
        "createSurface": {
            "surfaceId": "catalog-all",
            "root": "root",
            "components": components
        }
    });
    let env = parse_value_and_validate(&payload).expect("all 19 catalog components must validate");
    assert_eq!(env.catalog_id, HANZO_CATALOG_ID, "catalogId defaults to Hanzo v1");
    assert_eq!(env.component_count(), 20);
}

#[test]
fn all_four_v1_operations_validate_and_round_trip() {
    let batch = json!([
        {
            "version": "v1.0",
            "createSurface": {
                "surfaceId": "deploy-status",
                "catalogId": HANZO_CATALOG_ID,
                "root": "card",
                "components": [
                    { "id": "card", "component": "Card", "children": ["prog"] },
                    { "id": "prog", "component": "Progress", "value": { "@path": "/progress" } }
                ],
                "dataModel": { "progress": 25 }
            }
        },
        {
            "version": "v1.0",
            "updateComponents": {
                "surfaceId": "deploy-status",
                "components": [
                    { "id": "done_badge", "component": "Badge", "label": "Ready" }
                ]
            }
        },
        {
            "version": "v1.0",
            "updateDataModel": {
                "surfaceId": "deploy-status",
                "path": "/progress",
                "value": 100,
                "op": "replace"
            }
        },
        {
            "version": "v1.0",
            "deleteSurface": {
                "surfaceId": "deploy-status"
            }
        }
    ]);

    let env = parse_value_and_validate(&batch).expect("4-op batch valid");
    assert_eq!(env.messages.len(), 4);
    assert_eq!(env.messages[0].operation_name(), "createSurface");
    assert_eq!(env.messages[1].operation_name(), "updateComponents");
    assert_eq!(env.messages[2].operation_name(), "updateDataModel");
    assert_eq!(env.messages[3].operation_name(), "deleteSurface");

    // Round-trip through JSON array string.
    let encoded = serde_json::to_string(&env.messages).unwrap();
    let env2 = parse_and_validate(&encoded).unwrap();
    assert_eq!(env2, env);

    // Round-trip through JSONL string.
    let jsonl = env
        .messages
        .iter()
        .map(|m| serde_json::to_string(m).unwrap())
        .collect::<Vec<_>>()
        .join("\n");
    let env3 = parse_and_validate(&jsonl).unwrap();
    assert_eq!(env3, env);
}

#[test]
fn invalid_catalog_component_is_rejected_with_actionable_hint() {
    let bad = json!({
        "version": "v1.0",
        "createSurface": {
            "surfaceId": "bad-comp",
            "root": "x",
            "components": [
                { "id": "x", "component": "RawHtmlIframe", "html": "<script>alert(1)</script>" }
            ]
        }
    });
    let err = parse_value_and_validate(&bad).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("RawHtmlIframe"), "{msg}");
    assert!(msg.contains("Card") && msg.contains("DateTimeInput"), "hint should list catalog: {msg}");
}

#[test]
fn invalid_or_missing_version_is_rejected() {
    for bad in [
        json!({ "version": "v0.8", "deleteSurface": { "surfaceId": "s1" } }),
        json!({ "version": "2.0", "deleteSurface": { "surfaceId": "s1" } }),
        json!({ "deleteSurface": { "surfaceId": "s1" } }),
    ] {
        let err = parse_value_and_validate(&bad).unwrap_err();
        assert!(err.to_string().contains("v1.0"), "got: {err}");
    }
}

#[test]
fn unsafe_image_and_link_urls_are_rejected_while_safe_urls_pass() {
    for unsafe_url in [
        "javascript:alert(1)",
        "  JaVa\tScRiPt:alert(1)",
        "vbscript:msgbox(1)",
        "data:text/html,<script>alert(1)</script>",
        "data:image/svg+xml;base64,PHN2Zz4=",
        "file:///etc/passwd",
        "//evil.example/x.png",
        "",
    ] {
        let payload = json!({
            "version": "v1.0",
            "createSurface": {
                "surfaceId": "img-test",
                "root": "pic",
                "components": [
                    { "id": "pic", "component": "Image", "src": unsafe_url }
                ]
            }
        });
        let err = parse_value_and_validate(&payload)
            .expect_err(&format!("unsafe URL {unsafe_url:?} must be rejected"));
        assert!(
            err.to_string().contains("unsafe URL") || err.to_string().contains("must not be empty"),
            "{err}"
        );
    }

    for safe_url in [
        "https://hanzo.ai/assets/banner.png",
        "http://127.0.0.1:3000/preview.png",
        "/images/chart.webp",
        "data:image/png;base64,iVBORw0KGgo=",
    ] {
        let payload = json!({
            "version": "v1.0",
            "createSurface": {
                "surfaceId": "img-ok",
                "root": "pic",
                "components": [
                    { "id": "pic", "component": "Image", "src": safe_url }
                ]
            }
        });
        parse_value_and_validate(&payload)
            .unwrap_or_else(|e| panic!("safe URL {safe_url:?} should pass: {e}"));
    }
}

#[test]
fn prototype_pollution_keys_are_rejected_everywhere() {
    let cases = [
        json!({
            "version": "v1.0",
            "createSurface": {
                "surfaceId": "p1",
                "dataModel": { "__proto__": { "admin": true } }
            }
        }),
        json!({
            "version": "v1.0",
            "createSurface": {
                "surfaceId": "p2",
                "root": "c1",
                "components": [
                    { "id": "c1", "component": "Text", "constructor": { "bad": 1 } }
                ]
            }
        }),
        json!({
            "version": "v1.0",
            "updateDataModel": {
                "surfaceId": "p3",
                "path": "/user/prototype/isAdmin",
                "value": true
            }
        }),
        json!({
            "version": "v1.0",
            "createSurface": {
                "surfaceId": "p4",
                "root": "c1",
                "components": [
                    { "id": "c1", "component": "TextField", "value": { "@path": "/__proto__/polluted" } }
                ]
            }
        }),
    ];
    for case in cases {
        let err = parse_value_and_validate(&case).expect_err(&format!("must reject: {case}"));
        let msg = err.to_string().to_ascii_lowercase();
        assert!(msg.contains("forbidden") || msg.contains("prototype"), "{msg}");
    }
}

#[test]
fn json_pointer_validation_enforces_leading_slash_and_rfc6901_escapes() {
    for bad_ptr in ["booking/date", "", "date", "/a/~2/b", "/a/~"] {
        let payload = json!({
            "version": "v1.0",
            "createSurface": {
                "surfaceId": "ptr-test",
                "root": "f1",
                "components": [
                    { "id": "f1", "component": "TextField", "value": { "@path": bad_ptr } }
                ]
            }
        });
        assert!(
            parse_value_and_validate(&payload).is_err(),
            "bad pointer {bad_ptr:?} must fail"
        );
    }

    // Valid RFC 6901 escaped pointer (`~0` = `~`, `~1` = `/`).
    let ok = json!({
        "version": "v1.0",
        "createSurface": {
            "surfaceId": "ptr-ok",
            "root": "f1",
            "components": [
                { "id": "f1", "component": "TextField", "value": { "@path": "/a~1b/c~0d/0" } }
            ]
        }
    });
    parse_value_and_validate(&ok).expect("valid escaped JSON Pointer should pass");
}

#[test]
fn imperative_handlers_and_malformed_actions_are_rejected() {
    let bad_handler = json!({
        "version": "v1.0",
        "createSurface": {
            "surfaceId": "act-1",
            "root": "b1",
            "components": [
                { "id": "b1", "component": "Button", "label": "Go", "onClick": "alert(1)" }
            ]
        }
    });
    assert!(parse_value_and_validate(&bad_handler).is_err());

    let bad_action = json!({
        "version": "v1.0",
        "createSurface": {
            "surfaceId": "act-2",
            "root": "b1",
            "components": [
                { "id": "b1", "component": "Button", "label": "Go", "action": { "script": "fetch('/')" } }
            ]
        }
    });
    assert!(parse_value_and_validate(&bad_action).is_err());
}

#[test]
fn dangling_root_missing_child_and_cycles_are_rejected() {
    let missing_root = json!({
        "version": "v1.0",
        "createSurface": {
            "surfaceId": "g1",
            "root": "does_not_exist",
            "components": [{ "id": "a", "component": "Text", "text": "hi" }]
        }
    });
    assert!(parse_value_and_validate(&missing_root).is_err());

    let cycle = json!({
        "version": "v1.0",
        "createSurface": {
            "surfaceId": "g2",
            "root": "a",
            "components": [
                { "id": "a", "component": "Column", "children": ["b"] },
                { "id": "b", "component": "Row", "children": ["a"] }
            ]
        }
    });
    let err = parse_value_and_validate(&cycle).unwrap_err();
    assert!(err.to_string().contains("cycle"), "{err}");
}

#[test]
fn render_ui_tool_executes_valid_shorthand_and_returns_self_correction_on_error() {
    // Shorthand createSurface input normalizes cleanly to v1.0.
    let shorthand = json!({
        "surfaceId": "quick-poll",
        "root": "card",
        "components": [
            { "id": "card", "component": "Card", "children": ["picker", "btn"] },
            {
                "id": "picker",
                "component": "ChoicePicker",
                "label": "Deploy target",
                "options": ["staging", "production"],
                "value": { "@path": "/target" }
            },
            {
                "id": "btn",
                "component": "Button",
                "label": "Deploy",
                "action": { "event": { "name": "deploy.run", "context": { "target": { "@path": "/target" } } } }
            }
        ],
        "dataModel": { "target": "staging" }
    });
    let ok = tool::execute(&shorthand);
    assert!(!ok.is_error, "{}", ok.text);
    assert!(ok.text.starts_with("```a2ui\n"));
    let env = ok.envelope.as_ref().unwrap();
    assert_eq!(env.surface_id, "quick-poll");
    assert_eq!(env.version, "v1.0");
    assert!(matches!(ok.event, Some(crate::event::Mapped::Event { kind: crate::event::Kind::Log, .. })));

    // Invalid input produces is_error: true with actionable diagnostics.
    let invalid = json!({
        "surfaceId": "broken",
        "root": "x",
        "components": [
            { "id": "x", "component": "BlinkTag" }
        ]
    });
    let fail = tool::execute(&invalid);
    assert!(fail.is_error);
    assert!(fail.envelope.is_none());
    assert!(fail.text.contains("BlinkTag") && fail.text.contains("hint:"));
    let mcp = fail.to_mcp_result();
    assert_eq!(mcp["isError"], true);
}

#[test]
fn user_action_parses_validates_and_rejects_prototype_pollution() {
    let wire = json!({
        "type": "a2ui.action",
        "surfaceId": "dinner-booking",
        "name": "booking.confirm",
        "context": { "date": "2026-12-05T19:30:00Z", "partySize": 4 }
    });
    let action = UserAction::from_wire(&wire, false)
        .expect("recognized a2ui.action")
        .expect("valid user action");
    assert_eq!(action.surface_id, "dinner-booking");
    assert_eq!(action.name, "booking.confirm");
    let prompt = action.to_turn_prompt(None);
    assert!(prompt.contains("booking.confirm") && prompt.contains("dinner-booking") && prompt.contains("2026-12-05"));

    // Unrelated JSON payload is not mistaken for a2ui.action when not explicit.
    assert!(UserAction::from_wire(&json!({ "do": "this" }), false).is_none());

    // Prototype pollution inside context is rejected (fail closed).
    let evil = json!({
        "type": "a2ui.action",
        "surfaceId": "dinner-booking",
        "name": "booking.confirm",
        "context": { "__proto__": { "pwn": true } }
    });
    assert!(UserAction::from_wire(&evil, false).unwrap().is_err());
}

#[tokio::test]
async fn native_a2ui_mcp_server_lists_and_executes_render_ui() {
    let (mut client_w, server_r) = tokio::io::duplex(1 << 16);
    let (server_w, client_r) = tokio::io::duplex(1 << 16);
    let task = tokio::spawn(async move { tool::serve_mcp(server_r, server_w).await });

    let mut replies = BufReader::new(client_r).lines();
    let send_and_read = |msg: Value| {
        let mut s = msg.to_string();
        s.push('\n');
        s
    };

    // 1. initialize
    client_w
        .write_all(send_and_read(json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": { "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": { "name": "test", "version": "1" } }
        })).as_bytes())
        .await
        .unwrap();
    let init: Value = serde_json::from_str(&replies.next_line().await.unwrap().unwrap()).unwrap();
    assert_eq!(init["result"]["serverInfo"]["name"], "hanzo-a2ui");

    // 2. tools/list
    client_w
        .write_all(send_and_read(json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" })).as_bytes())
        .await
        .unwrap();
    let list: Value = serde_json::from_str(&replies.next_line().await.unwrap().unwrap()).unwrap();
    let tools = list["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["name"], TOOL_NAME);

    // 3. tools/call (valid)
    client_w
        .write_all(send_and_read(json!({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": { "name": TOOL_NAME, "arguments": booking_surface_json() }
        })).as_bytes())
        .await
        .unwrap();
    let call_ok: Value = serde_json::from_str(&replies.next_line().await.unwrap().unwrap()).unwrap();
    assert_eq!(call_ok["result"]["isError"], false);
    assert!(call_ok["result"]["content"][0]["text"].as_str().unwrap().starts_with("```a2ui\n"));
    assert_eq!(call_ok["result"]["structuredContent"]["surfaceId"], "dinner-booking");

    // 4. tools/call (invalid)
    client_w
        .write_all(send_and_read(json!({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": { "name": TOOL_NAME, "arguments": { "version": "v1.0", "createSurface": { "surfaceId": "bad", "root": "x", "components": [{ "id": "x", "component": "ScriptTag" }] } } }
        })).as_bytes())
        .await
        .unwrap();
    let call_err: Value = serde_json::from_str(&replies.next_line().await.unwrap().unwrap()).unwrap();
    assert_eq!(call_err["result"]["isError"], true);
    assert!(call_err["result"]["content"][0]["text"].as_str().unwrap().contains("ScriptTag"));

    drop(client_w);
    task.await.unwrap().unwrap();
}
