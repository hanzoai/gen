//! Native `render_ui` agent tool for A2UI 1.0 + lightweight stdio MCP server.
//!
//! Exposes a single canonical tool (`render_ui`) that:
//! 1. Accepts A2UI 1.0 messages (`createSurface`, `updateComponents`,
//!    `updateDataModel`, `deleteSurface`), a batch `{ "messages": [...] }`, or
//!    shorthand `createSurface` fields (`surfaceId`, `root`, `components`, `dataModel`).
//! 2. Runs the zero-trust A2UI 1.0 validator, returning clear actionable errors
//!    (`isError: true`) on malformed payloads so the model self-corrects.
//! 3. Emits both a fenced ```` ```a2ui ```` markdown block (for markdown chat
//!    transcripts rendered by `@hanzo/ui/a2ui`) and a structured [`Mapped`]
//!    harness event (for streaming UI clients).

use anyhow::Result;
use serde_json::{json, Map, Value};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};

use crate::event::Mapped;

use super::{
    parse_value_and_validate, validate, Envelope, ValidationError, CATALOG_COMPONENTS,
    HANZO_CATALOG_ID, TOOL_NAME, VERSION,
};

/// Return true if `name` identifies the native A2UI tool (bare or MCP-qualified).
pub fn is_a2ui_tool_name(name: &str) -> bool {
    let trimmed = name.trim();
    if trimmed.eq_ignore_ascii_case(TOOL_NAME) || trimmed.eq_ignore_ascii_case("a2ui") {
        return true;
    }
    let tail = trimmed
        .rsplit(['/', ':'])
        .next()
        .unwrap_or(trimmed);
    let tail = tail.rsplit("__").next().unwrap_or(tail);
    tail.eq_ignore_ascii_case(TOOL_NAME) || tail.eq_ignore_ascii_case("a2ui")
}

/// Concise system-prompt instructions teaching agents how to emit A2UI 1.0 surfaces.
pub fn system_prompt_guide() -> &'static str {
    concat!(
        "You can render rich interactive interfaces natively with Google A2UI 1.0 ",
        "using the `render_ui` tool or a fenced ```a2ui JSON block.\n",
        "- Always set \"version\": \"v1.0\" and \"catalogId\": \"https://hanzo.ai/a2ui/catalog/v1\".\n",
        "- Operations: createSurface, updateComponents, updateDataModel, deleteSurface.\n",
        "- Allowed components: Card, Column, Row, List, Tabs, Modal, Divider, Text, Image, Icon, ",
        "Badge, Progress, Button, TextField, DateTimeInput, CheckBox, Switch, ChoicePicker, Slider.\n",
        "- Bind reactive values with { \"@path\": \"/pointer\" } (RFC 6901 JSON Pointer starting with '/').\n",
        "- Wire interactive buttons/controls with zero-trust actions: ",
        "{ \"action\": { \"event\": { \"name\": \"...\", \"context\": { ... } } } }.\n",
        "- Never emit javascript:/vbscript:/file: URLs or inline script handlers."
    )
}

/// JSON-Schema / MCP tool definition for `render_ui`.
pub fn definition() -> Value {
    json!({
        "name": TOOL_NAME,
        "description": "Render or update an interactive Google A2UI 1.0 interface (cards, forms, date pickers, buttons, checkboxes, sliders, tabs, lists) inside /chat and /dev conversations using the Hanzo catalog (https://hanzo.ai/a2ui/catalog/v1).",
        "inputSchema": {
            "type": "object",
            "additionalProperties": true,
            "properties": {
                "version": {
                    "type": "string",
                    "const": VERSION,
                    "description": "A2UI protocol version (must be \"v1.0\")."
                },
                "createSurface": {
                    "type": "object",
                    "description": "Create or replace an interactive UI surface.",
                    "required": ["surfaceId"],
                    "properties": {
                        "surfaceId": { "type": "string" },
                        "catalogId": { "type": "string", "default": HANZO_CATALOG_ID },
                        "root": { "type": "string" },
                        "components": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["id", "component"],
                                "properties": {
                                    "id": { "type": "string" },
                                    "component": {
                                        "type": "string",
                                        "enum": CATALOG_COMPONENTS
                                    }
                                }
                            }
                        },
                        "dataModel": { "type": "object" },
                        "sendDataModel": { "type": "boolean" }
                    }
                },
                "updateComponents": {
                    "type": "object",
                    "description": "Incrementally update components on an existing surface.",
                    "required": ["surfaceId", "components"]
                },
                "updateDataModel": {
                    "type": "object",
                    "description": "Mutate the surface dataModel at an RFC 6901 JSON Pointer starting with '/'.",
                    "required": ["surfaceId"],
                    "properties": {
                        "surfaceId": { "type": "string" },
                        "path": { "type": "string", "pattern": "^/" },
                        "value": {},
                        "op": { "type": "string", "enum": ["replace", "add", "remove"] }
                    }
                },
                "deleteSurface": {
                    "type": "object",
                    "description": "Remove an existing surface.",
                    "required": ["surfaceId"]
                },
                "messages": {
                    "type": "array",
                    "description": "Ordered batch of A2UI v1.0 messages targeting the same surfaceId."
                },
                "surfaceId": {
                    "type": "string",
                    "description": "Shorthand createSurface surfaceId when passing flat fields."
                },
                "catalogId": { "type": "string", "default": HANZO_CATALOG_ID },
                "root": { "type": "string" },
                "components": { "type": "array" },
                "dataModel": { "type": "object" },
                "sendDataModel": { "type": "boolean" }
            }
        }
    })
}

/// Structured outcome of executing [`TOOL_NAME`].
#[derive(Debug, Clone, PartialEq)]
pub struct ToolResult {
    pub is_error: bool,
    /// Fenced ```` ```a2ui ```` markdown block on success, or actionable errors on failure.
    pub text: String,
    /// Validated A2UI 1.0 envelope on success.
    pub envelope: Option<Envelope>,
    /// Normalized harness event ready for session streaming on success.
    pub event: Option<Mapped>,
}

impl ToolResult {
    fn ok(envelope: Envelope) -> Self {
        let text = envelope.to_markdown();
        let event = Mapped::a2ui(&envelope);
        Self {
            is_error: false,
            text,
            envelope: Some(envelope),
            event: Some(event),
        }
    }

    fn err(error: ValidationError) -> Self {
        Self {
            is_error: true,
            text: error.to_string(),
            envelope: None,
            event: None,
        }
    }

    /// Encode as an MCP `tools/call` `result` object.
    pub fn to_mcp_result(&self) -> Value {
        let mut out = json!({
            "content": [{ "type": "text", "text": self.text }],
            "isError": self.is_error,
        });
        if let Some(env) = &self.envelope {
            out["structuredContent"] = serde_json::to_value(env).unwrap_or(Value::Null);
        }
        out
    }
}

/// Normalize shorthand tool inputs into canonical A2UI 1.0 message JSON before strict validation.
fn normalize_tool_input(arguments: &Value) -> Result<Value, ValidationError> {
    validate::check_raw_safety(arguments, "$")?;
    let Some(obj) = arguments.as_object() else {
        return Err(ValidationError::single(
            "$",
            "render_ui arguments must be a JSON object",
            Some("Pass an A2UI v1.0 message ({ \"version\": \"v1.0\", \"createSurface\": { ... } }) or { \"surfaceId\", \"root\", \"components\" }."),
        ));
    };

    // Already a batch `{ "messages": [...] }` or explicit operation envelope.
    if obj.contains_key("messages")
        || obj.contains_key("createSurface")
        || obj.contains_key("updateComponents")
        || obj.contains_key("updateDataModel")
        || obj.contains_key("deleteSurface")
    {
        return Ok(arguments.clone());
    }

    // Shorthand flat createSurface: `{ "surfaceId": "...", "root": "...", "components": [...], ... }`.
    if obj.contains_key("surfaceId") {
        let version = match obj.get("version") {
            Some(Value::String(v)) => v.clone(),
            Some(_) => {
                return Err(ValidationError::single(
                    "$.version",
                    "version must be the string \"v1.0\"",
                    Some("Set \"version\": \"v1.0\" or omit it in shorthand createSurface calls."),
                ));
            }
            None => VERSION.to_string(),
        };
        let mut cs = Map::new();
        for (k, v) in obj {
            if k != "version" {
                cs.insert(k.clone(), v.clone());
            }
        }
        return Ok(json!({
            "version": version,
            "createSurface": Value::Object(cs),
        }));
    }

    Err(ValidationError::single(
        "$",
        "unrecognized render_ui input: missing A2UI operation or surfaceId",
        Some("Provide createSurface, updateComponents, updateDataModel, deleteSurface, messages[], or shorthand surfaceId/components."),
    ))
}

/// Validate and execute a `render_ui` tool call.
pub fn execute(arguments: &Value) -> ToolResult {
    match normalize_tool_input(arguments).and_then(|v| parse_value_and_validate(&v)) {
        Ok(envelope) => ToolResult::ok(envelope),
        Err(err) => ToolResult::err(err),
    }
}

/// Lightweight stdio MCP server exposing the native A2UI 1.0 `render_ui` tool
/// (`gen __a2ui`). Requires no external runtime and starts in <1 ms.
pub async fn serve_mcp<R, W>(input: R, mut output: W) -> Result<()>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let mut lines = BufReader::new(input).lines();
    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let Some(id) = msg.get("id") else {
            // JSON-RPC notification (e.g. notifications/initialized): no reply.
            continue;
        };
        let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
        let reply = match method {
            "initialize" => {
                let proto = msg
                    .pointer("/params/protocolVersion")
                    .and_then(Value::as_str)
                    .unwrap_or("2025-06-18");
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "protocolVersion": proto,
                        "capabilities": { "tools": {} },
                        "serverInfo": {
                            "name": "hanzo-a2ui",
                            "version": env!("CARGO_PKG_VERSION"),
                        },
                        "instructions": system_prompt_guide(),
                    }
                })
            }
            "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": [definition()] }
            }),
            "tools/call" => {
                let name = msg.pointer("/params/name").and_then(Value::as_str).unwrap_or("");
                if is_a2ui_tool_name(name) {
                    let args = msg.pointer("/params/arguments").cloned().unwrap_or_else(|| json!({}));
                    let res = execute(&args);
                    json!({ "jsonrpc": "2.0", "id": id, "result": res.to_mcp_result() })
                } else {
                    json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32602, "message": format!("unknown tool {name:?}; expected {TOOL_NAME:?}") }
                    })
                }
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("Method not found: {method}") }
            }),
        };
        let mut encoded = reply.to_string();
        encoded.push('\n');
        output.write_all(encoded.as_bytes()).await?;
        output.flush().await?;
    }
    Ok(())
}

/// Entry point of `gen __a2ui` over stdio.
pub async fn main() -> Result<()> {
    serve_mcp(tokio::io::stdin(), tokio::io::stdout()).await
}
