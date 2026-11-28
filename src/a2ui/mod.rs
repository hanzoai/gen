//! Native Google A2UI 1.0 protocol types, Hanzo catalog schema, validation,
//! markdown fenced-block helpers, incoming user actions, and agent tool support.
//!
//! Wire format follows Google's A2UI 1.0 specification (`version: "v1.0"`):
//! - `createSurface`    (`surfaceId`, `catalogId`, `root`, `components`, `dataModel`, `sendDataModel`)
//! - `updateComponents` (`surfaceId`, `components`)
//! - `updateDataModel`  (`surfaceId`, `path`, `value`, `op`)
//! - `deleteSurface`    (`surfaceId`)
//!
//! Default catalog: [`HANZO_CATALOG_ID`] (`"https://hanzo.ai/a2ui/catalog/v1"`),
//! rendered natively by `@hanzo/ui/a2ui` in `/chat` and `/dev`.

pub mod tool;
pub mod validate;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub use validate::{
    validate_envelope, validate_json_pointer, validate_message, validate_user_action,
    ValidationError, ValidationIssue,
};

/// Canonical A2UI protocol version emitted and accepted by Hanzo Gen.
pub const VERSION: &str = "v1.0";

/// Default Hanzo A2UI v1 component catalog URI.
pub const HANZO_CATALOG_ID: &str = "https://hanzo.ai/a2ui/catalog/v1";

/// Canonical agent tool name for emitting interactive A2UI surfaces.
pub const TOOL_NAME: &str = "render_ui";

/// Wire type tag for incoming user action payloads from rendered surfaces.
pub const USER_ACTION_TYPE: &str = "a2ui.action";

/// Allowlisted standard A2UI 1.0 component types in the Hanzo catalog.
pub const CATALOG_COMPONENTS: &[&str] = &[
    "Card",
    "Column",
    "Row",
    "List",
    "Tabs",
    "Modal",
    "Divider",
    "Text",
    "Image",
    "Icon",
    "Badge",
    "Progress",
    "Button",
    "TextField",
    "DateTimeInput",
    "CheckBox",
    "Switch",
    "ChoicePicker",
    "Slider",
];

fn default_catalog_id() -> String {
    HANZO_CATALOG_ID.to_string()
}

/// One A2UI 1.0 protocol message (`version: "v1.0"` + exactly one operation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub version: String,
    #[serde(flatten)]
    pub operation: Operation,
}

impl Message {
    /// Construct a `v1.0` `createSurface` message.
    pub fn create_surface(surface: CreateSurface) -> Self {
        Self {
            version: VERSION.to_string(),
            operation: Operation::CreateSurface(surface),
        }
    }

    /// Construct a `v1.0` `updateComponents` message.
    pub fn update_components(update: UpdateComponents) -> Self {
        Self {
            version: VERSION.to_string(),
            operation: Operation::UpdateComponents(update),
        }
    }

    /// Construct a `v1.0` `updateDataModel` message.
    pub fn update_data_model(update: UpdateDataModel) -> Self {
        Self {
            version: VERSION.to_string(),
            operation: Operation::UpdateDataModel(update),
        }
    }

    /// Construct a `v1.0` `deleteSurface` message.
    pub fn delete_surface(surface_id: impl Into<String>) -> Self {
        Self {
            version: VERSION.to_string(),
            operation: Operation::DeleteSurface(DeleteSurface {
                surface_id: surface_id.into(),
            }),
        }
    }

    /// The `surfaceId` targeted by this message.
    pub fn surface_id(&self) -> &str {
        match &self.operation {
            Operation::CreateSurface(s) => &s.surface_id,
            Operation::UpdateComponents(u) => &u.surface_id,
            Operation::UpdateDataModel(u) => &u.surface_id,
            Operation::DeleteSurface(d) => &d.surface_id,
        }
    }

    /// The catalog ID if this message declares one (`createSurface`).
    pub fn catalog_id(&self) -> Option<&str> {
        match &self.operation {
            Operation::CreateSurface(s) => Some(&s.catalog_id),
            _ => None,
        }
    }

    /// Number of components carried by this message (0 for data/delete ops).
    pub fn component_count(&self) -> usize {
        match &self.operation {
            Operation::CreateSurface(s) => s.components.len(),
            Operation::UpdateComponents(u) => u.components.len(),
            Operation::UpdateDataModel(_) | Operation::DeleteSurface(_) => 0,
        }
    }

    /// Wire operation name (`createSurface`, `updateComponents`, `updateDataModel`, `deleteSurface`).
    pub fn operation_name(&self) -> &'static str {
        match &self.operation {
            Operation::CreateSurface(_) => "createSurface",
            Operation::UpdateComponents(_) => "updateComponents",
            Operation::UpdateDataModel(_) => "updateDataModel",
            Operation::DeleteSurface(_) => "deleteSurface",
        }
    }

    /// Validate this message against the A2UI 1.0 zero-trust rules.
    pub fn validate(&self) -> Result<(), ValidationError> {
        validate_message(self)
    }
}

/// The four canonical A2UI 1.0 operations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Operation {
    CreateSurface(CreateSurface),
    UpdateComponents(UpdateComponents),
    UpdateDataModel(UpdateDataModel),
    DeleteSurface(DeleteSurface),
}

/// Initialize or replace a UI surface.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CreateSurface {
    pub surface_id: String,
    #[serde(default = "default_catalog_id")]
    pub catalog_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<Component>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_model: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub send_data_model: Option<bool>,
}

/// Incremental component update for an existing surface.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateComponents {
    pub surface_id: String,
    pub components: Vec<Component>,
}

/// JSON Pointer mutation operation on a surface's data model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DataModelOp {
    Replace,
    Add,
    Remove,
}

/// Update a surface's reactive data model at an RFC 6901 JSON Pointer `path`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateDataModel {
    pub surface_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub op: Option<DataModelOp>,
}

/// Remove a surface from the conversation view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeleteSurface {
    pub surface_id: String,
}

/// One flat-graph component node inside a surface.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Component {
    pub id: String,
    pub component: String,
    #[serde(flatten)]
    pub props: Map<String, Value>,
}

impl Component {
    /// Construct a component node with the given ID, catalog type, and props.
    pub fn new(id: impl Into<String>, component: impl Into<String>, props: Map<String, Value>) -> Self {
        Self {
            id: id.into(),
            component: component.into(),
            props,
        }
    }
}

/// Declarative reactive binding (`{ "@path": "/..." }`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PathBinding {
    #[serde(rename = "@path")]
    pub path: String,
}

/// Zero-trust declarative action (`{ "event": { "name": "...", "context": { ... } } }`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Action {
    pub event: ActionEvent,
}

/// Event payload dispatched when a user triggers an interactive component.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionEvent {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<Map<String, Value>>,
}

/// A validated A2UI 1.0 emission ready for streaming events and markdown rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Envelope {
    pub version: String,
    pub surface_id: String,
    pub catalog_id: String,
    pub messages: Vec<Message>,
}

impl Envelope {
    /// Build and validate an [`Envelope`] from one or more A2UI 1.0 messages.
    pub fn from_messages(messages: Vec<Message>) -> Result<Self, ValidationError> {
        validate_envelope(&messages)?;
        let surface_id = messages[0].surface_id().to_string();
        let catalog_id = messages
            .iter()
            .find_map(|m| m.catalog_id().map(str::to_string))
            .unwrap_or_else(default_catalog_id);
        Ok(Self {
            version: VERSION.to_string(),
            surface_id,
            catalog_id,
            messages,
        })
    }

    /// Total components across all messages in this envelope.
    pub fn component_count(&self) -> usize {
        self.messages.iter().map(Message::component_count).sum()
    }

    /// Render as a fenced ```` ```a2ui ```` markdown block compatible with `@hanzo/ui/a2ui`.
    ///
    /// A single message serializes as one JSON object; multiple messages serialize
    /// as a JSON array so both `JSON.parse` and streaming parsers consume it cleanly.
    pub fn to_markdown(&self) -> String {
        let body = if self.messages.len() == 1 {
            serde_json::to_string_pretty(&self.messages[0]).unwrap_or_else(|_| "{}".to_string())
        } else {
            serde_json::to_string_pretty(&self.messages).unwrap_or_else(|_| "[]".to_string())
        };
        format!("```a2ui\n{body}\n```")
    }
}

/// Incoming user interaction dispatched by `@hanzo/ui/a2ui` (`a2ui.action`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UserAction {
    pub surface_id: String,
    pub name: String,
    #[serde(default)]
    pub context: Map<String, Value>,
}

impl UserAction {
    /// Parse an incoming wire payload if it carries an `a2ui.action` object.
    ///
    /// Returns `None` when `value` is not tagged as `a2ui.action` (unless
    /// `explicit_command` is true, e.g. from `command == "a2ui.action"`).
    /// Returns `Some(Err(...))` when it claims to be an `a2ui.action` but fails
    /// deserialization or zero-trust validation (fail closed).
    pub fn from_wire(value: &Value, explicit_command: bool) -> Option<Result<Self, ValidationError>> {
        let obj = value.as_object()?;
        let is_tagged = obj.get("type").and_then(Value::as_str) == Some(USER_ACTION_TYPE);
        if !explicit_command && !is_tagged {
            return None;
        }
        let target = obj.get("action").filter(|v| v.is_object()).unwrap_or(value);
        if let Err(err) = validate::check_raw_safety(target, "$") {
            return Some(Err(err));
        }
        match serde_json::from_value::<UserAction>(target.clone()) {
            Ok(action) => match validate_user_action(&action) {
                Ok(()) => Some(Ok(action)),
                Err(err) => Some(Err(err)),
            },
            Err(err) => Some(Err(ValidationError::single(
                "$",
                format!("invalid a2ui.action payload: {err}"),
                Some("Provide { \"surfaceId\": \"...\", \"name\": \"...\", \"context\": { ... } }."),
            ))),
        }
    }

    /// Validate this user action against zero-trust safety rules.
    pub fn validate(&self) -> Result<(), ValidationError> {
        validate_user_action(self)
    }

    /// Format this user action as a structured turn prompt for an agent session.
    pub fn to_turn_prompt(&self, user_note: Option<&str>) -> String {
        let payload = serde_json::json!({
            "type": USER_ACTION_TYPE,
            "surfaceId": self.surface_id,
            "name": self.name,
            "context": self.context,
        });
        let json_str = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string());
        let note = user_note.map(str::trim).filter(|s| !s.is_empty());
        match note {
            Some(text) => format!(
                "{text}\n\n[a2ui.action surfaceId={} name={}]\n```json\n{json_str}\n```",
                self.surface_id, self.name
            ),
            None => format!(
                "User triggered A2UI action `{}` on surface `{}`.\n```json\n{json_str}\n```",
                self.name, self.surface_id
            ),
        }
    }
}

/// Parse raw JSON text (single A2UI message, JSON array of messages, `{ "messages": [...] }`,
/// or newline-delimited JSONL) and validate into a canonical [`Envelope`].
pub fn parse_and_validate(raw: &str) -> Result<Envelope, ValidationError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ValidationError::single(
            "$",
            "empty A2UI payload",
            Some("Provide a valid A2UI v1.0 JSON message with version \"v1.0\"."),
        ));
    }

    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        return parse_value_and_validate(&value);
    }

    // Fall back to JSONL (one A2UI 1.0 JSON message per non-empty line).
    let mut raw_messages = Vec::new();
    for (idx, line) in trimmed.lines().enumerate() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(l).map_err(|e| {
            ValidationError::single(
                format!("$.lines[{idx}]"),
                format!("malformed A2UI JSON: {e}"),
                Some("Ensure the A2UI payload is valid JSON (single object, array, or JSONL)."),
            )
        })?;
        raw_messages.push(v);
    }
    parse_values_and_validate(&raw_messages)
}

/// Parse a `serde_json::Value` (single message, array, or `{ "messages": [...] }`)
/// and validate every message into an [`Envelope`].
pub fn parse_value_and_validate(value: &Value) -> Result<Envelope, ValidationError> {
    validate::check_raw_safety(value, "$")?;
    match value {
        Value::Array(items) => parse_values_and_validate(items),
        Value::Object(map) => {
            if let Some(items) = map.get("messages").and_then(Value::as_array) {
                parse_values_and_validate(items)
            } else {
                parse_values_and_validate(std::slice::from_ref(value))
            }
        }
        _ => Err(ValidationError::single(
            "$",
            "A2UI payload must be a JSON object or array of A2UI v1.0 messages",
            Some("Use { \"version\": \"v1.0\", \"createSurface\": { ... } }."),
        )),
    }
}

fn parse_values_and_validate(values: &[Value]) -> Result<Envelope, ValidationError> {
    if values.is_empty() {
        return Err(ValidationError::single(
            "$",
            "A2UI message list must not be empty",
            Some("Provide at least one A2UI v1.0 message (e.g. createSurface)."),
        ));
    }
    let mut messages = Vec::with_capacity(values.len());
    let mut issues = Vec::new();
    for (idx, v) in values.iter().enumerate() {
        let prefix = if values.len() == 1 {
            "$".to_string()
        } else {
            format!("$[{idx}]")
        };
        if let Err(err) = validate::check_raw_safety(v, &prefix) {
            issues.extend(err.issues);
            continue;
        }
        if let Some(ver) = v.get("version").and_then(Value::as_str) {
            if ver != VERSION {
                issues.push(ValidationIssue::with_hint(
                    format!("{prefix}.version"),
                    format!("unsupported A2UI version {ver:?}; expected \"{VERSION}\""),
                    format!("Set \"version\": \"{VERSION}\"."),
                ));
                continue;
            }
        } else {
            issues.push(ValidationIssue::with_hint(
                format!("{prefix}.version"),
                "missing required \"version\" field",
                format!("Set \"version\": \"{VERSION}\"."),
            ));
            continue;
        }
        match serde_json::from_value::<Message>(v.clone()) {
            Ok(msg) => messages.push(msg),
            Err(err) => issues.push(ValidationIssue::with_hint(
                prefix,
                format!("invalid A2UI v1.0 message shape: {err}"),
                "Each message must include \"version\": \"v1.0\" and one of: createSurface, updateComponents, updateDataModel, deleteSurface.",
            )),
        }
    }
    if !issues.is_empty() {
        return Err(ValidationError { issues });
    }
    Envelope::from_messages(messages)
}

/// Extract all fenced ```` ```a2ui ```` (or `~~~a2ui`) code blocks from markdown text.
pub fn extract_fenced_blocks(markdown: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut active_fence: Option<(char, usize, bool)> = None;
    let mut buf = String::new();

    for line in markdown.lines() {
        let trimmed = line.trim_start();
        if let Some((ch, len, is_a2ui)) = active_fence {
            let closing_len = trimmed.chars().take_while(|&c| c == ch).count();
            if closing_len >= len && trimmed[closing_len..].trim().is_empty() {
                if is_a2ui && !buf.trim().is_empty() {
                    blocks.push(buf.trim().to_string());
                }
                buf.clear();
                active_fence = None;
            } else if is_a2ui {
                buf.push_str(line);
                buf.push('\n');
            }
        } else if let Some(first) = trimmed.chars().next().filter(|&c| c == '`' || c == '~') {
            let count = trimmed.chars().take_while(|&c| c == first).count();
            if count >= 3 {
                let info = trimmed[count..].trim();
                let lang = info.split_whitespace().next().unwrap_or("");
                // Backtick fences cannot contain backticks in their info string (CommonMark).
                if first == '`' && info.contains('`') {
                    continue;
                }
                let is_a2ui = lang.eq_ignore_ascii_case("a2ui");
                active_fence = Some((first, count, is_a2ui));
                buf.clear();
            }
        }
    }
    blocks
}

/// Extract and validate all valid A2UI 1.0 envelopes embedded as ```` ```a2ui ````
/// fenced blocks inside assistant markdown text.
pub fn extract_validated_envelopes(markdown: &str) -> Vec<Envelope> {
    extract_fenced_blocks(markdown)
        .into_iter()
        .filter_map(|raw| parse_and_validate(&raw).ok())
        .collect()
}

#[cfg(test)]
mod tests;
