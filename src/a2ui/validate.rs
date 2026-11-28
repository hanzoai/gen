//! Zero-trust A2UI 1.0 schema & security validator.
//!
//! Enforces:
//! - Exact protocol version (`"v1.0"`)
//! - Safe `surfaceId`, `catalogId`, and component `id` identifiers
//! - Allowlisted Hanzo A2UI v1 catalog components only (19 components)
//! - RFC 6901 JSON Pointer syntax starting with `/` on all `@path` bindings and `updateDataModel.path`
//! - Prototype pollution prevention (`__proto__`, `constructor`, `prototype`) in keys & pointers
//! - Safe URL allowlist on `Image` and URL-bearing properties (rejects `javascript:`, `vbscript:`, `file:`, `data:text/html`, `data:image/svg+xml`)
//! - Zero-trust `action: { event: { name, context? } }` structure (rejects inline scripts/handlers)

use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::fmt;

use super::{
    Component, CreateSurface, DataModelOp, Message, Operation, UpdateComponents, UpdateDataModel,
    UserAction, CATALOG_COMPONENTS, VERSION,
};

/// Upper bound on component nodes in a single surface message.
pub const MAX_COMPONENTS: usize = 256;
/// Upper bound on JSON nesting depth inspected by the validator.
pub const MAX_DEPTH: usize = 32;
/// Upper bound on identifier length (`surfaceId`, component `id`, action `name`).
pub const MAX_ID_LEN: usize = 128;

const FORBIDDEN_KEYS: &[&str] = &["__proto__", "constructor", "prototype"];

const IMPERATIVE_KEYS: &[&str] = &[
    "script",
    "code",
    "eval",
    "handler",
    "onclick",
    "onchange",
    "onsubmit",
    "onerror",
    "onload",
    "js",
    "javascript",
    "function",
];

const URL_PROP_KEYS: &[&str] = &[
    "src",
    "url",
    "href",
    "imageurl",
    "fallbacksrc",
    "avatarurl",
    "iconurl",
    "poster",
];

/// One actionable validation failure at a specific JSON path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationIssue {
    pub path: String,
    pub message: String,
    pub hint: Option<String>,
}

impl ValidationIssue {
    pub fn new(path: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            message: message.into(),
            hint: None,
        }
    }

    pub fn with_hint(
        path: impl Into<String>,
        message: impl Into<String>,
        hint: impl Into<String>,
    ) -> Self {
        Self {
            path: path.into(),
            message: message.into(),
            hint: Some(hint.into()),
        }
    }
}

/// Collection of actionable A2UI validation errors returned to the model or caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationError {
    pub issues: Vec<ValidationIssue>,
}

impl ValidationError {
    pub fn single(
        path: impl Into<String>,
        message: impl Into<String>,
        hint: Option<&str>,
    ) -> Self {
        Self {
            issues: vec![ValidationIssue {
                path: path.into(),
                message: message.into(),
                hint: hint.map(str::to_string),
            }],
        }
    }
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "A2UI v1.0 validation failed ({} issue(s)):", self.issues.len())?;
        for issue in &self.issues {
            write!(f, "- {}: {}", issue.path, issue.message)?;
            if let Some(hint) = &issue.hint {
                write!(f, " (hint: {hint})")?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

impl std::error::Error for ValidationError {}

/// Recursively scan a raw JSON value for prototype pollution keys and depth bounds.
pub(crate) fn check_raw_safety(value: &Value, path: &str) -> Result<(), ValidationError> {
    let mut issues = Vec::new();
    scan_safety(value, path, 0, &mut issues);
    if issues.is_empty() {
        Ok(())
    } else {
        Err(ValidationError { issues })
    }
}

fn scan_safety(value: &Value, path: &str, depth: usize, issues: &mut Vec<ValidationIssue>) {
    if depth > MAX_DEPTH {
        issues.push(ValidationIssue::with_hint(
            path,
            format!("JSON nesting depth exceeds maximum of {MAX_DEPTH}"),
            "Flatten the component tree or dataModel structure.",
        ));
        return;
    }
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                if is_forbidden_key(k) {
                    issues.push(ValidationIssue::with_hint(
                        format!("{path}.{k}"),
                        format!("forbidden prototype-pollution key {k:?}"),
                        "Remove __proto__, constructor, and prototype keys.",
                    ));
                    continue;
                }
                scan_safety(v, &format!("{path}.{k}"), depth + 1, issues);
            }
        }
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                scan_safety(item, &format!("{path}[{i}]"), depth + 1, issues);
            }
        }
        _ => {}
    }
}

fn is_forbidden_key(k: &str) -> bool {
    FORBIDDEN_KEYS.iter().any(|bad| k.eq_ignore_ascii_case(bad))
}

fn is_valid_identifier(id: &str) -> bool {
    let trimmed = id.trim();
    !trimmed.is_empty()
        && trimmed == id
        && id.len() <= MAX_ID_LEN
        && !is_forbidden_key(id)
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':'))
}

/// Validate an RFC 6901 JSON Pointer that MUST start with `'/'` and contain no
/// prototype pollution segments.
pub fn validate_json_pointer(ptr: &str, path: &str, issues: &mut Vec<ValidationIssue>) {
    if ptr.is_empty() || !ptr.starts_with('/') {
        issues.push(ValidationIssue::with_hint(
            path,
            format!("invalid JSON Pointer {ptr:?}: must start with '/'"),
            "Use an RFC 6901 JSON Pointer starting with '/', e.g. \"/booking/date\".",
        ));
        return;
    }
    if ptr.chars().any(char::is_control) {
        issues.push(ValidationIssue::new(
            path,
            "JSON Pointer must not contain control characters",
        ));
        return;
    }
    for segment in ptr[1..].split('/') {
        let mut chars = segment.chars().peekable();
        let mut decoded = String::with_capacity(segment.len());
        while let Some(c) = chars.next() {
            if c == '~' {
                match chars.next() {
                    Some('0') => decoded.push('~'),
                    Some('1') => decoded.push('/'),
                    other => {
                        issues.push(ValidationIssue::with_hint(
                            path,
                            format!("invalid escape '~{}' in JSON Pointer {ptr:?}", other.map_or_else(String::new, |ch| ch.to_string())),
                            "In RFC 6901 JSON Pointers, '~' must be escaped as '~0' (tilde) or '~1' (slash).",
                        ));
                        return;
                    }
                }
            } else {
                decoded.push(c);
            }
        }
        if is_forbidden_key(&decoded) {
            issues.push(ValidationIssue::with_hint(
                path,
                format!("JSON Pointer {ptr:?} contains forbidden segment {decoded:?}"),
                "Do not reference __proto__, constructor, or prototype in data bindings.",
            ));
            return;
        }
    }
}

/// Validate a sequence of messages belonging to one [`super::Envelope`].
pub fn validate_envelope(messages: &[Message]) -> Result<(), ValidationError> {
    if messages.is_empty() {
        return Err(ValidationError::single(
            "$",
            "envelope must contain at least one A2UI v1.0 message",
            Some("Include a createSurface, updateComponents, updateDataModel, or deleteSurface message."),
        ));
    }
    let mut issues = Vec::new();
    let expected_surface = messages[0].surface_id();
    for (i, msg) in messages.iter().enumerate() {
        let prefix = if messages.len() == 1 {
            "$".to_string()
        } else {
            format!("$[{i}]")
        };
        validate_message_into(msg, &prefix, &mut issues);
        if msg.surface_id() != expected_surface {
            issues.push(ValidationIssue::with_hint(
                format!("{prefix}.surfaceId"),
                format!(
                    "mismatched surfaceId {:?} in batch (expected {:?})",
                    msg.surface_id(),
                    expected_surface
                ),
                "All messages in a single envelope must target the same surfaceId.",
            ));
        }
    }
    if issues.is_empty() {
        Ok(())
    } else {
        Err(ValidationError { issues })
    }
}

/// Validate a single A2UI 1.0 [`Message`].
pub fn validate_message(msg: &Message) -> Result<(), ValidationError> {
    let mut issues = Vec::new();
    validate_message_into(msg, "$", &mut issues);
    if issues.is_empty() {
        Ok(())
    } else {
        Err(ValidationError { issues })
    }
}

fn validate_message_into(msg: &Message, prefix: &str, issues: &mut Vec<ValidationIssue>) {
    if msg.version != VERSION {
        issues.push(ValidationIssue::with_hint(
            format!("{prefix}.version"),
            format!("unsupported A2UI version {:?}; expected \"{VERSION}\"", msg.version),
            format!("Set \"version\": \"{VERSION}\"."),
        ));
    }
    match &msg.operation {
        Operation::CreateSurface(cs) => validate_create_surface(cs, &format!("{prefix}.createSurface"), issues),
        Operation::UpdateComponents(uc) => validate_update_components(uc, &format!("{prefix}.updateComponents"), issues),
        Operation::UpdateDataModel(ud) => validate_update_data_model(ud, &format!("{prefix}.updateDataModel"), issues),
        Operation::DeleteSurface(ds) => validate_surface_id(&ds.surface_id, &format!("{prefix}.deleteSurface.surfaceId"), issues),
    }
}

fn validate_surface_id(id: &str, path: &str, issues: &mut Vec<ValidationIssue>) {
    if !is_valid_identifier(id) {
        issues.push(ValidationIssue::with_hint(
            path,
            format!("invalid surfaceId {id:?}"),
            "Use a non-empty identifier (1-128 chars) containing only letters, digits, '_', '-', '.', or ':'.",
        ));
    }
}

fn validate_catalog_id(catalog_id: &str, path: &str, issues: &mut Vec<ValidationIssue>) {
    let clean = catalog_id.trim();
    let allowed = clean.starts_with("https://")
        || clean.starts_with("http://localhost")
        || clean.starts_with("http://127.0.0.1");
    if clean.is_empty() || !allowed || clean.chars().any(char::is_control) {
        issues.push(ValidationIssue::with_hint(
            path,
            format!("invalid catalogId {catalog_id:?}"),
            format!("Use {:?} (or an https:// catalog URI).", super::HANZO_CATALOG_ID),
        ));
    }
}

fn validate_create_surface(cs: &CreateSurface, prefix: &str, issues: &mut Vec<ValidationIssue>) {
    validate_surface_id(&cs.surface_id, &format!("{prefix}.surfaceId"), issues);
    validate_catalog_id(&cs.catalog_id, &format!("{prefix}.catalogId"), issues);

    let ids = validate_components(&cs.components, &format!("{prefix}.components"), true, issues);
    if let Some(root) = &cs.root {
        if !is_valid_identifier(root) {
            issues.push(ValidationIssue::with_hint(
                format!("{prefix}.root"),
                format!("invalid root component id {root:?}"),
                "Provide a valid component id present in components[].",
            ));
        } else if !cs.components.is_empty() && !ids.contains(root.as_str()) {
            issues.push(ValidationIssue::with_hint(
                format!("{prefix}.root"),
                format!("root component {root:?} not found in components[]"),
                "Ensure one component in components[] has \"id\" matching \"root\".",
            ));
        }
    }
    if let Some(dm) = &cs.data_model {
        scan_safety(dm, &format!("{prefix}.dataModel"), 0, issues);
    }
}

fn validate_update_components(uc: &UpdateComponents, prefix: &str, issues: &mut Vec<ValidationIssue>) {
    validate_surface_id(&uc.surface_id, &format!("{prefix}.surfaceId"), issues);
    if uc.components.is_empty() {
        issues.push(ValidationIssue::with_hint(
            format!("{prefix}.components"),
            "updateComponents requires at least one component",
            "Pass a non-empty array of catalog components.",
        ));
        return;
    }
    let _ = validate_components(&uc.components, &format!("{prefix}.components"), false, issues);
}

fn validate_update_data_model(ud: &UpdateDataModel, prefix: &str, issues: &mut Vec<ValidationIssue>) {
    validate_surface_id(&ud.surface_id, &format!("{prefix}.surfaceId"), issues);
    if let Some(ptr) = &ud.path {
        validate_json_pointer(ptr, &format!("{prefix}.path"), issues);
    }
    let op = ud.op.unwrap_or(DataModelOp::Replace);
    match op {
        DataModelOp::Remove => {
            if ud.path.as_deref().is_none_or(|p| p == "/") {
                issues.push(ValidationIssue::with_hint(
                    format!("{prefix}.path"),
                    "op \"remove\" requires a non-root JSON Pointer path",
                    "Specify a path like \"/booking/note\", or use deleteSurface to remove the surface.",
                ));
            }
        }
        DataModelOp::Replace | DataModelOp::Add => {
            if ud.value.is_none() {
                issues.push(ValidationIssue::with_hint(
                    format!("{prefix}.value"),
                    format!("updateDataModel with op {:?} requires a \"value\" field", op),
                    "Provide a JSON \"value\" to set at the target path.",
                ));
            }
        }
    }
    if let Some(v) = &ud.value {
        scan_safety(v, &format!("{prefix}.value"), 0, issues);
    }
}

fn validate_components<'a>(
    components: &'a [Component],
    prefix: &str,
    closed_graph: bool,
    issues: &mut Vec<ValidationIssue>,
) -> HashSet<&'a str> {
    let mut ids = HashSet::with_capacity(components.len());
    let mut edges: HashMap<&'a str, Vec<&'a str>> = HashMap::new();

    if components.len() > MAX_COMPONENTS {
        issues.push(ValidationIssue::with_hint(
            prefix,
            format!("too many components ({}, max {MAX_COMPONENTS})", components.len()),
            "Split large interfaces into smaller surfaces or paginated lists.",
        ));
    }

    for (i, comp) in components.iter().enumerate() {
        let cpath = format!("{prefix}[{i}]");
        if !is_valid_identifier(&comp.id) {
            issues.push(ValidationIssue::with_hint(
                format!("{cpath}.id"),
                format!("invalid component id {:?}", comp.id),
                "Use a non-empty alphanumeric/'_'/'-'/'.'/':' id (max 128 chars).",
            ));
        } else if !ids.insert(comp.id.as_str()) {
            issues.push(ValidationIssue::with_hint(
                format!("{cpath}.id"),
                format!("duplicate component id {:?}", comp.id),
                "Each component id in a surface must be unique.",
            ));
        }

        if !CATALOG_COMPONENTS.contains(&comp.component.as_str()) {
            issues.push(ValidationIssue::with_hint(
                format!("{cpath}.component"),
                format!("unknown component type {:?}", comp.component),
                format!("Use an allowlisted Hanzo A2UI v1 component: {}", CATALOG_COMPONENTS.join(", ")),
            ));
        }

        validate_component_props(comp, &cpath, issues);
    }

    // Validate child references and detect cycles within the provided graph.
    for (i, comp) in components.iter().enumerate() {
        let cpath = format!("{prefix}[{i}]");
        let refs = collect_child_refs(&comp.props);
        for child_id in &refs {
            if *child_id == comp.id.as_str() {
                issues.push(ValidationIssue::with_hint(
                    format!("{cpath}.children"),
                    format!("component {:?} references itself as a child", comp.id),
                    "Remove self-referential child edges.",
                ));
            } else if closed_graph && !ids.contains(*child_id) {
                issues.push(ValidationIssue::with_hint(
                    format!("{cpath}.children"),
                    format!("child component {child_id:?} does not exist in components[]"),
                    "Define every referenced child component in components[] with a matching \"id\".",
                ));
            }
        }
        if !refs.is_empty() {
            edges.insert(comp.id.as_str(), refs);
        }
    }

    if let Some(cycle_node) = find_cycle(&edges) {
        issues.push(ValidationIssue::with_hint(
            prefix,
            format!("cycle detected in component graph involving {cycle_node:?}"),
            "A2UI component graphs must be acyclic trees/DAGs.",
        ));
    }

    ids
}

fn validate_component_props(comp: &Component, cpath: &str, issues: &mut Vec<ValidationIssue>) {
    let is_image = comp.component == "Image";
    for (k, v) in &comp.props {
        let kpath = format!("{cpath}.{k}");
        if is_forbidden_key(k) {
            issues.push(ValidationIssue::with_hint(
                &kpath,
                format!("forbidden prototype-pollution key {k:?}"),
                "Remove __proto__, constructor, and prototype keys.",
            ));
            continue;
        }
        if is_imperative_key(k) {
            issues.push(ValidationIssue::with_hint(
                &kpath,
                format!("imperative handler/script property {k:?} is not allowed in zero-trust A2UI"),
                "Use declarative action: { \"event\": { \"name\": \"...\", \"context\": { ... } } }.",
            ));
            continue;
        }
        if k == "action" {
            validate_action(v, &kpath, issues);
            continue;
        }
        let check_url = is_image && matches!(k.to_ascii_lowercase().as_str(), "src" | "url" | "imageurl" | "fallbacksrc")
            || is_url_prop_key(k);
        if check_url {
            if let Some(s) = v.as_str() {
                validate_safe_url(s, &kpath, issues);
            }
        }
        validate_prop_value(v, &kpath, 0, issues);
    }
}

fn validate_prop_value(v: &Value, path: &str, depth: usize, issues: &mut Vec<ValidationIssue>) {
    if depth > MAX_DEPTH {
        issues.push(ValidationIssue::with_hint(
            path,
            format!("property nesting depth exceeds maximum of {MAX_DEPTH}"),
            "Reduce nesting in component properties.",
        ));
        return;
    }
    match v {
        Value::Object(map) => {
            if let Some(raw_ptr) = map.get("@path") {
                match raw_ptr.as_str() {
                    Some(ptr) => validate_json_pointer(ptr, &format!("{path}.@path"), issues),
                    None => issues.push(ValidationIssue::with_hint(
                        format!("{path}.@path"),
                        "@path binding must be a JSON Pointer string",
                        "Use { \"@path\": \"/field\" }.",
                    )),
                }
            }
            for (k, val) in map {
                if is_forbidden_key(k) {
                    issues.push(ValidationIssue::with_hint(
                        format!("{path}.{k}"),
                        format!("forbidden prototype-pollution key {k:?}"),
                        "Remove __proto__, constructor, and prototype keys.",
                    ));
                    continue;
                }
                if is_url_prop_key(k) {
                    if let Some(s) = val.as_str() {
                        validate_safe_url(s, &format!("{path}.{k}"), issues);
                    }
                }
                if k != "@path" {
                    validate_prop_value(val, &format!("{path}.{k}"), depth + 1, issues);
                }
            }
        }
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                validate_prop_value(item, &format!("{path}[{i}]"), depth + 1, issues);
            }
        }
        _ => {}
    }
}

fn validate_action(v: &Value, path: &str, issues: &mut Vec<ValidationIssue>) {
    let Some(obj) = v.as_object() else {
        issues.push(ValidationIssue::with_hint(
            path,
            "action must be an object with an \"event\" field",
            "Use { \"event\": { \"name\": \"submit\", \"context\": { ... } } }.",
        ));
        return;
    };
    for k in obj.keys() {
        if is_forbidden_key(k) || is_imperative_key(k) {
            issues.push(ValidationIssue::with_hint(
                format!("{path}.{k}"),
                format!("disallowed key {k:?} inside action"),
                "Only declarative \"event\": { \"name\", \"context\" } is permitted.",
            ));
        }
    }
    let Some(event) = obj.get("event").and_then(Value::as_object) else {
        issues.push(ValidationIssue::with_hint(
            format!("{path}.event"),
            "action must contain an \"event\" object",
            "Use action: { \"event\": { \"name\": \"...\", \"context\": { ... } } }.",
        ));
        return;
    };
    match event.get("name").and_then(Value::as_str) {
        Some(name) if is_valid_identifier(name) => {}
        other => issues.push(ValidationIssue::with_hint(
            format!("{path}.event.name"),
            format!("invalid or missing action event name {other:?}"),
            "Provide a non-empty event name like \"booking.confirm\" (alphanumeric, '_', '-', '.', ':').",
        )),
    }
    if let Some(ctx) = event.get("context") {
        if !ctx.is_object() {
            issues.push(ValidationIssue::with_hint(
                format!("{path}.event.context"),
                "action.event.context must be a JSON object",
                "Map context keys to literal values or { \"@path\": \"/...\" } bindings.",
            ));
        } else {
            validate_prop_value(ctx, &format!("{path}.event.context"), 0, issues);
        }
    }
}

/// Reject unsafe URL schemes (`javascript:`, `vbscript:`, `file:`, `data:text/html`, `data:image/svg+xml`).
pub(crate) fn validate_safe_url(raw: &str, path: &str, issues: &mut Vec<ValidationIssue>) {
    // Strip ASCII whitespace and control characters before checking scheme to prevent
    // obfuscated bypasses like `"java\tscript:alert(1)"` or `" \njavascript:..."`.
    let normalized: String = raw
        .chars()
        .filter(|c| !c.is_ascii_control() && !c.is_ascii_whitespace())
        .collect::<String>()
        .to_ascii_lowercase();

    if normalized.is_empty() {
        issues.push(ValidationIssue::with_hint(
            path,
            "URL must not be empty",
            "Provide an https:// URL, relative /path, or safe raster data:image/* URI.",
        ));
        return;
    }

    let safe = normalized.starts_with("https://")
        || normalized.starts_with("http://")
        || (normalized.starts_with('/') && !normalized.starts_with("//"))
        || normalized.starts_with("data:image/png;")
        || normalized.starts_with("data:image/jpeg;")
        || normalized.starts_with("data:image/webp;")
        || normalized.starts_with("data:image/gif;");

    if !safe {
        issues.push(ValidationIssue::with_hint(
            path,
            format!("unsafe URL {raw:?} rejected by zero-trust policy"),
            "Use an https:// URL, relative /path, or safe raster data:image/(png|jpeg|webp|gif); URI (no javascript:, vbscript:, file:, or svg/html data URIs).",
        ));
    }
}

/// Validate an incoming [`UserAction`] (`a2ui.action`).
pub fn validate_user_action(action: &UserAction) -> Result<(), ValidationError> {
    let mut issues = Vec::new();
    validate_surface_id(&action.surface_id, "$.surfaceId", &mut issues);
    if !is_valid_identifier(&action.name) {
        issues.push(ValidationIssue::with_hint(
            "$.name",
            format!("invalid action name {:?}", action.name),
            "Action name must be a non-empty identifier (alphanumeric, '_', '-', '.', ':').",
        ));
    }
    let ctx_val = Value::Object(action.context.clone());
    scan_safety(&ctx_val, "$.context", 0, &mut issues);
    if issues.is_empty() {
        Ok(())
    } else {
        Err(ValidationError { issues })
    }
}

fn is_imperative_key(k: &str) -> bool {
    let lower = k.to_ascii_lowercase();
    IMPERATIVE_KEYS.iter().any(|bad| lower == *bad)
}

fn is_url_prop_key(k: &str) -> bool {
    let lower = k.to_ascii_lowercase();
    URL_PROP_KEYS.iter().any(|u| lower == *u)
}

fn collect_child_refs(props: &Map<String, Value>) -> Vec<&str> {
    let mut out = Vec::new();
    for key in ["child", "content", "trigger"] {
        if let Some(id) = props.get(key).and_then(Value::as_str) {
            out.push(id);
        }
    }
    if let Some(children) = props.get("children") {
        if let Some(arr) = children.as_array() {
            for item in arr {
                if let Some(id) = item.as_str() {
                    out.push(id);
                }
            }
        } else if let Some(obj) = children.as_object() {
            if let Some(arr) = obj.get("explicitList").and_then(Value::as_array) {
                for item in arr {
                    if let Some(id) = item.as_str() {
                        out.push(id);
                    }
                }
            }
            if let Some(id) = children.pointer("/template/componentId").and_then(Value::as_str) {
                out.push(id);
            }
        }
    }
    if let Some(tabs) = props.get("tabs").and_then(Value::as_array) {
        for tab in tabs {
            if let Some(id) = tab
                .get("child")
                .or_else(|| tab.get("content"))
                .and_then(Value::as_str)
            {
                out.push(id);
            }
        }
    }
    out
}

fn find_cycle<'a>(edges: &HashMap<&'a str, Vec<&'a str>>) -> Option<&'a str> {
    // 0 = unvisited, 1 = visiting, 2 = visited
    let mut state: HashMap<&'a str, u8> = HashMap::new();
    fn dfs<'a>(
        node: &'a str,
        edges: &HashMap<&'a str, Vec<&'a str>>,
        state: &mut HashMap<&'a str, u8>,
    ) -> Option<&'a str> {
        state.insert(node, 1);
        if let Some(neighbors) = edges.get(node) {
            for &next in neighbors {
                match state.get(next).copied().unwrap_or(0) {
                    1 => return Some(next),
                    0 => {
                        if let Some(found) = dfs(next, edges, state) {
                            return Some(found);
                        }
                    }
                    _ => {}
                }
            }
        }
        state.insert(node, 2);
        None
    }

    for &node in edges.keys() {
        if state.get(node).copied().unwrap_or(0) == 0 {
            if let Some(found) = dfs(node, edges, &mut state) {
                return Some(found);
            }
        }
    }
    None
}
