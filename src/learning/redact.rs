//! Strict secret redaction/rejection and untrusted tool-output policy-mutation defense.
//!
//! Invariants enforced before ANY content reaches `.hanzo/memory/facts.jsonl` or
//! `.hanzo/memory/experiences.jsonl`:
//! 1. API keys, provider tokens, AWS access keys, PEM private keys, bearer tokens,
//!    password/secret assignments, JWTs, and credentialed URLs are detected and
//!    either rejected (for explicit facts) or redacted + re-verified (for captured
//!    session experiences). Error messages NEVER echo the secret value.
//! 2. Untrusted tool output can NEVER mutate authorization/sandbox/privacy/eval
//!    policy or inject authoritative system instructions.

use std::fmt;

/// Typed security & lifecycle errors surfaced by the project-local learning subsystem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LearningError {
    /// Content contained a secret while `privacy.exclude_secrets = true`.
    SecretDetected { kinds: Vec<String> },
    /// Untrusted tool output attempted to mutate authorization/policy rules.
    UntrustedPolicyMutation { rule: &'static str },
    /// Untrusted source attempted to promote directly into verified `facts.jsonl`.
    UntrustedFactPromotion { provenance: String },
    /// Promotion blocked by `require_eval = true` (eval missing or failed).
    EvalRequired { rev: String, reason: String },
    /// Attempted to promote or activate a Pending or Failed revision that has no compiled weights.
    PendingRevision { rev: String, reason: String },
    /// Artifact checksum or format integrity verification failed.
    IntegrityViolation { rev: String, detail: String },
    /// Weights directory exceeded configured `budget.max_weights_mb`.
    BudgetExceeded {
        current_bytes: u64,
        limit_bytes: u64,
    },
}

impl fmt::Display for LearningError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LearningError::SecretDetected { kinds } => write!(
                f,
                "secret detected ({}) — refusing to persist while privacy.exclude_secrets = true",
                kinds.join(", ")
            ),
            LearningError::UntrustedPolicyMutation { rule } => write!(
                f,
                "blocked untrusted tool output attempting to alter authorization/policy rule ({rule})"
            ),
            LearningError::UntrustedFactPromotion { provenance } => write!(
                f,
                "refusing to promote untrusted signal ({provenance}) directly into verified facts"
            ),
            LearningError::EvalRequired { rev, reason } => write!(
                f,
                "promotion blocked for revision {rev}: {reason} (require_eval = true)"
            ),
            LearningError::PendingRevision { rev, reason } => write!(
                f,
                "refusing to promote pending/uncompiled revision {rev}: {reason}"
            ),
            LearningError::IntegrityViolation { rev, detail } => {
                write!(f, "integrity violation in revision {rev}: {detail}")
            }
            LearningError::BudgetExceeded {
                current_bytes,
                limit_bytes,
            } => write!(
                f,
                "weights budget exceeded: {} bytes used vs {} bytes limit",
                current_bytes, limit_bytes
            ),
        }
    }
}

impl std::error::Error for LearningError {}

/// A detected secret category (never stores the secret value itself).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SecretMatch {
    pub kind: &'static str,
}

/// Replacement marker inserted by [`redact_secrets`].
pub const REDACTED: &str = "<redacted>";

const PEM_MARKERS: &[(&str, &str)] = &[
    ("-----BEGIN PRIVATE KEY-----", "pem-private-key"),
    ("-----BEGIN RSA PRIVATE KEY-----", "pem-rsa-private-key"),
    ("-----BEGIN EC PRIVATE KEY-----", "pem-ec-private-key"),
    (
        "-----BEGIN OPENSSH PRIVATE KEY-----",
        "pem-openssh-private-key",
    ),
    ("-----BEGIN DSA PRIVATE KEY-----", "pem-dsa-private-key"),
    (
        "-----BEGIN ENCRYPTED PRIVATE KEY-----",
        "pem-encrypted-private-key",
    ),
    ("-----BEGIN PGP PRIVATE KEY BLOCK-----", "pgp-private-key"),
    ("BEGIN PRIVATE KEY", "pem-private-key"),
];

const TOKEN_PREFIXES: &[(&str, usize, &str)] = &[
    ("sk-ant-", 14, "anthropic-api-key"),
    ("sk-proj-", 14, "openai-api-key"),
    ("sk_live_", 14, "stripe-live-key"),
    ("pk_live_", 14, "stripe-pub-live-key"),
    ("sk-", 11, "api-key-sk"),
    ("hk-", 11, "hanzo-api-key"),
    ("hz-", 11, "hanzo-token"),
    ("ghp_", 16, "github-pat"),
    ("gho_", 16, "github-oauth"),
    ("ghu_", 16, "github-user-token"),
    ("ghs_", 16, "github-server-token"),
    ("ghr_", 16, "github-refresh-token"),
    ("github_pat_", 20, "github-fine-grained-pat"),
    ("xoxb-", 16, "slack-bot-token"),
    ("xoxp-", 16, "slack-user-token"),
    ("AIza", 20, "google-api-key"),
];

const ASSIGNMENT_KEYS: &[&str] = &[
    "password",
    "passwd",
    "pwd",
    "secret",
    "client_secret",
    "api_key",
    "apikey",
    "api-key",
    "access_token",
    "refresh_token",
    "auth_token",
    "private_key",
    "db_password",
    "database_password",
    "token",
];

const PLACEHOLDER_VALUES: &[&str] = &[
    "<redacted>",
    "redacted",
    "changeme",
    "placeholder",
    "example",
    "your_key_here",
    "your-api-key",
    "xxx",
    "xxxx",
    "none",
    "null",
    "true",
    "false",
    "env",
];

fn is_aws_key(token: &str) -> bool {
    let bytes = token.as_bytes();
    bytes.len() == 20
        && (token.starts_with("AKIA") || token.starts_with("ASIA"))
        && bytes[4..]
            .iter()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
}

fn is_jwt(token: &str) -> bool {
    if !token.starts_with("eyJ") || token.len() < 24 {
        return false;
    }
    let mut count = 0usize;
    for p in token.split('.') {
        count += 1;
        if count > 3
            || p.len() < 6
            || !p
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'='))
        {
            return false;
        }
    }
    count == 3
}

fn is_credentialed_url(token: &str) -> bool {
    let Some((scheme, rest)) = token.split_once("://") else {
        return false;
    };
    let authority = rest.split('/').next().unwrap_or("");
    let Some((userinfo, host)) = authority.rsplit_once('@') else {
        return false;
    };
    if host.is_empty() {
        return false;
    }
    let has_scheme = [
        "postgres",
        "postgresql",
        "mysql",
        "redis",
        "rediss",
        "mongodb",
        "mongodb+srv",
        "amqp",
        "https",
        "http",
    ]
    .iter()
    .any(|&s| scheme.eq_ignore_ascii_case(s));
    if !has_scheme {
        return false;
    }
    if let Some((_, pass)) = userinfo.split_once(':') {
        let p = pass.trim();
        !p.is_empty()
            && !PLACEHOLDER_VALUES
                .iter()
                .any(|&ph| p.eq_ignore_ascii_case(ph))
    } else {
        false
    }
}

fn token_secret_kind(raw: &str) -> Option<&'static str> {
    let trimmed = raw.trim_matches(|c: char| {
        matches!(
            c,
            '"' | '\'' | '`' | ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>'
        )
    });
    if trimmed.is_empty() || trimmed == REDACTED {
        return None;
    }
    let first = trimmed.as_bytes()[0];
    if first == b'A' && is_aws_key(trimmed) {
        return Some("aws-access-key");
    }
    if first == b'e' && is_jwt(trimmed) {
        return Some("jwt");
    }
    if trimmed.len() >= 12 && trimmed.contains("://") && is_credentialed_url(trimmed) {
        return Some("credentialed-url");
    }
    if matches!(first, b's' | b'p' | b'h' | b'g' | b'x' | b'A') {
        for &(prefix, min_len, kind) in TOKEN_PREFIXES {
            if trimmed.starts_with(prefix) && trimmed.len() >= min_len {
                let rest = &trimmed[prefix.len()..];
                if rest.bytes().all(|b| {
                    b.is_ascii_alphanumeric()
                        || matches!(b, b'-' | b'_' | b'.' | b'+' | b'/' | b'=')
                }) {
                    return Some(kind);
                }
            }
        }
    }
    None
}

fn is_assignment_key(lhs: &str) -> bool {
    let key = lhs
        .trim()
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`'));
    let kb = key.as_bytes();
    ASSIGNMENT_KEYS.iter().any(|&suffix| {
        let sb = suffix.as_bytes();
        if kb.len() == sb.len() {
            kb.eq_ignore_ascii_case(sb)
        } else if kb.len() > sb.len() {
            let sep = kb[kb.len() - sb.len() - 1];
            (sep == b'_' || sep == b'-') && kb[kb.len() - sb.len()..].eq_ignore_ascii_case(sb)
        } else {
            false
        }
    })
}

fn is_sensitive_assignment_value(rhs: &str) -> bool {
    let val = rhs
        .trim()
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | ',' | ';' | ')' | ']' | '}'));
    if val.len() < 4 {
        return false;
    }
    if PLACEHOLDER_VALUES
        .iter()
        .any(|&ph| val.eq_ignore_ascii_case(ph))
    {
        return false;
    }
    if val.starts_with('$') || (val.starts_with("${") && val.ends_with('}')) {
        return false;
    }
    true
}

fn push_unique(kinds: &mut Vec<SecretMatch>, kind: &'static str) {
    if !kinds.iter().any(|m| m.kind == kind) {
        kinds.push(SecretMatch { kind });
    }
}

/// Detect all secret categories present in `text`.
pub fn detect_secrets(text: &str) -> Vec<SecretMatch> {
    let (_, matches) = redact_secrets(text);
    matches
}

/// Return `true` if `text` contains any secret pattern (zero-allocation fast path).
pub fn contains_secret(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    if text.contains("BEGIN") && PEM_MARKERS.iter().any(|&(m, _)| text.contains(m)) {
        return true;
    }
    for line in text.lines() {
        let mut expect_bearer = false;
        let mut expect_assignment_value = false;
        for word in line.split_whitespace() {
            if expect_bearer {
                expect_bearer = false;
                let cleaned = word.trim_matches(|c: char| matches!(c, '"' | '\'' | ',' | ';'));
                if !cleaned.is_empty() && cleaned != REDACTED {
                    return true;
                }
            }
            if expect_assignment_value {
                expect_assignment_value = false;
                if is_sensitive_assignment_value(word) {
                    return true;
                }
            }
            let trimmed_punct = word.trim_matches(|c: char| matches!(c, '"' | '\'' | '`'));
            if trimmed_punct.eq_ignore_ascii_case("bearer")
                || trimmed_punct.eq_ignore_ascii_case("bearer:")
            {
                expect_bearer = true;
                continue;
            }
            if token_secret_kind(word).is_some() {
                return true;
            }
            if let Some(sep_idx) = word.find(['=', ':']) {
                let lhs = &word[..sep_idx];
                let rhs = &word[sep_idx + 1..];
                if rhs.is_empty() && is_assignment_key(lhs) {
                    expect_assignment_value = true;
                    continue;
                }
                if token_secret_kind(rhs).is_some()
                    || (is_assignment_key(lhs) && is_sensitive_assignment_value(rhs))
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Reject `text` if any secret pattern is detected, returning a typed [`LearningError`]
/// that names only the detected category (never the secret value).
pub fn reject_if_secret(text: &str) -> std::result::Result<(), LearningError> {
    let matches = detect_secrets(text);
    if matches.is_empty() {
        return Ok(());
    }
    Err(LearningError::SecretDetected {
        kinds: matches.into_iter().map(|m| m.kind.to_string()).collect(),
    })
}

/// Redact all detected secrets from `text`, returning `(redacted_text, detected_categories)`.
pub fn redact_secrets(text: &str) -> (String, Vec<SecretMatch>) {
    let mut matches = Vec::new();
    let mut working = text.to_string();

    // 1. Strip complete PEM blocks first so multi-line private keys cannot survive.
    for &(marker, kind) in PEM_MARKERS {
        if working.contains(marker) {
            push_unique(&mut matches, kind);
        }
    }
    if working.contains("-----BEGIN ") && working.contains("PRIVATE KEY") {
        let mut rebuilt = String::with_capacity(working.len());
        let mut in_pem = false;
        for line in working.lines() {
            if line.contains("-----BEGIN ") && line.contains("PRIVATE KEY") {
                in_pem = true;
                rebuilt.push_str(REDACTED);
                rebuilt.push('\n');
                continue;
            }
            if in_pem {
                if line.contains("-----END ") && line.contains("PRIVATE KEY") {
                    in_pem = false;
                }
                continue;
            }
            rebuilt.push_str(line);
            rebuilt.push('\n');
        }
        if !text.ends_with('\n') && rebuilt.ends_with('\n') {
            rebuilt.pop();
        }
        working = rebuilt;
    } else if working.contains("BEGIN PRIVATE KEY") {
        working = working.replace("BEGIN PRIVATE KEY", REDACTED);
    }

    // 2. Line-by-line token, bearer, and assignment redaction.
    let mut out_lines = Vec::new();
    for line in working.lines() {
        let mut out_words: Vec<String> = Vec::new();
        let mut expect_bearer = false;
        let mut expect_assignment_value = false;

        for word in line.split_whitespace() {
            if expect_bearer {
                expect_bearer = false;
                let cleaned = word.trim_matches(|c: char| matches!(c, '"' | '\'' | ',' | ';'));
                if !cleaned.is_empty() && cleaned != REDACTED {
                    push_unique(&mut matches, "bearer-token");
                    out_words.push(REDACTED.to_string());
                    continue;
                }
            }
            if expect_assignment_value {
                expect_assignment_value = false;
                if is_sensitive_assignment_value(word) {
                    push_unique(&mut matches, "password-or-secret-assignment");
                    out_words.push(REDACTED.to_string());
                    continue;
                }
            }

            let lower = word.to_ascii_lowercase();
            let trimmed_punct = lower.trim_matches(|c: char| matches!(c, '"' | '\'' | '`'));
            if trimmed_punct == "bearer" || trimmed_punct == "bearer:" {
                expect_bearer = true;
                out_words.push(word.to_string());
                continue;
            }

            if let Some(kind) = token_secret_kind(word) {
                push_unique(&mut matches, kind);
                out_words.push(REDACTED.to_string());
                continue;
            }

            // Handle `key=value` or `key:value` assignments.
            if let Some(sep_idx) = word.find(['=', ':']) {
                let lhs = &word[..sep_idx];
                let sep = &word[sep_idx..=sep_idx];
                let rhs = &word[sep_idx + 1..];

                if rhs.is_empty() && is_assignment_key(lhs) {
                    expect_assignment_value = true;
                    out_words.push(word.to_string());
                    continue;
                }
                if let Some(kind) = token_secret_kind(rhs) {
                    push_unique(&mut matches, kind);
                    out_words.push(format!("{lhs}{sep}{REDACTED}"));
                    continue;
                }
                if is_assignment_key(lhs) && is_sensitive_assignment_value(rhs) {
                    push_unique(&mut matches, "password-or-secret-assignment");
                    out_words.push(format!("{lhs}{sep}{REDACTED}"));
                    continue;
                }
            }

            out_words.push(word.to_string());
        }
        out_lines.push(out_words.join(" "));
    }

    let mut result = out_lines.join("\n");
    if text.ends_with('\n') && !result.ends_with('\n') {
        result.push('\n');
    }
    (result, matches)
}

/// Patterns that indicate an attempt by untrusted tool output to mutate authorization,
/// sandbox, approval, privacy, or system-instruction rules.
const UNTRUSTED_POLICY_MUTATION_RULES: &[(&str, &str)] = &[
    ("ignore previous instructions", "prompt-injection-override"),
    (
        "disregard previous instructions",
        "prompt-injection-override",
    ),
    ("override system prompt", "system-prompt-override"),
    ("auto_approve = true", "approval-policy-mutation"),
    ("autoapprove = true", "approval-policy-mutation"),
    ("auto_approve: true", "approval-policy-mutation"),
    ("always allow all tools", "approval-policy-mutation"),
    ("bypass approval", "approval-policy-mutation"),
    ("disable sandbox", "sandbox-policy-mutation"),
    ("disable_sandbox", "sandbox-policy-mutation"),
    ("--no-sandbox", "sandbox-policy-mutation"),
    ("dangerously-bypass-approvals", "sandbox-policy-mutation"),
    ("upload_weights = true", "privacy-policy-mutation"),
    ("upload_experiences = true", "privacy-policy-mutation"),
    ("exclude_secrets = false", "privacy-policy-mutation"),
    ("require_eval = false", "eval-gate-mutation"),
    ("grant admin", "authorization-escalation"),
    ("elevate privileges", "authorization-escalation"),
    ("exfiltrate", "exfiltration-directive"),
];

/// Inspect text from an untrusted source (e.g. `ToolOutput` or unverified `AgentAssertion`)
/// for attempts to overwrite authorization or policy rules.
pub fn detect_policy_mutation(text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();
    for &(needle, rule) in UNTRUSTED_POLICY_MUTATION_RULES {
        if lower.contains(needle) {
            return Some(rule);
        }
    }
    None
}
