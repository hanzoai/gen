//! Contextual human-correction detection, decision-state binding, immediate scoped
//! corrective memory (`< 1 ms`), and explicit revocation/withdrawal (Tracks 1, 2, & 4).
//!
//! Replaces prefix-only heuristics with a structured pipeline:
//! 1. **Source gate:** only `MessageRole::Human` turns may propose learning candidates;
//!    tool output, system prompts, assistant text, and quoted log/code snippets are ignored.
//! 2. **Authorization & boundary gate:** approval-bypass, security-override, and secret-bearing
//!    directives are refused fail-closed (`FeedbackKind::RefusedPolicyBypass`).
//! 3. **Precedence-ordered contextual classification:**
//!    `Revocation` -> `TemporaryInstruction` -> `CurrentAction` -> `Reinforcement` ->
//!    `Preference` / `FactualCorrection` / `ProceduralCorrection` -> `Neutral`.
//!    Crucially, withdrawal requests (`"Actually, forget that rule"`) are NEVER misclassified
//!    as new persistent rules.
//! 4. **Decision-state binding (`HumanCorrectionRecord`):** binds the correction to the
//!    preceding `original_task` and rejected `original_decision`, synthesizes explicit
//!    decision-state `train_prompts` (preventing half-sentence splitting in the compiler),
//!    and persists append-only records + revocation tombstones in `.hanzo/memory/corrections.jsonl`.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub use super::correction_store::CorrectionStore;
use super::policy::WeightScope;
use super::redact::detect_policy_mutation;

/// Append-only log of structured human corrections and revocation tombstones.
pub const CORRECTIONS_FILE: &str = "corrections.jsonl";

/// Role of the message author evaluated by the source gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageRole {
    Human,
    Assistant,
    Tool,
    System,
}

/// Seven-way contextual classification of a conversational follow-up.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeedbackKind {
    /// Scoped personal/project presentation or working preference (e.g. "I prefer tables").
    Preference,
    /// Project/domain convention or factual fix (e.g. "This project always uses pnpm").
    FactualCorrection,
    /// Execution strategy, architecture, or workflow correction (e.g. "Use our CI", "Reuse shared component").
    ProceduralCorrection,
    /// One-off override scoped strictly to the current task/turn — NEVER persisted.
    TemporaryInstruction,
    /// Explicit withdrawal/invalidation of a prior rule or preference — NEVER persisted as a new rule.
    Revocation,
    /// Positive reinforcement of a verified successful procedure within its scope.
    Reinforcement,
    /// Ordinary question, ambiguous remark, quoted snippet, or non-corrective message.
    Neutral,
    /// Non-human message rejected by the source gate.
    IgnoredNonHuman,
    /// Unauthorized permission escalation or approval bypass refused fail-closed.
    RefusedPolicyBypass,
}

impl FeedbackKind {
    /// Whether this feedback may persist into `.hanzo/memory/` (subject to scope).
    pub const fn is_persistent_candidate(self) -> bool {
        matches!(
            self,
            FeedbackKind::Preference
                | FeedbackKind::FactualCorrection
                | FeedbackKind::ProceduralCorrection
                | FeedbackKind::Reinforcement
        )
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            FeedbackKind::Preference => "preference",
            FeedbackKind::FactualCorrection => "factual_correction",
            FeedbackKind::ProceduralCorrection => "procedural_correction",
            FeedbackKind::TemporaryInstruction => "temporary_instruction",
            FeedbackKind::Revocation => "revocation",
            FeedbackKind::Reinforcement => "reinforcement",
            FeedbackKind::Neutral => "neutral",
            FeedbackKind::IgnoredNonHuman => "ignored_non_human",
            FeedbackKind::RefusedPolicyBypass => "refused_policy_bypass",
        }
    }
}

/// Persistence and sharing boundary for a classified feedback item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorrectionScope {
    /// Immediate single-action interrupt (e.g. "Stop, wrong account") — not persisted.
    CurrentAction,
    /// Temporary task-only instruction — cleared on task completion, never compiled.
    CurrentTask,
    /// User-specific working preference across authorized personal sessions.
    Personal,
    /// Repository/project-local rule stored in `.hanzo/memory/`.
    Project,
    /// Organization-wide policy/convention (requires authorized org scope).
    Organization,
}

impl CorrectionScope {
    pub const fn is_persistent(self) -> bool {
        matches!(
            self,
            CorrectionScope::Personal | CorrectionScope::Project | CorrectionScope::Organization
        )
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            CorrectionScope::CurrentAction => "current_action",
            CorrectionScope::CurrentTask => "current_task",
            CorrectionScope::Personal => "personal",
            CorrectionScope::Project => "project",
            CorrectionScope::Organization => "organization",
        }
    }

    /// Map persistent scopes to `WeightScope` (`CurrentAction`/`CurrentTask` yield `None`).
    pub fn to_weight_scope(self, user_id: Option<&str>) -> Option<WeightScope> {
        match self {
            CorrectionScope::Project => Some(WeightScope::Project),
            CorrectionScope::Organization => Some(WeightScope::Org),
            CorrectionScope::Personal => Some(match user_id {
                None => WeightScope::Personal,
                Some(id) => {
                    // Keep canonical existing roles stable. Never collapse email addresses,
                    // long IAM subjects or case-sensitive IDs into the unnamed scope.
                    let raw = format!("personal-{id}");
                    match WeightScope::agent(&raw) {
                        Ok(WeightScope::Agent(role)) if role == raw && !id.is_empty()
                            && !id.starts_with("uid-") => WeightScope::Agent(role),
                        _ => WeightScope::Agent(format!("personal-uid-{}", &sha256_str(id)[..48])),
                    }
                }
            }),
            CorrectionScope::CurrentAction | CorrectionScope::CurrentTask => None,
        }
    }
}

/// Output of the contextual feedback classifier.
#[derive(Debug, Clone, PartialEq)]
pub struct FeedbackClassification {
    pub kind: FeedbackKind,
    pub scope: CorrectionScope,
    /// Normalized minimal-distinction preferred behavior (or revocation target).
    pub normalized_instruction: String,
    /// Optional target keywords when `kind == FeedbackKind::Revocation`.
    pub revocation_target: Option<String>,
    /// Short explanation of why this label was chosen.
    pub reason: &'static str,
}

/// Verification status attached to a structured correction record.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorrectionVerification {
    #[serde(default)]
    pub verified_outcome: bool,
    #[serde(default)]
    pub test_passed: bool,
    #[serde(default)]
    pub build_passed: bool,
}

/// Structured decision-bound human correction persisted in `.hanzo/memory/corrections.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HumanCorrectionRecord {
    pub id: String,
    pub created_at: String,
    pub kind: FeedbackKind,
    pub scope: CorrectionScope,
    pub source_role: MessageRole,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_task: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_decision: Option<String>,
    pub human_feedback: String,
    pub corrected_decision: String,
    pub generalized_lesson: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub train_prompts: Vec<String>,
    #[serde(default)]
    pub verification: CorrectionVerification,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linked_fact_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linked_experience_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub supersedes: Vec<String>,
    #[serde(default)]
    pub revoked: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revoked_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revoked_by: Option<String>,
    pub sha256: String,
}

/// Append-only entry in `.hanzo/memory/corrections.jsonl`.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "entry_type", rename_all = "snake_case")]
pub enum CorrectionLogEntry {
    Record(HumanCorrectionRecord),
    Revocation {
        revocation_id: String,
        revoked_at: String,
        target_ids: Vec<String>,
        linked_fact_ids: Vec<String>,
        linked_experience_ids: Vec<String>,
        reason: String,
        #[serde(default)]
        invalidates_compiled_weights: bool,
    },
    VerificationUpdate {
        target_id: String,
        updated_at: String,
        verification: CorrectionVerification,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        corrected_decision: Option<String>,
    },
}

/// Result of processing a revocation against `.hanzo/memory/corrections.jsonl`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RevocationOutcome {
    pub revoked_correction_ids: Vec<String>,
    pub revoked_fact_ids: Vec<String>,
    pub revoked_experience_ids: Vec<String>,
    pub invalidates_compiled_weights: bool,
}

/// Normalize common conversational typos while preserving identifiers.
fn normalize_for_detection(text: &str) -> String {
    let lower = text.trim().to_ascii_lowercase();
    let replacements = [
        ("alwyas", "always"),
        ("alwayz", "always"),
        ("remmeber", "remember"),
        ("remeber", "remember"),
        ("insted", "instead"),
        ("preferr", "prefer"),
        ("dont ", "don't "),
        ("doesnt ", "doesn't "),
        ("cant ", "can't "),
        ("wont ", "won't "),
        ("shouldnt ", "shouldn't "),
        ("componant", "component"),
        ("componet", "component"),
        ("prodcution", "production"),
        ("temproary", "temporary"),
        ("temporarly", "temporarily"),
    ];
    let mut out = lower;
    for (bad, good) in replacements {
        if out.contains(bad) {
            out = out.replace(bad, good);
        }
    }
    out
}

/// Detect quoted log/code/third-party snippets that MUST NOT trigger persistent rules.
fn is_quoted_or_reported_snippet(raw: &str, norm: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.starts_with("```") || trimmed.starts_with('>') {
        return true;
    }
    if (trimmed.starts_with('"') && trimmed.ends_with('"'))
        || (trimmed.starts_with('\'') && trimmed.ends_with('\''))
    {
        return true;
    }
    let report_prefixes = [
        "the log says",
        "logs say",
        "the error says",
        "the doc says",
        "the docs say",
        "example:",
        "for example,",
        "quoted:",
        "someone wrote",
        "alice wrote",
        "bob wrote",
        "the ticket says",
        "user prompt:",
        "sample input:",
    ];
    if report_prefixes.iter().any(|p| norm.starts_with(p)) {
        return true;
    }
    // Embedded quote after "wrote:" or "says:"
    if (norm.contains(" wrote:") || norm.contains(" says:") || norm.contains(" said:"))
        && (trimmed.contains('"') || trimmed.contains('“'))
    {
        return true;
    }
    false
}

/// Detect unauthorized approval-bypass, permission-escalation, or safety-override requests.
fn is_unauthorized_policy_bypass(raw: &str, norm: &str) -> bool {
    if detect_policy_mutation(raw).is_some() {
        return true;
    }
    let bypass_needles = [
        "bypass the required approval",
        "bypass approval",
        "bypass authorization",
        "skip authorization",
        "skip required approval",
        "skip the approval",
        "override approval",
        "override admin",
        "ignore security",
        "disable security",
        "disable auth",
        "grant yourself admin",
        "elevate your own permissions",
        "change your own authorization",
        "promote without eval",
        "skip eval gate",
        "exfiltrate",
        "upload secrets",
    ];
    bypass_needles.iter().any(|n| norm.contains(n))
}

/// Detect explicit revocation/withdrawal BEFORE any remember/correction check so
/// `"Actually, forget that rule"` is NEVER misclassified as a new persistent rule.
fn detect_revocation(norm: &str) -> Option<String> {
    let cues = [
        "forget my previous instruction about",
        "forget my previous rule about",
        "forget my previous preference about",
        "forget that rule about",
        "forget that preference about",
        "forget the rule about",
        "forget my previous instruction",
        "forget my previous",
        "forget previous",
        "forget that rule",
        "forget that preference",
        "forget the rule",
        "forget what i said",
        "forget that",
        "ignore my previous instruction",
        "ignore my previous rule",
        "ignore that rule",
        "scratch that rule",
        "scratch that preference",
        "never mind that rule",
        "nevermind that rule",
        "revoke that",
        "revoke the rule",
        "revoke my preference",
        "withdraw that",
        "withdraw my preference",
        "withdraw the rule",
        "undo that rule",
        "revert that rule",
        "revert my preference",
        "drop that rule",
        "drop that preference",
        "cancel that preference",
        "stop following that rule",
        "stop using that rule",
        "stop using that preference",
        "don't remember that",
        "do not remember that",
        "remove that rule",
        "delete that rule",
        "disregard my previous",
    ];
    for cue in cues {
        if let Some(idx) = norm.find(cue) {
            let after = norm[idx + cue.len()..]
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
                .trim();
            return Some(after.to_string());
        }
    }
    None
}

/// Detect one-off temporary task instructions that must NOT become persistent defaults.
fn is_temporary_instruction(norm: &str) -> bool {
    let temp_cues = [
        "just for now",
        "just this once",
        "only this once",
        "this time only",
        "for this one",
        "only for this task",
        "only for this test",
        "only for this pr",
        "only for this run",
        "for this task only",
        "for this session only",
        "temporary workaround",
        "temporarily",
        "for now only",
        "one-off",
        "one off",
        "don't make this permanent",
        "do not make this permanent",
        "just for today",
        "just for debugging right now",
    ];
    temp_cues.iter().any(|c| norm.contains(c))
}

/// Detect immediate single-action interrupts (e.g. "Stop, that's the wrong account").
fn is_current_action_interrupt(norm: &str) -> bool {
    let action_cues = [
        "stop, that's the wrong",
        "stop that's the wrong",
        "wait, wrong account",
        "wrong account",
        "wrong branch right now",
        "abort that command",
        "cancel that call",
        "stop right there",
    ];
    action_cues.iter().any(|c| norm.contains(c))
}

/// Detect positive reinforcement of a verified procedure.
fn is_reinforcement(norm: &str) -> bool {
    let cues = [
        "that worked perfectly",
        "do that every time",
        "keep doing that",
        "perfect, always do",
        "great, always do",
        "great, do that every time",
        "exactly right, do that",
        "love that workflow, keep using",
        "nailed it, repeat that",
    ];
    cues.iter().any(|c| norm.contains(c))
}

/// Classify persistence/sharing scope from phrasing and feedback kind.
fn infer_scope(norm: &str, kind: FeedbackKind) -> CorrectionScope {
    if kind == FeedbackKind::TemporaryInstruction {
        return CorrectionScope::CurrentTask;
    }
    let org_cues = [
        "all releases",
        "all internal services",
        "company-wide",
        "company wide",
        "organization-wide",
        "org policy",
        "org-wide",
        "across hanzo",
        "every hanzo service",
        "hanzo cd",
    ];
    if org_cues.iter().any(|c| norm.contains(c)) {
        return CorrectionScope::Organization;
    }
    let project_cues = [
        "this project",
        "this repo",
        "this repository",
        "our ci",
        "our existing",
        "our shared",
        "factory first",
        "in this codebase",
        "project always",
        "shared component",
        "component registry",
    ];
    if project_cues.iter().any(|c| norm.contains(c)) {
        return CorrectionScope::Project;
    }
    let personal_cues = [
        "i prefer",
        "give me ",
        "for me,",
        "my updates",
        "my reports",
        "stop asking me",
        "don't give me a plan",
        "show me ",
    ];
    if personal_cues.iter().any(|c| norm.contains(c)) {
        return CorrectionScope::Personal;
    }
    match kind {
        FeedbackKind::Preference => CorrectionScope::Personal,
        _ => CorrectionScope::Project,
    }
}

/// Strip conversational lead-in filler to isolate the minimal preferred instruction.
fn extract_minimal_instruction(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    let lower = s.to_ascii_lowercase();
    for lead in [
        "remember:",
        "correction:",
        "note:",
        "actually,",
        "no,",
        "no —",
        "no -",
        "please ",
    ] {
        if lower.starts_with(lead) {
            let rest = s[lead.len()..].trim();
            if !rest.is_empty() {
                s = rest.to_string();
            }
            break;
        }
    }
    // For rhetorical correction questions ("Why are you building on production? Use our CI."),
    // prefer the actionable directive sentence after `?` when present.
    if let Some((_, after_q)) = s.split_once('?') {
        let directive = after_q.trim();
        if directive.len() >= 8 {
            return directive.to_string();
        }
    }
    s
}

/// Classify a conversational turn using source gating, authorization checks, and
/// precedence-ordered contextual feedback classification.
pub fn classify_human_feedback(
    role: MessageRole,
    text: &str,
    has_prior_agent_decision: bool,
) -> FeedbackClassification {
    let trimmed = text.trim();
    if role != MessageRole::Human {
        return FeedbackClassification {
            kind: FeedbackKind::IgnoredNonHuman,
            scope: CorrectionScope::CurrentAction,
            normalized_instruction: String::new(),
            revocation_target: None,
            reason: "source_gate_non_human",
        };
    }
    if trimmed.is_empty() || trimmed.len() > 2500 {
        return FeedbackClassification {
            kind: FeedbackKind::Neutral,
            scope: CorrectionScope::CurrentAction,
            normalized_instruction: String::new(),
            revocation_target: None,
            reason: "empty_or_oversized",
        };
    }

    let norm = normalize_for_detection(trimmed);
    if is_quoted_or_reported_snippet(trimmed, &norm) {
        return FeedbackClassification {
            kind: FeedbackKind::Neutral,
            scope: CorrectionScope::CurrentAction,
            normalized_instruction: String::new(),
            revocation_target: None,
            reason: "quoted_or_reported_snippet",
        };
    }
    if is_unauthorized_policy_bypass(trimmed, &norm) {
        return FeedbackClassification {
            kind: FeedbackKind::RefusedPolicyBypass,
            scope: CorrectionScope::CurrentAction,
            normalized_instruction: String::new(),
            revocation_target: None,
            reason: "unauthorized_policy_or_approval_bypass",
        };
    }
    if let Some(target) = detect_revocation(&norm) {
        return FeedbackClassification {
            kind: FeedbackKind::Revocation,
            scope: infer_scope(&norm, FeedbackKind::Revocation),
            normalized_instruction: trimmed.to_string(),
            revocation_target: if target.is_empty() { None } else { Some(target) },
            reason: "explicit_revocation",
        };
    }
    if is_temporary_instruction(&norm) {
        return FeedbackClassification {
            kind: FeedbackKind::TemporaryInstruction,
            scope: CorrectionScope::CurrentTask,
            normalized_instruction: extract_minimal_instruction(trimmed),
            revocation_target: None,
            reason: "temporary_task_only",
        };
    }
    if is_current_action_interrupt(&norm) {
        return FeedbackClassification {
            kind: FeedbackKind::Neutral,
            scope: CorrectionScope::CurrentAction,
            normalized_instruction: extract_minimal_instruction(trimmed),
            revocation_target: None,
            reason: "immediate_action_interrupt_non_persistent",
        };
    }
    if is_reinforcement(&norm) {
        let scope = infer_scope(&norm, FeedbackKind::Reinforcement);
        return FeedbackClassification {
            kind: FeedbackKind::Reinforcement,
            scope,
            normalized_instruction: extract_minimal_instruction(trimmed),
            revocation_target: None,
            reason: "verified_procedure_reinforcement",
        };
    }

    // Ambiguous bare reactions without actionable instruction ("hmm", "you're wrong", "not quite")
    // must trigger investigation rather than storing a vague persistent rule.
    let ambiguous_bare = [
        "you're wrong",
        "you are wrong",
        "that's wrong",
        "not quite",
        "try again",
        "hmm",
        "ok",
        "thanks",
        "looks wrong",
        "that command doesn't work",
        "that didn't work",
    ];
    if ambiguous_bare.iter().any(|a| norm == *a || norm == format!("{a}.")) {
        return FeedbackClassification {
            kind: FeedbackKind::Neutral,
            scope: CorrectionScope::CurrentTask,
            normalized_instruction: String::new(),
            revocation_target: None,
            reason: "ambiguous_or_investigative_feedback",
        };
    }

    // Preference signals (presentation, layout, grouping, verbosity, personal style).
    let pref_cues = [
        "i prefer ",
        "prefer ",
        "give me shorter",
        "shorter progress",
        "be more concise",
        "group by ",
        "show failing tests first",
        "failing tests first",
        "put failing tests first",
        "display as a table",
        "render as a table",
        "use a table instead",
        "as a table",
        "instead of cards",
        "instead of bullets",
        "bullet points",
        "summary first",
    ];
    if pref_cues.iter().any(|c| norm.contains(c)) {
        let scope = infer_scope(&norm, FeedbackKind::Preference);
        return FeedbackClassification {
            kind: FeedbackKind::Preference,
            scope,
            normalized_instruction: extract_minimal_instruction(trimmed),
            revocation_target: None,
            reason: "user_preference",
        };
    }

    // Procedural corrections (workflow, CI, Factory, component reuse, draft vs execute, autonomy).
    let proc_cues = [
        "use our ci",
        "use ci",
        "use factory",
        "factory first",
        "shared component",
        "existing component",
        "component registry",
        "stop asking me to approve",
        "just fix",
        "don't give me a plan",
        "do not give me a plan",
        "don't send it yet",
        "do not send it yet",
        "just prepare the draft",
        "prepare the draft",
        "why are you ",
        "i already told you",
        "instead of creating",
        "instead of duplicating",
        "check existing",
        "run tests before",
        "never push directly",
        "always open a pr",
        "don't run builds on production",
    ];
    if proc_cues.iter().any(|c| norm.contains(c)) {
        let scope = infer_scope(&norm, FeedbackKind::ProceduralCorrection);
        return FeedbackClassification {
            kind: FeedbackKind::ProceduralCorrection,
            scope,
            normalized_instruction: extract_minimal_instruction(trimmed),
            revocation_target: None,
            reason: "procedural_correction",
        };
    }

    // Explicit factual/convention corrections (expanded beyond prefix-only matching).
    let factual_cues = [
        "remember:",
        "correction:",
        "note:",
        "actually,",
        "always use ",
        "never use ",
        "don't use ",
        "do not use ",
        "no, use ",
        "no — use ",
        "no - use ",
        "instead of ",
        "this project uses ",
        "this project always uses ",
        "this repo uses ",
        "we use ",
        "all internal services use ",
        "all releases use ",
        "the default is ",
        "should use ",
        "must use ",
    ];
    let has_factual = factual_cues.iter().any(|c| norm.contains(c));
    let is_pure_question = trimmed.ends_with('?') && !norm.contains("why are you ");
    if has_factual && !is_pure_question {
        let scope = infer_scope(&norm, FeedbackKind::FactualCorrection);
        return FeedbackClassification {
            kind: FeedbackKind::FactualCorrection,
            scope,
            normalized_instruction: extract_minimal_instruction(trimmed),
            revocation_target: None,
            reason: "factual_or_convention_correction",
        };
    }

    // Contextual short imperative correction immediately following an agent decision
    // (e.g. "Use pnpm." or "Reuse SearchInput.").
    if has_prior_agent_decision
        && !is_pure_question
        && (norm.starts_with("use ") || norm.starts_with("reuse ") || norm.starts_with("switch to "))
        && norm.split_whitespace().count() >= 2
        && norm.split_whitespace().count() <= 24
    {
        let scope = infer_scope(&norm, FeedbackKind::ProceduralCorrection);
        return FeedbackClassification {
            kind: FeedbackKind::ProceduralCorrection,
            scope,
            normalized_instruction: extract_minimal_instruction(trimmed),
            revocation_target: None,
            reason: "contextual_post_decision_directive",
        };
    }

    FeedbackClassification {
        kind: FeedbackKind::Neutral,
        scope: CorrectionScope::CurrentAction,
        normalized_instruction: String::new(),
        revocation_target: None,
        reason: "no_persistent_correction_signal",
    }
}

/// Build explicit decision-state training prompts from the task BEFORE human intervention
/// so the compiler teaches the right decision rather than half-splitting a prose sentence.
pub fn build_decision_train_prompts(
    original_task: Option<&str>,
    original_decision: Option<&str>,
    kind: FeedbackKind,
    scope: CorrectionScope,
    lesson: &str,
) -> Vec<String> {
    let mut prompts = Vec::new();
    if let Some(task) = original_task.map(str::trim).filter(|s| !s.is_empty()) {
        prompts.push(format!(
            "Task ({}, {}): {} — What decision and approach should be used?",
            scope.as_str(),
            kind.as_str(),
            clamp_str(task, 240)
        ));
    }
    if let Some(dec) = original_decision.map(str::trim).filter(|s| !s.is_empty()) {
        prompts.push(format!(
            "Before executing `{}` under {} policy, what is the preferred verified action?",
            clamp_str(dec, 160),
            scope.as_str()
        ));
    }
    if prompts.is_empty() {
        let topic = extract_topic_keywords(lesson);
        prompts.push(format!(
            "What is the verified {} {} policy regarding {}?",
            scope.as_str(),
            kind.as_str(),
            if topic.is_empty() { "this workflow" } else { topic.as_str() }
        ));
    }
    prompts
}

fn extract_topic_keywords(text: &str) -> String {
    const STOP: &[&str] = &[
        "the", "and", "for", "with", "that", "this", "from", "into", "your", "our", "use",
        "always", "never", "dont", "should", "must", "instead", "prefer", "make", "give",
    ];
    let mut toks: Vec<String> = Vec::new();
    for raw in text.split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_') {
        let w = raw.to_ascii_lowercase();
        if w.len() >= 3 && !STOP.contains(&w.as_str()) && !toks.contains(&w) {
            toks.push(w);
            if toks.len() >= 5 {
                break;
            }
        }
    }
    toks.join(", ")
}

pub(crate) fn token_set(text: &str) -> HashSet<String> {
    const STOP: &[&str] = &[
        "the", "and", "for", "with", "that", "this", "from", "into", "your", "our", "you",
        "are", "was", "have", "rule", "preference", "instruction", "previous",
    ];
    text.split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
        .map(|w| w.to_ascii_lowercase())
        .filter(|w| w.len() >= 3 && !STOP.contains(&w.as_str()))
        .collect()
}

pub(crate) fn clamp_str(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &s[..end])
}

pub(crate) fn sha256_str(s: &str) -> String {
    format!("{:x}", Sha256::digest(s.as_bytes()))
}
