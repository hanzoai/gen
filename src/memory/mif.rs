//! MIF 1.0 (Modeled Information Format) JSON-LD export/import mapping for
//! `.mem` <-> MNEMOS / `zoo.network` interoperability.
//!
//! Aligns with MIF 1.0 (<https://mif-spec.dev>) and MNEMOS's native CHARON mapping:
//! - `@id`: deterministic `urn:mif:<uuid5>` derived from the memory ID
//! - `conceptType`: `episodic | semantic | procedural`
//! - `provenance`: W3C-PROV aligned source/agent/commit metadata
//! - `properties`: namespaced scalar extensions (`hanzo:*`, `mnemos:*`, `zoo:*`)
//! - Fail-closed vault redaction (`namespace == "vault"` redacts content unless authorized).

use std::collections::BTreeMap;

use anyhow::{bail, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::dag::{EpisodicCommit, EpisodicDagStore};
use super::skill::CompiledSkill;

/// MIF 1.0 JSON-LD context URL (matching `mif-spec.dev` / MNEMOS CHARON).
pub const MIF_CONTEXT_URL: &str = "https://mif-spec.dev/ns/context.jsonld";
/// MIF 1.0 concept JSON schema ID.
pub const MIF_SCHEMA_ID: &str = "https://mif-spec.dev/schema/mif.schema.json";
/// MIF specification version emitted by this module.
pub const MIF_SPEC_VERSION: &str = "1.0";
/// Vault redaction sentinel matching MNEMOS CHARON boundary rules.
pub const VAULT_REDACTED_CONTENT: &str = "[CONTENT ENCRYPTED]";

/// RFC 4122 URL namespace UUID (`6ba7b811-9dad-11d1-80b4-00c04fd430c8`).
const UUID_NAMESPACE_URL: [u8; 16] = [
    0x6b, 0xa7, 0xb8, 0x11, 0x9d, 0xad, 0x11, 0xd1, 0x80, 0xb4, 0x00, 0xc0, 0x4f, 0xd4, 0x30, 0xc8,
];

/// MIF 1.0 ontological concept triad.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MifConceptType {
    Episodic,
    Semantic,
    Procedural,
}

/// W3C-PROV provenance block inside a MIF 1.0 concept.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MifProvenance {
    #[serde(rename = "@type", default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    #[serde(rename = "agentVersion", default, skip_serializing_if = "Option::is_none")]
    pub agent_version: Option<String>,
    #[serde(rename = "sourceType", default, skip_serializing_if = "Option::is_none")]
    pub source_type: Option<String>,
    #[serde(rename = "sourceRef", default, skip_serializing_if = "Option::is_none")]
    pub source_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
}

/// One MIF 1.0 JSON-LD concept record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MifConcept {
    #[serde(rename = "@context")]
    pub context: String,
    #[serde(rename = "@id")]
    pub id: String,
    #[serde(rename = "@type")]
    pub kind: String,
    #[serde(rename = "conceptType")]
    pub concept_type: MifConceptType,
    pub content: String,
    pub created: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modified: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub namespace: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<MifProvenance>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub properties: BTreeMap<String, Value>,
}

/// Portable MIF 1.0 JSON-LD bundle for `.mem` <-> MNEMOS / `zoo.network` interchange.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MifBundle {
    #[serde(rename = "@context")]
    pub context: String,
    pub spec_version: String,
    pub schema_id: String,
    pub source_system: String,
    pub source_version: String,
    pub exported_at: String,
    pub concept_count: usize,
    pub concepts: Vec<MifConcept>,
}

/// Report returned after importing a [`MifBundle`] into a local `.mem` DAG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MifImportReport {
    pub imported: usize,
    pub skipped_vault_redacted: usize,
    pub committed_ids: Vec<String>,
}

/// Compute the deterministic MIF 1.0 `urn:mif:<uuid5>` identifier for a memory ID,
/// matching MNEMOS's `uuid5(uuid5(URL, "https://mnemos.dev/id"), memory_id)`.
pub fn mif_urn_for_id(memory_id: &str) -> String {
    let mnemos_ns = uuidv5(&UUID_NAMESPACE_URL, b"https://mnemos.dev/id");
    let id_uuid = uuidv5(&mnemos_ns, memory_id.as_bytes());
    format!("urn:mif:{}", format_uuid(&id_uuid))
}

/// Export episodic `.mem` commits and compiled Tier 3 skills into a MIF 1.0 JSON-LD bundle.
///
/// When `redact_vault` is `true` (recommended fail-closed default), any record in
/// `namespace == "vault"` has its content replaced with `[CONTENT ENCRYPTED]` and
/// `provenance.sourceRef` replaced with `"redacted"`.
pub fn export_to_mif(
    commits: &[EpisodicCommit],
    skills: &[CompiledSkill],
    default_namespace: &str,
    zoo_bank_namespace: Option<&str>,
    redact_vault: bool,
) -> MifBundle {
    let mut concepts = Vec::with_capacity(commits.len() + skills.len());
    let base_ns = if default_namespace.trim().is_empty() {
        "default"
    } else {
        default_namespace.trim()
    };

    for c in commits {
        let ns = if c.scope.trim().is_empty() || c.scope == "project" {
            base_ns.to_string()
        } else {
            c.scope.clone()
        };
        let is_vault = redact_vault && ns.eq_ignore_ascii_case("vault");
        let mut props = BTreeMap::new();
        props.insert("hanzo:memory_id".into(), json!(c.id));
        props.insert("hanzo:commit_hash".into(), json!(c.commit_hash));
        props.insert("hanzo:version".into(), json!(c.version));
        props.insert("hanzo:provenance".into(), json!(c.provenance));
        props.insert("mnemos:id".into(), json!(c.id));
        if let Some(parent) = &c.parent_hash {
            props.insert("hanzo:parent_hash".into(), json!(parent));
        }
        if let Some(zoo_ns) = zoo_bank_namespace.filter(|s| !s.trim().is_empty()) {
            props.insert("zoo:bank_namespace".into(), json!(zoo_ns.trim()));
        }
        concepts.push(MifConcept {
            context: MIF_CONTEXT_URL.to_string(),
            id: mif_urn_for_id(&c.id),
            kind: "Concept".to_string(),
            concept_type: MifConceptType::Episodic,
            content: if is_vault {
                VAULT_REDACTED_CONTENT.to_string()
            } else {
                c.content.clone()
            },
            created: c.ts.clone(),
            modified: Some(c.ts.clone()),
            namespace: ns,
            tags: c.tags.clone(),
            summary: None,
            provenance: Some(MifProvenance {
                kind: Some("Provenance".to_string()),
                agent: Some("hanzo-gen".to_string()),
                agent_version: Some(env!("CARGO_PKG_VERSION").to_string()),
                source_type: Some(map_source_type(&c.provenance).to_string()),
                source_ref: Some(if is_vault {
                    "redacted".to_string()
                } else {
                    c.commit_hash.clone()
                }),
                confidence: Some(1.0),
            }),
            properties: props,
        });
    }

    for s in skills {
        let is_vault = redact_vault && base_ns.eq_ignore_ascii_case("vault");
        let mut props = BTreeMap::new();
        props.insert("hanzo:skill_id".into(), json!(s.id));
        props.insert("hanzo:skill_slug".into(), json!(s.slug));
        props.insert("hanzo:skill_sha256".into(), json!(s.skill_sha256));
        props.insert("mnemos:id".into(), json!(s.id));
        if let Some(zoo_ns) = zoo_bank_namespace.filter(|z| !z.trim().is_empty()) {
            props.insert("zoo:bank_namespace".into(), json!(zoo_ns.trim()));
        }
        let body_text = if s.body.is_empty() {
            s.claims
                .iter()
                .map(|cl| cl.text.as_str())
                .collect::<Vec<_>>()
                .join("\n")
        } else {
            s.body.clone()
        };
        concepts.push(MifConcept {
            context: MIF_CONTEXT_URL.to_string(),
            id: mif_urn_for_id(&s.id),
            kind: "Concept".to_string(),
            concept_type: MifConceptType::Semantic,
            content: if is_vault {
                VAULT_REDACTED_CONTENT.to_string()
            } else {
                body_text
            },
            created: s.compiled_at.clone(),
            modified: Some(s.compiled_at.clone()),
            namespace: base_ns.to_string(),
            tags: s.entities.clone(),
            summary: if is_vault || s.gist.is_empty() {
                None
            } else {
                Some(s.gist.clone())
            },
            provenance: Some(MifProvenance {
                kind: Some("Provenance".to_string()),
                agent: Some("hanzo-gen".to_string()),
                agent_version: Some(env!("CARGO_PKG_VERSION").to_string()),
                source_type: Some("agent_inferred".to_string()),
                source_ref: Some(if is_vault {
                    "redacted".to_string()
                } else {
                    s.skill_sha256.clone()
                }),
                confidence: Some(s.confidence),
            }),
            properties: props,
        });
    }

    MifBundle {
        context: MIF_CONTEXT_URL.to_string(),
        spec_version: MIF_SPEC_VERSION.to_string(),
        schema_id: MIF_SCHEMA_ID.to_string(),
        source_system: "hanzo-gen".to_string(),
        source_version: env!("CARGO_PKG_VERSION").to_string(),
        exported_at: Utc::now().to_rfc3339(),
        concept_count: concepts.len(),
        concepts,
    }
}

/// Import a MIF 1.0 JSON-LD bundle (from MNEMOS, `zoo.network`, or `hanzo-gen`) into the
/// local episodic `.mem` commit DAG, preserving memory IDs, tags, and provenance while
/// enforcing secret and policy-mutation firewalls.
pub fn import_mif_into_dag(
    bundle: &MifBundle,
    dag: &EpisodicDagStore,
    fallback_scope: &str,
) -> Result<MifImportReport> {
    if bundle.spec_version != MIF_SPEC_VERSION {
        bail!(
            "unsupported MIF spec_version `{}` (expected `{MIF_SPEC_VERSION}`)",
            bundle.spec_version
        );
    }
    let mut imported = 0usize;
    let mut skipped_vault_redacted = 0usize;
    let mut committed_ids = Vec::new();

    for concept in &bundle.concepts {
        if concept.content.trim() == VAULT_REDACTED_CONTENT {
            skipped_vault_redacted += 1;
            continue;
        }
        let native_id = concept
            .properties
            .get("hanzo:memory_id")
            .or_else(|| concept.properties.get("mnemos:id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .unwrap_or_else(|| {
                concept
                    .id
                    .strip_prefix("urn:mif:")
                    .unwrap_or(&concept.id)
                    .replace(':', "_")
            });
        let scope = if concept.namespace.trim().is_empty() {
            fallback_scope
        } else {
            concept.namespace.trim()
        };
        let provenance = concept
            .properties
            .get("hanzo:provenance")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                concept
                    .provenance
                    .as_ref()
                    .and_then(|p| p.source_type.as_deref())
                    .filter(|s| !s.trim().is_empty())
            })
            .unwrap_or("mif_import");
        let commit = dag.commit(
            Some(&native_id),
            &concept.content,
            scope,
            provenance,
            concept.tags.clone(),
        )?;
        committed_ids.push(commit.id);
        imported += 1;
    }

    Ok(MifImportReport {
        imported,
        skipped_vault_redacted,
        committed_ids,
    })
}

/// Map internal Hanzo provenance labels onto the MIF 1.0 `Provenance.sourceType` enum.
fn map_source_type(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "explicit_fact" | "user_correction" | "user_explicit" | "user" => "user_explicit",
        "user_implicit" => "user_implicit",
        "agent_inferred" | "compiled_skill" | "agent_assertion" => "agent_inferred",
        "passing_test" | "verified_diff" | "failed_approach" | "system_generated" => {
            "system_generated"
        }
        _ => "external_import",
    }
}

/// RFC 4122 UUIDv5 (SHA-1 name-based UUID).
fn uuidv5(namespace: &[u8; 16], name: &[u8]) -> [u8; 16] {
    let mut input = Vec::with_capacity(16 + name.len());
    input.extend_from_slice(namespace);
    input.extend_from_slice(name);
    let digest = sha1_bytes(&input);
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&digest[..16]);
    uuid[6] = (uuid[6] & 0x0f) | 0x50; // version 5
    uuid[8] = (uuid[8] & 0x3f) | 0x80; // RFC 4122 variant
    uuid
}

fn format_uuid(b: &[u8; 16]) -> String {
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
    )
}

/// Self-contained FIPS 180-4 SHA-1 used exclusively for RFC 4122 UUIDv5 identifier derivation
/// (never for cryptographic security — Ed25519 + SHA-256 handle all signatures and hashes).
fn sha1_bytes(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h[0], h[1], h[2], h[3], h[4]);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A827999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1BBCDCu32),
                _ => (b ^ c ^ d, 0xCA62C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }

    let mut out = [0u8; 20];
    for (i, &word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}
