//! Pure-Rust `.hmem` v1 binary compiler and verifier.
//!
//! 100% byte-compatible with `hanzo-engine/src/memory/mod.rs::MemoryBank::{save_hmem, load_hmem}`:
//! `[0..4]=b"HMEM"`, `[4..8]=1u32 LE`, `[8..16]=payload_len:u64 LE (<= 512 MiB)`, `[16..]=compact JSON`.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::format::{sha256_bytes, HMEM_FORMAT_VERSION, HMEM_MAGIC, MAX_HMEM_PAYLOAD_BYTES};
pub use super::hmem_ple::{
    derive_cue_from_text, ple_hash_fingerprint, ple_hash_rows, tokenize_cue_deterministic,
    PleHashConfig, QuantizedDeltaRow, RowQuant,
};
use super::memory::MemoryFact;
use super::redact::contains_secret;

pub const DEFAULT_HEAD_WIDTH: usize = 160;
pub const HMEM_COMPILER_VERSION: &str = "hanzo-gen-hmem/1.0.0";

/// MoDE contextual gate matching `hanzo-engine/src/memory/mod.rs::MoDEGate`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MoDEGate {
    Constant {
        gain: f32,
    },
    Contextual {
        router_key: Vec<f32>,
        temperature: f32,
        bias: f32,
        gain: f32,
    },
}

impl Default for MoDEGate {
    fn default() -> Self {
        Self::Constant { gain: 1.0 }
    }
}

impl MoDEGate {
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Constant { gain } => {
                anyhow::ensure!(
                    gain.is_finite(),
                    "MoDEGate::Constant non-finite gain {gain}"
                );
            }
            Self::Contextual {
                router_key,
                temperature,
                bias,
                gain,
            } => {
                anyhow::ensure!(
                    !router_key.is_empty(),
                    "MoDEGate::Contextual router_key empty"
                );
                anyhow::ensure!(
                    temperature.is_finite() && *temperature > 0.0,
                    "MoDEGate::Contextual temperature must be finite and > 0"
                );
                anyhow::ensure!(
                    bias.is_finite() && gain.is_finite(),
                    "MoDEGate::Contextual bias/gain non-finite"
                );
                anyhow::ensure!(
                    router_key.iter().all(|v| v.is_finite()),
                    "MoDEGate::Contextual router_key non-finite"
                );
            }
        }
        Ok(())
    }
}

/// Reversible low-rank weight-space delta `ΔW = U V^T`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LowRankWeightDelta {
    pub d_out: usize,
    pub d_in: usize,
    pub rank: usize,
    pub u: Vec<f32>,
    pub v: Vec<f32>,
}

impl LowRankWeightDelta {
    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(
            self.d_out > 0 && self.d_in > 0 && self.rank > 0,
            "LowRankWeightDelta dims must be > 0"
        );
        let eu = self
            .d_out
            .checked_mul(self.rank)
            .ok_or_else(|| anyhow!("LowRankWeightDelta u overflow"))?;
        let ev = self
            .d_in
            .checked_mul(self.rank)
            .ok_or_else(|| anyhow!("LowRankWeightDelta v overflow"))?;
        anyhow::ensure!(
            self.u.len() == eu && self.v.len() == ev,
            "LowRankWeightDelta length mismatch"
        );
        anyhow::ensure!(
            self.u.iter().all(|x| x.is_finite()) && self.v.iter().all(|x| x.is_finite()),
            "LowRankWeightDelta contains non-finite entries"
        );
        Ok(())
    }
}

/// Provenance record embedded inside every `.hmem` bank.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BankProvenance {
    pub source_repo: String,
    pub git_commit: String,
    pub created_at_utc: String,
    pub compiler_version: String,
    pub entry_count: usize,
    pub collision_count: usize,
    pub notes: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_arch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ple_hash_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
}

/// Wire-compatible `.hmem` v1 memory bank matching `hanzo-engine/src/memory/mod.rs::MemoryBank`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HmemBank {
    pub bank_id: String,
    pub namespace: String,
    pub version: u32,
    pub head_width: usize,
    pub quant: RowQuant,
    pub gate: MoDEGate,
    pub provenance: BankProvenance,
    pub rows: BTreeMap<u32, QuantizedDeltaRow>,
    pub symbol_index: BTreeMap<String, String>,
    pub value_proj_delta: Option<LowRankWeightDelta>,
}

impl HmemBank {
    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(
            !self.bank_id.trim().is_empty(),
            "HmemBank.bank_id must be non-empty"
        );
        anyhow::ensure!(
            !self.namespace.trim().is_empty(),
            "HmemBank.namespace must be non-empty"
        );
        anyhow::ensure!(
            self.version == HMEM_FORMAT_VERSION,
            "unsupported HmemBank.version {}",
            self.version
        );
        anyhow::ensure!(self.head_width > 0, "HmemBank.head_width must be > 0");
        self.gate.validate()?;
        for (&row_id, row) in &self.rows {
            row.validate(self.head_width).with_context(|| {
                format!("HmemBank {}/{} row {row_id}", self.namespace, self.bank_id)
            })?;
        }
        if let Some(ref lr) = self.value_proj_delta {
            lr.validate().with_context(|| {
                format!(
                    "HmemBank {}/{} value_proj_delta",
                    self.namespace, self.bank_id
                )
            })?;
        }
        Ok(())
    }

    /// Cryptographic SHA-256 digest matching `hanzo-engine/src/memory/mod.rs::content_sha256`.
    pub fn content_sha256(&self) -> String {
        let mut h = Sha256::new();
        h.update(b"hanzo.hmem.bank.v1\0");
        update_len_bytes(&mut h, self.namespace.as_bytes());
        update_len_bytes(&mut h, self.bank_id.as_bytes());
        h.update(self.version.to_le_bytes());
        h.update((self.head_width as u64).to_le_bytes());
        h.update([self.quant.tag()]);
        match &self.gate {
            MoDEGate::Constant { gain } => {
                h.update([0u8]);
                h.update(gain.to_bits().to_le_bytes());
            }
            MoDEGate::Contextual {
                router_key,
                temperature,
                bias,
                gain,
            } => {
                h.update([1u8]);
                h.update((router_key.len() as u64).to_le_bytes());
                for &v in router_key {
                    h.update(v.to_bits().to_le_bytes());
                }
                h.update(temperature.to_bits().to_le_bytes());
                h.update(bias.to_bits().to_le_bytes());
                h.update(gain.to_bits().to_le_bytes());
            }
        }
        h.update((self.rows.len() as u64).to_le_bytes());
        for (&row_id, qrow) in &self.rows {
            h.update(row_id.to_le_bytes());
            h.update([qrow.quant.tag()]);
            h.update((qrow.width as u64).to_le_bytes());
            h.update(qrow.scale.to_bits().to_le_bytes());
            update_len_bytes(&mut h, &qrow.payload);
        }
        match &self.value_proj_delta {
            None => h.update([0u8]),
            Some(lr) => {
                h.update([1u8]);
                h.update((lr.d_out as u64).to_le_bytes());
                h.update((lr.d_in as u64).to_le_bytes());
                h.update((lr.rank as u64).to_le_bytes());
                for &v in &lr.u {
                    h.update(v.to_bits().to_le_bytes());
                }
                for &v in &lr.v {
                    h.update(v.to_bits().to_le_bytes());
                }
            }
        }
        update_len_bytes(&mut h, self.provenance.source_repo.as_bytes());
        update_len_bytes(&mut h, self.provenance.git_commit.as_bytes());
        update_len_bytes(&mut h, self.provenance.compiler_version.as_bytes());
        update_opt_str(&mut h, self.provenance.model_arch.as_deref());
        update_opt_str(&mut h, self.provenance.tokenizer_sha256.as_deref());
        update_opt_str(&mut h, self.provenance.tokenizer_mode.as_deref());
        update_opt_str(&mut h, self.provenance.ple_hash_fingerprint.as_deref());
        update_opt_str(&mut h, self.provenance.corpus_sha256.as_deref());
        format!("{:x}", h.finalize())
    }
}

fn update_len_bytes(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

fn update_opt_str(h: &mut Sha256, opt: Option<&str>) {
    match opt {
        None => h.update([0u8]),
        Some(s) => {
            h.update([1u8]);
            update_len_bytes(h, s.as_bytes());
        }
    }
}

/// Structured knowledge fact ready for `.hmem` compilation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HmemFact {
    pub fact_id: String,
    #[serde(alias = "cue_trigram_topic")]
    pub cue: String,
    pub principle: String,
    #[serde(default)]
    pub equation_or_mechanism: String,
    #[serde(default)]
    pub domain_dimension: String,
    #[serde(default)]
    pub l3_ptr: String,
    #[serde(default)]
    pub source_repo: String,
    #[serde(default)]
    pub license: String,
}

impl HmemFact {
    pub fn from_memory_fact(fact: &MemoryFact) -> Self {
        Self {
            fact_id: fact.id.clone(),
            cue: derive_cue_from_text(&fact.text),
            principle: fact.text.trim().to_string(),
            equation_or_mechanism: String::new(),
            domain_dimension: fact.scope.to_string(),
            l3_ptr: fact
                .evidence_ref
                .clone()
                .unwrap_or_else(|| format!("memory/facts.jsonl#{}", fact.id)),
            source_repo: "project-local".to_string(),
            license: "apache-2.0".to_string(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollisionPolicy {
    #[default]
    Average,
    Reject,
}

#[derive(Clone, Debug)]
pub struct HmemCompileConfig {
    pub bank_id: String,
    pub namespace: String,
    pub head_width: usize,
    pub quant: RowQuant,
    pub gate: MoDEGate,
    pub ple: PleHashConfig,
    pub collision_policy: CollisionPolicy,
    pub source_repo: String,
    pub git_commit: String,
    pub model_arch: Option<String>,
    pub tokenizer_sha256: Option<String>,
    pub tokenizer_mode: Option<String>,
    pub base_model_sha256: Option<String>,
    pub project_id: Option<String>,
    pub notes: String,
}

impl Default for HmemCompileConfig {
    fn default() -> Self {
        Self {
            bank_id: "hanzo-memory-bank".to_string(),
            namespace: "org/hanzo".to_string(),
            head_width: DEFAULT_HEAD_WIDTH,
            quant: RowQuant::Int8,
            gate: MoDEGate::Constant { gain: 1.0 },
            ple: PleHashConfig::zen7_default(),
            collision_policy: CollisionPolicy::Average,
            source_repo: "hanzoai/gen".to_string(),
            git_commit: "local".to_string(),
            model_arch: Some("zen7".to_string()),
            tokenizer_sha256: None,
            tokenizer_mode: Some("deterministic-subword-v1".to_string()),
            base_model_sha256: None,
            project_id: None,
            notes: String::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HmemCompileReport {
    pub bank_id: String,
    pub namespace: String,
    pub head_width: usize,
    pub quant: RowQuant,
    pub entry_count: usize,
    pub unique_rows: usize,
    pub collision_count: usize,
    pub full_sig_conflicts: usize,
    pub ple_hash_fingerprint: String,
    pub corpus_sha256: String,
    pub content_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HmemVerifyReport {
    pub bank_id: String,
    pub namespace: String,
    pub version: u32,
    pub head_width: usize,
    pub quant: RowQuant,
    pub row_count: usize,
    pub entry_count: usize,
    pub collision_count: usize,
    pub ple_hash_fingerprint: Option<String>,
    pub content_sha256: String,
    pub file_bytes: usize,
}

fn deterministic_fact_delta(fact: &HmemFact, head_width: usize) -> Vec<f32> {
    let mut h = Sha256::new();
    h.update(b"hanzo.hmem.fact.delta.v1\0");
    update_len_bytes(&mut h, fact.fact_id.as_bytes());
    update_len_bytes(&mut h, fact.cue.as_bytes());
    update_len_bytes(&mut h, fact.principle.as_bytes());
    update_len_bytes(&mut h, fact.equation_or_mechanism.as_bytes());
    update_len_bytes(&mut h, fact.domain_dimension.as_bytes());
    let seed: [u8; 32] = h.finalize().into();

    let mut out = Vec::with_capacity(head_width);
    let mut block_idx = 0u32;
    while out.len() < head_width {
        let mut bh = Sha256::new();
        bh.update(seed);
        bh.update(block_idx.to_le_bytes());
        for &b in &bh.finalize() {
            if out.len() == head_width {
                break;
            }
            out.push(((f32::from(b) / 127.5) - 1.0) * 0.05);
        }
        block_idx = block_idx.wrapping_add(1);
    }
    out
}

/// Deterministically compile structured [`HmemFact`] entries into an [`HmemBank`].
pub fn compile_hmem_from_facts(
    facts: &[HmemFact],
    cfg: &HmemCompileConfig,
) -> Result<(HmemBank, HmemCompileReport)> {
    anyhow::ensure!(
        !cfg.bank_id.trim().is_empty(),
        "HmemCompileConfig.bank_id must be non-empty"
    );
    anyhow::ensure!(
        !cfg.namespace.trim().is_empty(),
        "HmemCompileConfig.namespace must be non-empty"
    );
    anyhow::ensure!(
        cfg.head_width > 0,
        "HmemCompileConfig.head_width must be > 0"
    );
    anyhow::ensure!(
        !facts.is_empty(),
        "cannot compile .hmem bank from empty fact list"
    );
    cfg.gate.validate()?;
    cfg.ple.validate()?;

    let num_heads = cfg.ple.num_heads();
    let ple_fp = ple_hash_fingerprint(&cfg.ple);
    let mut sig_owners: BTreeMap<Vec<u32>, String> = BTreeMap::new();
    let mut full_sig_conflicts: Vec<(String, String)> = Vec::new();
    let mut row_accum: BTreeMap<u32, (Vec<f32>, usize)> = BTreeMap::new();
    let mut symbol_index: BTreeMap<String, String> = BTreeMap::new();
    let mut collision_count = 0usize;
    let mut corpus_hasher = Sha256::new();

    for (idx, fact) in facts.iter().enumerate() {
        let cue = fact.cue.trim();
        let principle = fact.principle.trim();
        anyhow::ensure!(
            !cue.is_empty(),
            "fact #{idx} (`{}`) has empty cue",
            fact.fact_id
        );
        anyhow::ensure!(
            !principle.is_empty(),
            "fact #{idx} (`{}`) has empty principle",
            fact.fact_id
        );
        anyhow::ensure!(
            !contains_secret(cue)
                && !contains_secret(principle)
                && !contains_secret(&fact.equation_or_mechanism)
                && !contains_secret(&fact.l3_ptr),
            "secret pattern detected in fact `{}`; refusing to compile .hmem",
            fact.fact_id
        );

        let fact_key = if fact.fact_id.trim().is_empty() {
            format!("fact-{idx:06}")
        } else {
            fact.fact_id.trim().to_string()
        };
        let l3_ptr = if fact.l3_ptr.trim().is_empty() {
            format!("{}#{}", cfg.source_repo, fact_key)
        } else {
            fact.l3_ptr.trim().to_string()
        };

        let toks = tokenize_cue_deterministic(cue);
        let all_rows = ple_hash_rows(&cfg.ple, &[], &toks)?;
        anyhow::ensure!(
            all_rows.len() >= num_heads,
            "ple_hash_rows produced too few rows for `{fact_key}`"
        );
        let sig = all_rows[all_rows.len() - num_heads..].to_vec();

        if let Some(prev) = sig_owners.get(&sig) {
            full_sig_conflicts.push((prev.clone(), fact_key.clone()));
            if cfg.collision_policy == CollisionPolicy::Reject {
                continue;
            }
        } else {
            sig_owners.insert(sig.clone(), fact_key.clone());
        }

        symbol_index.insert(fact_key.clone(), l3_ptr);
        update_len_bytes(&mut corpus_hasher, fact_key.as_bytes());
        update_len_bytes(&mut corpus_hasher, cue.as_bytes());
        update_len_bytes(&mut corpus_hasher, principle.as_bytes());
        update_len_bytes(&mut corpus_hasher, fact.equation_or_mechanism.as_bytes());

        let vec = deterministic_fact_delta(fact, cfg.head_width);
        for &row_id in &sig {
            match row_accum.get_mut(&row_id) {
                Some((acc, cnt)) => {
                    collision_count += 1;
                    for (a, &v) in acc.iter_mut().zip(&vec) {
                        *a += v;
                    }
                    *cnt += 1;
                }
                None => {
                    row_accum.insert(row_id, (vec.clone(), 1));
                }
            }
        }
    }

    if cfg.collision_policy == CollisionPolicy::Reject && !full_sig_conflicts.is_empty() {
        let sample = full_sig_conflicts
            .iter()
            .take(5)
            .map(|(a, b)| format!("{a} <-> {b}"))
            .collect::<Vec<_>>()
            .join("; ");
        bail!(
            "refusing to silently overwrite {} full-signature colliding facts (examples: {sample})",
            full_sig_conflicts.len()
        );
    }

    let rows = row_accum
        .into_iter()
        .map(|(row_id, (acc, cnt))| {
            let vals = if cnt > 1 {
                let inv = 1.0 / (cnt as f32);
                acc.into_iter().map(|v| v * inv).collect()
            } else {
                acc
            };
            (row_id, QuantizedDeltaRow::encode(&vals, cfg.quant))
        })
        .collect::<BTreeMap<_, _>>();

    let corpus_sha256 = format!("{:x}", corpus_hasher.finalize());
    let notes = if cfg.notes.trim().is_empty() {
        format!(
            "compiled_by={} entries={} unique_rows={} collisions={} full_sig_conflicts={}",
            HMEM_COMPILER_VERSION,
            symbol_index.len(),
            rows.len(),
            collision_count,
            full_sig_conflicts.len()
        )
    } else {
        cfg.notes.clone()
    };

    let bank = HmemBank {
        bank_id: cfg.bank_id.clone(),
        namespace: cfg.namespace.clone(),
        version: HMEM_FORMAT_VERSION,
        head_width: cfg.head_width,
        quant: cfg.quant,
        gate: cfg.gate.clone(),
        provenance: BankProvenance {
            source_repo: cfg.source_repo.clone(),
            git_commit: cfg.git_commit.clone(),
            created_at_utc: Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
            compiler_version: HMEM_COMPILER_VERSION.to_string(),
            entry_count: symbol_index.len(),
            collision_count,
            notes,
            model_arch: cfg.model_arch.clone(),
            tokenizer_sha256: cfg.tokenizer_sha256.clone(),
            tokenizer_mode: cfg.tokenizer_mode.clone(),
            ple_hash_fingerprint: Some(ple_fp.clone()),
            corpus_sha256: Some(corpus_sha256.clone()),
            base_model_sha256: cfg.base_model_sha256.clone(),
            project_id: cfg.project_id.clone(),
        },
        rows,
        symbol_index,
        value_proj_delta: None,
    };
    bank.validate()?;

    let report = HmemCompileReport {
        bank_id: bank.bank_id.clone(),
        namespace: bank.namespace.clone(),
        head_width: bank.head_width,
        quant: bank.quant,
        entry_count: bank.provenance.entry_count,
        unique_rows: bank.rows.len(),
        collision_count,
        full_sig_conflicts: full_sig_conflicts.len(),
        ple_hash_fingerprint: ple_fp,
        corpus_sha256,
        content_sha256: bank.content_sha256(),
    };
    Ok((bank, report))
}

/// Persist an [`HmemBank`] to a versioned `.hmem` v1 file.
pub fn save_hmem(bank: &HmemBank, path: &Path) -> Result<usize> {
    bank.validate()?;
    let json = serde_json::to_vec(bank).context("serializing HmemBank JSON")?;
    anyhow::ensure!(
        !json.is_empty() && json.len() <= MAX_HMEM_PAYLOAD_BYTES,
        "HmemBank payload {} bytes outside valid range (1..={MAX_HMEM_PAYLOAD_BYTES})",
        json.len()
    );
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = std::fs::File::create(path)
        .with_context(|| format!("creating .hmem file {}", path.display()))?;
    f.write_all(HMEM_MAGIC)?;
    f.write_all(&HMEM_FORMAT_VERSION.to_le_bytes())?;
    f.write_all(&(json.len() as u64).to_le_bytes())?;
    f.write_all(&json)?;
    f.flush()?;
    Ok(16 + json.len())
}

pub fn load_hmem(path: &Path) -> Result<HmemBank> {
    load_hmem_with_limit(path, MAX_HMEM_PAYLOAD_BYTES)
}

/// Load and validate a `.hmem` v1 file, enforcing payload bounds BEFORE allocating.
pub fn load_hmem_with_limit(path: &Path, max_payload_bytes: usize) -> Result<HmemBank> {
    let mut f = std::fs::File::open(path)
        .with_context(|| format!("opening .hmem file {}", path.display()))?;
    let file_len = f.metadata()?.len();
    anyhow::ensure!(
        file_len >= 16,
        "{} is too short ({file_len} bytes)",
        path.display()
    );
    let mut header = [0u8; 16];
    f.read_exact(&mut header)?;
    anyhow::ensure!(
        &header[0..4] == HMEM_MAGIC,
        "{} has invalid .hmem magic",
        path.display()
    );
    let version = u32::from_le_bytes(header[4..8].try_into().unwrap());
    anyhow::ensure!(
        version == HMEM_FORMAT_VERSION,
        "unsupported .hmem version {version}"
    );
    let declared_len = u64::from_le_bytes(header[8..16].try_into().unwrap());
    anyhow::ensure!(
        declared_len > 0 && declared_len <= max_payload_bytes as u64,
        "{} declares payload of {declared_len} bytes, outside limit 1..={max_payload_bytes}",
        path.display()
    );
    anyhow::ensure!(
        declared_len.saturating_add(16) <= file_len,
        "{} declares payload of {declared_len} bytes but file is only {file_len} bytes",
        path.display()
    );
    let mut buf = vec![0u8; declared_len as usize];
    f.read_exact(&mut buf)?;
    let bank: HmemBank = serde_json::from_slice(&buf)
        .with_context(|| format!("parsing HmemBank JSON from {}", path.display()))?;
    bank.validate()?;
    Ok(bank)
}

/// Load, validate, and verify secret hygiene + optional namespace on a `.hmem` file.
pub fn verify_hmem(path: &Path, expected_namespace: Option<&str>) -> Result<HmemVerifyReport> {
    let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let bank = load_hmem(path)?;
    if let Some(expected_ns) = expected_namespace {
        anyhow::ensure!(
            bank.namespace == expected_ns,
            ".hmem namespace mismatch: expected `{expected_ns}`, got `{}`",
            bank.namespace
        );
    }
    let declared_len = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
    let payload_text = std::str::from_utf8(&raw[16..16 + declared_len])?;
    anyhow::ensure!(
        !contains_secret(payload_text),
        "secret pattern detected inside {}",
        path.display()
    );
    let _ = sha256_bytes(&raw);
    Ok(HmemVerifyReport {
        bank_id: bank.bank_id.clone(),
        namespace: bank.namespace.clone(),
        version: bank.version,
        head_width: bank.head_width,
        quant: bank.quant,
        row_count: bank.rows.len(),
        entry_count: bank.provenance.entry_count,
        collision_count: bank.provenance.collision_count,
        ple_hash_fingerprint: bank.provenance.ple_hash_fingerprint.clone(),
        content_sha256: bank.content_sha256(),
        file_bytes: raw.len(),
    })
}

#[cfg(test)]
#[path = "hmem_tests.rs"]
mod tests;
