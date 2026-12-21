//! Pure-Rust `.hmem` v1 binary compiler and verifier.
//!
//! 100% byte-compatible with `hanzo-engine/src/memory/mod.rs::MemoryBank::{save_hmem, load_hmem}`:
//! `[0..4]=b"HMEM"`, `[4..8]=1u32 LE`, `[8..16]=payload_len:u64 LE (<= 512 MiB)`, `[16..]=compact JSON`.

use std::collections::{BTreeMap, HashMap};
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::format::{HMEM_FORMAT_VERSION, HMEM_MAGIC, MAX_HMEM_PAYLOAD_BYTES};
pub use super::hmem_ple::{
    derive_cue_from_text, ple_hash_fingerprint, ple_hash_rows, tokenize_cue_deterministic,
    PleHashConfig, QuantizedDeltaRow, RowQuant,
};
use super::hmem_ple::{ple_hash_last_sig_unchecked, tokenize_cue_into};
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
        let mut row_hdr = [0u8; 25];
        for (&row_id, qrow) in &self.rows {
            row_hdr[0..4].copy_from_slice(&row_id.to_le_bytes());
            row_hdr[4] = qrow.quant.tag();
            row_hdr[5..13].copy_from_slice(&(qrow.width as u64).to_le_bytes());
            row_hdr[13..17].copy_from_slice(&qrow.scale.to_bits().to_le_bytes());
            row_hdr[17..25].copy_from_slice(&(qrow.payload.len() as u64).to_le_bytes());
            h.update(row_hdr);
            h.update(&qrow.payload);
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

fn deterministic_fact_delta_into(fact: &HmemFact, dst: &mut [f32]) {
    let mut h = Sha256::new();
    h.update(b"hanzo.hmem.fact.delta.v1\0");
    update_len_bytes(&mut h, fact.fact_id.as_bytes());
    update_len_bytes(&mut h, fact.cue.as_bytes());
    update_len_bytes(&mut h, fact.principle.as_bytes());
    update_len_bytes(&mut h, fact.equation_or_mechanism.as_bytes());
    update_len_bytes(&mut h, fact.domain_dimension.as_bytes());
    let seed: [u8; 32] = h.finalize().into();

    let head_width = dst.len();
    let mut pos = 0usize;
    let mut block_idx = 0u32;
    while pos < head_width {
        let mut bh = Sha256::new();
        bh.update(seed);
        bh.update(block_idx.to_le_bytes());
        let digest = bh.finalize();
        let take = (head_width - pos).min(digest.len());
        for i in 0..take {
            dst[pos + i] = ((f32::from(digest[i]) / 127.5) - 1.0) * 0.05;
        }
        pos += take;
        block_idx = block_idx.wrapping_add(1);
    }
}

struct PreparedChunk {
    keys: Vec<(String, String)>,
    sigs: Vec<u32>,
    deltas: Vec<f32>,
}

fn prepare_fact_chunk(
    base_idx: usize,
    chunk: &[HmemFact],
    cfg: &HmemCompileConfig,
) -> Result<PreparedChunk> {
    let num_heads = cfg.ple.num_heads();
    let head_width = cfg.head_width;
    let mut keys = Vec::with_capacity(chunk.len());
    let mut sigs = vec![0u32; chunk.len() * num_heads];
    let mut deltas = vec![0.0f32; chunk.len() * head_width];
    let mut toks = Vec::with_capacity(8);

    for (local_i, fact) in chunk.iter().enumerate() {
        let idx = base_idx + local_i;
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

        tokenize_cue_into(cue, &mut toks);
        anyhow::ensure!(
            !toks.is_empty(),
            "ple_hash_rows produced too few rows for `{fact_key}`"
        );
        let sig_slice = &mut sigs[local_i * num_heads..(local_i + 1) * num_heads];
        ple_hash_last_sig_unchecked(&cfg.ple, &toks, sig_slice);

        let delta_slice = &mut deltas[local_i * head_width..(local_i + 1) * head_width];
        deterministic_fact_delta_into(fact, delta_slice);
        keys.push((fact_key, l3_ptr));
    }

    Ok(PreparedChunk { keys, sigs, deltas })
}

fn hmem_worker_count(work_items: usize, min_items: usize) -> usize {
    if work_items < min_items {
        return 1;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16)
        .min((work_items / (min_items / 2).max(1)).max(1))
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
    let head_width = cfg.head_width;
    let ple_fp = ple_hash_fingerprint(&cfg.ple);

    // Phase 1: Parallel fact validation, PLE signature hashing, and delta projection.
    let prep_threads = hmem_worker_count(facts.len(), 128);
    let chunks: Vec<PreparedChunk> = if prep_threads <= 1 {
        vec![prepare_fact_chunk(0, facts, cfg)?]
    } else {
        let chunk_size = facts.len().div_ceil(prep_threads);
        let results: Vec<Result<PreparedChunk>> = std::thread::scope(|s| {
            let handles: Vec<_> = facts
                .chunks(chunk_size)
                .enumerate()
                .map(|(c_idx, chunk)| {
                    let base = c_idx * chunk_size;
                    s.spawn(move || prepare_fact_chunk(base, chunk, cfg))
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut ok_chunks = Vec::with_capacity(results.len());
        for res in results {
            ok_chunks.push(res?);
        }
        ok_chunks
    };

    // Phase 2: Deterministic index-ordered conflict detection, corpus SHA-256, and row pairing.
    let mut sig_owners: HashMap<&[u32], &str> = HashMap::with_capacity(facts.len());
    let mut full_sig_conflicts: Vec<(String, String)> = Vec::new();
    let mut symbol_index: BTreeMap<String, String> = BTreeMap::new();
    let mut corpus_hasher = Sha256::new();
    let mut row_pairs: Vec<(u32, u32, u32)> = Vec::with_capacity(facts.len() * num_heads);

    let mut global_idx = 0usize;
    for (c_idx, ch) in chunks.iter().enumerate() {
        for (local_i, (fact_key, l3_ptr)) in ch.keys.iter().enumerate() {
            let fact = &facts[global_idx];
            let sig = &ch.sigs[local_i * num_heads..(local_i + 1) * num_heads];

            if let Some(&prev) = sig_owners.get(sig) {
                full_sig_conflicts.push((prev.to_string(), fact_key.clone()));
                if cfg.collision_policy == CollisionPolicy::Reject {
                    global_idx += 1;
                    continue;
                }
            } else {
                sig_owners.insert(sig, fact_key.as_str());
            }

            symbol_index.insert(fact_key.clone(), l3_ptr.clone());
            update_len_bytes(&mut corpus_hasher, fact_key.as_bytes());
            update_len_bytes(&mut corpus_hasher, fact.cue.trim().as_bytes());
            update_len_bytes(&mut corpus_hasher, fact.principle.trim().as_bytes());
            update_len_bytes(&mut corpus_hasher, fact.equation_or_mechanism.as_bytes());

            // Encode (row_id, global_idx, chunk_and_local) for bit-exact ascending merge order.
            let c_u32 = c_idx as u32;
            let l_u32 = local_i as u32;
            for &row_id in sig {
                row_pairs.push((row_id, c_u32, l_u32));
            }
            global_idx += 1;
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

    // Phase 3: Sort by (row_id, chunk_idx, local_idx) to preserve exact FP summation order,
    // then quantize unique rows in parallel.
    row_pairs.sort_unstable();
    let mut runs: Vec<(u32, usize, usize)> = Vec::with_capacity(row_pairs.len());
    let mut pos = 0usize;
    while pos < row_pairs.len() {
        let row_id = row_pairs[pos].0;
        let start = pos;
        pos += 1;
        while pos < row_pairs.len() && row_pairs[pos].0 == row_id {
            pos += 1;
        }
        runs.push((row_id, start, pos - start));
    }
    let collision_count = row_pairs.len().saturating_sub(runs.len());

    let quant_row_run = |run_slice: &[(u32, usize, usize)],
                         pairs: &[(u32, u32, u32)],
                         chunks_ref: &[PreparedChunk]|
     -> Vec<(u32, QuantizedDeltaRow)> {
        let mut scratch = vec![0.0f32; head_width];
        let mut out = Vec::with_capacity(run_slice.len());
        for &(row_id, start, cnt) in run_slice {
            let (_, c0, l0) = pairs[start];
            let d0 = &chunks_ref[c0 as usize].deltas
                [l0 as usize * head_width..(l0 as usize + 1) * head_width];
            if cnt == 1 {
                out.push((row_id, QuantizedDeltaRow::encode(d0, cfg.quant)));
            } else {
                scratch.copy_from_slice(d0);
                for &(_, ci, li) in &pairs[start + 1..start + cnt] {
                    let di = &chunks_ref[ci as usize].deltas
                        [li as usize * head_width..(li as usize + 1) * head_width];
                    for (a, &v) in scratch.iter_mut().zip(di) {
                        *a += v;
                    }
                }
                let inv = 1.0 / (cnt as f32);
                for v in &mut scratch {
                    *v *= inv;
                }
                out.push((row_id, QuantizedDeltaRow::encode(&scratch, cfg.quant)));
            }
        }
        out
    };

    let quant_threads = hmem_worker_count(runs.len(), 2048);
    let rows: BTreeMap<u32, QuantizedDeltaRow> = if quant_threads <= 1 {
        quant_row_run(&runs, &row_pairs, &chunks)
            .into_iter()
            .collect()
    } else {
        let r_chunk = runs.len().div_ceil(quant_threads);
        let parts: Vec<Vec<(u32, QuantizedDeltaRow)>> = std::thread::scope(|s| {
            let pairs_ref = &row_pairs;
            let chunks_ref = &chunks;
            let handles: Vec<_> = runs
                .chunks(r_chunk)
                .map(|rslice| s.spawn(move || quant_row_run(rslice, pairs_ref, chunks_ref)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        parts.into_iter().flatten().collect()
    };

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
    let f = std::fs::File::create(path)
        .with_context(|| format!("creating .hmem file {}", path.display()))?;
    let mut w = BufWriter::with_capacity(64 * 1024, f);
    w.write_all(HMEM_MAGIC)?;
    w.write_all(&HMEM_FORMAT_VERSION.to_le_bytes())?;
    w.write_all(&(json.len() as u64).to_le_bytes())?;
    w.write_all(&json)?;
    w.flush()?;
    Ok(16 + json.len())
}

pub fn load_hmem(path: &Path) -> Result<HmemBank> {
    load_hmem_with_limit(path, MAX_HMEM_PAYLOAD_BYTES)
}

fn parse_hmem_slice(
    raw: &[u8],
    path: &Path,
    max_payload_bytes: usize,
) -> Result<(HmemBank, usize)> {
    anyhow::ensure!(
        raw.len() >= 16,
        "{} is too short ({} bytes)",
        path.display(),
        raw.len()
    );
    anyhow::ensure!(
        &raw[0..4] == HMEM_MAGIC,
        "{} has invalid .hmem magic",
        path.display()
    );
    let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    anyhow::ensure!(
        version == HMEM_FORMAT_VERSION,
        "unsupported .hmem version {version}"
    );
    let declared_len = u64::from_le_bytes(raw[8..16].try_into().unwrap());
    anyhow::ensure!(
        declared_len > 0 && declared_len <= max_payload_bytes as u64,
        "{} declares payload of {declared_len} bytes, outside limit 1..={max_payload_bytes}",
        path.display()
    );
    anyhow::ensure!(
        declared_len.saturating_add(16) <= raw.len() as u64,
        "{} declares payload of {declared_len} bytes but file is only {} bytes",
        path.display(),
        raw.len()
    );
    let len = declared_len as usize;
    let bank: HmemBank = serde_json::from_slice(&raw[16..16 + len])
        .with_context(|| format!("parsing HmemBank JSON from {}", path.display()))?;
    bank.validate()?;
    Ok((bank, len))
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
    let (bank, declared_len) = parse_hmem_slice(&raw, path, MAX_HMEM_PAYLOAD_BYTES)?;
    if let Some(expected_ns) = expected_namespace {
        anyhow::ensure!(
            bank.namespace == expected_ns,
            ".hmem namespace mismatch: expected `{expected_ns}`, got `{}`",
            bank.namespace
        );
    }
    let payload_text = std::str::from_utf8(&raw[16..16 + declared_len])?;
    anyhow::ensure!(
        !contains_secret(payload_text),
        "secret pattern detected inside {}",
        path.display()
    );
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
