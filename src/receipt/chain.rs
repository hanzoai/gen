//! The A-Chain's receipts as a verifier reads them: `AInferenceReceipt` of lux chains/aivm
//! (`receipts.go`), its keccak Merkle proof under `receipt_root` (`quorum_merkle.go`), the model
//! registry's `WeightHash` and the hardware attestation at the settle height.
//!
//! The encoding, the receipt hash (`keccak(DomainReceipt || encoding)`) and the proof fold are the
//! chain's own and pinned there byte for byte. How a node reads the chain is [`Chain`], a small
//! interface; [`ChainSnapshot`] answers it from a file. The engine to hanzod to A-Chain wiring that
//! serves real receipts is on another branch: until it lands, nothing here has read a live chain.

use serde_json::Value;
use sha3::{Digest, Keccak256};

use super::ledger::{Lookup, Origin};

/// `DomainReceipt` of the chain: the prefix of a receipt's hash.
const DOMAIN_RECEIPT: &[u8] = b"lux/aivmbridge/receipt/v1";
/// A proof may not claim more levels than a tree of 2^32 leaves has.
const MAX_PROOF_DEPTH: usize = 32;
/// `StatusCompleted` of the chain: a task that settled to an output.
pub const COMPLETED: u8 = 2;
/// `StatusFailed` of the chain: a task that settled to no output.
pub const FAILED: u8 = 3;

fn keccak(parts: &[&[u8]]) -> [u8; 32] {
    let mut h = Keccak256::new();
    parts.iter().for_each(|p| h.update(p));
    h.finalize().into()
}

/// The bytes of a `0x`-prefixed (or bare) hex string of exactly `len` bytes.
fn bytes(v: &Value, len: usize) -> Option<Vec<u8>> {
    let s = v.as_str()?;
    let s = s.strip_prefix("0x").unwrap_or(s);
    if s.len() != 2 * len || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    (0..len).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()).collect()
}

pub(crate) fn hash32(v: &Value) -> Option<[u8; 32]> {
    bytes(v, 32)?.try_into().ok()
}

/// A `uint256` as the chain's JSON writes it: decimal digits, or `0x` and hex digits, nothing else (no
/// sign, no second prefix). This reader holds amounts that fit 128 bits, which no fee reaches.
fn word(v: &Value) -> Option<[u8; 32]> {
    let s = v.as_str()?;
    let n = match s.strip_prefix("0x") {
        Some(h) if !h.is_empty() && h.bytes().all(|b| b.is_ascii_hexdigit()) => u128::from_str_radix(h, 16).ok()?,
        Some(_) => return None,
        None if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) => s.parse::<u128>().ok()?,
        None => return None,
    };
    let mut out = [0u8; 32];
    out[16..].copy_from_slice(&n.to_be_bytes());
    Some(out)
}

fn int(v: &Value, max: u64) -> Option<u64> {
    v.as_u64().filter(|n| *n <= max)
}

/// The pinned encoding of an `AInferenceReceipt`: 355 bytes in the chain's field order.
pub fn encode(r: &Value) -> Option<Vec<u8>> {
    let mut b = Vec::with_capacity(355);
    b.extend((int(&r["version"], u16::MAX.into())? as u16).to_be_bytes());
    for k in ["intentId", "taskId", "cChainId", "aChainId"] {
        b.extend(bytes(&r[k], 32)?);
    }
    b.extend(bytes(&r["requester"], 20)?);
    for k in ["modelSpecHash", "promptHash", "canonicalOutputHash"] {
        b.extend(bytes(&r[k], 32)?);
    }
    b.push(int(&r["status"], u8::MAX.into())? as u8);
    b.extend((int(&r["n"], u16::MAX.into())? as u16).to_be_bytes());
    b.extend((int(&r["threshold"], u16::MAX.into())? as u16).to_be_bytes());
    for k in ["winnersRoot", "operatorsRoot"] {
        b.extend(bytes(&r[k], 32)?);
    }
    b.extend(word(&r["feePaid"])?);
    b.extend(int(&r["settledAtHeight"], u64::MAX)?.to_be_bytes());
    Some(b)
}

/// `keccak(DomainReceipt || encoding)`: the leaf value a proof proves membership of.
pub fn receipt_hash(r: &Value) -> Option<[u8; 32]> {
    Some(keccak(&[DOMAIN_RECEIPT, &encode(r)?]))
}

/// `VerifyReceiptProof`: the leaf-hashed receipt folded with its siblings, by the index bit at each
/// level, is `root`, and the index is spent by the fold.
pub fn proof_holds(receipt_hash: [u8; 32], proof: &Value, root: [u8; 32]) -> bool {
    let (Some(siblings), Some(mut idx)) = (proof["siblings"].as_array(), int(&proof["index"], u32::MAX.into())) else { return false };
    if siblings.len() > MAX_PROOF_DEPTH {
        return false;
    }
    let mut cur = keccak(&[&receipt_hash]);
    for sib in siblings {
        let Some(sib) = hash32(sib) else { return false };
        cur = if idx % 2 == 0 { keccak(&[&cur, &sib]) } else { keccak(&[&sib, &cur]) };
        idx /= 2;
    }
    idx == 0 && cur == root
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[cfg(test)]
mod forge {
    use super::*;

    /// The leaf-hashed, odd-tail-duplicated keccak root of receipt hashes: what the chain commits.
    pub(crate) fn root_of(receipt_hashes: &[[u8; 32]]) -> [u8; 32] {
        let mut level: Vec<[u8; 32]> = receipt_hashes.iter().map(|h| keccak(&[h])).collect();
        if level.is_empty() {
            return [0; 32];
        }
        while level.len() > 1 {
            level = level.chunks(2).map(|p| keccak(&[&p[0], p.get(1).unwrap_or(&p[0])])).collect();
        }
        level[0]
    }

    /// The inclusion proof of leaf `idx` of `receipt_hashes`: the chain's `merkleProof`.
    pub(crate) fn proof_of(receipt_hashes: &[[u8; 32]], idx: usize) -> Value {
        let mut level: Vec<[u8; 32]> = receipt_hashes.iter().map(|h| keccak(&[h])).collect();
        let (start, mut i, mut siblings) = (idx, idx, Vec::new());
        while level.len() > 1 {
            let sib = if i % 2 == 0 { level.get(i + 1).unwrap_or(&level[i]) } else { &level[i - 1] };
            siblings.push(format!("0x{}", hex(sib)));
            level = level.chunks(2).map(|p| keccak(&[&p[0], p.get(1).unwrap_or(&p[0])])).collect();
            i /= 2;
        }
        serde_json::json!({"index": start, "siblings": siblings})
    }
}

#[cfg(test)]
pub(crate) use forge::{proof_of, root_of};

/// A settled receipt as the chain exports it: the receipt, its proof, and the `receipt_root` the
/// proof is against.
#[derive(Debug, Clone)]
pub struct Exported {
    pub receipt: Value,
    pub proof: Value,
    pub root: [u8; 32],
}

/// What a verifier asks of the A-Chain. Every answer is found, missing from a chain that answered, or
/// unreachable; unreachable is never a pass.
pub trait Chain {
    /// Every settled receipt for a prompt hash, in settlement order.
    fn receipts(&self, prompt_hash: &[u8; 32]) -> Lookup<Vec<Exported>>;
    /// Every settled receipt an account requested, in settlement order: the attempts it made, whichever
    /// prompt they carried.
    fn by_requester(&self, requester: &[u8; 20]) -> Lookup<Vec<Exported>>;
    /// The `WeightHash` the model registry holds for a `ModelSpecHash`.
    fn weight_hash(&self, model_spec_hash: &[u8; 32]) -> Lookup<[u8; 32]>;
    /// Whether the chain committed this `receipt_root`.
    fn root_committed(&self, root: &[u8; 32]) -> Lookup<bool>;
    /// Whether the hardware `Attestation` of the model's operators was valid at this settle height.
    fn attested_at(&self, height: u64) -> Lookup<bool>;
    /// The timestamp (RFC 3339) of the block at this height: the chain's clock, not the harness's.
    fn block_time(&self, height: u64) -> Lookup<String>;
    /// Where this reader got the chain from.
    fn origin(&self) -> &Origin;
}

/// The chain as a snapshot: `{receipts: {<promptHash>: [{receipt, proof, root}]}, requesters: {<address>: [{receipt,
/// proof, root}]}, weights: {<modelSpecHash>:
/// <weightHash>}, roots: [<receipt_root>], attested: {<height>: bool}, times: {<height>: <RFC 3339>}}`.
/// A section absent is unreachable.
#[derive(Debug, Clone)]
pub struct ChainSnapshot {
    pub data: Value,
    pub origin: Origin,
}

impl ChainSnapshot {
    fn section(&self, name: &str) -> Option<&Value> {
        self.data.get(name).filter(|v| !v.is_null())
    }
}

fn key(h: &[u8; 32]) -> String {
    hex(h)
}

/// The entry of a section keyed by a hash, tolerating the chain's `0x` prefix.
fn by_hash<'a>(section: &'a Value, h: &[u8; 32]) -> Option<&'a Value> {
    section.get(key(h)).or_else(|| section.get(format!("0x{}", key(h))))
}

fn exported(rows: &[Value]) -> Lookup<Vec<Exported>> {
    let parsed: Option<Vec<Exported>> = rows.iter().map(|r| Some(Exported { receipt: r["receipt"].clone(), proof: r["proof"].clone(), root: hash32(&r["root"])? })).collect();
    // An entry the reader cannot parse is not a receipt it can count.
    parsed.map_or(Lookup::Unreachable, Lookup::Found)
}

impl Chain for ChainSnapshot {
    fn receipts(&self, prompt_hash: &[u8; 32]) -> Lookup<Vec<Exported>> {
        let Some(sec) = self.section("receipts") else { return Lookup::Unreachable };
        let Some(rows) = by_hash(sec, prompt_hash).and_then(Value::as_array) else { return Lookup::Missing };
        exported(rows)
    }

    fn by_requester(&self, requester: &[u8; 20]) -> Lookup<Vec<Exported>> {
        let Some(sec) = self.section("requesters") else { return Lookup::Unreachable };
        let key = hex(requester);
        let Some(rows) = sec.get(&key).or_else(|| sec.get(format!("0x{key}"))).and_then(Value::as_array) else { return Lookup::Missing };
        exported(rows)
    }

    fn weight_hash(&self, model_spec_hash: &[u8; 32]) -> Lookup<[u8; 32]> {
        let Some(sec) = self.section("weights") else { return Lookup::Unreachable };
        match by_hash(sec, model_spec_hash) {
            Some(w) => hash32(w).map_or(Lookup::Unreachable, Lookup::Found),
            None => Lookup::Missing,
        }
    }

    fn root_committed(&self, root: &[u8; 32]) -> Lookup<bool> {
        let Some(sec) = self.section("roots").and_then(Value::as_array) else { return Lookup::Unreachable };
        Lookup::Found(sec.iter().filter_map(hash32).any(|r| &r == root))
    }

    fn attested_at(&self, height: u64) -> Lookup<bool> {
        let Some(sec) = self.section("attested") else { return Lookup::Unreachable };
        sec.get(height.to_string()).and_then(Value::as_bool).map_or(Lookup::Missing, Lookup::Found)
    }

    fn block_time(&self, height: u64) -> Lookup<String> {
        let Some(sec) = self.section("times") else { return Lookup::Unreachable };
        sec.get(height.to_string()).and_then(Value::as_str).map_or(Lookup::Missing, |t| Lookup::Found(t.to_string()))
    }

    fn origin(&self) -> &Origin {
        &self.origin
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn word32(b: u8) -> String {
        format!("0x{}", hex(&[b; 32]))
    }

    pub(crate) fn receipt(prompt: u8, model: u8) -> Value {
        json!({
            "version": 1, "intentId": word32(1), "taskId": word32(2), "cChainId": word32(3), "aChainId": word32(4),
            "requester": format!("0x{}", hex(&[5u8; 20])), "modelSpecHash": word32(model), "promptHash": word32(prompt), "canonicalOutputHash": word32(7),
            "status": 2, "n": 5, "threshold": 3, "winnersRoot": word32(8), "operatorsRoot": word32(9), "feePaid": "1000", "settledAtHeight": 161,
        })
    }

    #[test]
    fn a_receipt_encodes_to_the_pinned_355_bytes() {
        let e = encode(&receipt(6, 5)).unwrap();
        assert_eq!(e.len(), 355);
        assert_eq!(&e[..2], &[0, 1]);
        assert_eq!(e[2 + 32 * 4 + 20 + 32 * 3], 2, "status follows the three hashes");
        assert_eq!(&e[347..], &161u64.to_be_bytes());
    }

    #[test]
    fn a_proof_holds_for_every_leaf_of_an_odd_tree_and_for_no_other() {
        let leaves: Vec<[u8; 32]> = (1u8..=5).map(|i| receipt_hash(&receipt(i, 5)).unwrap()).collect();
        let root = root_of(&leaves);
        for (i, leaf) in leaves.iter().enumerate() {
            assert!(proof_holds(*leaf, &proof_of(&leaves, i), root), "leaf {i}");
            assert!(!proof_holds(leaves[(i + 1) % 5], &proof_of(&leaves, i), root), "another receipt under leaf {i}'s proof");
        }
        let mut p = proof_of(&leaves, 0);
        p["index"] = json!(4);
        assert!(!proof_holds(leaves[0], &p, root), "an index that shares its low bits proves nothing");
    }

    #[test]
    fn keccak_is_not_sha3() {
        assert_eq!(hex(&keccak(&[b""])), "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470");
    }
}
