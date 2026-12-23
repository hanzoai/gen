//! Proof-of-Useful-Intelligence (PoUI) work receipt emitter for `hanzo-gen`.
//!
//! Implements exact byte-for-byte SHA-256 preimage and fail-closed `$AI` Coin reward
//! parity with:
//! - `hanzoai/contracts/src/PouiSettlement.sol` (Hanzo L1, chain ID `36963`)
//! - `hanzoai/node/daemon/src/si_at_home.rs`
//!
//! Converts `hanzo-gen` verification and learning artifacts (`EvalReceipt` v2,
//! `RecursiveSI v1` `ItemOutcome` / `RecursiveSiReport`, and `TTT-NeuralEdit`
//! `EphemeralActivation`) into content-addressed [`PouiWorkReceipt`]s and on-chain
//! [`PouiSettlementSubmission`] payloads.

use std::fmt;

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::learning::eval_receipt_v2::{compute_example_lineage_sha256, DatasetOverlapReport};
use crate::learning::format::{EvalOutcome, EvalReceipt, RevisionRecord};
use crate::learning::redact::contains_secret;
use crate::learning::ttt::EphemeralActivation;
use crate::wsp::math::hex_encode;

use super::runner::{RecursiveSiReport, RsiRunConfig};
use super::spec::{AblationArm, AntiTamperSeal, ItemOutcome};

/// Exact domain separation prefix matching `PouiSettlement.sol::POUI_RECEIPT_DOMAIN`
/// and `si_at_home.rs::POUI_RECEIPT_DOMAIN`.
pub const POUI_RECEIPT_DOMAIN: &[u8] = b"hanzo:si-at-home:poui-receipt:v1\0";

/// Maximum AI Coin micro-units (`1 AI = 1_000_000` micro-units) per single receipt (100 AI cap).
pub const MAX_RECEIPT_REWARD_MICRO_UNITS: u64 = 100_000_000;

/// Wei per AI Coin micro-unit (`1 AI = 1_000_000 micro-units = 1e18 wei`).
pub const WEI_PER_MICRO_UNIT: u128 = 1_000_000_000_000u128;

/// Default Hanzo L1 Mainnet EVM chain ID.
pub const HANZO_MAINNET_CHAIN_ID: u64 = 36963;

/// Maximum permitted `node_id` byte length matching `PouiSettlement.sol::MAX_NODE_ID_LEN`.
pub const MAX_NODE_ID_LEN: usize = 128;

/// Canonical all-zero 64-character lowercase hex SHA-256 string (`bytes32(0)`).
pub const ZERO_SHA256_HEX: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

/// Open Proof-of-Useful-Intelligence (PoUI) work classes matching
/// `PouiSettlement.sol::WorkClass` and `si_at_home.rs::WorkClass`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PouiWorkClass {
    /// Open-weight inference serving and verification.
    OpenInference,
    /// Reinforcement Learning with Verifiable Rewards rollout verification.
    RlvrRolloutVerify,
    /// Blind pairwise or benchmark evaluation scoring.
    BlindEval,
    /// Nullspace delta optimization step for collaborative model improvement.
    NullspaceDeltaStep,
}

impl PouiWorkClass {
    /// All four open PoUI work classes in canonical Solidity enum order.
    pub const ALL: [Self; 4] = [
        Self::OpenInference,
        Self::RlvrRolloutVerify,
        Self::BlindEval,
        Self::NullspaceDeltaStep,
    ];

    /// Exact ASCII domain tag bytes matching `PouiSettlement.sol::workClassDomainTag`
    /// and `si_at_home.rs::WorkClass::domain_tag`.
    pub const fn domain_tag(self) -> &'static [u8] {
        match self {
            Self::OpenInference => b"open_inference",
            Self::RlvrRolloutVerify => b"rlvr_rollout_verify",
            Self::BlindEval => b"blind_eval",
            Self::NullspaceDeltaStep => b"nullspace_delta_step",
        }
    }

    /// Exact snake_case string name for the work class.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OpenInference => "open_inference",
            Self::RlvrRolloutVerify => "rlvr_rollout_verify",
            Self::BlindEval => "blind_eval",
            Self::NullspaceDeltaStep => "nullspace_delta_step",
        }
    }

    /// Solidity `enum WorkClass` ABI ordinal (`0..=3`).
    pub const fn solidity_enum_index(self) -> u8 {
        match self {
            Self::OpenInference => 0,
            Self::RlvrRolloutVerify => 1,
            Self::BlindEval => 2,
            Self::NullspaceDeltaStep => 3,
        }
    }
}

impl fmt::Display for PouiWorkClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Validation errors for [`PouiWorkReceipt`] fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReceiptValidationError {
    InvalidNodeId,
    InvalidWalletAddress,
    InvalidHexDigest(&'static str),
    ZeroDigest(&'static str),
}

impl fmt::Display for ReceiptValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidNodeId => write!(f, "node_id must be 1-128 chars of [A-Za-z0-9._-]"),
            Self::InvalidWalletAddress => write!(
                f,
                "wallet_address must be a valid public EVM or Bech32 address without paths or secrets"
            ),
            Self::InvalidHexDigest(field) => {
                write!(f, "{field} must be a 64-character lowercase hex SHA-256")
            }
            Self::ZeroDigest(field) => write!(f, "{field} must not be all zeros"),
        }
    }
}

impl std::error::Error for ReceiptValidationError {}

/// Content-addressed Proof-of-Useful-Intelligence (PoUI) work receipt matching
/// `si_at_home.rs::PouiWorkReceipt` and `PouiSettlement.sol::PouiWorkReceipt`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PouiWorkReceipt {
    pub node_id: String,
    pub wallet_address: String,
    pub work_class: PouiWorkClass,
    pub model_sha256: String,
    pub input_digest: String,
    pub output_digest: String,
    pub verified_tokens: u64,
    pub verified_rollouts_passed: u32,
    pub spot_check_seed: String,
    pub spot_check_passed: bool,
    pub receipt_digest: String,
}

impl PouiWorkReceipt {
    /// Construct and seal a content-addressed PoUI receipt, strictly validating every field.
    #[allow(clippy::too_many_arguments)]
    pub fn new_sealed(
        node_id: impl Into<String>,
        wallet_address: impl Into<String>,
        work_class: PouiWorkClass,
        model_sha256: impl Into<String>,
        input_digest: impl Into<String>,
        output_digest: impl Into<String>,
        verified_tokens: u64,
        verified_rollouts_passed: u32,
        spot_check_seed: impl Into<String>,
        spot_check_passed: bool,
    ) -> std::result::Result<Self, ReceiptValidationError> {
        let mut receipt = Self {
            node_id: node_id.into(),
            wallet_address: wallet_address.into(),
            work_class,
            model_sha256: model_sha256.into(),
            input_digest: input_digest.into(),
            output_digest: output_digest.into(),
            verified_tokens,
            verified_rollouts_passed,
            spot_check_seed: spot_check_seed.into(),
            spot_check_passed,
            receipt_digest: String::new(),
        };
        receipt.validate_fields()?;
        receipt.receipt_digest = receipt.compute_digest();
        Ok(receipt)
    }

    /// Validate all receipt fields (strict node/wallet hygiene, no paths or secrets,
    /// non-zero lowercase 64-char hex SHA-256 digests).
    pub fn validate_fields(&self) -> std::result::Result<(), ReceiptValidationError> {
        validate_node_id(&self.node_id)?;
        validate_wallet_address(&self.wallet_address)?;
        validate_nonzero_sha256(&self.model_sha256, "model_sha256")?;
        validate_nonzero_sha256(&self.input_digest, "input_digest")?;
        validate_nonzero_sha256(&self.output_digest, "output_digest")?;
        validate_hex_sha256(&self.spot_check_seed, "spot_check_seed")?;
        Ok(())
    }

    /// Deterministically compute the canonical SHA-256 digest over all receipt fields.
    ///
    /// Exact byte-for-byte preimage matching `PouiSettlement.sol::computeReceiptDigest`
    /// and `si_at_home.rs::PouiWorkReceipt::compute_digest`:
    /// - `POUI_RECEIPT_DOMAIN`
    /// - `u32_be(len) || node_id`
    /// - `u32_be(len) || wallet_address`
    /// - `u32_be(len) || work_class.domain_tag()`
    /// - `u32_be(64)  || model_sha256`
    /// - `u32_be(64)  || input_digest`
    /// - `u32_be(64)  || output_digest`
    /// - `u64_be(verified_tokens)`
    /// - `u32_be(verified_rollouts_passed)`
    /// - `u32_be(64)  || spot_check_seed`
    /// - `u8(spot_check_passed)`
    pub fn compute_digest(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(POUI_RECEIPT_DOMAIN);
        update_len_prefixed(&mut hasher, self.node_id.as_bytes());
        update_len_prefixed(&mut hasher, self.wallet_address.as_bytes());
        update_len_prefixed(&mut hasher, self.work_class.domain_tag());
        update_len_prefixed(&mut hasher, self.model_sha256.as_bytes());
        update_len_prefixed(&mut hasher, self.input_digest.as_bytes());
        update_len_prefixed(&mut hasher, self.output_digest.as_bytes());
        hasher.update(self.verified_tokens.to_be_bytes());
        hasher.update(self.verified_rollouts_passed.to_be_bytes());
        update_len_prefixed(&mut hasher, self.spot_check_seed.as_bytes());
        hasher.update([u8::from(self.spot_check_passed)]);
        hex_encode(&hasher.finalize())
    }

    /// Verify field integrity and constant-time equality of `receipt_digest`.
    pub fn verify_digest(&self) -> bool {
        if self.validate_fields().is_err() {
            return false;
        }
        if validate_hex_sha256(&self.receipt_digest, "receipt_digest").is_err() {
            return false;
        }
        let expected = self.compute_digest();
        ct_eq_bytes(self.receipt_digest.as_bytes(), expected.as_bytes())
    }

    /// Deterministically compute AI Coin reward micro-units (`1 AI = 1_000_000` micro-units).
    ///
    /// Fail-closed: returns `0` if digest verification fails, any field is invalid,
    /// `spot_check_passed` is `false`, or verified work for the class is zero.
    /// Capped at [`MAX_RECEIPT_REWARD_MICRO_UNITS`] (`100 AI`).
    pub fn compute_ai_coin_micro_units(&self) -> u64 {
        if !self.verify_digest() || !self.spot_check_passed {
            return 0;
        }
        let rollouts = u64::from(self.verified_rollouts_passed);
        let raw = match self.work_class {
            PouiWorkClass::OpenInference => {
                if self.verified_tokens == 0 {
                    return 0;
                }
                self.verified_tokens.saturating_mul(2)
            }
            PouiWorkClass::RlvrRolloutVerify => {
                if rollouts == 0 {
                    return 0;
                }
                self.verified_tokens
                    .saturating_add(rollouts.saturating_mul(5_000))
            }
            PouiWorkClass::BlindEval => {
                if self.verified_tokens == 0 && rollouts == 0 {
                    return 0;
                }
                self.verified_tokens
                    .saturating_mul(3)
                    .saturating_add(rollouts.saturating_mul(2_500))
            }
            PouiWorkClass::NullspaceDeltaStep => {
                if self.verified_tokens == 0 && rollouts == 0 {
                    return 0;
                }
                self.verified_tokens
                    .saturating_mul(4)
                    .saturating_add(rollouts.saturating_mul(10_000))
            }
        };
        raw.min(MAX_RECEIPT_REWARD_MICRO_UNITS)
    }

    /// Deterministically compute AI Coin reward in wei (`micro_units * WEI_PER_MICRO_UNIT`).
    ///
    /// Fail-closed: returns `0` whenever [`Self::compute_ai_coin_micro_units`] returns `0`.
    pub fn compute_ai_coin_wei(&self) -> u128 {
        u128::from(self.compute_ai_coin_micro_units()).saturating_mul(WEI_PER_MICRO_UNIT)
    }
}

/// Node & payout identity metadata used by `hanzo-gen` converters when emitting PoUI receipts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PouiEmitterIdentity {
    pub node_id: String,
    pub wallet_address: String,
    /// Optional EVM payout address (required on-chain for QR-bound Bech32 wallets).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evm_recipient: Option<String>,
    /// Target chain ID (defaults to [`HANZO_MAINNET_CHAIN_ID`] = `36963`).
    pub chain_id: u64,
}

impl PouiEmitterIdentity {
    /// Create a validated emitter identity targeting Hanzo L1 Mainnet (`chain_id = 36963`).
    pub fn new(
        node_id: impl Into<String>,
        wallet_address: impl Into<String>,
    ) -> std::result::Result<Self, ReceiptValidationError> {
        let node_id = node_id.into();
        let wallet_address = wallet_address.into();
        validate_node_id(&node_id)?;
        validate_wallet_address(&wallet_address)?;
        let evm_recipient = is_evm_address(&wallet_address).then(|| wallet_address.to_ascii_lowercase());
        Ok(Self {
            node_id,
            wallet_address,
            evm_recipient,
            chain_id: HANZO_MAINNET_CHAIN_ID,
        })
    }

    /// Attach an explicit EVM recipient address (e.g. QR-bound EVM payout address for a Bech32 wallet).
    pub fn with_evm_recipient(mut self, recipient: impl Into<String>) -> Result<Self> {
        let recipient = recipient.into();
        if !is_evm_address(&recipient) {
            bail!("evm_recipient must be a valid non-zero 0x + 40 hex EVM address");
        }
        if is_evm_address(&self.wallet_address)
            && !self.wallet_address.eq_ignore_ascii_case(&recipient)
        {
            bail!("evm_recipient does not match wallet_address");
        }
        self.evm_recipient = Some(recipient.to_ascii_lowercase());
        Ok(self)
    }

    /// Override the target chain ID.
    pub fn with_chain_id(mut self, chain_id: u64) -> Self {
        self.chain_id = chain_id;
        self
    }
}

/// On-chain settlement payload ready for submission to `PouiSettlement.sol::settleReceipt`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PouiSettlementSubmission {
    pub receipt: PouiWorkReceipt,
    /// Expected canonical 64-char lowercase hex SHA-256 digest (matches `receipt.receipt_digest`).
    pub expected_digest: String,
    /// Pulsar-65 / ML-DSA-65 post-quantum attestation transcript hash (64-char lowercase hex).
    pub pq_attestation_hash: String,
    /// Target EVM chain ID (`36963` = Hanzo Mainnet default).
    pub chain_id: u64,
    /// Optional resolved EVM `recipient` (`0x...`) for `PouiSettlement.sol::PouiWorkReceipt.recipient`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipient_evm: Option<String>,
    /// Deterministic `$AI` reward in micro-units (`1 AI = 1_000_000` micro-units).
    pub reward_micro_units: u64,
    /// Deterministic `$AI` reward in wei (`reward_micro_units * 1e12`).
    pub reward_wei: u128,
}

impl PouiSettlementSubmission {
    /// Construct a validated on-chain settlement submission payload targeting Hanzo Mainnet (`36963`)
    /// by default (override via `chain_id: Some(...)`).
    ///
    /// Fail-closed: rejects tampered/invalid receipts, invalid attestation hashes, or mismatched
    /// EVM recipients.
    pub fn new(
        receipt: PouiWorkReceipt,
        pq_attestation_hash: impl Into<String>,
        chain_id: Option<u64>,
        recipient_evm: Option<String>,
    ) -> Result<Self> {
        if !receipt.verify_digest() {
            bail!("refusing to build PouiSettlementSubmission from invalid or tampered receipt");
        }
        let pq_attestation_hash = pq_attestation_hash.into();
        validate_hex_sha256(&pq_attestation_hash, "pq_attestation_hash")
            .map_err(|e| anyhow!("{e}"))?;

        let resolved_recipient = match recipient_evm {
            Some(evm) => {
                if !is_evm_address(&evm) {
                    bail!("recipient_evm must be a valid non-zero 0x + 40 hex EVM address");
                }
                if is_evm_address(&receipt.wallet_address)
                    && !receipt.wallet_address.eq_ignore_ascii_case(&evm)
                {
                    bail!("recipient_evm disagrees with EVM wallet_address on receipt");
                }
                Some(evm.to_ascii_lowercase())
            }
            None if is_evm_address(&receipt.wallet_address) => {
                Some(receipt.wallet_address.to_ascii_lowercase())
            }
            None => None,
        };

        let chain_id = chain_id.unwrap_or(HANZO_MAINNET_CHAIN_ID);
        if chain_id == 0 {
            bail!("chain_id must be non-zero");
        }

        let expected_digest = receipt.receipt_digest.clone();
        let reward_micro_units = receipt.compute_ai_coin_micro_units();
        let reward_wei = receipt.compute_ai_coin_wei();

        Ok(Self {
            receipt,
            expected_digest,
            pq_attestation_hash,
            chain_id,
            recipient_evm: resolved_recipient,
            reward_micro_units,
            reward_wei,
        })
    }

    /// Convenience constructor targeting Hanzo Mainnet (`chain_id = 36963`).
    pub fn for_mainnet(
        receipt: PouiWorkReceipt,
        pq_attestation_hash: impl Into<String>,
    ) -> Result<Self> {
        Self::new(receipt, pq_attestation_hash, Some(HANZO_MAINNET_CHAIN_ID), None)
    }

    /// Verify internal consistency and constant-time digest match across the submission payload.
    pub fn verify(&self) -> bool {
        if self.chain_id == 0 || !self.receipt.verify_digest() {
            return false;
        }
        if validate_hex_sha256(&self.expected_digest, "expected_digest").is_err() {
            return false;
        }
        if validate_hex_sha256(&self.pq_attestation_hash, "pq_attestation_hash").is_err() {
            return false;
        }
        if !ct_eq_bytes(
            self.expected_digest.as_bytes(),
            self.receipt.receipt_digest.as_bytes(),
        ) {
            return false;
        }
        if let Some(ref evm) = self.recipient_evm {
            if !is_evm_address(evm) {
                return false;
            }
            if is_evm_address(&self.receipt.wallet_address)
                && !self.receipt.wallet_address.eq_ignore_ascii_case(evm)
            {
                return false;
            }
        }
        let expected_micro = self.receipt.compute_ai_coin_micro_units();
        let expected_wei = self.receipt.compute_ai_coin_wei();
        self.reward_micro_units == expected_micro && self.reward_wei == expected_wei
    }

    /// Canonical `0x`-prefixed `bytes32` hex string for `PouiSettlement.sol`'s `expectedDigest`.
    pub fn expected_digest_bytes32(&self) -> String {
        format!("0x{}", self.expected_digest)
    }

    /// Canonical `0x`-prefixed `bytes32` hex string for `PouiSettlement.sol`'s `pqAttestationHash`.
    pub fn pq_attestation_bytes32(&self) -> String {
        format!("0x{}", self.pq_attestation_hash)
    }

    /// Serialize to a JSON representation matching `PouiSettlement.sol::settleReceipt(r, expectedDigest)`.
    pub fn to_solidity_calldata_json(&self) -> Value {
        json!({
            "chainId": self.chain_id,
            "expectedDigest": self.expected_digest_bytes32(),
            "receipt": {
                "nodeId": self.receipt.node_id,
                "recipient": self.recipient_evm,
                "walletAddressStr": self.receipt.wallet_address,
                "workClass": self.receipt.work_class.solidity_enum_index(),
                "workClassTag": self.receipt.work_class.as_str(),
                "modelSha256": format!("0x{}", self.receipt.model_sha256),
                "inputDigest": format!("0x{}", self.receipt.input_digest),
                "outputDigest": format!("0x{}", self.receipt.output_digest),
                "verifiedTokens": self.receipt.verified_tokens,
                "verifiedRolloutsPassed": self.receipt.verified_rollouts_passed,
                "spotCheckSeed": format!("0x{}", self.receipt.spot_check_seed),
                "spotCheckPassed": self.receipt.spot_check_passed,
                "pqAttestationHash": self.pq_attestation_bytes32(),
            },
            "rewardMicroUnits": self.reward_micro_units,
            "rewardWei": self.reward_wei.to_string(),
        })
    }
}

// ---------------------------------------------------------------------------
// Converters from `hanzo-gen` learning & RSI artifacts
// ---------------------------------------------------------------------------

/// Convert a `hanzo-eval-receipt-v2` [`EvalReceipt`] + [`RevisionRecord`] (+ optional
/// [`DatasetOverlapReport`]) into a sealed [`PouiWorkReceipt`] under [`PouiWorkClass::BlindEval`].
///
/// Fail-closed rules:
/// - `record.base_model_sha256` MUST be present and a valid non-zero 64-hex SHA-256.
/// - `spot_check_passed` is `true` ONLY when `eval_receipt.passed`, `eval_receipt.outcome == Passed`,
///   `!host_contention_invalidated`, and (when `overlap` is provided) zero training overlap with
///   `"project_independent"` manifest classification and no missing training evidence.
#[allow(clippy::too_many_arguments)]
pub fn from_eval_receipt_v2(
    identity: &PouiEmitterIdentity,
    record: &RevisionRecord,
    eval_receipt: &EvalReceipt,
    overlap: Option<&DatasetOverlapReport>,
    host_contention_invalidated: bool,
    verified_tokens: u64,
    spot_check_seed: Option<&str>,
) -> Result<PouiWorkReceipt> {
    let model_sha256 = record
        .base_model_sha256
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .ok_or_else(|| anyhow!("RevisionRecord missing verified base_model_sha256"))?;
    validate_nonzero_sha256(&model_sha256, "model_sha256").map_err(|e| anyhow!("{e}"))?;

    let input_digest = {
        let mut h = Sha256::new();
        h.update(b"hanzo:gen:eval-receipt-v2:input:v1\0");
        update_len_prefixed(&mut h, record.project_id.as_bytes());
        update_len_prefixed(&mut h, record.rev.as_bytes());
        update_len_prefixed(&mut h, record.namespace.as_bytes());
        update_len_prefixed(&mut h, record.git_rev.as_bytes());
        if let Some(ov) = overlap {
            let lineage = compute_example_lineage_sha256(&ov.eval_example_sha256s);
            update_len_prefixed(&mut h, lineage.as_bytes());
            update_len_prefixed(
                &mut h,
                ov.train_corpus_sha256.as_deref().unwrap_or("").as_bytes(),
            );
            update_len_prefixed(&mut h, ov.eval_population.as_bytes());
        }
        hex_encode(&h.finalize())
    };

    let output_digest = normalize_or_hash_digest(
        &eval_receipt.receipt_sha256,
        b"hanzo:gen:eval-receipt-v2:output:v1\0",
    )?;

    let overlap_ok = match overlap {
        Some(ov) => {
            !ov.missing_training_evidence
                && ov.example_overlap_count == 0
                && ov.manifest_classification == "project_independent"
        }
        None => true,
    };
    let spot_check_passed = eval_receipt.passed
        && eval_receipt.outcome == EvalOutcome::Passed
        && !host_contention_invalidated
        && overlap_ok;

    let passed_checks = eval_receipt
        .checks
        .iter()
        .filter(|c| c.passed)
        .count()
        .min(u32::MAX as usize) as u32;
    let verified_rollouts_passed = if spot_check_passed { passed_checks } else { 0 };

    let resolved_seed = match spot_check_seed {
        Some(seed) => {
            let lower = seed.trim().to_ascii_lowercase();
            validate_hex_sha256(&lower, "spot_check_seed").map_err(|e| anyhow!("{e}"))?;
            lower
        }
        None => domain_sha256(
            b"hanzo:gen:eval-receipt-v2:spot-seed:v1\0",
            &[
                record.project_id.as_bytes(),
                record.rev.as_bytes(),
                output_digest.as_bytes(),
            ],
        ),
    };

    PouiWorkReceipt::new_sealed(
        &identity.node_id,
        &identity.wallet_address,
        PouiWorkClass::BlindEval,
        model_sha256,
        input_digest,
        output_digest,
        verified_tokens,
        verified_rollouts_passed,
        resolved_seed,
        spot_check_passed,
    )
    .map_err(|e| anyhow!("{e}"))
}

/// Map a `RecursiveSI v1` [`AblationArm`] to its canonical [`PouiWorkClass`].
pub const fn work_class_for_rsi_arm(arm: AblationArm) -> PouiWorkClass {
    match arm {
        AblationArm::FrozenBaseline => PouiWorkClass::OpenInference,
        AblationArm::Rag | AblationArm::PersistentMemory | AblationArm::HarnessEvolution => {
            PouiWorkClass::RlvrRolloutVerify
        }
        AblationArm::NeuralEdit | AblationArm::UnrestrictedCombined => {
            PouiWorkClass::NullspaceDeltaStep
        }
    }
}

/// Convert a single `RecursiveSI v1` [`ItemOutcome`] (with its [`RsiRunConfig`]) into a sealed
/// [`PouiWorkReceipt`].
///
/// Enforces `cfg.sandbox.validate()?` fail-closed (refusing `docker`/`runc`/`orbstack`/`colima`).
#[allow(clippy::too_many_arguments)]
pub fn from_rsi_outcome(
    identity: &PouiEmitterIdentity,
    cfg: &RsiRunConfig,
    outcome: &ItemOutcome,
    verified_tokens: u64,
    work_class_override: Option<PouiWorkClass>,
    spot_check_seed: Option<&str>,
    spot_check_ok: bool,
) -> Result<PouiWorkReceipt> {
    // Fail-closed: never mint PoUI receipts for forbidden sandbox runtimes.
    cfg.sandbox.validate()?;

    from_rsi_parts(
        identity,
        &cfg.run_id,
        &cfg.model_id,
        &cfg.checkpoint_sha256,
        &cfg.harness_sha256,
        outcome,
        verified_tokens,
        work_class_override,
        spot_check_seed,
        spot_check_ok,
    )
}

/// Convert an [`ItemOutcome`] from a verified [`RecursiveSiReport`] into a sealed [`PouiWorkReceipt`].
///
/// Does not re-verify the full report seal per item (callers emitting for a whole report should
/// call `report.verify_seal()?` once before iterating, as [`RecursiveSiReport::emit_poui_receipts`] does).
pub fn from_rsi_report_outcome(
    identity: &PouiEmitterIdentity,
    report: &RecursiveSiReport,
    outcome: &ItemOutcome,
    verified_tokens: u64,
) -> Result<PouiWorkReceipt> {
    report.sandbox.validate()?;
    from_rsi_parts(
        identity,
        &report.run_id,
        &report.model_id,
        &report.seal.checkpoint_sha256,
        &report.seal.harness_sha256,
        outcome,
        verified_tokens,
        None,
        Some(&report.seal.seal_sha256),
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn from_rsi_parts(
    identity: &PouiEmitterIdentity,
    run_id: &str,
    model_id: &str,
    checkpoint_sha256: &str,
    harness_sha256: &str,
    outcome: &ItemOutcome,
    verified_tokens: u64,
    work_class_override: Option<PouiWorkClass>,
    spot_check_seed: Option<&str>,
    spot_check_ok: bool,
) -> Result<PouiWorkReceipt> {
    if run_id.trim().is_empty() || model_id.trim().is_empty() {
        bail!("RSI run_id and model_id must be non-empty to emit a PoUI receipt");
    }

    // Fail-closed: require verified model-call evidence on scored outcomes.
    outcome.check_evidence()?;

    let model_sha256 = resolve_model_sha256(model_id, checkpoint_sha256)?;
    let input_digest = domain_sha256(
        b"hanzo:gen:rsi:input:v1\0",
        &[
            run_id.as_bytes(),
            outcome.track.as_str().as_bytes(),
            outcome.arm.as_str().as_bytes(),
            outcome.item_id.as_bytes(),
            harness_sha256.as_bytes(),
        ],
    );
    let canonical_outcome_digest =
        AntiTamperSeal::compute_outcomes_digest(std::slice::from_ref(outcome));
    let output_digest =
        normalize_or_hash_digest(&canonical_outcome_digest, b"hanzo:gen:rsi:output:v1\0")?;

    let work_class = work_class_override.unwrap_or_else(|| work_class_for_rsi_arm(outcome.arm));
    let spot_check_passed = outcome.passed && outcome.scored() && spot_check_ok;
    let verified_rollouts_passed = u32::from(spot_check_passed);

    let resolved_seed = match spot_check_seed {
        Some(seed) => {
            let lower = seed.trim().to_ascii_lowercase();
            validate_hex_sha256(&lower, "spot_check_seed").map_err(|e| anyhow!("{e}"))?;
            lower
        }
        None => domain_sha256(
            b"hanzo:gen:rsi:spot-seed:v1\0",
            &[
                run_id.as_bytes(),
                outcome.track.as_str().as_bytes(),
                outcome.arm.as_str().as_bytes(),
                outcome.item_id.as_bytes(),
            ],
        ),
    };

    PouiWorkReceipt::new_sealed(
        &identity.node_id,
        &identity.wallet_address,
        work_class,
        model_sha256,
        input_digest,
        output_digest,
        verified_tokens,
        verified_rollouts_passed,
        resolved_seed,
        spot_check_passed,
    )
    .map_err(|e| anyhow!("{e}"))
}

/// Convert a `TTT-NeuralEdit` [`EphemeralActivation`] delta into a sealed [`PouiWorkReceipt`]
/// under [`PouiWorkClass::NullspaceDeltaStep`].
#[allow(clippy::too_many_arguments)]
pub fn from_ttt_delta(
    identity: &PouiEmitterIdentity,
    base_model_sha256: &str,
    activation: &EphemeralActivation,
    verified_tokens: u64,
    verified_rollouts_passed: u32,
    spot_check_seed: Option<&str>,
    spot_check_passed: bool,
) -> Result<PouiWorkReceipt> {
    let model_sha256 = base_model_sha256.trim().to_ascii_lowercase();
    validate_nonzero_sha256(&model_sha256, "model_sha256").map_err(|e| anyhow!("{e}"))?;

    let output_digest = activation.delta_sha256.trim().to_ascii_lowercase();
    validate_nonzero_sha256(&output_digest, "output_digest").map_err(|e| anyhow!("{e}"))?;

    let mvcc_bytes = activation
        .mvcc_rev
        .map(|r| r.to_be_bytes().to_vec())
        .unwrap_or_default();
    let input_digest = domain_sha256(
        b"hanzo:gen:ttt-delta:input:v1\0",
        &[
            activation.project_id.as_bytes(),
            activation.eval_probe_id.as_bytes(),
            activation.delta_sku.as_bytes(),
            activation.compiler_id.as_bytes(),
            &mvcc_bytes,
        ],
    );

    let resolved_seed = match spot_check_seed {
        Some(seed) => {
            let lower = seed.trim().to_ascii_lowercase();
            validate_hex_sha256(&lower, "spot_check_seed").map_err(|e| anyhow!("{e}"))?;
            lower
        }
        None => domain_sha256(
            b"hanzo:gen:ttt-delta:spot-seed:v1\0",
            &[
                activation.project_id.as_bytes(),
                activation.eval_probe_id.as_bytes(),
                output_digest.as_bytes(),
            ],
        ),
    };

    PouiWorkReceipt::new_sealed(
        &identity.node_id,
        &identity.wallet_address,
        PouiWorkClass::NullspaceDeltaStep,
        model_sha256,
        input_digest,
        output_digest,
        verified_tokens,
        verified_rollouts_passed,
        resolved_seed,
        spot_check_passed,
    )
    .map_err(|e| anyhow!("{e}"))
}

// ---------------------------------------------------------------------------
// Strict field validation & cryptographic helpers
// ---------------------------------------------------------------------------

fn update_len_prefixed(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u32).to_be_bytes());
    hasher.update(bytes);
}

fn domain_sha256(domain: &[u8], parts: &[&[u8]]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(domain);
    for part in parts {
        update_len_prefixed(&mut hasher, part);
    }
    hex_encode(&hasher.finalize())
}

fn resolve_model_sha256(model_id: &str, checkpoint_sha256: &str) -> Result<String> {
    let trimmed = checkpoint_sha256.trim();
    if trimmed.is_empty() {
        bail!("checkpoint_sha256 must be non-empty");
    }
    let lower = trimmed.to_ascii_lowercase();
    if validate_nonzero_sha256(&lower, "model_sha256").is_ok() {
        return Ok(lower);
    }
    if lower.len() == 64 && lower.bytes().all(|b| b == b'0') {
        bail!("checkpoint_sha256 must not be all zeros");
    }
    Ok(domain_sha256(
        b"hanzo:gen:rsi:checkpoint:v1\0",
        &[model_id.as_bytes(), trimmed.as_bytes()],
    ))
}

fn normalize_or_hash_digest(raw: &str, domain: &[u8]) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("digest input must be non-empty");
    }
    let lower = trimmed.to_ascii_lowercase();
    if validate_nonzero_sha256(&lower, "digest").is_ok() {
        return Ok(lower);
    }
    if lower.len() == 64 && lower.bytes().all(|b| b == b'0') {
        bail!("digest must not be all zeros");
    }
    Ok(domain_sha256(domain, &[trimmed.as_bytes()]))
}

/// Constant-time byte-slice equality without short-circuiting.
fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    std::hint::black_box(diff) == 0
}

/// Strictly validate `node_id` (`1..=128` chars of `[A-Za-z0-9._-]`, no path traversal or secrets).
pub fn validate_node_id(node_id: &str) -> std::result::Result<(), ReceiptValidationError> {
    if node_id.is_empty()
        || node_id.len() > MAX_NODE_ID_LEN
        || node_id.contains("..")
        || !node_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err(ReceiptValidationError::InvalidNodeId);
    }
    if contains_secret(node_id) {
        return Err(ReceiptValidationError::InvalidNodeId);
    }
    Ok(())
}

/// Return `true` if `addr` is a syntactically valid non-zero EVM `0x` + 40 hex address.
pub fn is_evm_address(addr: &str) -> bool {
    let Some(hex_part) = addr.strip_prefix("0x") else {
        return false;
    };
    hex_part.len() == 40
        && hex_part.chars().all(|c| c.is_ascii_hexdigit())
        && !hex_part.bytes().all(|b| b == b'0')
}

/// Strictly validate a public wallet address (EVM `0x...` or Bech32 `hanzo1`/`lux1`/`ai1`/...),
/// rejecting empty strings, zero EVM addresses, filesystem paths, whitespace/control chars,
/// and secret/private-key material.
pub fn validate_wallet_address(addr: &str) -> std::result::Result<(), ReceiptValidationError> {
    if addr.is_empty() || addr.trim() != addr || !(16..=128).contains(&addr.len()) {
        return Err(ReceiptValidationError::InvalidWalletAddress);
    }
    if addr.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(ReceiptValidationError::InvalidWalletAddress);
    }

    let lower = addr.to_ascii_lowercase();
    for forbidden in [
        "/",
        "\\",
        "..",
        "~",
        "://",
        "sk-",
        "sk_",
        "hk-",
        "hz-",
        "ghp_",
        "gho_",
        "ghu_",
        "ghs_",
        "ghr_",
        "github_pat_",
        "xoxb-",
        "xoxp-",
        "nsec1",
        "xprv",
        "private",
        "secret",
        "bearer",
    ] {
        if lower.contains(forbidden) {
            return Err(ReceiptValidationError::InvalidWalletAddress);
        }
    }
    if contains_secret(addr) {
        return Err(ReceiptValidationError::InvalidWalletAddress);
    }

    // Format 1: EVM 0x + 40 non-zero hex characters (42 chars total).
    if addr.starts_with("0x") {
        if is_evm_address(addr) {
            return Ok(());
        }
        return Err(ReceiptValidationError::InvalidWalletAddress);
    }

    // Format 2: Bech32 / Lux / Hanzo / AI Chain public address.
    let valid_chars = addr
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'));
    let valid_prefix = ["hanzo1", "lux1", "ai1", "x-lux1", "p-lux1", "c-lux1"]
        .iter()
        .any(|p| lower.starts_with(p));
    if valid_chars && valid_prefix && addr.len() >= 20 {
        return Ok(());
    }

    Err(ReceiptValidationError::InvalidWalletAddress)
}

/// Validate a 64-character lowercase hex SHA-256 string (all-zero allowed, e.g. `spot_check_seed`).
pub fn validate_hex_sha256(
    s: &str,
    field: &'static str,
) -> std::result::Result<(), ReceiptValidationError> {
    if s.len() != 64
        || !s
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(ReceiptValidationError::InvalidHexDigest(field));
    }
    Ok(())
}

/// Validate a non-zero 64-character lowercase hex SHA-256 string.
pub fn validate_nonzero_sha256(
    s: &str,
    field: &'static str,
) -> std::result::Result<(), ReceiptValidationError> {
    validate_hex_sha256(s, field)?;
    if s.bytes().all(|b| b == b'0') {
        return Err(ReceiptValidationError::ZeroDigest(field));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    use crate::embedded::minimal::eval::HostContention;
    use crate::learning::format::{ArtifactKind, EvalCheck, RevisionStatus};
    use crate::learning::policy::WeightScope;
    use crate::rsi::runner::{
        run_recursive_si, run_recursive_si_with_poui, GenHarnessExecutor, RsiTask,
    };
    use crate::rsi::spec::{RsiTrack, SandboxIsolationPolicy};
    use crate::rsi::split::Split;

    use super::*;

    fn repeat_byte_hex(byte: u8) -> String {
        hex_encode(&[byte; 32])
    }

    // -----------------------------------------------------------------------
    // Cross-language SHA-256 & reward parity with PouiSettlement.t.sol
    // -----------------------------------------------------------------------

    #[test]
    fn cross_language_sha256_test_vectors_match_solidity_and_si_at_home_1_to_1() {
        // Vector 1: open_inference
        // PouiSettlement.t.sol NODE_WALLET_1 = 0x70997970C51812dc3A010C7d01b50e0d17dc79C8
        // walletAddressStr = "" -> canonical lowercase EVM hex
        let r1 = PouiWorkReceipt::new_sealed(
            "bc250-home-01",
            "0x70997970c51812dc3a010c7d01b50e0d17dc79c8",
            PouiWorkClass::OpenInference,
            repeat_byte_hex(0x11),
            repeat_byte_hex(0x22),
            repeat_byte_hex(0x33),
            12_500,
            0,
            repeat_byte_hex(0x44),
            true,
        )
        .unwrap();
        assert_eq!(
            r1.receipt_digest,
            "0d7a80c2c9ca9bc98ecee564d222fd3b08c5b0d7eadaaf2cd5d9d366dc2a8b79"
        );
        assert!(r1.verify_digest());
        assert_eq!(r1.compute_ai_coin_micro_units(), 25_000);
        assert_eq!(r1.compute_ai_coin_wei(), 25_000u128 * WEI_PER_MICRO_UNIT);

        // Vector 2: rlvr_rollout_verify
        let r2 = PouiWorkReceipt::new_sealed(
            "xbox-sx-dev-01",
            "0x3c44cdddb6a900fa2b585dd299e03d12fa4293bc",
            PouiWorkClass::RlvrRolloutVerify,
            repeat_byte_hex(0xaa),
            repeat_byte_hex(0xbb),
            repeat_byte_hex(0xcc),
            4_000,
            12,
            repeat_byte_hex(0xdd),
            true,
        )
        .unwrap();
        assert_eq!(
            r2.receipt_digest,
            "162e99975afd8d12c87382b38f6769da7aa5cdd17f2cfda71c998d7c4876d7db"
        );
        assert!(r2.verify_digest());
        assert_eq!(r2.compute_ai_coin_micro_units(), 64_000);
        assert_eq!(r2.compute_ai_coin_wei(), 64_000u128 * WEI_PER_MICRO_UNIT);

        // Vector 3: blind_eval (spot_check_seed = bytes32(0))
        // PouiSettlement.t.sol NODE_WALLET_3 = 0x90F79bf6EB2c4f870365E785982E1f101E93b906
        let r3 = PouiWorkReceipt::new_sealed(
            "rog-ally-x-07",
            "0x90f79bf6eb2c4f870365e785982e1f101e93b906",
            PouiWorkClass::BlindEval,
            repeat_byte_hex(0x01),
            repeat_byte_hex(0x02),
            repeat_byte_hex(0x03),
            1_000,
            4,
            ZERO_SHA256_HEX,
            true,
        )
        .unwrap();
        assert_eq!(
            r3.receipt_digest,
            "d382f29818c43acb3d0a39682644570e6e357ec2054e806025b46c00e9a1672a"
        );
        assert!(r3.verify_digest());
        assert_eq!(r3.compute_ai_coin_micro_units(), 13_000);
        assert_eq!(r3.compute_ai_coin_wei(), 13_000u128 * WEI_PER_MICRO_UNIT);

        // Vector 4: nullspace_delta_step with Bech32 hanzo1... wallet
        let r4 = PouiWorkReceipt::new_sealed(
            "mac-m4-max-99",
            "hanzo1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq9a8b7c",
            PouiWorkClass::NullspaceDeltaStep,
            repeat_byte_hex(0xfe),
            repeat_byte_hex(0xdc),
            repeat_byte_hex(0xba),
            50_000,
            8,
            repeat_byte_hex(0x98),
            true,
        )
        .unwrap();
        assert_eq!(
            r4.receipt_digest,
            "1ef46c8f887d0c200af4e2d3b67aba7e9f223607923303c7b85b85297db2b0e1"
        );
        assert!(r4.verify_digest());
        assert_eq!(r4.compute_ai_coin_micro_units(), 280_000);
        assert_eq!(r4.compute_ai_coin_wei(), 280_000u128 * WEI_PER_MICRO_UNIT);
    }

    // -----------------------------------------------------------------------
    // Fail-closed security, tampering, caps, and validation tests
    // -----------------------------------------------------------------------

    #[test]
    fn fail_closed_spot_check_false_tampered_digest_zero_work_and_100_ai_cap() {
        // spot_check_passed = false -> valid digest, 0 reward
        let failed_spot = PouiWorkReceipt::new_sealed(
            "bc250-home-01",
            "0x70997970c51812dc3a010c7d01b50e0d17dc79c8",
            PouiWorkClass::OpenInference,
            repeat_byte_hex(0x11),
            repeat_byte_hex(0x22),
            repeat_byte_hex(0x33),
            12_500,
            0,
            repeat_byte_hex(0x44),
            false,
        )
        .unwrap();
        assert!(failed_spot.verify_digest());
        assert_eq!(failed_spot.compute_ai_coin_micro_units(), 0);
        assert_eq!(failed_spot.compute_ai_coin_wei(), 0);

        // Tampered token count -> verify_digest = false & reward = 0
        let mut tampered = PouiWorkReceipt::new_sealed(
            "bc250-home-01",
            "0x70997970c51812dc3a010c7d01b50e0d17dc79c8",
            PouiWorkClass::OpenInference,
            repeat_byte_hex(0x11),
            repeat_byte_hex(0x22),
            repeat_byte_hex(0x33),
            12_500,
            0,
            repeat_byte_hex(0x44),
            true,
        )
        .unwrap();
        assert_eq!(tampered.compute_ai_coin_micro_units(), 25_000);
        tampered.verified_tokens = 999_999;
        assert!(!tampered.verify_digest());
        assert_eq!(tampered.compute_ai_coin_micro_units(), 0);
        assert_eq!(tampered.compute_ai_coin_wei(), 0);
        assert!(PouiSettlementSubmission::for_mainnet(tampered, repeat_byte_hex(0x55)).is_err());

        // Tampered digest hex -> verify_digest = false & reward = 0
        let mut tampered_digest = PouiWorkReceipt::new_sealed(
            "bc250-home-01",
            "0x70997970c51812dc3a010c7d01b50e0d17dc79c8",
            PouiWorkClass::OpenInference,
            repeat_byte_hex(0x11),
            repeat_byte_hex(0x22),
            repeat_byte_hex(0x33),
            12_500,
            0,
            repeat_byte_hex(0x44),
            true,
        )
        .unwrap();
        tampered_digest.receipt_digest = repeat_byte_hex(0xff);
        assert!(!tampered_digest.verify_digest());
        assert_eq!(tampered_digest.compute_ai_coin_micro_units(), 0);

        // RLVR with 0 rollouts fails closed even with non-zero tokens
        let rlvr_zero = PouiWorkReceipt::new_sealed(
            "xbox-sx-dev-01",
            "0x3c44cdddb6a900fa2b585dd299e03d12fa4293bc",
            PouiWorkClass::RlvrRolloutVerify,
            repeat_byte_hex(0xaa),
            repeat_byte_hex(0xbb),
            repeat_byte_hex(0xcc),
            50_000,
            0,
            repeat_byte_hex(0xdd),
            true,
        )
        .unwrap();
        assert!(rlvr_zero.verify_digest());
        assert_eq!(rlvr_zero.compute_ai_coin_micro_units(), 0);

        // 100 AI cap (`MAX_RECEIPT_REWARD_MICRO_UNITS = 100_000_000` -> `100e18` wei)
        let capped = PouiWorkReceipt::new_sealed(
            "bc250-home-01",
            "0x70997970c51812dc3a010c7d01b50e0d17dc79c8",
            PouiWorkClass::OpenInference,
            repeat_byte_hex(0x11),
            repeat_byte_hex(0x22),
            repeat_byte_hex(0x33),
            u64::MAX,
            0,
            repeat_byte_hex(0x44),
            true,
        )
        .unwrap();
        assert_eq!(
            capped.compute_ai_coin_micro_units(),
            MAX_RECEIPT_REWARD_MICRO_UNITS
        );
        assert_eq!(capped.compute_ai_coin_wei(), 100_000_000_000_000_000_000u128);
    }

    #[test]
    fn rejects_invalid_node_id_wallet_secrets_paths_and_zero_digests() {
        // Invalid node IDs
        let too_long = "a".repeat(MAX_NODE_ID_LEN + 1);
        for bad_node in [
            "",
            "node with spaces",
            "../escape",
            "node/slash",
            "node\nnewline",
            "sk-live-1234567890abcdef1234567890",
            too_long.as_str(),
        ] {
            assert_eq!(
                validate_node_id(bad_node),
                Err(ReceiptValidationError::InvalidNodeId),
                "expected invalid node_id: {bad_node:?}"
            );
        }

        // Valid wallets (EVM checksummed/lowercase & Bech32 hanzo1/lux1/ai1)
        for ok_wallet in [
            "0x70997970C51812dc3A010C7d01b50e0d17dc79C8",
            "0x3c44cdddb6a900fa2b585dd299e03d12fa4293bc",
            "hanzo1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq9a8b7c",
            "lux1qxy2kgdygjrsqtzq2n0yrf2493p83kkfjhx0wlh",
            "ai1qxy2kgdygjrsqtzq2n0yrf2493p83kkfjhx0wlh",
            "X-lux1qxy2kgdygjrsqtzq2n0yrf2493p83kkfjhx0wlh",
        ] {
            assert!(
                validate_wallet_address(ok_wallet).is_ok(),
                "expected valid wallet: {ok_wallet:?}"
            );
        }

        // Invalid wallets (empty, paths, secrets, zero EVM, truncated, wrong prefix)
        for bad_wallet in [
            "",
            "   ",
            " 0x70997970c51812dc3a010c7d01b50e0d17dc79c8 ",
            "0x0000000000000000000000000000000000000000",
            "0x1234",
            "/Users/alice/.hanzo/wallet.key",
            "C:\\Users\\alice\\keys\\wallet",
            "../secrets/wallet.json",
            "https://evil.example/wallet",
            "sk-live-1234567890abcdef1234567890",
            "hk-1234567890abcdef1234567890",
            "ghp_1234567890abcdef1234567890abcdef",
            "nsec1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq",
            "xprv9s21ZrQH143K3QTDL4LXw2F7HEK3wJUD2nW2nRk4stbPy6cq3jPPqjiChkVvvNKmPGJxWUtg6LnF5kejMRNNU3TGtRBeJgk33yuGBxrMPHi",
            "bitcoin1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqq",
        ] {
            assert_eq!(
                validate_wallet_address(bad_wallet),
                Err(ReceiptValidationError::InvalidWalletAddress),
                "expected invalid wallet: {bad_wallet:?}"
            );
        }

        // Zero required digests rejected; uppercase hex rejected
        let valid_sha = repeat_byte_hex(0xab);
        let upper_sha = valid_sha.to_ascii_uppercase();
        assert_eq!(
            PouiWorkReceipt::new_sealed(
                "node-1",
                "0x70997970c51812dc3a010c7d01b50e0d17dc79c8",
                PouiWorkClass::OpenInference,
                ZERO_SHA256_HEX,
                &valid_sha,
                &valid_sha,
                100,
                0,
                ZERO_SHA256_HEX,
                true,
            )
            .unwrap_err(),
            ReceiptValidationError::ZeroDigest("model_sha256")
        );
        assert_eq!(
            PouiWorkReceipt::new_sealed(
                "node-1",
                "0x70997970c51812dc3a010c7d01b50e0d17dc79c8",
                PouiWorkClass::OpenInference,
                &valid_sha,
                ZERO_SHA256_HEX,
                &valid_sha,
                100,
                0,
                ZERO_SHA256_HEX,
                true,
            )
            .unwrap_err(),
            ReceiptValidationError::ZeroDigest("input_digest")
        );
        assert_eq!(
            PouiWorkReceipt::new_sealed(
                "node-1",
                "0x70997970c51812dc3a010c7d01b50e0d17dc79c8",
                PouiWorkClass::OpenInference,
                &valid_sha,
                &valid_sha,
                ZERO_SHA256_HEX,
                100,
                0,
                ZERO_SHA256_HEX,
                true,
            )
            .unwrap_err(),
            ReceiptValidationError::ZeroDigest("output_digest")
        );
        assert_eq!(
            PouiWorkReceipt::new_sealed(
                "node-1",
                "0x70997970c51812dc3a010c7d01b50e0d17dc79c8",
                PouiWorkClass::OpenInference,
                &upper_sha,
                &valid_sha,
                &valid_sha,
                100,
                0,
                ZERO_SHA256_HEX,
                true,
            )
            .unwrap_err(),
            ReceiptValidationError::InvalidHexDigest("model_sha256")
        );
    }

    // -----------------------------------------------------------------------
    // Converters: EvalReceiptV2, RSI Outcome / Report, TTT-NeuralEdit Delta
    // -----------------------------------------------------------------------

    #[test]
    fn converter_from_eval_receipt_v2_enforces_overlap_and_contention_fail_closed() {
        let identity = PouiEmitterIdentity::new(
            "rog-ally-x-07",
            "0x90f79bf6eb2c4f870365e785982e1f101e93b906",
        )
        .unwrap();

        let record = RevisionRecord {
            rev: "rev-0007".into(),
            status: RevisionStatus::Evaluated,
            pending_reason: None,
            created_at: "2026-12-23T00:00:00Z".into(),
            model: "zen7-mini".into(),
            artifact_kind: ArtifactKind::CompressedDeltaBundle,
            delta_sku: Some("delta-v1".into()),
            delta_sha256: Some(repeat_byte_hex(0x42)),
            org_id: Some("hanzo".into()),
            base_model_sha256: Some(repeat_byte_hex(0x11)),
            tokenizer_sha256: Some(repeat_byte_hex(0x12)),
            content_sha256: Some(repeat_byte_hex(0x13)),
            project_id: "proj-alpha".into(),
            namespace: "org/hanzo/project/proj-alpha".into(),
            git_rev: "deadbeef".into(),
            scope: WeightScope::Project,
            compiler: "zen7_semantic_compiler".into(),
            evidence_ids: vec![],
            fact_count: 10,
            experience_count: 2,
            artifacts: None,
            eval_receipt: None,
            parent_rev: None,
            promoted: false,
            engine_mvcc_rev: Some(1),
            engine_bank_id: None,
        };

        let eval_receipt = EvalReceipt {
            rev: "rev-0007".into(),
            evaluated_at: "2026-12-23T00:05:00Z".into(),
            outcome: EvalOutcome::Passed,
            passed: true,
            engine_evaluated: true,
            verified_delta_sha256: Some(repeat_byte_hex(0x42)),
            score: 0.96,
            threshold: 0.85,
            checks: vec![
                EvalCheck {
                    name: "dataset_overlap".into(),
                    passed: true,
                    score: 1.0,
                    detail: "ok".into(),
                },
                EvalCheck {
                    name: "host_contention".into(),
                    passed: true,
                    score: 1.0,
                    detail: "quiet".into(),
                },
                EvalCheck {
                    name: "generated_answer".into(),
                    passed: true,
                    score: 0.96,
                    detail: "pass".into(),
                },
            ],
            summary: "PASS".into(),
            receipt_sha256: repeat_byte_hex(0x77),
        };

        let clean_overlap = DatasetOverlapReport {
            train_corpus_sha256: Some(repeat_byte_hex(0x88)),
            train_example_count: 10,
            eval_example_sha256s: vec![repeat_byte_hex(0x99)],
            example_overlap_count: 0,
            missing_training_evidence: false,
            eval_population: "project_independent".into(),
            manifest_classification: "project_independent".into(),
        };

        // Clean independent eval -> BlindEval receipt with reward: 1_000*3 + 3*2_500 = 10_500
        let receipt = from_eval_receipt_v2(
            &identity,
            &record,
            &eval_receipt,
            Some(&clean_overlap),
            false,
            1_000,
            None,
        )
        .unwrap();
        assert_eq!(receipt.work_class, PouiWorkClass::BlindEval);
        assert!(receipt.verify_digest());
        assert!(receipt.spot_check_passed);
        assert_eq!(receipt.verified_rollouts_passed, 3);
        assert_eq!(receipt.compute_ai_coin_micro_units(), 10_500);

        // Host contention invalidated -> spot_check_passed = false -> reward 0 fail-closed
        let contended = from_eval_receipt_v2(
            &identity,
            &record,
            &eval_receipt,
            Some(&clean_overlap),
            true,
            1_000,
            None,
        )
        .unwrap();
        assert!(contended.verify_digest());
        assert!(!contended.spot_check_passed);
        assert_eq!(contended.compute_ai_coin_micro_units(), 0);

        // Dataset overlap > 0 -> spot_check_passed = false -> reward 0 fail-closed
        let mut leaky = clean_overlap.clone();
        leaky.example_overlap_count = 1;
        leaky.manifest_classification = "dev_only".into();
        let leaked_receipt = from_eval_receipt_v2(
            &identity,
            &record,
            &eval_receipt,
            Some(&leaky),
            false,
            1_000,
            None,
        )
        .unwrap();
        assert!(!leaked_receipt.spot_check_passed);
        assert_eq!(leaked_receipt.compute_ai_coin_micro_units(), 0);

        // Missing base_model_sha256 -> error fail-closed
        let mut missing_model = record;
        missing_model.base_model_sha256 = None;
        assert!(from_eval_receipt_v2(
            &identity,
            &missing_model,
            &eval_receipt,
            Some(&clean_overlap),
            false,
            1_000,
            None,
        )
        .is_err());
    }

    #[test]
    fn converter_from_ttt_delta_and_settlement_submission_bech32() {
        let identity = PouiEmitterIdentity::new(
            "mac-m4-max-99",
            "hanzo1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq9a8b7c",
        )
        .unwrap()
        .with_evm_recipient("0x70997970C51812dc3A010C7d01b50e0d17dc79C8")
        .unwrap();

        let activation = EphemeralActivation {
            project_id: "ttt-task-42".into(),
            eval_probe_id: "task-42".into(),
            delta_sha256: repeat_byte_hex(0xba),
            delta_sku: "nullspace-rank8-v1".into(),
            compiler_id: "hanzo-engine:nullspace_svd".into(),
            delta_path: PathBuf::from("/tmp/delta.safetensors"),
            mvcc_rev: Some(3),
        };

        let receipt = from_ttt_delta(
            &identity,
            &repeat_byte_hex(0xfe),
            &activation,
            5_000,
            2,
            None,
            true,
        )
        .unwrap();
        assert_eq!(receipt.work_class, PouiWorkClass::NullspaceDeltaStep);
        assert_eq!(receipt.model_sha256, repeat_byte_hex(0xfe));
        assert_eq!(receipt.output_digest, repeat_byte_hex(0xba));
        assert!(receipt.verify_digest());
        // 5_000 * 4 + 2 * 10_000 = 40_000 micro-units
        assert_eq!(receipt.compute_ai_coin_micro_units(), 40_000);
        assert_eq!(
            receipt.compute_ai_coin_wei(),
            40_000u128 * WEI_PER_MICRO_UNIT
        );

        let submission = PouiSettlementSubmission::new(
            receipt,
            repeat_byte_hex(0x65),
            None,
            identity.evm_recipient.clone(),
        )
        .unwrap();
        assert_eq!(submission.chain_id, HANZO_MAINNET_CHAIN_ID);
        assert_eq!(submission.chain_id, 36963);
        assert!(submission.verify());
        assert_eq!(submission.reward_micro_units, 40_000);
        let calldata = submission.to_solidity_calldata_json();
        assert_eq!(calldata["chainId"], 36963);
        assert_eq!(calldata["receipt"]["workClass"], 3);
        assert_eq!(
            calldata["receipt"]["recipient"],
            "0x70997970c51812dc3a010c7d01b50e0d17dc79c8"
        );
    }

    #[test]
    fn converter_from_rsi_outcome_and_runner_wiring_enforces_hanzo_vm_and_seal() {
        let identity = PouiEmitterIdentity::new(
            "bc250-home-01",
            "0x70997970c51812dc3a010c7d01b50e0d17dc79c8",
        )
        .unwrap();

        let cfg = RsiRunConfig::full_matrix(
            "rsi-poui-test-1",
            "zen7-mini",
            repeat_byte_hex(0x11),
            repeat_byte_hex(0x22),
        );
        let tasks: Vec<RsiTask> = (0..4)
            .map(|i| RsiTask {
                item_id: format!("rsi-code-{i:02}"),
                track: RsiTrack::RsiCode,
                family: format!("fam-{i:02}"),
                prompt: format!("Solve RSI-Code test task {i}"),
                verifier_cmd: "true".into(),
                split: Split::Report,
                setup_files: BTreeMap::new(),
                verifier_files: Vec::new(),
                grader_files: BTreeMap::new(),
                sealed: true,
            })
            .collect();

        let executor = GenHarnessExecutor::new(|_cfg, task, arm| {
            let passed = !matches!(arm, AblationArm::FrozenBaseline) || task.item_id.ends_with("00");
            Ok(ItemOutcome {
                item_id: task.item_id.clone(),
                track: task.track,
                arm,
                split: task.split,
                passed,
                infra_error: None,
                model_calls: 1,
                request_ids: vec![format!("req-{}-{}", task.item_id, arm.as_str())],
                usd_cost_micros: Some(12_000),
                watt_hours_micros: Some(600_000),
                tokens: Some(1_000),
                engine_build: "1.7.110@abcdef0".into(),
                host_contention: HostContention {
                    invalidated: false,
                    detail: "idle".into(),
                },
                trainable: false,
            })
        });

        // Direct single-outcome conversion
        let outcome = ItemOutcome {
            item_id: "rsi-code-00".into(),
            track: RsiTrack::RsiCode,
            arm: AblationArm::NeuralEdit,
            split: Split::Report,
            passed: true,
            infra_error: None,
            model_calls: 1,
            request_ids: vec!["req-rsi-code-00-neural_edit".into()],
            usd_cost_micros: Some(12_000),
            watt_hours_micros: Some(600_000),
            tokens: Some(2_500),
            engine_build: "1.7.110@abcdef0".into(),
            host_contention: HostContention {
                invalidated: false,
                detail: "idle".into(),
            },
            trainable: false,
        };
        let expected_output_digest =
            AntiTamperSeal::compute_outcomes_digest(std::slice::from_ref(&outcome));
        let r_single =
            from_rsi_outcome(&identity, &cfg, &outcome, 2_500, None, None, true).unwrap();
        assert_eq!(r_single.work_class, PouiWorkClass::NullspaceDeltaStep);
        assert_eq!(r_single.model_sha256, repeat_byte_hex(0x11));
        assert_eq!(r_single.output_digest, expected_output_digest);
        assert!(r_single.verify_digest());
        // 2_500 * 4 + 1 * 10_000 = 20_000
        assert_eq!(r_single.compute_ai_coin_micro_units(), 20_000);

        // Forbidden docker sandbox must fail closed
        let mut docker_cfg = cfg.clone();
        docker_cfg.sandbox = SandboxIsolationPolicy {
            runtime: "docker".into(),
            ..SandboxIsolationPolicy::default()
        };
        assert!(from_rsi_outcome(&identity, &docker_cfg, &outcome, 2_500, None, None, true).is_err());

        // End-to-end runner wiring via `run_recursive_si_with_poui`
        let (mut report, receipts) =
            run_recursive_si_with_poui(&cfg, &tasks, &executor, &identity, 1_000).unwrap();
        assert_eq!(receipts.len(), report.outcomes.len());
        assert!(!receipts.is_empty());

        let mut passed_count = 0usize;
        let mut class_counts: BTreeMap<PouiWorkClass, usize> = BTreeMap::new();
        for (o, r) in report.outcomes.iter().zip(receipts.iter()) {
            assert!(r.verify_digest());
            *class_counts.entry(r.work_class).or_default() += 1;
            if o.passed {
                passed_count += 1;
                assert!(r.spot_check_passed);
                assert!(r.compute_ai_coin_micro_units() > 0);
            } else {
                assert!(!r.spot_check_passed);
                assert_eq!(r.compute_ai_coin_micro_units(), 0);
            }
        }
        assert!(class_counts.contains_key(&PouiWorkClass::OpenInference));
        assert!(class_counts.contains_key(&PouiWorkClass::RlvrRolloutVerify));
        assert!(class_counts.contains_key(&PouiWorkClass::NullspaceDeltaStep));

        // Submissions only include passing/rewardable receipts
        let submissions = report
            .emit_poui_submissions(&identity, 1_000, &repeat_byte_hex(0x99))
            .unwrap();
        assert_eq!(submissions.len(), passed_count);
        for sub in &submissions {
            assert!(sub.verify());
            assert_eq!(sub.chain_id, HANZO_MAINNET_CHAIN_ID);
            assert!(sub.reward_micro_units > 0);
        }

        // Tampering with the RSI report breaks AntiTamperSeal and blocks PoUI emission fail-closed
        report.outcomes[0].passed = !report.outcomes[0].passed;
        assert!(report.emit_poui_receipts(&identity, 1_000).is_err());
        assert!(report
            .emit_poui_submissions(&identity, 1_000, &repeat_byte_hex(0x99))
            .is_err());

        // Verify original run_recursive_si still works identically
        let plain = run_recursive_si(&cfg, &tasks, &executor).unwrap();
        assert!(plain.verify_seal().is_ok());
    }

    #[test]
    fn work_class_tags_and_submission_tamper_detection() {
        assert_eq!(PouiWorkClass::OpenInference.domain_tag(), b"open_inference");
        assert_eq!(
            PouiWorkClass::RlvrRolloutVerify.domain_tag(),
            b"rlvr_rollout_verify"
        );
        assert_eq!(PouiWorkClass::BlindEval.domain_tag(), b"blind_eval");
        assert_eq!(
            PouiWorkClass::NullspaceDeltaStep.domain_tag(),
            b"nullspace_delta_step"
        );
        assert_eq!(POUI_RECEIPT_DOMAIN, b"hanzo:si-at-home:poui-receipt:v1\0");
        assert_eq!(MAX_RECEIPT_REWARD_MICRO_UNITS, 100_000_000);
        assert_eq!(WEI_PER_MICRO_UNIT, 1_000_000_000_000u128);

        let r = PouiWorkReceipt::new_sealed(
            "bc250-home-01",
            "0x70997970c51812dc3a010c7d01b50e0d17dc79c8",
            PouiWorkClass::OpenInference,
            repeat_byte_hex(0x11),
            repeat_byte_hex(0x22),
            repeat_byte_hex(0x33),
            12_500,
            0,
            repeat_byte_hex(0x44),
            true,
        )
        .unwrap();

        let mut sub = PouiSettlementSubmission::for_mainnet(r.clone(), repeat_byte_hex(0xaa)).unwrap();
        assert!(sub.verify());
        assert_eq!(
            sub.expected_digest_bytes32(),
            "0x0d7a80c2c9ca9bc98ecee564d222fd3b08c5b0d7eadaaf2cd5d9d366dc2a8b79"
        );

        // Tampering reward or expected_digest invalidates submission
        sub.reward_micro_units += 1;
        assert!(!sub.verify());
        sub.reward_micro_units -= 1;
        assert!(sub.verify());
        sub.expected_digest = repeat_byte_hex(0xbb);
        assert!(!sub.verify());

        // Mismatched EVM recipient is rejected fail-closed
        assert!(PouiSettlementSubmission::new(
            r,
            repeat_byte_hex(0xaa),
            None,
            Some("0x3c44cdddb6a900fa2b585dd299e03d12fa4293bc".into()),
        )
        .is_err());

        // BlindEval & NullspaceDeltaStep zero-work fail closed
        for wc in [PouiWorkClass::BlindEval, PouiWorkClass::NullspaceDeltaStep] {
            let zero_work = PouiWorkReceipt::new_sealed(
                "bc250-home-01",
                "0x70997970c51812dc3a010c7d01b50e0d17dc79c8",
                wc,
                repeat_byte_hex(0x11),
                repeat_byte_hex(0x22),
                repeat_byte_hex(0x33),
                0,
                0,
                ZERO_SHA256_HEX,
                true,
            )
            .unwrap();
            assert!(zero_work.verify_digest());
            assert_eq!(zero_work.compute_ai_coin_micro_units(), 0);
        }
    }
}
