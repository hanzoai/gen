//! Bridge #3: Promoted RSI Capability Publisher (`Market.sol` + `hanzo-engine`
//! `ResidentRegistry`).
//!
//! Atomically bridges verified `RecursiveSI v1` / Mugen promotion artifacts to:
//! 1. **Hanzo L1 `Market.sol` (`chain_id = 36963`, `/v1/chain/hanzo/rpc`)**:
//!    content-addressed `MarketRegistrationManifest` enforcing exact contract
//!    invariants (`KIND_*` Keccak-256 constants, `BPS_DENOMINATOR = 10_000`,
//!    `DEFAULT_MAX_PROTOCOL_FEE_BPS = 2_000`, `MAX_CONTRIBUTORS = 16`, strict
//!    non-zero `parentSha256` lineage for `Hmem` and `Expert` deltas, valid
//!    non-zero EVM addresses, and exact `computeAssetId` derivation).
//! 2. **`hanzo-engine` `ResidentRegistry` (`a0c72a56b` shared-weight multi-SKU
//!    switching)**: zero-copy `ResidentRegistryOverlay` hot-swap descriptor with
//!    pinned shared MoE `base_expert_bank_sha256`, overlay digest, and atomic
//!    `parent_overlay_sha256` rollback pointer.
//! 3. **Fail-closed atomic persistence & rollback**: immutable write-once JSON
//!    promotion receipts, atomic `active.json` / `previous.json` reload files
//!    for `hanzo-engine`, and audited atomic `rollback()` to `parent_overlay_sha256`.

use std::collections::BTreeSet;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::private;
use crate::rsi::runner::RecursiveSiReport;
use crate::rsi::spec::{AblationArm, RsiTrack, SandboxIsolationPolicy};
use crate::wsp::math::hex_encode;

/// Canonical Hanzo L1 chain ID (`Market.sol` deployment target).
pub const HANZO_L1_CHAIN_ID: u64 = 36963;
/// Canonical Hanzo L1 RPC path (`Market.sol` docstring).
pub const HANZO_L1_RPC_PATH: &str = "/v1/chain/hanzo/rpc";
/// `Market.sol::BPS_DENOMINATOR`.
pub const BPS_DENOMINATOR: u16 = 10_000;
/// `Market.sol::DEFAULT_MAX_PROTOCOL_FEE_BPS` (20% initial `$SI`-governed cap).
pub const DEFAULT_MAX_PROTOCOL_FEE_BPS: u16 = 2_000;
/// `Market.sol::MAX_CONTRIBUTORS`.
pub const MAX_CONTRIBUTORS: usize = 16;
/// Canonical 32-byte all-zero hex digest (`bytes32(0)`).
pub const ZERO_DIGEST_HEX: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";
/// Schema version for persisted promotion bundles and manifests.
pub const PROMOTION_SCHEMA_VERSION: &str = "hanzo-rsi-promotion-v1";

// ---------------------------------------------------------------------------
// Asset kinds matching `Market.sol` (`KIND_* = keccak256(...)`)
// ---------------------------------------------------------------------------

/// Canonical marketplace asset kinds mirroring `Market.sol`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MarketAssetKind {
    Hmem,
    Agent,
    Expert,
    Dataset,
    Skill,
    Nft,
    Compute,
}

impl MarketAssetKind {
    pub const ALL: [Self; 7] = [
        Self::Hmem,
        Self::Agent,
        Self::Expert,
        Self::Dataset,
        Self::Skill,
        Self::Nft,
        Self::Compute,
    ];

    /// Canonical lowercase string hashed by `Market.sol` (`keccak256("<kind>")`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Hmem => "hmem",
            Self::Agent => "agent",
            Self::Expert => "expert",
            Self::Dataset => "dataset",
            Self::Skill => "skill",
            Self::Nft => "nft",
            Self::Compute => "compute",
        }
    }

    /// Exact `bytes32` constant matching `Market.sol::KIND_*`.
    pub fn keccak256_bytes(&self) -> [u8; 32] {
        keccak256(self.as_str().as_bytes())
    }

    /// `0x`-prefixed 32-byte hex representation of `Market.sol::KIND_*`.
    pub fn keccak256_hex(&self) -> String {
        format!("0x{}", hex_encode(&self.keccak256_bytes()))
    }

    /// Strict lineage rule: `.hmem` memory banks (`Market.sol` line 277) and
    /// specialist `Expert` weight/overlay deltas MUST reference a non-zero
    /// `parent_sha256` ancestor.
    pub fn requires_nonzero_parent(&self) -> bool {
        matches!(self, Self::Hmem | Self::Expert)
    }
}

impl fmt::Display for MarketAssetKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MarketAssetKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "hmem" => Ok(Self::Hmem),
            "agent" => Ok(Self::Agent),
            "expert" => Ok(Self::Expert),
            "dataset" => Ok(Self::Dataset),
            "skill" => Ok(Self::Skill),
            "nft" => Ok(Self::Nft),
            "compute" => Ok(Self::Compute),
            other => bail!(
                "unknown Market.sol asset kind '{other}' (expected one of: hmem, agent, expert, dataset, skill, nft, compute)"
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// Contributor splits & Market.sol invariant validation
// ---------------------------------------------------------------------------

/// Contributor revenue split entry mirroring `Market.sol::Contributor`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContributorSplit {
    /// EVM `0x` 20-byte account address (non-zero).
    pub account: String,
    /// Basis-point share (`1..=10_000`, matching `Market.sol::setContributors`).
    pub share_bps: u16,
}

impl ContributorSplit {
    pub fn new(account: impl Into<String>, share_bps: u16) -> Result<Self> {
        let normalized = validate_evm_address(&account.into())?;
        if share_bps == 0 || share_bps > BPS_DENOMINATOR {
            bail!(
                "invalid contributor share_bps {share_bps} (must be in 1..={BPS_DENOMINATOR})"
            );
        }
        Ok(Self {
            account: normalized,
            share_bps,
        })
    }
}

/// Validate a canonical 32-byte hex digest (accepting optional `0x` prefix)
/// and return normalized 64-char lowercase hex.
pub fn normalize_sha256_digest(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if stripped.len() != 64 || !stripped.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!(
            "invalid 32-byte SHA-256 hex digest '{raw}' (expected 64 hex chars, with optional 0x prefix)"
        );
    }
    Ok(stripped.to_ascii_lowercase())
}

/// True when a normalized 64-char hex digest is `bytes32(0)`.
pub fn is_zero_digest(hex64: &str) -> bool {
    hex64.len() == 64 && hex64.bytes().all(|b| b == b'0')
}

/// Decode a normalized 64-char lowercase hex digest to `[u8; 32]`.
fn decode_hex32(hex64: &str) -> Result<[u8; 32]> {
    let norm = normalize_sha256_digest(hex64)?;
    let mut out = [0u8; 32];
    let bytes = norm.as_bytes();
    for i in 0..32 {
        let hi = hex_nibble(bytes[2 * i])?;
        let lo = hex_nibble(bytes[2 * i + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => bail!("invalid hex digit '{}'", b as char),
    }
}

/// Validate a non-zero EVM `0x` 20-byte address and normalize to lowercase `0x...`.
pub fn validate_evm_address(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let Some(hex) = trimmed.strip_prefix("0x") else {
        bail!("invalid EVM address '{raw}': must start with '0x'");
    };
    if hex.len() != 40 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("invalid EVM address '{raw}': expected '0x' followed by 40 hex chars");
    }
    let lower = hex.to_ascii_lowercase();
    if lower.bytes().all(|b| b == b'0') {
        bail!("zero EVM address (0x0000...0000) is forbidden by Market.sol");
    }
    Ok(format!("0x{lower}"))
}

fn decode_evm_address(addr: &str) -> Result<[u8; 20]> {
    let norm = validate_evm_address(addr)?;
    let hex = &norm.as_bytes()[2..];
    let mut out = [0u8; 20];
    for i in 0..20 {
        out[i] = (hex_nibble(hex[2 * i])? << 4) | hex_nibble(hex[2 * i + 1])?;
    }
    Ok(out)
}

/// Validate `sku_id` as a safe filesystem component (no path traversal).
pub fn validate_sku_id(sku_id: &str) -> Result<String> {
    let trimmed = sku_id.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        bail!("invalid sku_id '{sku_id}': must be 1..=128 characters");
    }
    if trimmed.starts_with('.') || trimmed.contains("..") {
        bail!("invalid sku_id '{sku_id}': must not start with '.' or contain '..'");
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        bail!(
            "invalid sku_id '{sku_id}': only ASCII alphanumeric, '-', '_', and '.' are permitted"
        );
    }
    Ok(trimmed.to_string())
}

/// Validate contributor list and fee basis points against `Market.sol` invariants:
/// - `1..=16` (`MAX_CONTRIBUTORS`) contributors
/// - every contributor has a valid non-zero EVM `0x` address, unique account, and `share_bps > 0`
/// - `protocol_fee_bps <= max_protocol_fee_bps` (`<= 10_000`)
/// - `node_share_bps + protocol_fee_bps + royalty_bps <= 10_000`
/// - `sum(contributors.share_bps) <= 10_000`
/// - `sum(contributors.share_bps) + node_share_bps + protocol_fee_bps <= 10_000`
///
/// Returns `(normalized_contributors, contributor_total_bps, owner_residual_usage_bps)`.
pub fn validate_market_splits(
    contributors: &[ContributorSplit],
    node_share_bps: u16,
    protocol_fee_bps: u16,
    royalty_bps: u16,
    max_protocol_fee_bps: u16,
) -> Result<(Vec<ContributorSplit>, u16, u16)> {
    if max_protocol_fee_bps > BPS_DENOMINATOR {
        bail!(
            "max_protocol_fee_bps ({max_protocol_fee_bps}) exceeds BPS_DENOMINATOR ({BPS_DENOMINATOR})"
        );
    }
    if protocol_fee_bps > max_protocol_fee_bps {
        bail!(
            "protocol_fee_bps ({protocol_fee_bps}) exceeds max_protocol_fee_bps ({max_protocol_fee_bps})"
        );
    }

    let fee_and_royalty_total =
        u32::from(node_share_bps) + u32::from(protocol_fee_bps) + u32::from(royalty_bps);
    if fee_and_royalty_total > u32::from(BPS_DENOMINATOR) {
        bail!(
            "node_share_bps ({node_share_bps}) + protocol_fee_bps ({protocol_fee_bps}) + royalty_bps ({royalty_bps}) = {fee_and_royalty_total} exceeds BPS_DENOMINATOR ({BPS_DENOMINATOR})"
        );
    }

    if contributors.is_empty() || contributors.len() > MAX_CONTRIBUTORS {
        bail!(
            "invalid contributor count {} (must be in 1..={MAX_CONTRIBUTORS})",
            contributors.len()
        );
    }

    let mut seen = BTreeSet::new();
    let mut normalized = Vec::with_capacity(contributors.len());
    let mut contrib_bps: u32 = 0;

    for (idx, c) in contributors.iter().enumerate() {
        let acct = validate_evm_address(&c.account)
            .with_context(|| format!("contributor[{idx}] invalid address"))?;
        if !seen.insert(acct.clone()) {
            bail!("duplicate contributor address '{acct}' at index {idx}");
        }
        if c.share_bps == 0 {
            bail!("contributor[{idx}] ({acct}) has share_bps == 0 (forbidden by Market.sol)");
        }
        contrib_bps += u32::from(c.share_bps);
        normalized.push(ContributorSplit {
            account: acct,
            share_bps: c.share_bps,
        });
    }

    if contrib_bps > u32::from(BPS_DENOMINATOR) {
        bail!(
            "contributor share_bps sum ({contrib_bps}) exceeds BPS_DENOMINATOR ({BPS_DENOMINATOR})"
        );
    }

    let usage_total_bps = contrib_bps + u32::from(node_share_bps) + u32::from(protocol_fee_bps);
    if usage_total_bps > u32::from(BPS_DENOMINATOR) {
        bail!(
            "contributors ({contrib_bps}) + node_share_bps ({node_share_bps}) + protocol_fee_bps ({protocol_fee_bps}) = {usage_total_bps} exceeds BPS_DENOMINATOR ({BPS_DENOMINATOR})"
        );
    }

    let owner_residual_usage_bps = (u32::from(BPS_DENOMINATOR) - usage_total_bps) as u16;
    Ok((normalized, contrib_bps as u16, owner_residual_usage_bps))
}

/// Exact Rust port of `Market.sol::computeAssetId`:
/// `uint256(keccak256(abi.encode(assetKind, contentSha256, parentSha256, namespace, creator)))`.
pub fn compute_market_asset_id(
    asset_kind: MarketAssetKind,
    content_sha256: &str,
    parent_sha256: &str,
    namespace: &str,
    creator: &str,
) -> Result<String> {
    let kind_bytes = asset_kind.keccak256_bytes();
    let content_bytes = decode_hex32(content_sha256)?;
    let parent_bytes = decode_hex32(parent_sha256)?;
    let creator_bytes = decode_evm_address(creator)?;

    // Standard Solidity ABI encoding for (bytes32, bytes32, bytes32, string, address):
    // Head: 5 x 32 bytes (offset to dynamic string is 5 * 32 = 160 = 0xa0).
    let ns_bytes = namespace.as_bytes();
    let padded_ns_len = ns_bytes.len().div_ceil(32) * 32;
    let mut encoded = Vec::with_capacity(160 + 32 + padded_ns_len);

    encoded.extend_from_slice(&kind_bytes);
    encoded.extend_from_slice(&content_bytes);
    encoded.extend_from_slice(&parent_bytes);

    let mut offset_slot = [0u8; 32];
    offset_slot[24..32].copy_from_slice(&160u64.to_be_bytes());
    encoded.extend_from_slice(&offset_slot);

    let mut addr_slot = [0u8; 32];
    addr_slot[12..32].copy_from_slice(&creator_bytes);
    encoded.extend_from_slice(&addr_slot);

    let mut len_slot = [0u8; 32];
    len_slot[24..32].copy_from_slice(&(ns_bytes.len() as u64).to_be_bytes());
    encoded.extend_from_slice(&len_slot);

    encoded.extend_from_slice(ns_bytes);
    encoded.resize(encoded.len() + (padded_ns_len - ns_bytes.len()), 0u8);

    Ok(format!("0x{}", hex_encode(&keccak256(&encoded))))
}

// ---------------------------------------------------------------------------
// MarketRegistrationManifest
// ---------------------------------------------------------------------------

/// Input specification for constructing a validated `MarketRegistrationManifest`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketRegistrationInput {
    pub asset_kind: MarketAssetKind,
    pub creator: String,
    pub content_sha256: String,
    pub parent_sha256: String,
    pub namespace: String,
    pub metadata_uri: String,
    pub price_per_call_wei: u128,
    pub license_price_wei: u128,
    pub sale_price_wei: u128,
    pub node_share_bps: u16,
    pub protocol_fee_bps: u16,
    pub royalty_bps: u16,
    #[serde(default = "default_max_protocol_fee_bps")]
    pub max_protocol_fee_bps: u16,
    pub contributors: Vec<ContributorSplit>,
}

fn default_max_protocol_fee_bps() -> u16 {
    DEFAULT_MAX_PROTOCOL_FEE_BPS
}

/// Content-addressed manifest ready to submit to `Market.sol::registerAsset(...)`
/// and `Market.sol::setContributors(...)` on Hanzo L1 (`chain_id = 36963`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarketRegistrationManifest {
    pub schema_version: String,
    pub chain_id: u64,
    pub rpc_path: String,
    pub asset_kind: MarketAssetKind,
    pub asset_kind_bytes32: String,
    pub creator: String,
    pub content_sha256: String,
    pub parent_sha256: String,
    pub namespace: String,
    pub metadata_uri: String,
    pub price_per_call_wei: u128,
    pub license_price_wei: u128,
    pub sale_price_wei: u128,
    pub node_share_bps: u16,
    pub protocol_fee_bps: u16,
    pub royalty_bps: u16,
    pub max_protocol_fee_bps: u16,
    pub contributors: Vec<ContributorSplit>,
    pub owner_residual_usage_bps: u16,
    pub predicted_asset_id: String,
    pub manifest_digest: String,
}

impl MarketRegistrationManifest {
    /// Validate all `Market.sol` invariants fail-closed and build a sealed manifest.
    pub fn build(input: MarketRegistrationInput) -> Result<Self> {
        let creator = validate_evm_address(&input.creator)?;
        let content_sha256 = normalize_sha256_digest(&input.content_sha256)?;
        if is_zero_digest(&content_sha256) {
            bail!("content_sha256 must be non-zero (Market.sol::ZeroDigest)");
        }

        let parent_sha256 = normalize_sha256_digest(&input.parent_sha256)?;
        if input.asset_kind.requires_nonzero_parent() && is_zero_digest(&parent_sha256) {
            bail!(
                "asset_kind '{}' requires a non-zero parent_sha256 for lineage enforcement",
                input.asset_kind
            );
        }

        let namespace = input.namespace.trim().to_string();
        if namespace.is_empty() {
            bail!("namespace must be non-empty");
        }
        let metadata_uri = input.metadata_uri.trim().to_string();
        if metadata_uri.is_empty() {
            bail!("metadata_uri must be non-empty");
        }

        let (contributors, _contrib_bps, owner_residual_usage_bps) = validate_market_splits(
            &input.contributors,
            input.node_share_bps,
            input.protocol_fee_bps,
            input.royalty_bps,
            input.max_protocol_fee_bps,
        )?;

        let asset_kind_bytes32 = input.asset_kind.keccak256_hex();
        let predicted_asset_id = compute_market_asset_id(
            input.asset_kind,
            &content_sha256,
            &parent_sha256,
            &namespace,
            &creator,
        )?;

        let mut manifest = Self {
            schema_version: PROMOTION_SCHEMA_VERSION.to_string(),
            chain_id: HANZO_L1_CHAIN_ID,
            rpc_path: HANZO_L1_RPC_PATH.to_string(),
            asset_kind: input.asset_kind,
            asset_kind_bytes32,
            creator,
            content_sha256,
            parent_sha256,
            namespace,
            metadata_uri,
            price_per_call_wei: input.price_per_call_wei,
            license_price_wei: input.license_price_wei,
            sale_price_wei: input.sale_price_wei,
            node_share_bps: input.node_share_bps,
            protocol_fee_bps: input.protocol_fee_bps,
            royalty_bps: input.royalty_bps,
            max_protocol_fee_bps: input.max_protocol_fee_bps,
            contributors,
            owner_residual_usage_bps,
            predicted_asset_id,
            manifest_digest: String::new(),
        };
        manifest.manifest_digest = manifest.compute_digest();
        Ok(manifest)
    }

    /// Deterministic SHA-256 digest over all canonical fields of the manifest.
    pub fn compute_digest(&self) -> String {
        let mut h = Sha256::new();
        update_str(&mut h, &self.schema_version);
        h.update(self.chain_id.to_le_bytes());
        update_str(&mut h, &self.rpc_path);
        update_str(&mut h, self.asset_kind.as_str());
        update_str(&mut h, &self.asset_kind_bytes32);
        update_str(&mut h, &self.creator);
        update_str(&mut h, &self.content_sha256);
        update_str(&mut h, &self.parent_sha256);
        update_str(&mut h, &self.namespace);
        update_str(&mut h, &self.metadata_uri);
        h.update(self.price_per_call_wei.to_le_bytes());
        h.update(self.license_price_wei.to_le_bytes());
        h.update(self.sale_price_wei.to_le_bytes());
        h.update(self.node_share_bps.to_le_bytes());
        h.update(self.protocol_fee_bps.to_le_bytes());
        h.update(self.royalty_bps.to_le_bytes());
        h.update(self.max_protocol_fee_bps.to_le_bytes());
        h.update((self.contributors.len() as u64).to_le_bytes());
        for c in &self.contributors {
            update_str(&mut h, &c.account);
            h.update(c.share_bps.to_le_bytes());
        }
        h.update(self.owner_residual_usage_bps.to_le_bytes());
        update_str(&mut h, &self.predicted_asset_id);
        hex_encode(&h.finalize())
    }

    /// Fail-closed integrity & contract invariant verification.
    pub fn verify(&self) -> Result<()> {
        if self.chain_id != HANZO_L1_CHAIN_ID {
            bail!(
                "invalid chain_id {} (expected Hanzo L1 {HANZO_L1_CHAIN_ID})",
                self.chain_id
            );
        }
        if self.asset_kind_bytes32 != self.asset_kind.keccak256_hex() {
            bail!("asset_kind_bytes32 mismatch for '{}'", self.asset_kind);
        }
        let creator = validate_evm_address(&self.creator)?;
        if creator != self.creator {
            bail!("creator address is not canonical lowercase");
        }
        let content = normalize_sha256_digest(&self.content_sha256)?;
        if is_zero_digest(&content) {
            bail!("content_sha256 must be non-zero");
        }
        let parent = normalize_sha256_digest(&self.parent_sha256)?;
        if self.asset_kind.requires_nonzero_parent() && is_zero_digest(&parent) {
            bail!("asset_kind '{}' requires non-zero parent_sha256", self.asset_kind);
        }
        if self.namespace.trim().is_empty() || self.metadata_uri.trim().is_empty() {
            bail!("namespace and metadata_uri must be non-empty");
        }
        let (_, _, residual) = validate_market_splits(
            &self.contributors,
            self.node_share_bps,
            self.protocol_fee_bps,
            self.royalty_bps,
            self.max_protocol_fee_bps,
        )?;
        if residual != self.owner_residual_usage_bps {
            bail!(
                "owner_residual_usage_bps mismatch (recorded {}, expected {residual})",
                self.owner_residual_usage_bps
            );
        }
        let expected_asset_id = compute_market_asset_id(
            self.asset_kind,
            &content,
            &parent,
            &self.namespace,
            &creator,
        )?;
        if expected_asset_id != self.predicted_asset_id {
            bail!(
                "predicted_asset_id mismatch (recorded {}, expected {expected_asset_id})",
                self.predicted_asset_id
            );
        }
        let expected_digest = self.compute_digest();
        if expected_digest != self.manifest_digest {
            bail!(
                "manifest_digest tamper detected (recorded {}, computed {expected_digest})",
                self.manifest_digest
            );
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// ResidentRegistryOverlay (`hanzo-engine` zero-copy hot-swap descriptor)
// ---------------------------------------------------------------------------

/// Zero-copy hot-swap descriptor for `hanzo-engine`'s `ResidentRegistry`
/// (`a0c72a56b` shared-weight multi-SKU switching).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentRegistryOverlay {
    /// Target SKU identifier served by `hanzo-engine`.
    pub sku_id: String,
    /// Pinned shared MoE expert bank SHA-256 digest kept resident across SKU swaps.
    pub base_expert_bank_sha256: String,
    /// Active `.hmem` / nullspace delta / LoRA adapter SHA-256 digest.
    pub overlay_sha256: String,
    /// Atomic rollback pointer to the previous overlay SHA-256 digest.
    pub parent_overlay_sha256: String,
    /// Hard memory admission ceiling in bytes for this overlay.
    pub max_overlay_bytes: u64,
    /// Automatically revert to `parent_overlay_sha256` if canary checks fail.
    pub rollback_on_canary_fail: bool,
    /// UNIX epoch timestamp (seconds) when this overlay was promoted.
    pub promoted_at_unix: u64,
}

impl ResidentRegistryOverlay {
    /// Validate overlay invariants fail-closed and return normalized copy.
    pub fn validated(&self, require_nonzero_parent: bool) -> Result<Self> {
        let sku_id = validate_sku_id(&self.sku_id)?;
        let base_expert_bank_sha256 = normalize_sha256_digest(&self.base_expert_bank_sha256)
            .context("invalid base_expert_bank_sha256")?;
        if is_zero_digest(&base_expert_bank_sha256) {
            bail!("base_expert_bank_sha256 must be non-zero");
        }
        let overlay_sha256 =
            normalize_sha256_digest(&self.overlay_sha256).context("invalid overlay_sha256")?;
        if is_zero_digest(&overlay_sha256) {
            bail!("overlay_sha256 must be non-zero");
        }
        let parent_overlay_sha256 = normalize_sha256_digest(&self.parent_overlay_sha256)
            .context("invalid parent_overlay_sha256")?;
        if require_nonzero_parent && is_zero_digest(&parent_overlay_sha256) {
            bail!("parent_overlay_sha256 must be non-zero for atomic rollback lineage");
        }
        if overlay_sha256 == parent_overlay_sha256 {
            bail!("overlay_sha256 must differ from parent_overlay_sha256 (self-referential lineage)");
        }
        if self.max_overlay_bytes == 0 {
            bail!("max_overlay_bytes must be > 0");
        }
        if self.promoted_at_unix == 0 {
            bail!("promoted_at_unix must be > 0");
        }
        Ok(Self {
            sku_id,
            base_expert_bank_sha256,
            overlay_sha256,
            parent_overlay_sha256,
            max_overlay_bytes: self.max_overlay_bytes,
            rollback_on_canary_fail: self.rollback_on_canary_fail,
            promoted_at_unix: self.promoted_at_unix,
        })
    }

    /// Deterministic content-addressed key suitable for `hanzo-quant::ResidentRegistry`.
    pub fn resident_registry_key(&self) -> String {
        format!(
            "{}:{}:{}",
            self.sku_id, self.base_expert_bank_sha256, self.overlay_sha256
        )
    }

    /// Deterministic SHA-256 digest of this overlay descriptor.
    pub fn overlay_digest(&self) -> String {
        let mut h = Sha256::new();
        update_str(&mut h, &self.sku_id);
        update_str(&mut h, &self.base_expert_bank_sha256);
        update_str(&mut h, &self.overlay_sha256);
        update_str(&mut h, &self.parent_overlay_sha256);
        h.update(self.max_overlay_bytes.to_le_bytes());
        h.update([u8::from(self.rollback_on_canary_fail)]);
        h.update(self.promoted_at_unix.to_le_bytes());
        hex_encode(&h.finalize())
    }
}

// ---------------------------------------------------------------------------
// Mugen / RecursiveSI eval promotion gate proof
// ---------------------------------------------------------------------------

/// Policy thresholds enforced before any artifact may be published or hot-swapped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromotionGatePolicy {
    /// Minimum required pass-rate delta (in percentage points) vs frozen baseline.
    pub min_score_delta_pp: f64,
    /// Maximum permitted two-sided paired McNemar p-value.
    pub max_p_value: f64,
}

impl Default for PromotionGatePolicy {
    fn default() -> Self {
        Self {
            min_score_delta_pp: 0.0,
            max_p_value: 0.05,
        }
    }
}

/// Cryptographically sealed Mugen / `RecursiveSI v1` gate proof required to
/// authorize capability promotion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromotionGateProof {
    pub run_id: String,
    pub mugen_passed: bool,
    pub eval_gate_passed: bool,
    pub artifact_verified: bool,
    pub score_delta_pp: f64,
    pub mcnemar_p_value: f64,
    pub sandbox: SandboxIsolationPolicy,
    /// SHA-256 seal digest linking back to the verified eval / `AntiTamperSeal`.
    pub eval_seal_sha256: String,
}

impl PromotionGateProof {
    /// Build a verified `PromotionGateProof` directly from a sealed `RecursiveSiReport`.
    /// Calls `report.verify_seal()` fail-closed before extracting metrics.
    pub fn from_rsi_report(
        report: &RecursiveSiReport,
        track: RsiTrack,
        arm: AblationArm,
        mugen_passed: bool,
    ) -> Result<Self> {
        report
            .verify_seal()
            .context("cannot construct PromotionGateProof from tampered RecursiveSiReport")?;
        let summary = report
            .summaries
            .iter()
            .find(|s| s.track == track && s.arm == arm)
            .ok_or_else(|| anyhow!("missing summary for track={track} arm={arm}"))?;
        let mcnemar = summary.mcnemar_vs_baseline.as_ref().ok_or_else(|| {
            anyhow!("arm '{arm}' has no paired McNemar comparison vs frozen_baseline")
        })?;
        Ok(Self {
            run_id: report.run_id.clone(),
            mugen_passed,
            eval_gate_passed: !summary.inconclusive
                && mcnemar.delta_pp > 0.0
                && mcnemar.exact_p_value <= 0.05,
            artifact_verified: true,
            score_delta_pp: mcnemar.delta_pp,
            mcnemar_p_value: mcnemar.exact_p_value,
            sandbox: report.sandbox.clone(),
            eval_seal_sha256: report.seal.seal_sha256.clone(),
        })
    }

    /// Fail-closed validation of all Mugen, eval, isolation, and seal checks.
    pub fn validate(&self, policy: &PromotionGatePolicy) -> Result<()> {
        if self.run_id.trim().is_empty() {
            bail!("promotion gate proof requires a non-empty run_id");
        }
        if !self.mugen_passed {
            bail!(
                "promotion rejected fail-closed: candidate '{}' did not pass Mugen gate",
                self.run_id
            );
        }
        if !self.eval_gate_passed {
            bail!(
                "promotion rejected fail-closed: candidate '{}' did not pass eval gate",
                self.run_id
            );
        }
        if !self.artifact_verified {
            bail!(
                "promotion rejected fail-closed: candidate '{}' artifact is unverified",
                self.run_id
            );
        }
        self.sandbox
            .validate()
            .context("promotion rejected fail-closed: invalid sandbox isolation policy")?;

        if !self.score_delta_pp.is_finite() || self.score_delta_pp < policy.min_score_delta_pp {
            bail!(
                "promotion rejected fail-closed: score_delta_pp ({}) < required minimum ({})",
                self.score_delta_pp,
                policy.min_score_delta_pp
            );
        }
        if !self.mcnemar_p_value.is_finite()
            || !(0.0..=1.0).contains(&self.mcnemar_p_value)
            || self.mcnemar_p_value > policy.max_p_value
        {
            bail!(
                "promotion rejected fail-closed: mcnemar_p_value ({}) exceeds max_p_value ({})",
                self.mcnemar_p_value,
                policy.max_p_value
            );
        }
        let seal = normalize_sha256_digest(&self.eval_seal_sha256)
            .context("invalid eval_seal_sha256 in promotion gate proof")?;
        if is_zero_digest(&seal) {
            bail!("promotion rejected fail-closed: eval_seal_sha256 must be non-zero");
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// PromotionBundle, ActiveOverlayState, RollbackReceipt & PromotionPublisher
// ---------------------------------------------------------------------------

/// Input request to atomically publish a promoted RSI capability to both
/// `Market.sol` (manifest) and `hanzo-engine` (`ResidentRegistryOverlay`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromotionRequest {
    pub market: MarketRegistrationInput,
    pub sku_id: String,
    pub base_expert_bank_sha256: String,
    pub max_overlay_bytes: u64,
    pub rollback_on_canary_fail: bool,
    /// Optional explicit promotion timestamp (defaults to current UNIX seconds).
    #[serde(default)]
    pub promoted_at_unix: Option<u64>,
    pub gate: PromotionGateProof,
}

/// Immutable atomic bundle coupling a validated `MarketRegistrationManifest`
/// with its matching `ResidentRegistryOverlay` and verified `PromotionGateProof`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromotionBundle {
    pub schema_version: String,
    pub bundle_digest: String,
    pub manifest: MarketRegistrationManifest,
    pub overlay: ResidentRegistryOverlay,
    pub gate: PromotionGateProof,
    pub receipt_path: PathBuf,
    pub active_manifest_path: PathBuf,
}

impl PromotionBundle {
    /// Deterministic SHA-256 over the coupled manifest, overlay, and gate seal.
    pub fn compute_bundle_digest(
        manifest: &MarketRegistrationManifest,
        overlay: &ResidentRegistryOverlay,
        gate: &PromotionGateProof,
    ) -> String {
        let mut h = Sha256::new();
        update_str(&mut h, PROMOTION_SCHEMA_VERSION);
        update_str(&mut h, &manifest.manifest_digest);
        update_str(&mut h, &overlay.overlay_digest());
        update_str(&mut h, &gate.run_id);
        update_str(&mut h, &gate.eval_seal_sha256.to_ascii_lowercase());
        hex_encode(&h.finalize())
    }

    /// Verify both the inner manifest, overlay-to-manifest lineage binding, and bundle digest.
    pub fn verify(&self, gate_policy: &PromotionGatePolicy) -> Result<()> {
        self.gate.validate(gate_policy)?;
        self.manifest.verify()?;
        let normalized_overlay = self
            .overlay
            .validated(self.manifest.asset_kind.requires_nonzero_parent())?;
        if normalized_overlay != self.overlay {
            bail!("overlay descriptor is not canonical");
        }
        if self.overlay.overlay_sha256 != self.manifest.content_sha256 {
            bail!(
                "overlay_sha256 ({}) does not match manifest content_sha256 ({})",
                self.overlay.overlay_sha256,
                self.manifest.content_sha256
            );
        }
        if self.overlay.parent_overlay_sha256 != self.manifest.parent_sha256 {
            bail!(
                "parent_overlay_sha256 ({}) does not match manifest parent_sha256 ({})",
                self.overlay.parent_overlay_sha256,
                self.manifest.parent_sha256
            );
        }
        let expected = Self::compute_bundle_digest(&self.manifest, &self.overlay, &self.gate);
        if expected != self.bundle_digest {
            bail!(
                "promotion bundle_digest tamper detected (recorded {}, computed {expected})",
                self.bundle_digest
            );
        }
        Ok(())
    }
}

/// Atomic state file watched / reloaded by `hanzo-engine` for a given SKU.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveOverlayState {
    pub schema_version: String,
    pub generation: u64,
    pub last_action: String,
    pub bundle_digest: Option<String>,
    pub manifest_digest: Option<String>,
    pub overlay: ResidentRegistryOverlay,
    pub previous_overlay_sha256: Option<String>,
    pub updated_at_unix: u64,
}

/// Immutable audit receipt persisted on every atomic `rollback()`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RollbackReceipt {
    pub schema_version: String,
    pub rollback_digest: String,
    pub sku_id: String,
    pub generation: u64,
    pub rolled_back_from_sha256: String,
    pub restored_overlay: ResidentRegistryOverlay,
    pub reason: String,
    pub rolled_back_at_unix: u64,
    pub receipt_path: PathBuf,
    pub active_manifest_path: PathBuf,
}

/// Atomic capability publisher & rollback controller bridging promoted RSI
/// outputs to `Market.sol` manifests and `hanzo-engine` `ResidentRegistry` reload state.
#[derive(Debug, Clone)]
pub struct PromotionPublisher {
    store_dir: PathBuf,
    gate_policy: PromotionGatePolicy,
}

impl PromotionPublisher {
    pub fn new(store_dir: impl Into<PathBuf>) -> Self {
        Self {
            store_dir: store_dir.into(),
            gate_policy: PromotionGatePolicy::default(),
        }
    }

    pub fn with_gate_policy(mut self, gate_policy: PromotionGatePolicy) -> Self {
        self.gate_policy = gate_policy;
        self
    }

    pub fn store_dir(&self) -> &Path {
        &self.store_dir
    }

    pub fn gate_policy(&self) -> &PromotionGatePolicy {
        &self.gate_policy
    }

    fn receipts_dir(&self) -> PathBuf {
        self.store_dir.join("receipts")
    }

    fn overlays_dir(&self) -> PathBuf {
        self.store_dir.join("overlays")
    }

    fn sku_dir(&self, sku_id: &str) -> PathBuf {
        self.store_dir.join("skus").join(sku_id)
    }

    pub fn active_manifest_path(&self, sku_id: &str) -> Result<PathBuf> {
        let sku = validate_sku_id(sku_id)?;
        Ok(self.sku_dir(&sku).join("active.json"))
    }

    pub fn previous_manifest_path(&self, sku_id: &str) -> Result<PathBuf> {
        let sku = validate_sku_id(sku_id)?;
        Ok(self.sku_dir(&sku).join("previous.json"))
    }

    /// Validate Mugen/eval gates and `Market.sol` invariants fail-closed,
    /// construct BOTH `MarketRegistrationManifest` and `ResidentRegistryOverlay`
    /// atomically, persist an immutable write-once JSON receipt, and atomically
    /// swap the SKU's `active.json` reload manifest for `hanzo-engine`.
    pub fn publish(&self, request: PromotionRequest) -> Result<PromotionBundle> {
        // 1. Fail-closed Mugen / eval gate & sandbox isolation validation.
        request.gate.validate(&self.gate_policy)?;

        // 2. Build & validate `Market.sol` registration manifest.
        let manifest = MarketRegistrationManifest::build(request.market)?;

        // 3. Build & validate coupled `hanzo-engine` `ResidentRegistryOverlay`.
        let promoted_at_unix = request.promoted_at_unix.unwrap_or_else(unix_now_secs);
        let overlay = ResidentRegistryOverlay {
            sku_id: request.sku_id,
            base_expert_bank_sha256: request.base_expert_bank_sha256,
            overlay_sha256: manifest.content_sha256.clone(),
            parent_overlay_sha256: manifest.parent_sha256.clone(),
            max_overlay_bytes: request.max_overlay_bytes,
            rollback_on_canary_fail: request.rollback_on_canary_fail,
            promoted_at_unix,
        }
        .validated(manifest.asset_kind.requires_nonzero_parent())?;

        // 4. If this SKU already has an active overlay, enforce strict lineage
        //    continuity for chained delta upgrades (`parent_overlay_sha256 == active.overlay_sha256`).
        let existing_active = self.read_active_state_opt(&overlay.sku_id)?;
        if let Some(ref current) = existing_active {
            if current.overlay.base_expert_bank_sha256 != overlay.base_expert_bank_sha256 {
                bail!(
                    "SKU '{}' base_expert_bank_sha256 mismatch (active {}, candidate {})",
                    overlay.sku_id,
                    current.overlay.base_expert_bank_sha256,
                    overlay.base_expert_bank_sha256
                );
            }
            if overlay.parent_overlay_sha256 != current.overlay.overlay_sha256 {
                bail!(
                    "SKU '{}' lineage break: candidate parent_overlay_sha256 ({}) must match currently active overlay_sha256 ({})",
                    overlay.sku_id,
                    overlay.parent_overlay_sha256,
                    current.overlay.overlay_sha256
                );
            }
        }

        // 5. Normalize gate seal digest & compute deterministic bundle digest.
        let mut gate = request.gate;
        gate.eval_seal_sha256 = normalize_sha256_digest(&gate.eval_seal_sha256)?;
        let bundle_digest = PromotionBundle::compute_bundle_digest(&manifest, &overlay, &gate);

        let receipts_dir = self.receipts_dir();
        let overlays_dir = self.overlays_dir();
        let sku_dir = self.sku_dir(&overlay.sku_id);
        std::fs::create_dir_all(&receipts_dir)?;
        std::fs::create_dir_all(&overlays_dir)?;
        std::fs::create_dir_all(&sku_dir)?;

        let receipt_path = receipts_dir.join(format!("{bundle_digest}.json"));
        let active_manifest_path = sku_dir.join("active.json");
        let previous_manifest_path = sku_dir.join("previous.json");
        let overlay_snapshot_path = overlays_dir.join(format!("{}.json", overlay.overlay_sha256));

        let bundle = PromotionBundle {
            schema_version: PROMOTION_SCHEMA_VERSION.to_string(),
            bundle_digest: bundle_digest.clone(),
            manifest: manifest.clone(),
            overlay: overlay.clone(),
            gate,
            receipt_path: receipt_path.clone(),
            active_manifest_path: active_manifest_path.clone(),
        };
        bundle.verify(&self.gate_policy)?;

        // 6. Persist immutable write-once promotion receipt (O_CREAT|O_EXCL + fsync + hard_link).
        let receipt_bytes = serde_json::to_vec_pretty(&bundle)?;
        private::create(&receipt_path, &receipt_bytes).with_context(|| {
            format!(
                "immutable promotion receipt '{}' already exists or could not be created",
                receipt_path.display()
            )
        })?;

        // 7. Persist content-addressed overlay snapshot for O(1) rollback lookup.
        let overlay_bytes = serde_json::to_vec_pretty(&overlay)?;
        private::write(&overlay_snapshot_path, &overlay_bytes)?;

        // 8. Atomically rotate `previous.json` and swap `active.json` for `hanzo-engine`.
        let next_generation = existing_active
            .as_ref()
            .map(|s| s.generation.saturating_add(1))
            .unwrap_or(1);
        let prev_sha = if let Some(ref current) = existing_active {
            let prev_bytes = serde_json::to_vec_pretty(&current.overlay)?;
            private::write(&previous_manifest_path, &prev_bytes)?;
            Some(current.overlay.overlay_sha256.clone())
        } else {
            None
        };

        let active_state = ActiveOverlayState {
            schema_version: PROMOTION_SCHEMA_VERSION.to_string(),
            generation: next_generation,
            last_action: "promote".to_string(),
            bundle_digest: Some(bundle.bundle_digest.clone()),
            manifest_digest: Some(manifest.manifest_digest),
            overlay,
            previous_overlay_sha256: prev_sha,
            updated_at_unix: promoted_at_unix,
        };
        let active_bytes = serde_json::to_vec_pretty(&active_state)?;
        private::write(&active_manifest_path, &active_bytes)?;

        Ok(bundle)
    }

    /// Atomically roll back `sku_id` to its active overlay's `parent_overlay_sha256`.
    ///
    /// Fails closed if `sku_id` has no active state or if the active overlay's
    /// `parent_overlay_sha256` is all-zeros (`bytes32(0)`).
    pub fn rollback(&self, sku_id: &str, reason: &str) -> Result<RollbackReceipt> {
        let sku = validate_sku_id(sku_id)?;
        let reason_trimmed = reason.trim();
        if reason_trimmed.is_empty() {
            bail!("rollback requires a non-empty audit reason");
        }

        let current = self.active_overlay(&sku)?;
        let from_overlay = current.overlay;
        let target_sha = normalize_sha256_digest(&from_overlay.parent_overlay_sha256)?;
        if is_zero_digest(&target_sha) {
            bail!(
                "cannot roll back SKU '{sku}': active overlay {} has zero parent_overlay_sha256",
                from_overlay.overlay_sha256
            );
        }

        let now = unix_now_secs();
        let snapshot_path = self.overlays_dir().join(format!("{target_sha}.json"));
        let restored_overlay = if snapshot_path.is_file() {
            let raw = std::fs::read(&snapshot_path).with_context(|| {
                format!("failed reading overlay snapshot '{}'", snapshot_path.display())
            })?;
            let snap: ResidentRegistryOverlay = serde_json::from_slice(&raw)?;
            if snap.sku_id != sku
                || snap.overlay_sha256 != target_sha
                || snap.base_expert_bank_sha256 != from_overlay.base_expert_bank_sha256
            {
                bail!(
                    "overlay snapshot '{}' failed consistency check for SKU '{sku}'",
                    snapshot_path.display()
                );
            }
            snap.validated(false)?
        } else {
            // Rollback to the pre-promotion genesis/baseline parent overlay.
            ResidentRegistryOverlay {
                sku_id: sku.clone(),
                base_expert_bank_sha256: from_overlay.base_expert_bank_sha256.clone(),
                overlay_sha256: target_sha.clone(),
                parent_overlay_sha256: ZERO_DIGEST_HEX.to_string(),
                max_overlay_bytes: from_overlay.max_overlay_bytes,
                rollback_on_canary_fail: from_overlay.rollback_on_canary_fail,
                promoted_at_unix: now,
            }
            .validated(false)?
        };

        let next_generation = current.generation.saturating_add(1);
        let rollback_digest = {
            let mut h = Sha256::new();
            update_str(&mut h, PROMOTION_SCHEMA_VERSION);
            update_str(&mut h, "rollback");
            update_str(&mut h, &sku);
            h.update(next_generation.to_le_bytes());
            update_str(&mut h, &from_overlay.overlay_sha256);
            update_str(&mut h, &restored_overlay.overlay_sha256);
            update_str(&mut h, reason_trimmed);
            h.update(now.to_le_bytes());
            hex_encode(&h.finalize())
        };

        let receipts_dir = self.receipts_dir();
        let sku_dir = self.sku_dir(&sku);
        std::fs::create_dir_all(&receipts_dir)?;
        std::fs::create_dir_all(&sku_dir)?;

        let receipt_path = receipts_dir.join(format!("rollback-{rollback_digest}.json"));
        let active_manifest_path = sku_dir.join("active.json");
        let previous_manifest_path = sku_dir.join("previous.json");

        let receipt = RollbackReceipt {
            schema_version: PROMOTION_SCHEMA_VERSION.to_string(),
            rollback_digest,
            sku_id: sku.clone(),
            generation: next_generation,
            rolled_back_from_sha256: from_overlay.overlay_sha256.clone(),
            restored_overlay: restored_overlay.clone(),
            reason: reason_trimmed.to_string(),
            rolled_back_at_unix: now,
            receipt_path: receipt_path.clone(),
            active_manifest_path: active_manifest_path.clone(),
        };

        // Persist immutable rollback audit receipt first.
        let receipt_bytes = serde_json::to_vec_pretty(&receipt)?;
        private::create(&receipt_path, &receipt_bytes)?;

        // Rotate `previous.json` and atomically swap `active.json` to restored parent overlay.
        let prev_bytes = serde_json::to_vec_pretty(&from_overlay)?;
        private::write(&previous_manifest_path, &prev_bytes)?;

        let active_state = ActiveOverlayState {
            schema_version: PROMOTION_SCHEMA_VERSION.to_string(),
            generation: next_generation,
            last_action: "rollback".to_string(),
            bundle_digest: None,
            manifest_digest: None,
            overlay: restored_overlay,
            previous_overlay_sha256: Some(from_overlay.overlay_sha256),
            updated_at_unix: now,
        };
        let active_bytes = serde_json::to_vec_pretty(&active_state)?;
        private::write(&active_manifest_path, &active_bytes)?;

        Ok(receipt)
    }

    /// Load the currently active `hanzo-engine` reload state for `sku_id`.
    pub fn active_overlay(&self, sku_id: &str) -> Result<ActiveOverlayState> {
        let sku = validate_sku_id(sku_id)?;
        self.read_active_state_opt(&sku)?
            .ok_or_else(|| anyhow!("no active ResidentRegistryOverlay for SKU '{sku}'"))
    }

    /// Load the prior `ResidentRegistryOverlay` recorded before the latest swap.
    pub fn previous_overlay(&self, sku_id: &str) -> Result<Option<ResidentRegistryOverlay>> {
        let path = self.previous_manifest_path(sku_id)?;
        if !path.is_file() {
            return Ok(None);
        }
        let raw = std::fs::read(&path)?;
        let overlay: ResidentRegistryOverlay = serde_json::from_slice(&raw)?;
        Ok(Some(overlay))
    }

    /// Load and cryptographically verify an immutable promotion receipt by `bundle_digest`.
    pub fn load_receipt(&self, bundle_digest: &str) -> Result<PromotionBundle> {
        let norm = normalize_sha256_digest(bundle_digest)?;
        let path = self.receipts_dir().join(format!("{norm}.json"));
        let raw = std::fs::read(&path)
            .with_context(|| format!("promotion receipt '{}' not found", path.display()))?;
        let bundle: PromotionBundle = serde_json::from_slice(&raw)?;
        if bundle.bundle_digest != norm {
            bail!(
                "receipt filename digest ({norm}) does not match inner bundle_digest ({})",
                bundle.bundle_digest
            );
        }
        bundle.verify(&self.gate_policy)?;
        Ok(bundle)
    }

    fn read_active_state_opt(&self, sku: &str) -> Result<Option<ActiveOverlayState>> {
        let path = self.sku_dir(sku).join("active.json");
        if !path.is_file() {
            return Ok(None);
        }
        let raw = std::fs::read(&path)?;
        let state: ActiveOverlayState = serde_json::from_slice(&raw)?;
        Ok(Some(state))
    }
}

fn update_str(h: &mut Sha256, s: &str) {
    h.update((s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(1)
        .max(1)
}

// ---------------------------------------------------------------------------
// Zero-dependency Ethereum / Solidity Keccak-256 (padding 0x01)
// ---------------------------------------------------------------------------

const KECCAK_RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

const KECCAK_RHO: [u32; 24] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];

const KECCAK_PI: [usize; 24] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

fn keccak_f1600(state: &mut [u64; 25]) {
    for &rc in &KECCAK_RC {
        // Theta
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        for x in 0..5 {
            let t = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                state[x + 5 * y] ^= t;
            }
        }

        // Rho & Pi
        let mut last = state[1];
        for i in 0..24 {
            let j = KECCAK_PI[i];
            let tmp = state[j];
            state[j] = last.rotate_left(KECCAK_RHO[i]);
            last = tmp;
        }

        // Chi
        for y in 0..5 {
            let base = 5 * y;
            let row = [
                state[base],
                state[base + 1],
                state[base + 2],
                state[base + 3],
                state[base + 4],
            ];
            for x in 0..5 {
                state[base + x] = row[x] ^ ((!row[(x + 1) % 5]) & row[(x + 2) % 5]);
            }
        }

        // Iota
        state[0] ^= rc;
    }
}

/// Pure-Rust Ethereum/Solidity Keccak-256 (`0x01` domain padding, rate = 136 bytes).
pub fn keccak256(input: &[u8]) -> [u8; 32] {
    const RATE: usize = 136;
    let mut state = [0u64; 25];

    let (blocks, rem) = input.as_chunks::<RATE>();
    for block in blocks {
        for (i, lane) in block.as_chunks::<8>().0.iter().enumerate() {
            state[i] ^= u64::from_le_bytes(*lane);
        }
        keccak_f1600(&mut state);
    }

    let mut last = [0u8; RATE];
    last[..rem.len()].copy_from_slice(rem);
    last[rem.len()] ^= 0x01;
    last[RATE - 1] ^= 0x80;
    for (i, lane) in last.as_chunks::<8>().0.iter().enumerate() {
        state[i] ^= u64::from_le_bytes(*lane);
    }
    keccak_f1600(&mut state);

    let mut out = [0u8; 32];
    for i in 0..4 {
        out[8 * i..8 * (i + 1)].copy_from_slice(&state[i].to_le_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// Comprehensive unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::embedded::minimal::budget::RunCaps;
    use crate::embedded::minimal::eval::HostContention;
    use crate::rsi::runner::{
        analyze_outcomes, run_recursive_si, GenHarnessExecutor, RsiRunConfig, RsiTask,
    };
    use crate::rsi::spec::ItemOutcome;
    use crate::rsi::split::Split;
    use tempfile::TempDir;

    fn sha_hex(tag: &str) -> String {
        let mut h = Sha256::new();
        h.update(tag.as_bytes());
        hex_encode(&h.finalize())
    }

    fn evm_addr(n: u8) -> String {
        format!("0x{:040x}", u128::from(n) + 0x1000)
    }

    fn valid_gate_proof(run_id: &str) -> PromotionGateProof {
        PromotionGateProof {
            run_id: run_id.to_string(),
            mugen_passed: true,
            eval_gate_passed: true,
            artifact_verified: true,
            score_delta_pp: 8.5,
            mcnemar_p_value: 0.004,
            sandbox: SandboxIsolationPolicy::default(),
            eval_seal_sha256: sha_hex(&format!("seal:{run_id}")),
        }
    }

    fn sample_request(
        kind: MarketAssetKind,
        sku_id: &str,
        content_tag: &str,
        parent_sha256: String,
    ) -> PromotionRequest {
        PromotionRequest {
            market: MarketRegistrationInput {
                asset_kind: kind,
                creator: evm_addr(1),
                content_sha256: sha_hex(content_tag),
                parent_sha256,
                namespace: format!("hanzo.rsi.{}", kind.as_str()),
                metadata_uri: format!("ipfs://bafy/{content_tag}.json"),
                price_per_call_wei: 1_000_000_000_000_000, // 0.001 $AI
                license_price_wei: 50_000_000_000_000_000_000,
                sale_price_wei: 0,
                node_share_bps: 2_000,
                protocol_fee_bps: 500,
                royalty_bps: 1_000,
                max_protocol_fee_bps: DEFAULT_MAX_PROTOCOL_FEE_BPS,
                contributors: vec![
                    ContributorSplit::new(evm_addr(2), 4_000).unwrap(),
                    ContributorSplit::new(evm_addr(3), 1_500).unwrap(),
                ],
            },
            sku_id: sku_id.to_string(),
            base_expert_bank_sha256: sha_hex("zen-moe-shared-expert-bank-v1"),
            max_overlay_bytes: 64 * 1024 * 1024,
            rollback_on_canary_fail: true,
            promoted_at_unix: Some(1_760_000_000),
            gate: valid_gate_proof(&format!("run-{content_tag}")),
        }
    }

    #[test]
    fn keccak256_matches_ethereum_standard_vectors_and_market_kinds() {
        assert_eq!(
            hex_encode(&keccak256(b"")),
            "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
        );
        assert_eq!(
            hex_encode(&keccak256(b"abc")),
            "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45"
        );
        assert_eq!(
            hex_encode(&keccak256(b"Transfer(address,address,uint256)")),
            "ddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
        );

        // Every MarketAssetKind produces a unique non-zero bytes32 kind constant.
        let mut kinds = BTreeSet::new();
        for kind in MarketAssetKind::ALL {
            let hex = kind.keccak256_hex();
            assert!(hex.starts_with("0x") && hex.len() == 66);
            assert_ne!(&hex[2..], ZERO_DIGEST_HEX);
            assert!(kinds.insert(hex));
            assert_eq!(MarketAssetKind::from_str(kind.as_str()).unwrap(), kind);
        }
        assert!(MarketAssetKind::Hmem.requires_nonzero_parent());
        assert!(MarketAssetKind::Expert.requires_nonzero_parent());
        assert!(!MarketAssetKind::Dataset.requires_nonzero_parent());
        assert!(!MarketAssetKind::Skill.requires_nonzero_parent());
        assert!(!MarketAssetKind::Agent.requires_nonzero_parent());
        assert!(!MarketAssetKind::Nft.requires_nonzero_parent());
        assert!(!MarketAssetKind::Compute.requires_nonzero_parent());
    }

    #[test]
    fn publish_valid_hmem_expert_dataset_and_skill_assets() {
        let dir = TempDir::new().unwrap();
        let publisher = PromotionPublisher::new(dir.path());

        // 1. `.hmem` bank (requires non-zero parent_sha256)
        let hmem_req = sample_request(
            MarketAssetKind::Hmem,
            "zen-32b-hmem",
            "hmem-bank-v1",
            sha_hex("hmem-parent-v0"),
        );
        let hmem_bundle = publisher.publish(hmem_req).unwrap();
        assert_eq!(hmem_bundle.manifest.chain_id, HANZO_L1_CHAIN_ID);
        assert_eq!(hmem_bundle.manifest.asset_kind, MarketAssetKind::Hmem);
        assert_eq!(hmem_bundle.manifest.owner_residual_usage_bps, 2_000);
        assert!(hmem_bundle.manifest.verify().is_ok());
        assert!(hmem_bundle.receipt_path.is_file());
        assert!(hmem_bundle.active_manifest_path.is_file());
        let reloaded = publisher.load_receipt(&hmem_bundle.bundle_digest).unwrap();
        assert_eq!(reloaded, hmem_bundle);

        // 2. Specialist `Expert` delta (requires non-zero parent_sha256)
        let expert_req = sample_request(
            MarketAssetKind::Expert,
            "zen-32b-rust-expert",
            "expert-delta-v1",
            sha_hex("expert-base-v0"),
        );
        let expert_bundle = publisher.publish(expert_req).unwrap();
        assert_eq!(expert_bundle.manifest.asset_kind, MarketAssetKind::Expert);
        assert_eq!(
            expert_bundle.overlay.overlay_sha256,
            expert_bundle.manifest.content_sha256
        );
        assert_eq!(
            expert_bundle.overlay.parent_overlay_sha256,
            expert_bundle.manifest.parent_sha256
        );

        // 3. `Dataset` (zero parent allowed for root curated corpus)
        let dataset_req = sample_request(
            MarketAssetKind::Dataset,
            "rsi-code-dataset",
            "dataset-corpus-v1",
            ZERO_DIGEST_HEX.to_string(),
        );
        let dataset_bundle = publisher.publish(dataset_req).unwrap();
        assert_eq!(dataset_bundle.manifest.asset_kind, MarketAssetKind::Dataset);
        assert_eq!(dataset_bundle.manifest.parent_sha256, ZERO_DIGEST_HEX);

        // 4. `Skill` (zero parent allowed for root verified SKILL.md artifact)
        let skill_req = sample_request(
            MarketAssetKind::Skill,
            "hanzoskills-rust-wsp",
            "skill-rust-wsp-v1",
            ZERO_DIGEST_HEX.to_string(),
        );
        let skill_bundle = publisher.publish(skill_req).unwrap();
        assert_eq!(skill_bundle.manifest.asset_kind, MarketAssetKind::Skill);
        assert!(skill_bundle.manifest.predicted_asset_id.starts_with("0x"));
        assert_eq!(skill_bundle.manifest.predicted_asset_id.len(), 66);
    }

    #[test]
    fn fail_closed_rejects_zero_parent_for_hmem_and_expert() {
        let dir = TempDir::new().unwrap();
        let publisher = PromotionPublisher::new(dir.path());

        let zero_hmem = sample_request(
            MarketAssetKind::Hmem,
            "sku-hmem-zero",
            "hmem-orphan",
            ZERO_DIGEST_HEX.to_string(),
        );
        let err = publisher.publish(zero_hmem).unwrap_err().to_string();
        assert!(
            err.contains("parent_sha256"),
            "expected parent_sha256 lineage error, got: {err}"
        );

        let zero_expert = sample_request(
            MarketAssetKind::Expert,
            "sku-expert-zero",
            "expert-orphan",
            ZERO_DIGEST_HEX.to_string(),
        );
        let err = publisher.publish(zero_expert).unwrap_err().to_string();
        assert!(
            err.contains("parent_sha256"),
            "expected parent_sha256 lineage error, got: {err}"
        );

        // Also reject zero content_sha256 for any kind.
        let mut zero_content = sample_request(
            MarketAssetKind::Skill,
            "sku-zero-content",
            "skill-x",
            ZERO_DIGEST_HEX.to_string(),
        );
        zero_content.market.content_sha256 = ZERO_DIGEST_HEX.to_string();
        assert!(publisher.publish(zero_content).is_err());
    }

    #[test]
    fn fail_closed_rejects_contributor_bps_and_address_violations() {
        let dir = TempDir::new().unwrap();
        let publisher = PromotionPublisher::new(dir.path());

        // 0 contributors -> rejected
        let mut no_contribs = sample_request(
            MarketAssetKind::Dataset,
            "sku-c0",
            "c0",
            ZERO_DIGEST_HEX.to_string(),
        );
        no_contribs.market.contributors.clear();
        assert!(publisher.publish(no_contribs).is_err());

        // > 16 contributors (17 > MAX_CONTRIBUTORS) -> rejected
        let mut too_many = sample_request(
            MarketAssetKind::Dataset,
            "sku-c17",
            "c17",
            ZERO_DIGEST_HEX.to_string(),
        );
        too_many.market.contributors = (1u8..=17)
            .map(|i| ContributorSplit {
                account: evm_addr(i + 10),
                share_bps: 100,
            })
            .collect();
        assert!(publisher.publish(too_many).is_err());

        // Exactly 16 contributors summing cleanly within remaining usage bps -> accepted!
        let mut exact_16 = sample_request(
            MarketAssetKind::Dataset,
            "sku-c16",
            "c16",
            ZERO_DIGEST_HEX.to_string(),
        );
        exact_16.market.node_share_bps = 1_000;
        exact_16.market.protocol_fee_bps = 1_000;
        exact_16.market.royalty_bps = 500;
        exact_16.market.contributors = (1u8..=16)
            .map(|i| ContributorSplit {
                account: evm_addr(i + 10),
                share_bps: 500, // 16 * 500 = 8_000 -> total usage = 10_000
            })
            .collect();
        let b16 = publisher.publish(exact_16).unwrap();
        assert_eq!(b16.manifest.owner_residual_usage_bps, 0);

        // Contributor share_bps == 0 -> rejected
        let mut zero_share = sample_request(
            MarketAssetKind::Dataset,
            "sku-zero-share",
            "zs",
            ZERO_DIGEST_HEX.to_string(),
        );
        zero_share.market.contributors = vec![ContributorSplit {
            account: evm_addr(5),
            share_bps: 0,
        }];
        assert!(publisher.publish(zero_share).is_err());

        // Duplicate contributor accounts -> rejected
        let mut dup_acct = sample_request(
            MarketAssetKind::Dataset,
            "sku-dup",
            "dup",
            ZERO_DIGEST_HEX.to_string(),
        );
        dup_acct.market.contributors = vec![
            ContributorSplit {
                account: evm_addr(5),
                share_bps: 1_000,
            },
            ContributorSplit {
                account: evm_addr(5).to_ascii_uppercase().replace("0X", "0x"),
                share_bps: 1_000,
            },
        ];
        assert!(publisher.publish(dup_acct).is_err());

        // Contributor sum + node_share_bps + protocol_fee_bps > 10_000 -> rejected
        let mut usage_overflow = sample_request(
            MarketAssetKind::Dataset,
            "sku-usage-over",
            "uo",
            ZERO_DIGEST_HEX.to_string(),
        );
        usage_overflow.market.node_share_bps = 3_000;
        usage_overflow.market.protocol_fee_bps = 1_000;
        usage_overflow.market.contributors = vec![ContributorSplit {
            account: evm_addr(6),
            share_bps: 6_001,
        }];
        assert!(publisher.publish(usage_overflow).is_err());

        // node_share_bps + protocol_fee_bps + royalty_bps > 10_000 -> rejected
        let mut fee_royalty_overflow = sample_request(
            MarketAssetKind::Dataset,
            "sku-fee-over",
            "fo",
            ZERO_DIGEST_HEX.to_string(),
        );
        fee_royalty_overflow.market.node_share_bps = 5_000;
        fee_royalty_overflow.market.protocol_fee_bps = 1_500;
        fee_royalty_overflow.market.royalty_bps = 3_501;
        fee_royalty_overflow.market.contributors = vec![ContributorSplit {
            account: evm_addr(7),
            share_bps: 100,
        }];
        assert!(publisher.publish(fee_royalty_overflow).is_err());

        // protocol_fee_bps > DEFAULT_MAX_PROTOCOL_FEE_BPS (2000) -> rejected
        let mut proto_cap = sample_request(
            MarketAssetKind::Dataset,
            "sku-proto-cap",
            "pc",
            ZERO_DIGEST_HEX.to_string(),
        );
        proto_cap.market.protocol_fee_bps = 2_001;
        assert!(publisher.publish(proto_cap).is_err());

        // Invalid EVM addresses (missing 0x, wrong length, non-hex, zero address)
        for bad_addr in [
            "1234567890abcdef1234567890abcdef12345678",
            "0x1234",
            "0xzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
            "0x0000000000000000000000000000000000000000",
        ] {
            let mut bad_creator = sample_request(
                MarketAssetKind::Skill,
                "sku-bad-creator",
                "bc",
                ZERO_DIGEST_HEX.to_string(),
            );
            bad_creator.market.creator = bad_addr.to_string();
            assert!(
                publisher.publish(bad_creator).is_err(),
                "expected bad creator '{bad_addr}' to fail"
            );

            let mut bad_contrib = sample_request(
                MarketAssetKind::Skill,
                "sku-bad-contrib",
                "bco",
                ZERO_DIGEST_HEX.to_string(),
            );
            bad_contrib.market.contributors = vec![ContributorSplit {
                account: bad_addr.to_string(),
                share_bps: 1_000,
            }];
            assert!(
                publisher.publish(bad_contrib).is_err(),
                "expected bad contributor '{bad_addr}' to fail"
            );
        }
    }

    #[test]
    fn fail_closed_rejects_unverified_or_unpromoted_artifacts() {
        let dir = TempDir::new().unwrap();
        let publisher = PromotionPublisher::new(dir.path());

        // Mugen failed
        let mut bad_mugen = sample_request(
            MarketAssetKind::Hmem,
            "sku-mugen-fail",
            "mf",
            sha_hex("p0"),
        );
        bad_mugen.gate.mugen_passed = false;
        assert!(publisher.publish(bad_mugen).is_err());

        // Eval gate failed
        let mut bad_eval = sample_request(
            MarketAssetKind::Hmem,
            "sku-eval-fail",
            "ef",
            sha_hex("p0"),
        );
        bad_eval.gate.eval_gate_passed = false;
        assert!(publisher.publish(bad_eval).is_err());

        // Artifact unverified
        let mut unverified = sample_request(
            MarketAssetKind::Hmem,
            "sku-unverified",
            "uv",
            sha_hex("p0"),
        );
        unverified.gate.artifact_verified = false;
        assert!(publisher.publish(unverified).is_err());

        // Insignificant McNemar p-value (> 0.05)
        let mut high_p = sample_request(
            MarketAssetKind::Hmem,
            "sku-high-p",
            "hp",
            sha_hex("p0"),
        );
        high_p.gate.mcnemar_p_value = 0.25;
        assert!(publisher.publish(high_p).is_err());

        // Negative delta
        let mut neg_delta = sample_request(
            MarketAssetKind::Hmem,
            "sku-neg",
            "nd",
            sha_hex("p0"),
        );
        neg_delta.gate.score_delta_pp = -1.2;
        assert!(publisher.publish(neg_delta).is_err());

        // Forbidden sandbox runtime (docker)
        let mut bad_sandbox = sample_request(
            MarketAssetKind::Hmem,
            "sku-docker",
            "dk",
            sha_hex("p0"),
        );
        bad_sandbox.gate.sandbox.runtime = "docker".to_string();
        assert!(publisher.publish(bad_sandbox).is_err());

        // Zero eval_seal_sha256
        let mut zero_seal = sample_request(
            MarketAssetKind::Hmem,
            "sku-zero-seal",
            "zs",
            sha_hex("p0"),
        );
        zero_seal.gate.eval_seal_sha256 = ZERO_DIGEST_HEX.to_string();
        assert!(publisher.publish(zero_seal).is_err());

        // Ensure zero state leaked to disk on rejected promotions
        assert!(!dir.path().join("receipts").exists());
        assert!(!dir.path().join("skus").exists());
    }

    #[test]
    fn atomic_publish_hot_swap_and_multi_step_rollback() {
        let dir = TempDir::new().unwrap();
        let publisher = PromotionPublisher::new(dir.path());
        let sku = "zen-coder-32b";
        let base_p0 = sha_hex("overlay-genesis-p0");

        // Promote v1 with parent = P0
        let v1_req = sample_request(MarketAssetKind::Hmem, sku, "overlay-v1", base_p0.clone());
        let v1 = publisher.publish(v1_req).unwrap();

        let active1 = publisher.active_overlay(sku).unwrap();
        assert_eq!(active1.generation, 1);
        assert_eq!(active1.last_action, "promote");
        assert_eq!(active1.overlay, v1.overlay);
        assert!(publisher.previous_overlay(sku).unwrap().is_none());

        // Attempting to publish v2 with a broken parent (not pointing to active v1) MUST fail closed!
        let broken_v2 = sample_request(
            MarketAssetKind::Hmem,
            sku,
            "overlay-v2-broken",
            sha_hex("unrelated-parent"),
        );
        assert!(publisher.publish(broken_v2).is_err());
        assert_eq!(publisher.active_overlay(sku).unwrap().overlay, v1.overlay);

        // Promote v2 chaining cleanly off v1.overlay.overlay_sha256
        let mut v2_req = sample_request(
            MarketAssetKind::Hmem,
            sku,
            "overlay-v2",
            v1.overlay.overlay_sha256.clone(),
        );
        v2_req.promoted_at_unix = Some(1_760_000_600);
        let v2 = publisher.publish(v2_req).unwrap();

        let active2 = publisher.active_overlay(sku).unwrap();
        assert_eq!(active2.generation, 2);
        assert_eq!(active2.overlay, v2.overlay);
        assert_eq!(
            active2.previous_overlay_sha256.as_deref(),
            Some(v1.overlay.overlay_sha256.as_str())
        );
        assert_eq!(publisher.previous_overlay(sku).unwrap(), Some(v1.overlay.clone()));

        // Atomic rollback #1: v2 -> v1 (exact prior snapshot restored)
        let rb1 = publisher
            .rollback(sku, "canary p99 latency exceeded SLA")
            .unwrap();
        assert_eq!(rb1.generation, 3);
        assert_eq!(rb1.rolled_back_from_sha256, v2.overlay.overlay_sha256);
        assert_eq!(rb1.restored_overlay, v1.overlay);
        assert!(rb1.receipt_path.is_file());

        let active3 = publisher.active_overlay(sku).unwrap();
        assert_eq!(active3.generation, 3);
        assert_eq!(active3.last_action, "rollback");
        assert_eq!(active3.overlay, v1.overlay);
        assert_eq!(publisher.previous_overlay(sku).unwrap(), Some(v2.overlay.clone()));

        // Atomic rollback #2: v1 -> genesis baseline P0
        let rb2 = publisher
            .rollback(sku, "revert to pre-promotion baseline P0")
            .unwrap();
        assert_eq!(rb2.generation, 4);
        assert_eq!(rb2.rolled_back_from_sha256, v1.overlay.overlay_sha256);
        assert_eq!(rb2.restored_overlay.overlay_sha256, base_p0);
        assert_eq!(rb2.restored_overlay.parent_overlay_sha256, ZERO_DIGEST_HEX);

        let active4 = publisher.active_overlay(sku).unwrap();
        assert_eq!(active4.overlay.overlay_sha256, base_p0);

        // Atomic rollback #3: P0 has zero parent -> MUST fail closed!
        assert!(publisher.rollback(sku, "cannot pass genesis").is_err());

        // Tampering with an immutable receipt on disk MUST be caught by `load_receipt`.
        let mut tampered: PromotionBundle =
            serde_json::from_slice(&std::fs::read(&v1.receipt_path).unwrap()).unwrap();
        tampered.manifest.price_per_call_wei += 1;
        std::fs::write(&v1.receipt_path, serde_json::to_vec_pretty(&tampered).unwrap()).unwrap();
        assert!(publisher.load_receipt(&v1.bundle_digest).is_err());
    }

    #[test]
    fn bridges_sealed_recursive_si_report_into_promotion_publisher() {
        let cfg = RsiRunConfig {
            run_id: "rsi-bridge-3-e2e".into(),
            model_id: "zen-coder-32b".into(),
            checkpoint_sha256: sha_hex("ckpt-base"),
            harness_sha256: sha_hex("harness-v1"),
            tracks: vec![RsiTrack::RsiCode],
            arms: vec![AblationArm::FrozenBaseline, AblationArm::NeuralEdit],
            sandbox: SandboxIsolationPolicy::default(),
            max_steps: None,
            caps: RunCaps::default(),
            inference_policy: None,
        };

        // 24 items (>= MIN_PAIRED_ITEMS): baseline passes 4, neural_edit passes 24
        // (0 regressions, +20 wins => delta = +83.3 pp, exact p = 2^-19 < 0.00001)
        let mut outcomes = Vec::new();
        for i in 0..24 {
            let item_id = format!("code-{i:02}");
            outcomes.push(ItemOutcome {
                item_id: item_id.clone(),
                track: RsiTrack::RsiCode,
                arm: AblationArm::FrozenBaseline,
                split: Split::Report,
                passed: i < 4,
                infra_error: None,
                model_calls: 1,
                request_ids: vec![format!("req-base-{i:02}")],
                usd_cost_micros: Some(10_000),
                watt_hours_micros: Some(500_000),
                tokens: Some(128),
                engine_build: "1.7.110@abcdef0".into(),
                host_contention: HostContention {
                    invalidated: false,
                    detail: "idle".into(),
                },
                trainable: false,
            });
            outcomes.push(ItemOutcome {
                item_id,
                track: RsiTrack::RsiCode,
                arm: AblationArm::NeuralEdit,
                split: Split::Report,
                passed: true,
                infra_error: None,
                model_calls: 1,
                request_ids: vec![format!("req-edit-{i:02}")],
                usd_cost_micros: Some(12_000),
                watt_hours_micros: Some(600_000),
                tokens: Some(128),
                engine_build: "1.7.110@abcdef0".into(),
                host_contention: HostContention {
                    invalidated: false,
                    detail: "idle".into(),
                },
                trainable: false,
            });
        }
        let mut report = analyze_outcomes(&cfg, outcomes).unwrap();
        let gate = PromotionGateProof::from_rsi_report(
            &report,
            RsiTrack::RsiCode,
            AblationArm::NeuralEdit,
            true,
        )
        .unwrap();
        assert!(gate.eval_gate_passed);
        assert!(gate.score_delta_pp > 80.0);
        assert!(gate.mcnemar_p_value < 0.01);

        let dir = TempDir::new().unwrap();
        let publisher = PromotionPublisher::new(dir.path());
        let mut req = sample_request(
            MarketAssetKind::Expert,
            "zen-coder-32b-code-expert",
            "neural-edit-code-delta-1",
            sha_hex("ckpt-base"),
        );
        req.gate = gate;
        let bundle = publisher.publish(req).unwrap();
        assert_eq!(bundle.gate.eval_seal_sha256, report.seal.seal_sha256);

        // Tamper with the RecursiveSiReport -> from_rsi_report MUST fail closed!
        report.outcomes[0].passed = !report.outcomes[0].passed;
        assert!(PromotionGateProof::from_rsi_report(
            &report,
            RsiTrack::RsiCode,
            AblationArm::NeuralEdit,
            true,
        )
        .is_err());

        // Also ensure end-to-end harness report compiles and seals cleanly.
        let smoke_cfg = RsiRunConfig::full_matrix(
            "smoke-check",
            "zen-32b",
            sha_hex("ckpt"),
            sha_hex("harness"),
        );
        let smoke_tasks: Vec<RsiTask> = smoke_cfg
            .tracks
            .iter()
            .enumerate()
            .map(|(i, &track)| RsiTask {
                item_id: format!("smoke-{i:02}"),
                track,
                family: format!("smoke-fam-{i:02}"),
                prompt: format!("Smoke verify {track}"),
                verifier_cmd: "true".into(),
                split: Split::Report,
                setup_files: BTreeMap::new(),
                verifier_files: Vec::new(),
                grader_files: BTreeMap::new(),
                sealed: true,
            })
            .collect();
        let smoke_exec = GenHarnessExecutor::new(|_cfg, task, arm| {
            Ok(ItemOutcome {
                item_id: task.item_id.clone(),
                track: task.track,
                arm,
                split: task.split,
                passed: true,
                infra_error: None,
                model_calls: 1,
                request_ids: vec![format!("req-{}-{}", task.item_id, arm.as_str())],
                usd_cost_micros: Some(1_000),
                watt_hours_micros: Some(50_000),
                tokens: Some(64),
                engine_build: "1.7.110@abcdef0".into(),
                host_contention: HostContention {
                    invalidated: false,
                    detail: "idle".into(),
                },
                trainable: false,
            })
        });
        let smoke_report = run_recursive_si(&smoke_cfg, &smoke_tasks, &smoke_exec).unwrap();
        assert!(smoke_report.verify_seal().is_ok());
    }

    #[test]
    fn fail_closed_rejects_invalid_overlays_path_traversal_and_duplicate_receipts() {
        let dir = TempDir::new().unwrap();
        let publisher = PromotionPublisher::new(dir.path());

        // Path traversal / unsafe sku_id rejected
        for bad_sku in ["", "../escape", "a/b", ".hidden", "bad sku"] {
            let req = sample_request(
                MarketAssetKind::Skill,
                bad_sku,
                "skill-sku-check",
                ZERO_DIGEST_HEX.to_string(),
            );
            assert!(
                publisher.publish(req).is_err(),
                "expected bad sku_id '{bad_sku}' to fail"
            );
        }

        // max_overlay_bytes == 0 rejected
        let mut zero_bytes = sample_request(
            MarketAssetKind::Hmem,
            "sku-zb",
            "zb",
            sha_hex("p0"),
        );
        zero_bytes.max_overlay_bytes = 0;
        assert!(publisher.publish(zero_bytes).is_err());

        // Zero base_expert_bank_sha256 rejected
        let mut zero_bank = sample_request(
            MarketAssetKind::Hmem,
            "sku-zbank",
            "zbank",
            sha_hex("p0"),
        );
        zero_bank.base_expert_bank_sha256 = ZERO_DIGEST_HEX.to_string();
        assert!(publisher.publish(zero_bank).is_err());

        // Self-referential lineage (content_sha256 == parent_sha256) rejected
        let mut self_ref = sample_request(
            MarketAssetKind::Hmem,
            "sku-selfref",
            "same-digest",
            sha_hex("same-digest"),
        );
        self_ref.market.content_sha256 = sha_hex("same-digest");
        assert!(publisher.publish(self_ref).is_err());

        // Publish valid v1 on sku-dup-check; re-publishing identical immutable receipt MUST fail closed
        let req1 = sample_request(
            MarketAssetKind::Agent,
            "sku-dup-check",
            "agent-v1",
            ZERO_DIGEST_HEX.to_string(),
        );
        let b1 = publisher.publish(req1.clone()).unwrap();
        assert!(publisher.publish(req1).is_err());

        // Switching base_expert_bank_sha256 mid-SKU MUST fail closed
        let mut bank_mismatch = sample_request(
            MarketAssetKind::Agent,
            "sku-dup-check",
            "agent-v2",
            b1.overlay.overlay_sha256.clone(),
        );
        bank_mismatch.base_expert_bank_sha256 = sha_hex("different-base-expert-bank");
        assert!(publisher.publish(bank_mismatch).is_err());

        // Manifest tamper detection catches chain_id / digest / predicted_asset_id mutation
        let mut tampered_manifest = b1.manifest.clone();
        tampered_manifest.chain_id = 1;
        assert!(tampered_manifest.verify().is_err());

        let mut tampered_id = b1.manifest.clone();
        tampered_id.predicted_asset_id = format!("0x{}", sha_hex("forged-asset-id"));
        assert!(tampered_id.verify().is_err());
    }
}
