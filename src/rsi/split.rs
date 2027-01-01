//! The selection / report split: what a loop may choose on, and what it may report.
//!
//! Anything that picks, accepts, ranks or rolls back a candidate (an edit, an
//! arm, a harness variant) looks only at the `Select` side. Every number put in
//! a report comes from the `Report` side. The two sides share no item id, no family
//! and no prompt, so a score that is reported was never chosen on. A prompt is compared
//! as [`normalise`] reads it (case, spacing and every number folded away), exactly and
//! by word-trigram overlap, so a numeric twin or a light rewording is the same prompt.
//!
//! `spec/fixtures/split.json` is the contract the Python mirror also meets.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::wsp::math::hex_encode;

/// Canonical private sealed `Report` share: 65% (650 per mille), leaving 35% public `Select`.
pub const CANONICAL_PRIVATE_REPORT_PER_MILLE: u32 = 650;
/// Lower bound of the canonical private held-out split window: 60% (600 per mille).
pub const MIN_PRIVATE_REPORT_PER_MILLE: u32 = 600;
/// Upper bound of the canonical private held-out split window: 70% (700 per mille).
pub const MAX_PRIVATE_REPORT_PER_MILLE: u32 = 700;
/// Lower bound of the realized private held-out share (items and families): 55%.
pub const MIN_REALIZED_PRIVATE_SHARE_PCT: u32 = 55;
/// Upper bound of the realized private held-out share (items and families): 75%.
pub const MAX_REALIZED_PRIVATE_SHARE_PCT: u32 = 75;
/// Schema identifier for one-way sealed index contamination fingerprint manifests.
pub const SEALED_FINGERPRINT_SCHEMA: &str = "hanzo-sealed-index-fingerprints/v1";
/// SHA-256 hex digest of an empty byte string (`normalise` of an empty/whitespace prompt).
const EMPTY_PROMPT_SHA256: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

/// Which side of the split an item is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    /// Chosen on: candidates are picked, accepted and rolled back by these items.
    Select,
    /// Reported on: scores and statistics come from these items alone.
    #[default]
    Report,
}

impl Split {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Select => "select",
            Self::Report => "report",
        }
    }
}

/// The side `item_id` falls on for `seed`: `report_per_mille` of a thousand
/// buckets go to `Report`. The bucket is the first eight bytes (little endian)
/// of SHA-256 over `seed` (u64 LE), the id's byte length (u64 LE) and the id,
/// taken modulo 1000, so the same item lands on the same side in every language.
pub fn assign(item_id: &str, seed: u64, report_per_mille: u32) -> Split {
    let mut h = Sha256::new();
    h.update(seed.to_le_bytes());
    h.update((item_id.len() as u64).to_le_bytes());
    h.update(item_id.as_bytes());
    let digest = h.finalize();
    let bucket = u64::from_le_bytes(digest[..8].try_into().expect("8 bytes")) % 1000;
    if bucket < u64::from(report_per_mille) {
        Split::Report
    } else {
        Split::Select
    }
}

/// Family-clustered deterministic split assignment: hashes `family_id` with the
/// exact same cross-language SHA-256 bucketing as [`assign`] so every item in a
/// family lands on the same side with zero intra-family leakage.
pub fn assign_family(family_id: &str, seed: u64, report_per_mille: u32) -> Split {
    assign(family_id, seed, report_per_mille)
}

/// Deterministic uniform 256-bit sort key for ordering families within a stratum:
/// `SHA-256(seed_le || 0x00 || family_id)`. Callers tie-break on `family_id`.
fn family_sort_key(seed: u64, family_id: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(seed.to_le_bytes());
    h.update([0u8]);
    h.update(family_id.as_bytes());
    h.finalize().into()
}

/// Lowercase 64-hex SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex_encode(&Sha256::digest(bytes))
}

/// Validate that `report_per_mille` falls within the canonical 60–70% private
/// held-out window (`MIN_PRIVATE_REPORT_PER_MILLE..=MAX_PRIVATE_REPORT_PER_MILLE`).
pub fn validate_report_per_mille(report_per_mille: u32) -> Result<(), Refused> {
    if !(MIN_PRIVATE_REPORT_PER_MILLE..=MAX_PRIVATE_REPORT_PER_MILLE).contains(&report_per_mille) {
        return Err(Refused::ReportPerMilleOutOfBounds {
            report_per_mille,
            min: MIN_PRIVATE_REPORT_PER_MILLE,
            max: MAX_PRIVATE_REPORT_PER_MILLE,
        });
    }
    Ok(())
}

/// A prompt with its case (ASCII), its spacing and its numbers folded away: ASCII upper case
/// lowered, every maximal run of ASCII digits replaced by `#`, whitespace collapsed to one space.
pub fn normalise(prompt: &str) -> String {
    let mut out = String::with_capacity(prompt.len());
    let mut in_digits = false;
    for c in prompt.chars() {
        if c.is_ascii_digit() {
            if !in_digits {
                out.push('#');
            }
            in_digits = true;
        } else {
            in_digits = false;
            out.push(c.to_ascii_lowercase());
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The word trigrams of a normalised prompt; a prompt of fewer than three words is its own one gram.
fn grams(normalised: &str) -> BTreeSet<String> {
    let words: Vec<&str> = normalised.split(' ').filter(|w| !w.is_empty()).collect();
    if words.len() < 3 {
        return BTreeSet::from([normalised.to_string()]);
    }
    words.windows(3).map(|w| w.join(" ")).collect()
}

/// An item as the split sees it: its id, its family, the SHA-256 of its normalised prompt and its trigrams.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub id: String,
    pub family: String,
    pub digest: String,
    pub grams: BTreeSet<String>,
}

impl Entry {
    pub fn new(id: impl Into<String>, family: impl Into<String>, prompt: &str) -> Self {
        let normalised = normalise(prompt);
        Self {
            id: id.into(),
            family: family.into(),
            digest: hex_encode(&Sha256::digest(normalised.as_bytes())),
            grams: grams(&normalised),
        }
    }

    /// Whether two prompts share at least 80% of their trigrams (Jaccard, compared in integers).
    fn near(&self, other: &Entry) -> bool {
        let inter = self.grams.intersection(&other.grams).count();
        let union = self.grams.len() + other.grams.len() - inter;
        union > 0 && inter * 10 >= union * 8
    }

    /// True if the prompt normalized to the empty string (empty or whitespace-only).
    pub fn has_empty_prompt(&self) -> bool {
        self.digest == EMPTY_PROMPT_SHA256 || self.grams.iter().all(|g| g.is_empty())
    }
}

/// Validate that a realized private share (`private_count / total_count`) lies within
/// `MIN_REALIZED_PRIVATE_SHARE_PCT..=MAX_REALIZED_PRIVATE_SHARE_PCT` (`55%..=75%`) using
/// exact integer arithmetic.
fn validate_realized_share(
    axis: &'static str,
    private_count: usize,
    total_count: usize,
) -> Result<(), Refused> {
    let lhs = (private_count as u128) * 100;
    let min = (total_count as u128) * u128::from(MIN_REALIZED_PRIVATE_SHARE_PCT);
    let max = (total_count as u128) * u128::from(MAX_REALIZED_PRIVATE_SHARE_PCT);
    if total_count == 0 || lhs < min || lhs > max {
        return Err(Refused::RealizedShareOutOfBounds {
            axis,
            private_count,
            total_count,
            min_pct: MIN_REALIZED_PRIVATE_SHARE_PCT,
            max_pct: MAX_REALIZED_PRIVATE_SHARE_PCT,
        });
    }
    Ok(())
}

/// Why a split is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refused {
    EmptyReport,
    EmptySelect,
    MissingId,
    EmptyPrompt(String),
    MissingFamily(String),
    DuplicateId(String),
    SharedId(String),
    SharedFamily(String),
    SharedDigest(String),
    SharedNearDuplicate(String),
    FamilyCrossesStrata {
        family: String,
        first_stratum: String,
        second_stratum: String,
    },
    MixedStratification {
        item_id: String,
    },
    ReportPerMilleOutOfBounds {
        report_per_mille: u32,
        min: u32,
        max: u32,
    },
    RealizedShareOutOfBounds {
        axis: &'static str,
        private_count: usize,
        total_count: usize,
        min_pct: u32,
        max_pct: u32,
    },
}

impl Refused {
    /// The stable code the fixtures name.
    pub fn code(&self) -> &'static str {
        match self {
            Self::EmptyReport => "empty_report",
            Self::EmptySelect => "empty_select",
            Self::MissingId => "missing_id",
            Self::EmptyPrompt(_) => "empty_prompt",
            Self::MissingFamily(_) => "missing_family",
            Self::DuplicateId(_) => "duplicate_id",
            Self::SharedId(_) => "shared_id",
            Self::SharedFamily(_) => "shared_family",
            Self::SharedDigest(_) => "shared_digest",
            Self::SharedNearDuplicate(_) => "shared_near_duplicate",
            Self::FamilyCrossesStrata { .. } => "family_crosses_strata",
            Self::MixedStratification { .. } => "mixed_stratification",
            Self::ReportPerMilleOutOfBounds { .. } => "report_per_mille_out_of_bounds",
            Self::RealizedShareOutOfBounds { .. } => "realized_share_out_of_bounds",
        }
    }
}

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyReport => f.write_str("split refused: the report side is empty"),
            Self::EmptySelect => f.write_str("split refused: the select side is empty"),
            Self::MissingId => f.write_str("split refused: item has an empty or whitespace-only item_id"),
            Self::EmptyPrompt(id) => write!(f, "split refused: item `{id}` has an empty or whitespace-only prompt"),
            Self::MissingFamily(id) => write!(f, "split refused: item `{id}` names no family, so twins cannot be told apart"),
            Self::DuplicateId(id) => write!(f, "split refused: item `{id}` appears more than once"),
            Self::SharedFamily(id) => write!(f, "split refused: item `{id}` is in a family that has items on the select side"),
            Self::SharedId(id) => write!(f, "split refused: item `{id}` is on both the select and the report side"),
            Self::SharedDigest(id) => write!(f, "split refused: item `{id}` repeats a select-side prompt on the report side"),
            Self::SharedNearDuplicate(id) => write!(f, "split refused: item `{id}` is a near duplicate of a select-side prompt"),
            Self::FamilyCrossesStrata {
                family,
                first_stratum,
                second_stratum,
            } => write!(
                f,
                "split refused: family `{family}` appears in multiple strata (`{first_stratum}` and `{second_stratum}`)"
            ),
            Self::MixedStratification { item_id } => write!(
                f,
                "split refused: mixed stratified and unstratified items (item `{item_id}` has no stratum while other items specify strata)"
            ),
            Self::ReportPerMilleOutOfBounds {
                report_per_mille,
                min,
                max,
            } => write!(
                f,
                "split refused: report_per_mille={report_per_mille} is outside allowed canonical bounds {min}..={max}"
            ),
            Self::RealizedShareOutOfBounds {
                axis,
                private_count,
                total_count,
                min_pct,
                max_pct,
            } => {
                let pct = if *total_count == 0 {
                    0.0
                } else {
                    (*private_count as f64 * 100.0) / (*total_count as f64)
                };
                write!(
                    f,
                    "split refused: realized private {axis} share {pct:.2}% ({private_count}/{total_count}) is outside allowed bounds {min_pct}%..={max_pct}%"
                )
            }
        }
    }
}

impl std::error::Error for Refused {}

/// Refuse a split whose report side is empty, that has an item with no family, or
/// whose report side shares an id, a family or a prompt with the select side.
pub fn ensure_disjoint(select: &[Entry], report: &[Entry]) -> Result<(), Refused> {
    if report.is_empty() {
        return Err(Refused::EmptyReport);
    }
    if let Some(e) = select.iter().chain(report).find(|e| e.family.trim().is_empty()) {
        return Err(Refused::MissingFamily(e.id.trim().to_string()));
    }
    for r in report {
        let r_id = r.id.trim();
        let r_family = r.family.trim();
        if select.iter().any(|s| s.id.trim() == r_id) {
            return Err(Refused::SharedId(r_id.to_string()));
        }
        if select.iter().any(|s| s.family.trim() == r_family) {
            return Err(Refused::SharedFamily(r_id.to_string()));
        }
        if select.iter().any(|s| s.digest == r.digest) {
            return Err(Refused::SharedDigest(r_id.to_string()));
        }
        if select.iter().any(|s| s.near(r)) {
            return Err(Refused::SharedNearDuplicate(r_id.to_string()));
        }
    }
    Ok(())
}

/// Per-stratum aggregate split counts (counts only — never raw prompts or IDs).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StratumSplitCounts {
    pub total_items: usize,
    pub public_select_items: usize,
    pub private_report_items: usize,
    pub total_families: usize,
    pub public_select_families: usize,
    pub private_report_families: usize,
}

/// Result of family-clustered partitioning into public `Select` (~35%) and private sealed `Report` (~65%).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitPartition<T> {
    pub public_select: Vec<T>,
    pub private_report: Vec<T>,
    pub select_entries: Vec<Entry>,
    pub report_entries: Vec<Entry>,
    pub total_families: usize,
    pub public_select_families: usize,
    pub private_report_families: usize,
    pub strata: BTreeMap<String, StratumSplitCounts>,
}

/// Deterministically partition `items` by `family_id` into public `Select` and private
/// sealed `Report` sides.
///
/// Enforces fail-closed:
/// - `report_per_mille` within `600..=700`
/// - Every item has a non-empty family and unique `item_id`
/// - Every family stays strictly on one side (`assign_family`)
/// - Both `Select` and `Report` sides are non-empty
/// - Full disjointness (`ensure_disjoint`: zero shared IDs, families, prompt digests, or near duplicates)
pub fn partition_items<T, F>(
    items: Vec<T>,
    seed: u64,
    report_per_mille: u32,
    mut to_entry: F,
) -> Result<SplitPartition<T>, Refused>
where
    F: FnMut(&T) -> Entry,
{
    partition_items_stratified(items, seed, report_per_mille, |item| (to_entry(item), None))
}

/// Deterministically partition `items` by `family_id` into public `Select` and private
/// sealed `Report` sides, stratified by an optional domain/track/category label.
///
/// When at least two distinct non-empty strata are present, each stratum is partitioned
/// independently in sorted stratum order:
/// - Any `family_id` appearing in two different strata (or mixing stratified and
///   unstratified items) is refused fail-closed with [`Refused::FamilyCrossesStrata`].
/// - Within a stratum with `n >= 2` families, families are sorted deterministically by
///   `(SHA-256(seed_le || "\0" || family_id), family_id)` and the first
///   `k = round(n * report_per_mille / 1000).clamp(1, n - 1)` families go to
///   [`Split::Report`], guaranteeing at least one family in both `public_select` and
///   `private_report` for every multi-family stratum.
/// - Within a stratum with `n == 1` family, assignment falls back to [`assign_family`].
///
/// When fewer than two distinct non-empty strata are present, assignment falls back to
/// unstratified [`assign_family`] for backwards compatibility.
pub fn partition_items_stratified<T, F>(
    items: Vec<T>,
    seed: u64,
    report_per_mille: u32,
    mut to_entry_and_stratum: F,
) -> Result<SplitPartition<T>, Refused>
where
    F: FnMut(&T) -> (Entry, Option<String>),
{
    validate_report_per_mille(report_per_mille)?;

    let total_items = items.len();
    let mut seen_ids = BTreeSet::new();
    let mut family_to_stratum: BTreeMap<String, Option<String>> = BTreeMap::new();
    let mut stratum_families: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut saw_stratified = false;
    let mut first_unstratified_id: Option<String> = None;
    let mut staged: Vec<(T, Entry, Option<String>)> = Vec::with_capacity(total_items);

    for item in items {
        let (mut entry, raw_stratum) = to_entry_and_stratum(&item);
        let trimmed_id = entry.id.trim();
        if trimmed_id.is_empty() {
            return Err(Refused::MissingId);
        }
        if trimmed_id.len() != entry.id.len() {
            entry.id = trimmed_id.to_string();
        }
        let trimmed_family = entry.family.trim();
        if trimmed_family.is_empty() {
            return Err(Refused::MissingFamily(entry.id));
        }
        if trimmed_family.len() != entry.family.len() {
            entry.family = trimmed_family.to_string();
        }
        if entry.has_empty_prompt() {
            return Err(Refused::EmptyPrompt(entry.id));
        }
        if !seen_ids.insert(entry.id.clone()) {
            return Err(Refused::DuplicateId(entry.id));
        }

        let stratum = raw_stratum.and_then(|s| {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        });

        if stratum.is_some() {
            saw_stratified = true;
        } else if first_unstratified_id.is_none() {
            first_unstratified_id = Some(entry.id.clone());
        }

        if let Some(prev) = family_to_stratum.get(&entry.family) {
            if prev != &stratum {
                return Err(Refused::FamilyCrossesStrata {
                    family: entry.family,
                    first_stratum: prev
                        .clone()
                        .unwrap_or_else(|| "<unstratified>".to_string()),
                    second_stratum: stratum.unwrap_or_else(|| "<unstratified>".to_string()),
                });
            }
        } else {
            if let Some(ref s) = stratum {
                stratum_families
                    .entry(s.clone())
                    .or_default()
                    .insert(entry.family.clone());
            }
            family_to_stratum.insert(entry.family.clone(), stratum.clone());
        }

        staged.push((item, entry, stratum));
    }

    if saw_stratified {
        if let Some(item_id) = first_unstratified_id {
            return Err(Refused::MixedStratification { item_id });
        }
    }

    let mut family_assignment: BTreeMap<String, Split> = BTreeMap::new();
    if stratum_families.len() >= 2 {
        for fams in stratum_families.values() {
            let mut fam_list: Vec<String> = fams.iter().cloned().collect();
            let n = fam_list.len();
            if n == 1 {
                let fam = fam_list.pop().expect("single family");
                let side = assign_family(&fam, seed, report_per_mille);
                family_assignment.insert(fam, side);
            } else {
                fam_list.sort_by(|a, b| {
                    family_sort_key(seed, a)
                        .cmp(&family_sort_key(seed, b))
                        .then_with(|| a.cmp(b))
                });
                let rounded = ((n as u128) * u128::from(report_per_mille) + 500) / 1000;
                let k = (rounded as usize).clamp(1, n - 1);
                for (idx, fam) in fam_list.into_iter().enumerate() {
                    let side = if idx < k {
                        Split::Report
                    } else {
                        Split::Select
                    };
                    family_assignment.insert(fam, side);
                }
            }
        }
    } else {
        for fam in family_to_stratum.keys() {
            family_assignment.insert(fam.clone(), assign_family(fam, seed, report_per_mille));
        }
    }

    let mut public_select = Vec::new();
    let mut private_report = Vec::new();
    let mut select_entries = Vec::new();
    let mut report_entries = Vec::new();
    let mut select_families = BTreeSet::new();
    let mut report_families = BTreeSet::new();
    let mut stratum_select_items: BTreeMap<String, usize> = BTreeMap::new();
    let mut stratum_report_items: BTreeMap<String, usize> = BTreeMap::new();
    let mut stratum_select_fams: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut stratum_report_fams: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    for (item, entry, stratum) in staged {
        match family_assignment[&entry.family] {
            Split::Select => {
                select_families.insert(entry.family.clone());
                if let Some(ref s) = stratum {
                    *stratum_select_items.entry(s.clone()).or_insert(0) += 1;
                    stratum_select_fams
                        .entry(s.clone())
                        .or_default()
                        .insert(entry.family.clone());
                }
                select_entries.push(entry);
                public_select.push(item);
            }
            Split::Report => {
                report_families.insert(entry.family.clone());
                if let Some(ref s) = stratum {
                    *stratum_report_items.entry(s.clone()).or_insert(0) += 1;
                    stratum_report_fams
                        .entry(s.clone())
                        .or_default()
                        .insert(entry.family.clone());
                }
                report_entries.push(entry);
                private_report.push(item);
            }
        }
    }

    ensure_disjoint(&select_entries, &report_entries)?;
    if select_entries.is_empty() {
        return Err(Refused::EmptySelect);
    }

    let public_select_families = select_families.len();
    let private_report_families = report_families.len();
    let total_families = select_families.union(&report_families).count();

    validate_realized_share("items", private_report.len(), total_items)?;
    validate_realized_share("families", private_report_families, total_families)?;

    let mut strata = BTreeMap::new();
    for stratum in stratum_families.keys() {
        let pub_items = stratum_select_items.get(stratum).copied().unwrap_or(0);
        let priv_items = stratum_report_items.get(stratum).copied().unwrap_or(0);
        let pub_fams = stratum_select_fams.get(stratum).map_or(0, BTreeSet::len);
        let priv_fams = stratum_report_fams.get(stratum).map_or(0, BTreeSet::len);
        strata.insert(
            stratum.clone(),
            StratumSplitCounts {
                total_items: pub_items + priv_items,
                public_select_items: pub_items,
                private_report_items: priv_items,
                total_families: pub_fams + priv_fams,
                public_select_families: pub_fams,
                private_report_families: priv_fams,
            },
        );
    }

    debug_assert_eq!(public_select.len() + private_report.len(), total_items);
    debug_assert_eq!(
        public_select_families + private_report_families,
        total_families
    );
    debug_assert!(public_select_families > 0 && private_report_families > 0);
    debug_assert!(
        strata.is_empty()
            || (strata.values().map(|c| c.total_items).sum::<usize>() == total_items
                && strata.values().map(|c| c.total_families).sum::<usize>() == total_families)
    );

    Ok(SplitPartition {
        public_select,
        private_report,
        select_entries,
        report_entries,
        total_families,
        public_select_families,
        private_report_families,
        strata,
    })
}

/// Deterministic content digest over a list of split entries (sorted by `(id, family, digest)`).
pub fn entries_sha256(entries: &[Entry]) -> String {
    let mut sorted: Vec<(&str, &str, &str)> = entries
        .iter()
        .map(|e| (e.id.trim(), e.family.trim(), e.digest.as_str()))
        .collect();
    sorted.sort_unstable();
    let mut h = Sha256::new();
    for (id, family, digest) in sorted {
        for field in [id, family, digest] {
            h.update((field.len() as u64).to_le_bytes());
            h.update(field.as_bytes());
        }
    }
    hex_encode(&h.finalize())
}

/// One-way contamination fingerprint manifest for a 65/35 sealed benchmark split.
///
/// Contains ONLY one-way SHA-256 digests and aggregate counts — NEVER raw private prompts,
/// raw private item IDs, or answers — so the manifest can be safely published and used by
/// contamination scanners without exposing private held-out items.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SealedFingerprintManifest {
    pub schema_version: String,
    pub index_name: String,
    pub split_seed: u64,
    pub report_per_mille: u32,
    pub total_items: usize,
    pub public_select_items: usize,
    pub private_report_items: usize,
    pub private_report_share_pct: f64,
    pub total_families: usize,
    pub public_select_families: usize,
    pub private_report_families: usize,
    pub public_select_sha256: String,
    pub private_report_sha256: String,
    pub private_prompt_sha256s: Vec<String>,
    pub private_trigram_sha256s: Vec<String>,
    pub private_item_ids_sha256: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub strata: BTreeMap<String, StratumSplitCounts>,
}

/// Build a one-way [`SealedFingerprintManifest`] from disjoint `Select` and `Report` entries.
///
/// When serialized artifact bytes (`public_select_bytes`, `private_report_bytes`) are provided,
/// `public_select_sha256` and `private_report_sha256` hash those exact bytes; otherwise they
/// fall back to deterministic [`entries_sha256`] digests.
pub fn build_sealed_fingerprints(
    index_name: impl Into<String>,
    split_seed: u64,
    report_per_mille: u32,
    select_entries: &[Entry],
    report_entries: &[Entry],
    public_select_bytes: Option<&[u8]>,
    private_report_bytes: Option<&[u8]>,
) -> Result<SealedFingerprintManifest, Refused> {
    validate_report_per_mille(report_per_mille)?;
    for entry in select_entries.iter().chain(report_entries.iter()) {
        if entry.id.trim().is_empty() {
            return Err(Refused::MissingId);
        }
        if entry.family.trim().is_empty() {
            return Err(Refused::MissingFamily(entry.id.clone()));
        }
        if entry.has_empty_prompt() {
            return Err(Refused::EmptyPrompt(entry.id.clone()));
        }
    }
    ensure_disjoint(select_entries, report_entries)?;
    if select_entries.is_empty() {
        return Err(Refused::EmptySelect);
    }

    let select_families: BTreeSet<&str> =
        select_entries.iter().map(|e| e.family.trim()).collect();
    let report_families: BTreeSet<&str> =
        report_entries.iter().map(|e| e.family.trim()).collect();
    let public_select_families = select_families.len();
    let private_report_families = report_families.len();
    let total_families = select_families.union(&report_families).count();

    let public_select_items = select_entries.len();
    let private_report_items = report_entries.len();
    let total_items = public_select_items + private_report_items;

    validate_realized_share("items", private_report_items, total_items)?;
    validate_realized_share("families", private_report_families, total_families)?;

    let private_report_share_pct = if total_items == 0 {
        0.0
    } else {
        (private_report_items as f64 * 100.0) / (total_items as f64)
    };

    let public_select_sha256 = public_select_bytes
        .map(sha256_hex)
        .unwrap_or_else(|| entries_sha256(select_entries));
    let private_report_sha256 = private_report_bytes
        .map(sha256_hex)
        .unwrap_or_else(|| entries_sha256(report_entries));

    let mut prompt_hashes = BTreeSet::new();
    let mut trigram_hashes = BTreeSet::new();
    let mut item_id_hashes = BTreeSet::new();

    for entry in report_entries {
        prompt_hashes.insert(entry.digest.clone());
        item_id_hashes.insert(sha256_hex(entry.id.trim().as_bytes()));
        for gram in &entry.grams {
            if gram.split(' ').filter(|w| !w.is_empty()).count() >= 3 {
                trigram_hashes.insert(sha256_hex(gram.as_bytes()));
            }
        }
    }

    Ok(SealedFingerprintManifest {
        schema_version: SEALED_FINGERPRINT_SCHEMA.to_string(),
        index_name: index_name.into(),
        split_seed,
        report_per_mille,
        total_items,
        public_select_items,
        private_report_items,
        private_report_share_pct,
        total_families,
        public_select_families,
        private_report_families,
        public_select_sha256,
        private_report_sha256,
        private_prompt_sha256s: prompt_hashes.into_iter().collect(),
        private_trigram_sha256s: trigram_hashes.into_iter().collect(),
        private_item_ids_sha256: item_id_hashes.into_iter().collect(),
        strata: BTreeMap::new(),
    })
}
