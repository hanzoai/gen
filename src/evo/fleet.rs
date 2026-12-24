//! HIP-0310 §6.1 / §7.1–§7.3 / §8.2 7-Resource Fair Market-Rate Fleet Scheduler,
//! Multi-Timezone Follow-the-Sun UTC Coverage, Strict Private Job Isolation,
//! Fail-Closed `w_PoUI = 0`, and Zero-Dust Daily `AI -> Auto-Stake -> SI` Split
//! (`hanzo-evo fleet`).
//!
//! Pure Rust, zero external dependencies beyond workspace crates, zero env var reads.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};

use super::safetensors::write_bytes_atomic;
use super::{HANZO_MAINNET_CHAIN_ID, POUI_SETTLEMENT_CONTRACT};

/// Canonical schema version for linked device manifests (`hanzo-evo-fleet-devices/v1`).
pub const FLEET_DEVICES_SCHEMA_VERSION: &str = "hanzo-evo-fleet-devices/v1";

/// Canonical schema version for the 7-resource fair market-rate schedule.
pub const MARKET_RATE_SCHEMA_VERSION: &str = "hanzo-open-ai-market-rates/v1";

/// Canonical schema version for emitted fleet schedule plans.
pub const FLEET_SCHEDULE_SCHEMA_VERSION: &str = "hanzo-evo-fleet-plan/v1";

/// Fixed-point `$AI` micro-units per `1.0 $AI` (`1 AI = 1_000_000 micro-units = 10^18 wei`).
pub const AI_MICRO_UNITS_PER_AI: u64 = 1_000_000;

/// Parse `"HH:MM"` into minutes from midnight (`0..=1440`, permitting `"24:00"` as `1440`).
#[inline]
pub fn parse_hhmm(s: &str) -> Result<u32> {
    let trimmed = s.trim();
    let b = trimmed.as_bytes();
    if b.len() == 5 && b[2] == b':' {
        let (d0, d1, d3, d4) = (b[0], b[1], b[3], b[4]);
        if d0.is_ascii_digit()
            && d1.is_ascii_digit()
            && d3.is_ascii_digit()
            && d4.is_ascii_digit()
        {
            let hh = u32::from(d0 - b'0') * 10 + u32::from(d1 - b'0');
            let mm = u32::from(d3 - b'0') * 10 + u32::from(d4 - b'0');
            if hh == 24 && mm == 0 {
                return Ok(1440);
            }
            if hh > 23 || mm > 59 {
                bail!("out-of-range HH:MM time '{s}'");
            }
            return Ok(hh * 60 + mm);
        }
    }
    if !b.contains(&b':') {
        bail!("invalid HH:MM time '{s}' (missing ':')");
    }
    bail!("invalid HH:MM time '{s}'")
}

/// Format minutes from midnight (`0..=1440`) into `"HH:MM"` (`1440` -> `"24:00"`).
#[inline]
pub fn format_hhmm(mins: u32) -> String {
    if mins == 1440 {
        return String::from("24:00");
    }
    let m = mins % 1440;
    let hh = (m / 60) as u8;
    let mm = (m % 60) as u8;
    let mut out = String::with_capacity(5);
    out.push((b'0' + (hh / 10)) as char);
    out.push((b'0' + (hh % 10)) as char);
    out.push(':');
    out.push((b'0' + (mm / 10)) as char);
    out.push((b'0' + (mm % 10)) as char);
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceArch {
    Cuda,
    Metal,
    Rocm,
    Vulkan,
    Cpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SharePolicy {
    LocalOnly,
    OrgProject,
    PublicUniformSubspace,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceStatus {
    Online,
    Active,
    Draining,
    Paused,
    Offline,
}

impl DeviceStatus {
    pub const fn is_schedulable(self) -> bool {
        matches!(self, Self::Online | Self::Active)
    }
}

/// 3-Axis Opt-In Free Plan Constitution & Mining Modes (HIP-0310 §7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum RewardMode {
    /// Axis 2: idle compute / OSS storage -> fair-market platform credits.
    FreePlanCredits,
    /// Axis 1: anonymous PII-scrubbed DP learnings -> higher free-plan limits (no wallet/mining).
    FreePlanHigherLimits,
    /// Axis 3: scheduled PoUI compute -> `$AI` payouts + daily `AI -> Auto-Stake -> SI`.
    #[default]
    MineAiAndAutoStakeSi,
    /// Axis 3 hybrid: auto-staked `$SI` + liquid portion converted to API/inference credits.
    SplitCreditsAndAi,
}

/// Exact per-device hardware caps committed by the device owner (HIP-0310 §7.2).
/// The scheduler NEVER over-allocates beyond these committed bounds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResourceCommitConfig {
    pub max_gpu_vram_pct: u8,
    pub max_gpu_compute_pct: u8,
    pub max_cpu_cores: u32,
    pub max_ram_gb: u32,
    pub max_storage_gb: u32,
    pub max_upload_mbps: u32,
    pub max_hours_per_day: f64,
    pub pause_on_battery: bool,
}

impl Default for ResourceCommitConfig {
    fn default() -> Self {
        Self {
            max_gpu_vram_pct: 100,
            max_gpu_compute_pct: 100,
            max_cpu_cores: 8,
            max_ram_gb: 64,
            max_storage_gb: 0,
            max_upload_mbps: 100,
            max_hours_per_day: 24.0,
            pause_on_battery: true,
        }
    }
}

/// Owner-declared local compute availability window (default overnight `03:00-09:00`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeclaredWindow {
    pub start_hhmm: String,
    pub end_hhmm: String,
    pub tz_offset_mins: i32,
    #[serde(default)]
    pub days: Vec<String>,
    #[serde(default)]
    pub winddown_mins: u32,
}

impl DeclaredWindow {
    #[inline]
    pub fn raw_duration_mins(&self) -> Result<u32> {
        let s = parse_hhmm(&self.start_hhmm)?;
        let e = parse_hhmm(&self.end_hhmm)?;
        if e > s {
            Ok(e - s)
        } else if e < s {
            Ok((1440 - s) + e)
        } else {
            bail!(
                "declared window {}-{} has zero duration",
                self.start_hhmm,
                self.end_hhmm
            );
        }
    }

    #[inline]
    pub fn usable_mins(&self) -> Result<u32> {
        let dur = self.raw_duration_mins()?;
        Ok(dur.saturating_sub(self.winddown_mins))
    }

    /// Single-pass parse returning `(usable_mins, interval_count, intervals)` with
    /// zero heap allocations and no repeated `parse_hhmm` calls.
    #[inline]
    fn parse_usable_and_utc(&self) -> Result<(u32, usize, [[u32; 2]; 2])> {
        let s = parse_hhmm(&self.start_hhmm)?;
        let e = parse_hhmm(&self.end_hhmm)?;
        let dur = if e > s {
            e - s
        } else if e < s {
            (1440 - s) + e
        } else {
            bail!(
                "declared window {}-{} has zero duration",
                self.start_hhmm,
                self.end_hhmm
            );
        };
        let usable = dur.saturating_sub(self.winddown_mins);
        if usable == 0 {
            return Ok((0, 0, [[0, 0]; 2]));
        }
        let s_utc = (s as i32 - self.tz_offset_mins).rem_euclid(1440) as u32;
        let usable_clamped = usable.min(1440);
        let e_utc_unwrapped = s_utc + usable_clamped;
        if e_utc_unwrapped <= 1440 {
            Ok((usable, 1, [[s_utc, e_utc_unwrapped], [0, 0]]))
        } else {
            Ok((usable, 2, [[s_utc, 1440], [0, e_utc_unwrapped - 1440]]))
        }
    }

    /// Converts the active compute window (excluding winddown) into 1 or 2 `[start_utc, end_utc]`
    /// intervals within `0..=1440` UTC minutes, handling timezone & midnight wraps cleanly.
    pub fn utc_active_intervals(&self) -> Result<Vec<[u32; 2]>> {
        let (_, count, ivs) = self.parse_usable_and_utc()?;
        let mut out = Vec::with_capacity(count);
        for iv in &ivs[..count] {
            out.push(*iv);
        }
        Ok(out)
    }
}

/// Merge arbitrary `[start_min, end_min]` intervals in `0..=1440` UTC into sorted,
/// disjoint, coalesced intervals.
pub fn merge_utc_intervals(intervals: &[[u32; 2]]) -> Vec<[u32; 2]> {
    if intervals.len() <= 16 {
        let mut cleaned: Vec<[u32; 2]> = Vec::with_capacity(intervals.len());
        for &[s, e] in intervals {
            let cs = s.min(1440);
            let ce = e.min(1440);
            if cs < ce {
                cleaned.push([cs, ce]);
            }
        }
        if cleaned.len() <= 1 {
            return cleaned;
        }
        cleaned.sort_unstable_by_key(|&[s, e]| (s, e));
        let mut write = 0usize;
        for read in 1..cleaned.len() {
            let [s, e] = cleaned[read];
            if s <= cleaned[write][1] {
                if e > cleaned[write][1] {
                    cleaned[write][1] = e;
                }
            } else {
                write += 1;
                cleaned[write] = [s, e];
            }
        }
        cleaned.truncate(write + 1);
        return cleaned;
    }

    // O(M + 1440) zero-sort stack difference-array sweep over 0..=1440 UTC minutes.
    let mut diff = [0i32; 1441];
    let mut min_s = 1440usize;
    let mut max_e = 0usize;
    for &[s, e] in intervals {
        let cs = (s.min(1440)) as usize;
        let ce = (e.min(1440)) as usize;
        if cs < ce {
            diff[cs] += 1;
            diff[ce] -= 1;
            if cs < min_s {
                min_s = cs;
            }
            if ce > max_e {
                max_e = ce;
            }
        }
    }
    merge_utc_diff(&diff, min_s, max_e)
}

#[inline]
fn merge_utc_diff(diff: &[i32; 1441], min_s: usize, max_e: usize) -> Vec<[u32; 2]> {
    if min_s >= max_e {
        return Vec::new();
    }
    let mut merged: Vec<[u32; 2]> = Vec::with_capacity(4);
    let mut active: i32 = 0;
    let mut in_run = false;
    let mut run_start = 0u32;
    for (m, &d) in diff.iter().enumerate().take(max_e).skip(min_s) {
        active += d;
        if active > 0 {
            if !in_run {
                in_run = true;
                run_start = m as u32;
            }
        } else if in_run {
            merged.push([run_start, m as u32]);
            in_run = false;
        }
    }
    if in_run {
        merged.push([run_start, max_e as u32]);
    }
    merged
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UtcWindowSummary {
    pub start_utc: String,
    pub end_utc: String,
    pub start_utc_min: u32,
    pub end_utc_min: u32,
    pub active_mins: u32,
}

/// Global multi-timezone follow-the-sun UTC coverage summary across `0..1440` minutes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FollowTheSunCoverage {
    pub merged_utc_intervals: Vec<UtcWindowSummary>,
    pub covered_mins: u32,
    pub uncovered_mins: u32,
    pub coverage_pct: f64,
    pub continuous_24h: bool,
}

pub fn compute_follow_the_sun_coverage(intervals: &[[u32; 2]]) -> FollowTheSunCoverage {
    compute_follow_the_sun_coverage_from_merged(merge_utc_intervals(intervals))
}

fn compute_follow_the_sun_coverage_from_merged(merged: Vec<[u32; 2]>) -> FollowTheSunCoverage {
    let covered_mins: u32 = merged.iter().map(|&[s, e]| e - s).sum::<u32>().min(1440);
    let uncovered_mins = 1440u32.saturating_sub(covered_mins);
    let coverage_pct = (f64::from(covered_mins) / 1440.0) * 100.0;
    let mut merged_utc_intervals = Vec::with_capacity(merged.len());
    for [s, e] in merged {
        merged_utc_intervals.push(UtcWindowSummary {
            start_utc: format_hhmm(s),
            end_utc: format_hhmm(e),
            start_utc_min: s,
            end_utc_min: e,
            active_mins: e - s,
        });
    }
    FollowTheSunCoverage {
        merged_utc_intervals,
        covered_mins,
        uncovered_mins,
        coverage_pct,
        continuous_24h: covered_mins == 1440,
    }
}

fn default_true() -> bool {
    true
}

/// Single linked participant device conforming to `hanzo-evo-fleet-devices/v1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinkedDevice {
    pub device_id: String,
    pub owner_id: String,
    pub arch: DeviceArch,
    pub vram_gb: u32,
    pub measured_tok_s: f64,
    #[serde(default = "default_max_seqs")]
    pub max_seqs: u32,
    #[serde(default)]
    pub supports_training: bool,
    #[serde(default)]
    pub supports_128k: bool,
    pub share_policy: SharePolicy,
    pub declared_windows: Vec<DeclaredWindow>,
    pub status: DeviceStatus,
    pub auto_stake_pct: u8,
    #[serde(default = "default_true")]
    pub provide_compute: bool,
    #[serde(default)]
    pub provide_storage: bool,
    #[serde(default)]
    pub storage_quota_gb: u32,
    #[serde(default)]
    pub share_anonymous_learnings: bool,
    #[serde(default)]
    pub reward_mode: RewardMode,
    #[serde(default)]
    pub oss_projects: Vec<String>,
    #[serde(default)]
    pub resource_commit: ResourceCommitConfig,
    /// Runtime battery state; when `true` and `resource_commit.pause_on_battery == true`,
    /// compute scheduling is paused fail-closed (`0` compute allocation).
    #[serde(default)]
    pub on_battery: bool,
    /// PoUI verification status; when `false`, `w_PoUI = 0.0` fail-closed (zero payout).
    #[serde(default = "default_true")]
    pub poui_verified: bool,
    #[serde(default)]
    pub registered_at_utc: String,
}

fn default_max_seqs() -> u32 {
    4
}

impl LinkedDevice {
    /// Validate scalar device metadata (excluding `declared_windows`, which callers
    /// can validate in the same pass as UTC interval extraction).
    #[inline]
    fn validate_scalars(&self) -> Result<()> {
        if self.device_id.trim().is_empty() {
            bail!("device_id must be non-empty");
        }
        if self.owner_id.trim().is_empty() {
            bail!("owner_id must be non-empty for device '{}'", self.device_id);
        }
        if !self.measured_tok_s.is_finite() || self.measured_tok_s < 0.0 {
            bail!(
                "measured_tok_s must be finite and >= 0 for device '{}'",
                self.device_id
            );
        }
        if self.auto_stake_pct > 100 {
            bail!(
                "auto_stake_pct must be in 0..=100 for device '{}', got {}",
                self.device_id,
                self.auto_stake_pct
            );
        }
        if self.resource_commit.max_gpu_vram_pct > 100
            || self.resource_commit.max_gpu_compute_pct > 100
        {
            bail!(
                "max_gpu_vram_pct and max_gpu_compute_pct must be 0..=100 for device '{}'",
                self.device_id
            );
        }
        if !self.resource_commit.max_hours_per_day.is_finite()
            || !(0.0..=24.0).contains(&self.resource_commit.max_hours_per_day)
        {
            bail!(
                "max_hours_per_day must be finite and in 0.0..=24.0 for device '{}'",
                self.device_id
            );
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        self.validate_scalars()?;
        for w in &self.declared_windows {
            let _ = w.usable_mins()?;
        }
        Ok(())
    }

    pub fn is_paused_for_battery(&self) -> bool {
        self.resource_commit.pause_on_battery && self.on_battery
    }

    pub fn committed_vram_gb(&self) -> f64 {
        f64::from(self.vram_gb) * f64::from(self.resource_commit.max_gpu_vram_pct.min(100)) / 100.0
    }

    pub fn committed_tok_s(&self) -> f64 {
        self.measured_tok_s * f64::from(self.resource_commit.max_gpu_compute_pct.min(100)) / 100.0
    }

    pub fn committed_usable_mins(&self) -> Result<f64> {
        if self.is_paused_for_battery() {
            return Ok(0.0);
        }
        let mut raw_usable: u32 = 0;
        for w in &self.declared_windows {
            raw_usable = raw_usable.saturating_add(w.usable_mins()?);
        }
        let daily_cap_mins = self.resource_commit.max_hours_per_day.clamp(0.0, 24.0) * 60.0;
        Ok(f64::from(raw_usable).min(daily_cap_mins))
    }

    pub fn committed_storage_gb(&self) -> u32 {
        if !self.provide_storage {
            return 0;
        }
        if self.resource_commit.max_storage_gb > 0 {
            self.storage_quota_gb.min(self.resource_commit.max_storage_gb)
        } else {
            self.storage_quota_gb
        }
    }

    pub fn utc_timeline_summaries(&self) -> Result<Vec<UtcWindowSummary>> {
        let mut out = Vec::new();
        for w in &self.declared_windows {
            for [s, e] in w.utc_active_intervals()? {
                out.push(UtcWindowSummary {
                    start_utc: format_hhmm(s),
                    end_utc: format_hhmm(e),
                    start_utc_min: s,
                    end_utc_min: e,
                    active_mins: e - s,
                });
            }
        }
        Ok(out)
    }
}

/// Top-level `hanzo-evo-fleet-devices/v1` manifest (HIP-0310 §8.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FleetDevicesManifest {
    pub schema_version: String,
    pub updated_at_utc: String,
    pub devices: Vec<LinkedDevice>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub jobs: Vec<FleetJob>,
}

impl FleetDevicesManifest {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read fleet manifest '{}'", path.display()))?;
        let manifest: Self = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse fleet manifest '{}'", path.display()))?;
        manifest.validate()?;
        Ok(manifest)
    }

    pub fn validate(&self) -> Result<()> {
        if self.schema_version != FLEET_DEVICES_SCHEMA_VERSION {
            bail!(
                "unsupported fleet manifest schema_version '{}' (expected '{}')",
                self.schema_version,
                FLEET_DEVICES_SCHEMA_VERSION
            );
        }
        for dev in &self.devices {
            dev.validate()?;
        }
        Ok(())
    }

    /// Construct a valid starter `hanzo-evo-fleet-devices/v1` manifest demonstrating
    /// 4-timezone follow-the-sun 24h coverage, all 3 opt-in axes, and OSS storage pinning.
    pub fn sample() -> Self {
        let now = Utc::now().to_rfc3339();
        Self {
            schema_version: FLEET_DEVICES_SCHEMA_VERSION.to_string(),
            updated_at_utc: now.clone(),
            devices: vec![
                LinkedDevice {
                    device_id: "us-west-mac-studio-01".to_string(),
                    owner_id: "hanzo-research".to_string(),
                    arch: DeviceArch::Metal,
                    vram_gb: 192,
                    measured_tok_s: 120.0,
                    max_seqs: 8,
                    supports_training: true,
                    supports_128k: true,
                    share_policy: SharePolicy::PublicUniformSubspace,
                    declared_windows: vec![DeclaredWindow {
                        start_hhmm: "02:30".to_string(),
                        end_hhmm: "09:00".to_string(),
                        tz_offset_mins: -480, // UTC-8
                        days: vec!["daily".to_string()],
                        winddown_mins: 30,
                    }],
                    status: DeviceStatus::Online,
                    auto_stake_pct: 50,
                    provide_compute: true,
                    provide_storage: true,
                    storage_quota_gb: 500,
                    share_anonymous_learnings: false,
                    reward_mode: RewardMode::MineAiAndAutoStakeSi,
                    oss_projects: vec![
                        "zenlm".to_string(),
                        "zoo-labs".to_string(),
                        "hanzo-oss".to_string(),
                    ],
                    resource_commit: ResourceCommitConfig {
                        max_gpu_vram_pct: 80,
                        max_gpu_compute_pct: 90,
                        max_cpu_cores: 16,
                        max_ram_gb: 128,
                        max_storage_gb: 500,
                        max_upload_mbps: 250,
                        max_hours_per_day: 6.0,
                        pause_on_battery: true,
                    },
                    on_battery: false,
                    poui_verified: true,
                    registered_at_utc: now.clone(),
                },
                LinkedDevice {
                    device_id: "eu-central-gpu-node-02".to_string(),
                    owner_id: "hanzo-research".to_string(),
                    arch: DeviceArch::Cuda,
                    vram_gb: 80,
                    measured_tok_s: 210.0,
                    max_seqs: 16,
                    supports_training: true,
                    supports_128k: true,
                    share_policy: SharePolicy::PublicUniformSubspace,
                    declared_windows: vec![DeclaredWindow {
                        start_hhmm: "02:30".to_string(),
                        end_hhmm: "09:00".to_string(),
                        tz_offset_mins: 60, // UTC+1
                        days: vec!["daily".to_string()],
                        winddown_mins: 30,
                    }],
                    status: DeviceStatus::Online,
                    auto_stake_pct: 75,
                    provide_compute: true,
                    provide_storage: true,
                    storage_quota_gb: 250,
                    share_anonymous_learnings: false,
                    reward_mode: RewardMode::SplitCreditsAndAi,
                    oss_projects: vec!["zenlm".to_string(), "zoo-labs".to_string()],
                    resource_commit: ResourceCommitConfig {
                        max_gpu_vram_pct: 90,
                        max_gpu_compute_pct: 95,
                        max_cpu_cores: 24,
                        max_ram_gb: 128,
                        max_storage_gb: 250,
                        max_upload_mbps: 500,
                        max_hours_per_day: 6.0,
                        pause_on_battery: true,
                    },
                    on_battery: false,
                    poui_verified: true,
                    registered_at_utc: now.clone(),
                },
                LinkedDevice {
                    device_id: "apac-tokyo-rocm-03".to_string(),
                    owner_id: "zoo-contributor-01".to_string(),
                    arch: DeviceArch::Rocm,
                    vram_gb: 24,
                    measured_tok_s: 85.0,
                    max_seqs: 4,
                    supports_training: false,
                    supports_128k: false,
                    share_policy: SharePolicy::PublicUniformSubspace,
                    declared_windows: vec![DeclaredWindow {
                        start_hhmm: "02:30".to_string(),
                        end_hhmm: "09:00".to_string(),
                        tz_offset_mins: 540, // UTC+9
                        days: vec!["daily".to_string()],
                        winddown_mins: 30,
                    }],
                    status: DeviceStatus::Online,
                    auto_stake_pct: 0,
                    provide_compute: true,
                    provide_storage: true,
                    storage_quota_gb: 120,
                    share_anonymous_learnings: false,
                    reward_mode: RewardMode::FreePlanCredits,
                    oss_projects: vec![
                        "zenlm".to_string(),
                        "zoo-labs".to_string(),
                        "hanzo-oss".to_string(),
                    ],
                    resource_commit: ResourceCommitConfig {
                        max_gpu_vram_pct: 75,
                        max_gpu_compute_pct: 80,
                        max_cpu_cores: 8,
                        max_ram_gb: 32,
                        max_storage_gb: 120,
                        max_upload_mbps: 100,
                        max_hours_per_day: 6.0,
                        pause_on_battery: true,
                    },
                    on_battery: false,
                    poui_verified: true,
                    registered_at_utc: now.clone(),
                },
                LinkedDevice {
                    device_id: "us-east-anon-laptop-04".to_string(),
                    owner_id: "community-user-02".to_string(),
                    arch: DeviceArch::Metal,
                    vram_gb: 16,
                    measured_tok_s: 45.0,
                    max_seqs: 2,
                    supports_training: false,
                    supports_128k: false,
                    share_policy: SharePolicy::LocalOnly,
                    declared_windows: vec![DeclaredWindow {
                        start_hhmm: "03:00".to_string(),
                        end_hhmm: "09:00".to_string(),
                        tz_offset_mins: -300, // UTC-5
                        days: vec!["daily".to_string()],
                        winddown_mins: 15,
                    }],
                    status: DeviceStatus::Online,
                    auto_stake_pct: 0,
                    provide_compute: false,
                    provide_storage: false,
                    storage_quota_gb: 0,
                    share_anonymous_learnings: true,
                    reward_mode: RewardMode::FreePlanHigherLimits,
                    oss_projects: Vec::new(),
                    resource_commit: ResourceCommitConfig {
                        max_gpu_vram_pct: 50,
                        max_gpu_compute_pct: 50,
                        max_cpu_cores: 4,
                        max_ram_gb: 16,
                        max_storage_gb: 0,
                        max_upload_mbps: 25,
                        max_hours_per_day: 4.0,
                        pause_on_battery: true,
                    },
                    on_battery: false,
                    poui_verified: true,
                    registered_at_utc: now,
                },
            ],
            jobs: Vec::new(),
        }
    }
}

// =========================================================================
// Job Spec & Strict Privacy Isolation
// =========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FleetJobClass {
    Train,
    #[serde(rename = "longctx_128k")]
    LongCtx128k,
    EvalShard,
    RolloutShard,
    #[serde(rename = "cmaes_tier1")]
    CmaEsTier1,
    StoragePin,
}

/// Job visibility tier enforcing strict `Private` owner isolation (HIP-0310 §7.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobVisibility {
    Private,
    #[serde(alias = "org")]
    OrgProject,
    #[default]
    Public,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FleetJob {
    pub job_id: String,
    pub job_class: FleetJobClass,
    pub owner_id: String,
    #[serde(default)]
    pub visibility: JobVisibility,
    #[serde(default)]
    pub min_vram_gb: f64,
    #[serde(default)]
    pub est_mins: f64,
    #[serde(default)]
    pub total_units: u64,
    #[serde(default)]
    pub storage_gb: u32,
    #[serde(default)]
    pub oss_project: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardAssignment {
    pub job_id: String,
    pub job_class: FleetJobClass,
    pub device_id: String,
    pub assigned_units: u64,
    pub fraction: f64,
    pub allocated_mins: f64,
    pub allocated_storage_gb: u32,
    pub predicted_completion_mins: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnscheduledJob {
    pub job_id: String,
    pub job_class: FleetJobClass,
    pub reason: String,
}

/// Fail-closed authorization check deciding whether `dev` may execute `job`.
///
/// Normative invariants (HIP-0310 §7.2):
/// - Offline/paused/draining devices are never eligible.
/// - Compute jobs are blocked when `pause_on_battery && on_battery`.
/// - `JobVisibility::Private` jobs NEVER leave `job.owner_id`'s own devices.
/// - `JobVisibility::OrgProject` jobs never run on another owner's `LocalOnly` device.
/// - `JobVisibility::Public` jobs run on another owner's device only when
///   `share_policy == SharePolicy::PublicUniformSubspace`.
pub fn device_permits_job(dev: &LinkedDevice, job: &FleetJob) -> bool {
    if !dev.status.is_schedulable() {
        return false;
    }
    if job.job_class != FleetJobClass::StoragePin && dev.is_paused_for_battery() {
        return false;
    }
    let same_owner = dev.owner_id == job.owner_id;
    match job.visibility {
        JobVisibility::Private => same_owner,
        JobVisibility::OrgProject => same_owner || dev.share_policy != SharePolicy::LocalOnly,
        JobVisibility::Public => {
            same_owner || dev.share_policy == SharePolicy::PublicUniformSubspace
        }
    }
}

pub fn default_fleet_jobs(owner_id: &str) -> Vec<FleetJob> {
    vec![
        FleetJob {
            job_id: "overnight-rlvr-train".to_string(),
            job_class: FleetJobClass::Train,
            owner_id: owner_id.to_string(),
            visibility: JobVisibility::OrgProject,
            min_vram_gb: 64.0,
            est_mins: 90.0,
            total_units: 1,
            storage_gb: 0,
            oss_project: None,
        },
        FleetJob {
            job_id: "gate10-longctx-128k".to_string(),
            job_class: FleetJobClass::LongCtx128k,
            owner_id: owner_id.to_string(),
            visibility: JobVisibility::OrgProject,
            min_vram_gb: 64.0,
            est_mins: 40.0,
            total_units: 1,
            storage_gb: 0,
            oss_project: None,
        },
        FleetJob {
            job_id: "cmaes-tier1-eval-shards".to_string(),
            job_class: FleetJobClass::EvalShard,
            owner_id: owner_id.to_string(),
            visibility: JobVisibility::Public,
            min_vram_gb: 0.0,
            est_mins: 60.0,
            total_units: 1000,
            storage_gb: 0,
            oss_project: Some("zenlm".to_string()),
        },
        FleetJob {
            job_id: "oss-weights-pin".to_string(),
            job_class: FleetJobClass::StoragePin,
            owner_id: owner_id.to_string(),
            visibility: JobVisibility::Public,
            min_vram_gb: 0.0,
            est_mins: 0.0,
            total_units: 1,
            storage_gb: 40,
            oss_project: Some("zenlm".to_string()),
        },
    ]
}

// =========================================================================
// 7-Resource Fair Market-Rate Schedule & Zero-Dust AI -> Auto-Stake -> SI
// =========================================================================

/// HIP-0310 §6.1 7-Resource Fair Market-Rate Schedule (`hanzo-open-ai-market-rates/v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarketRateSchedule {
    pub schema_version: String,
    /// `$0.025 / VRAM-GB-hr` (at `100 tok/s` reference).
    pub gpu_usd_per_vram_gb_hr: f64,
    /// `$0.012 / core-hr`.
    pub cpu_usd_per_core_hr: f64,
    /// `$0.080 / device-hr`.
    pub npu_usd_per_device_hr: f64,
    /// `$0.0025 / GB-hr`.
    pub ram_usd_per_gb_hr: f64,
    /// `$0.0008 / GB-day`.
    pub storage_usd_per_gb_day: f64,
    /// `$0.050 / TB`.
    pub disk_io_usd_per_tb: f64,
    /// `$0.015 / GB`.
    pub bandwidth_usd_per_gb: f64,
    /// Constitutional 1:1 parity (`1.0`).
    pub falsification_to_discovery_ratio: f64,
}

impl Default for MarketRateSchedule {
    fn default() -> Self {
        Self {
            schema_version: MARKET_RATE_SCHEMA_VERSION.to_string(),
            gpu_usd_per_vram_gb_hr: 0.025,
            cpu_usd_per_core_hr: 0.012,
            npu_usd_per_device_hr: 0.080,
            ram_usd_per_gb_hr: 0.0025,
            storage_usd_per_gb_day: 0.0008,
            disk_io_usd_per_tb: 0.050,
            bandwidth_usd_per_gb: 0.015,
            falsification_to_discovery_ratio: 1.0,
        }
    }
}

/// Per-device 7-resource fair market-rate payout breakdown (HIP-0310 §6.1 & §6.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FairRatePayoutBreakdown {
    pub gpu_usd: f64,
    pub cpu_usd: f64,
    pub npu_usd: f64,
    pub ram_usd: f64,
    pub storage_usd: f64,
    pub disk_io_usd: f64,
    pub bandwidth_usd: f64,
    pub raw_total_usd: f64,
    pub poui_verified_weight: f64,
    pub symmetric_discovery_falsification_ratio: f64,
    pub estimated_daily_payout_usd: f64,
}

/// Compute the 7-resource fair payout for a single device with fail-closed `w_PoUI = 0`
/// on idle (`allocated_mins == 0 && allocated_storage_gb == 0`) or unverified (`!dev.poui_verified`) devices.
pub fn estimate_device_fair_payout(
    dev: &LinkedDevice,
    allocated_mins: f64,
    allocated_storage_gb: u32,
    committed_vram_gb: f64,
    committed_tok_s: f64,
    rates: &MarketRateSchedule,
) -> FairRatePayoutBreakdown {
    let active_hrs = (allocated_mins / 60.0).max(0.0);
    let tok_factor = if committed_tok_s > 0.0 {
        (committed_tok_s / 100.0).clamp(0.25, 4.0)
    } else {
        0.0
    };

    let gpu_usd = if dev.provide_compute && active_hrs > 0.0 {
        committed_vram_gb * active_hrs * rates.gpu_usd_per_vram_gb_hr * tok_factor
    } else {
        0.0
    };
    let cpu_usd = if dev.provide_compute && active_hrs > 0.0 {
        f64::from(dev.resource_commit.max_cpu_cores) * active_hrs * rates.cpu_usd_per_core_hr
    } else {
        0.0
    };
    let npu_usd = if dev.provide_compute && active_hrs > 0.0 {
        active_hrs * rates.npu_usd_per_device_hr
    } else {
        0.0
    };
    let ram_usd = if dev.provide_compute && active_hrs > 0.0 {
        f64::from(dev.resource_commit.max_ram_gb) * active_hrs * rates.ram_usd_per_gb_hr
    } else {
        0.0
    };
    let storage_usd = if dev.provide_storage && allocated_storage_gb > 0 {
        f64::from(allocated_storage_gb) * rates.storage_usd_per_gb_day
    } else {
        0.0
    };
    let est_disk_tb = (active_hrs * 0.15) + (f64::from(allocated_storage_gb) / 1024.0);
    let disk_io_usd = if active_hrs > 0.0 || allocated_storage_gb > 0 {
        est_disk_tb * rates.disk_io_usd_per_tb
    } else {
        0.0
    };
    let max_gb_per_hr = (f64::from(dev.resource_commit.max_upload_mbps) * 3600.0) / 8000.0;
    let bw_window_hrs = active_hrs.max(if allocated_storage_gb > 0 { 0.25 } else { 0.0 });
    let est_bw_gb =
        (active_hrs * 0.5 + f64::from(allocated_storage_gb) * 0.05).min(max_gb_per_hr * bw_window_hrs);
    let bandwidth_usd = est_bw_gb * rates.bandwidth_usd_per_gb;

    let raw_total_usd =
        gpu_usd + cpu_usd + npu_usd + ram_usd + storage_usd + disk_io_usd + bandwidth_usd;

    // Fail-closed PoUI verification weight: strictly 0.0 if idle OR unverified.
    let poui_verified_weight =
        if dev.poui_verified && (allocated_mins > 0.0 || allocated_storage_gb > 0) {
            1.0
        } else {
            0.0
        };
    let estimated_daily_payout_usd = raw_total_usd * poui_verified_weight;

    FairRatePayoutBreakdown {
        gpu_usd,
        cpu_usd,
        npu_usd,
        ram_usd,
        storage_usd,
        disk_io_usd,
        bandwidth_usd,
        raw_total_usd,
        poui_verified_weight,
        symmetric_discovery_falsification_ratio: rates.falsification_to_discovery_ratio,
        estimated_daily_payout_usd,
    }
}

/// Zero-dust daily `AI -> Auto-Stake -> SI` settlement split (HIP-0310 §6.5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DailyAutoStakeSplit {
    pub reward_mode: RewardMode,
    pub ai_usd_price: f64,
    pub auto_stake_pct: u8,
    pub total_ai_micro: u64,
    pub auto_staked_si_micro: u64,
    pub liquid_ai_micro: u64,
    pub dust_micro: u64,
    pub platform_credits_usd: f64,
    pub wallet_required: bool,
}

/// Compute exact zero-dust integer micro-unit split (`auto_staked_si_micro + liquid_ai_micro == total_ai_micro`).
pub fn compute_daily_auto_stake_split(
    reward_mode: RewardMode,
    payout_usd: f64,
    ai_usd_price: f64,
    auto_stake_pct: u8,
) -> Result<DailyAutoStakeSplit> {
    if !ai_usd_price.is_finite() || ai_usd_price <= 0.0 {
        bail!("--ai-usd-price must be finite and > 0.0, got {ai_usd_price}");
    }
    if auto_stake_pct > 100 {
        bail!("auto_stake_pct must be 0..=100, got {auto_stake_pct}");
    }
    let clean_usd = if payout_usd.is_finite() && payout_usd > 0.0 {
        payout_usd
    } else {
        0.0
    };

    match reward_mode {
        RewardMode::FreePlanHigherLimits => Ok(DailyAutoStakeSplit {
            reward_mode,
            ai_usd_price,
            auto_stake_pct: 0,
            total_ai_micro: 0,
            auto_staked_si_micro: 0,
            liquid_ai_micro: 0,
            dust_micro: 0,
            platform_credits_usd: 0.0,
            wallet_required: false,
        }),
        RewardMode::FreePlanCredits => Ok(DailyAutoStakeSplit {
            reward_mode,
            ai_usd_price,
            auto_stake_pct: 0,
            total_ai_micro: 0,
            auto_staked_si_micro: 0,
            liquid_ai_micro: 0,
            dust_micro: 0,
            platform_credits_usd: clean_usd,
            wallet_required: false,
        }),
        RewardMode::MineAiAndAutoStakeSi | RewardMode::SplitCreditsAndAi => {
            let total_ai_micro = if clean_usd <= 0.0 {
                0
            } else {
                ((clean_usd / ai_usd_price) * (AI_MICRO_UNITS_PER_AI as f64)).round() as u64
            };
            let auto_staked_si_micro =
                ((u128::from(total_ai_micro) * u128::from(auto_stake_pct)) / 100u128) as u64;
            let liquid_ai_micro = total_ai_micro - auto_staked_si_micro;
            let dust_micro = total_ai_micro - (auto_staked_si_micro + liquid_ai_micro);
            let platform_credits_usd = if reward_mode == RewardMode::SplitCreditsAndAi {
                (liquid_ai_micro as f64 / AI_MICRO_UNITS_PER_AI as f64) * ai_usd_price
            } else {
                0.0
            };
            Ok(DailyAutoStakeSplit {
                reward_mode,
                ai_usd_price,
                auto_stake_pct,
                total_ai_micro,
                auto_staked_si_micro,
                liquid_ai_micro,
                dust_micro,
                platform_credits_usd,
                wallet_required: true,
            })
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceScheduleReport {
    pub device_id: String,
    pub owner_id: String,
    pub arch: DeviceArch,
    pub status: DeviceStatus,
    pub share_policy: SharePolicy,
    pub reward_mode: RewardMode,
    pub share_anonymous_learnings: bool,
    pub provide_compute: bool,
    pub provide_storage: bool,
    pub paused_for_battery: bool,
    pub poui_verified: bool,
    pub oss_projects: Vec<String>,
    pub auto_stake_pct: u8,
    pub supports_training: bool,
    pub supports_128k: bool,
    pub raw_vram_gb: u32,
    pub committed_vram_gb: f64,
    pub raw_tok_s: f64,
    pub committed_tok_s: f64,
    pub committed_usable_mins: f64,
    pub allocated_mins: f64,
    pub remaining_mins: f64,
    pub utilization_pct: f64,
    pub committed_storage_gb: u32,
    pub allocated_storage_gb: u32,
    pub remaining_storage_gb: u32,
    pub resource_commit: ResourceCommitConfig,
    pub fair_market_payout: FairRatePayoutBreakdown,
    pub daily_auto_stake_split: DailyAutoStakeSplit,
    pub utc_24h_windows: Vec<UtcWindowSummary>,
    pub assignments: Vec<ShardAssignment>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FleetCapacitySummary {
    pub total_committed_vram_gb: f64,
    pub total_committed_tok_s: f64,
    pub total_committed_mins: f64,
    pub total_allocated_mins: f64,
    pub total_committed_storage_gb: u32,
    pub total_allocated_storage_gb: u32,
    pub free_plan_oss_storage_gb: u32,
    pub anonymous_learning_contributors: usize,
    pub free_plan_higher_limits_devices: usize,
    pub total_estimated_daily_payout_usd: f64,
    pub total_ai_micro: u64,
    pub total_auto_staked_si_micro: u64,
    pub total_liquid_ai_micro: u64,
    pub total_dust_micro: u64,
    pub total_platform_credits_usd: f64,
    pub reward_tier_counts: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FleetScheduleReport {
    pub schema_version: String,
    pub generated_at_utc: String,
    pub settlement_chain_id: u64,
    pub poui_settlement_contract: String,
    pub ai_usd_price: f64,
    pub devices_total: usize,
    pub devices_schedulable: usize,
    pub jobs_requested: usize,
    pub assignments_count: usize,
    pub unscheduled_count: usize,
    pub fleet_utilization_pct: f64,
    pub predicted_completion_mins: f64,
    pub follow_the_sun_utc: FollowTheSunCoverage,
    pub market_rate_schedule: MarketRateSchedule,
    pub capacity_summary: FleetCapacitySummary,
    pub device_timelines: Vec<DeviceScheduleReport>,
    pub assignments: Vec<ShardAssignment>,
    pub unscheduled: Vec<UnscheduledJob>,
}

/// Plan a resource-capped, privacy-isolated, follow-the-sun fleet schedule and
/// compute exact 7-resource fair payouts and zero-dust daily `AI -> Auto-Stake -> SI` splits.
pub fn plan_fleet_schedule_with_rates(
    manifest: &FleetDevicesManifest,
    jobs: &[FleetJob],
    rates: &MarketRateSchedule,
    ai_usd_price: f64,
) -> Result<FleetScheduleReport> {
    if manifest.schema_version != FLEET_DEVICES_SCHEMA_VERSION {
        bail!(
            "unsupported fleet manifest schema_version '{}' (expected '{}')",
            manifest.schema_version,
            FLEET_DEVICES_SCHEMA_VERSION
        );
    }
    if !ai_usd_price.is_finite() || ai_usd_price <= 0.0 {
        bail!("--ai-usd-price must be finite and > 0.0, got {ai_usd_price}");
    }

    struct DevCap {
        owner_idx: u32,
        share_policy: SharePolicy,
        committed_vram: f64,
        committed_tok_s: f64,
        vram_x_tok_s: f64,
        committed_mins: f64,
        remaining_mins: f64,
        committed_storage_gb: u32,
        remaining_storage_gb: u32,
        assign_count: u32,
    }

    #[derive(Clone, Copy)]
    struct CompactAssignment {
        job_idx: u32,
        dev_idx: u32,
        assigned_units: u64,
        fraction: f64,
        allocated_mins: f64,
        allocated_storage_gb: u32,
    }

    let n_devs = manifest.devices.len();
    let mut caps: Vec<DevCap> = Vec::with_capacity(n_devs);
    // Compact flat storage for per-device UTC intervals `(start_offset, len)` so
    // `format_hhmm` String allocations are deferred to the parallel materializer.
    let mut utc_spans: Vec<(u32, u16)> = Vec::with_capacity(n_devs);
    let mut utc_raw_intervals: Vec<[u32; 2]> = Vec::with_capacity(n_devs * 2);
    let mut owner_intern: HashMap<&str, u32> = HashMap::with_capacity(16);

    // Pre-filtered ascending-order device index lists eliminate redundant checks
    // while preserving exact floating-point accumulation and tie-break order.
    let mut compute_devs: Vec<usize> = Vec::with_capacity(n_devs);
    let mut train_devs: Vec<usize> = Vec::with_capacity(n_devs / 2);
    let mut longctx_devs: Vec<usize> = Vec::with_capacity(n_devs / 2);
    let mut storage_devs: Vec<usize> = Vec::with_capacity(n_devs);

    // Direct O(M + 1440) follow-the-sun UTC coverage accumulator.
    let mut fts_diff = [0i32; 1441];
    let mut fts_min_s = 1440usize;
    let mut fts_max_e = 0usize;
    let mut devices_schedulable: usize = 0;

    // Single pass: validate devices, parse windows once, compute numeric capacities,
    // record raw UTC intervals and follow-the-sun diff array — zero String/LinkedDevice clones.
    for (idx, dev) in manifest.devices.iter().enumerate() {
        dev.validate_scalars()?;

        let paused_battery = dev.is_paused_for_battery();
        let schedulable = dev.status.is_schedulable();
        if schedulable {
            devices_schedulable += 1;
        }
        let active_fts = schedulable && dev.provide_compute && !paused_battery;

        let mut raw_usable: u32 = 0;
        let span_start = utc_raw_intervals.len() as u32;
        for w in &dev.declared_windows {
            let (usable, count, ivs) = w.parse_usable_and_utc()?;
            raw_usable = raw_usable.saturating_add(usable);
            for &[s, e] in &ivs[..count] {
                if active_fts {
                    let cs = (s.min(1440)) as usize;
                    let ce = (e.min(1440)) as usize;
                    if cs < ce {
                        fts_diff[cs] += 1;
                        fts_diff[ce] -= 1;
                        if cs < fts_min_s {
                            fts_min_s = cs;
                        }
                        if ce > fts_max_e {
                            fts_max_e = ce;
                        }
                    }
                }
                utc_raw_intervals.push([s, e]);
            }
        }
        let span_len = (utc_raw_intervals.len() as u32 - span_start) as u16;
        utc_spans.push((span_start, span_len));

        let committed_mins = if paused_battery {
            0.0
        } else {
            let daily_cap_mins = dev.resource_commit.max_hours_per_day.clamp(0.0, 24.0) * 60.0;
            f64::from(raw_usable).min(daily_cap_mins)
        };
        let committed_vram = dev.committed_vram_gb();
        let committed_tok_s = dev.committed_tok_s();
        let committed_storage = dev.committed_storage_gb();

        let next_owner_id = owner_intern.len() as u32;
        let owner_idx = *owner_intern
            .entry(dev.owner_id.as_str())
            .or_insert(next_owner_id);

        if active_fts {
            if committed_mins > 0.0 && committed_tok_s > 0.0 {
                compute_devs.push(idx);
            }
            if dev.supports_training {
                train_devs.push(idx);
            }
            if dev.supports_128k {
                longctx_devs.push(idx);
            }
        }
        if schedulable && dev.provide_storage {
            storage_devs.push(idx);
        }

        caps.push(DevCap {
            owner_idx,
            share_policy: dev.share_policy,
            committed_vram,
            committed_tok_s,
            vram_x_tok_s: committed_vram * committed_tok_s,
            committed_mins,
            remaining_mins: committed_mins,
            committed_storage_gb: committed_storage,
            remaining_storage_gb: committed_storage,
            assign_count: 0,
        });
    }

    let mut compact_assignments: Vec<CompactAssignment> = Vec::with_capacity(jobs.len() * 16);
    let mut unscheduled: Vec<UnscheduledJob> = Vec::new();
    let mut eligible: Vec<(usize, f64)> = Vec::with_capacity(compute_devs.len());

    #[inline(always)]
    fn policy_permits(cap: &DevCap, job_owner_idx: u32, vis: JobVisibility) -> bool {
        let same_owner = cap.owner_idx == job_owner_idx;
        match vis {
            JobVisibility::Private => same_owner,
            JobVisibility::OrgProject => same_owner || cap.share_policy != SharePolicy::LocalOnly,
            JobVisibility::Public => {
                same_owner || cap.share_policy == SharePolicy::PublicUniformSubspace
            }
        }
    }

    for (job_idx, job) in jobs.iter().enumerate() {
        let job_idx_u32 = job_idx as u32;
        let job_owner_idx = owner_intern
            .get(job.owner_id.as_str())
            .copied()
            .unwrap_or(u32::MAX);

        match job.job_class {
            FleetJobClass::Train => {
                let mut best: Option<(usize, f64)> = None;
                for &idx in &train_devs {
                    let cap = &caps[idx];
                    if !policy_permits(cap, job_owner_idx, job.visibility)
                        || cap.committed_vram + 1e-9 < job.min_vram_gb
                        || cap.remaining_mins + 1e-9 < job.est_mins
                    {
                        continue;
                    }
                    let score = cap.vram_x_tok_s;
                    let is_better = match best {
                        None => true,
                        Some((best_idx, best_score)) => match score.total_cmp(&best_score) {
                            std::cmp::Ordering::Greater => true,
                            std::cmp::Ordering::Less => false,
                            std::cmp::Ordering::Equal => {
                                manifest.devices[best_idx].device_id
                                    >= manifest.devices[idx].device_id
                            }
                        },
                    };
                    if is_better {
                        best = Some((idx, score));
                    }
                }

                if let Some((idx, _)) = best {
                    let cap = &mut caps[idx];
                    let alloc = job.est_mins.min(cap.remaining_mins);
                    cap.remaining_mins = (cap.remaining_mins - alloc).max(0.0);
                    cap.assign_count += 1;
                    compact_assignments.push(CompactAssignment {
                        job_idx: job_idx_u32,
                        dev_idx: idx as u32,
                        assigned_units: job.total_units.max(1),
                        fraction: 1.0,
                        allocated_mins: alloc,
                        allocated_storage_gb: 0,
                    });
                } else {
                    unscheduled.push(UnscheduledJob {
                        job_id: job.job_id.clone(),
                        job_class: job.job_class,
                        reason: format!(
                            "no eligible online training device meeting committed VRAM >= {:.1}GB, mins >= {:.1}, visibility {:?}",
                            job.min_vram_gb, job.est_mins, job.visibility
                        ),
                    });
                }
            }
            FleetJobClass::LongCtx128k => {
                let mut best: Option<(usize, f64, f64)> = None;
                for &idx in &longctx_devs {
                    let cap = &caps[idx];
                    if !policy_permits(cap, job_owner_idx, job.visibility)
                        || cap.committed_vram + 1e-9 < job.min_vram_gb
                        || cap.remaining_mins + 1e-9 < job.est_mins
                    {
                        continue;
                    }
                    let is_better = match best {
                        None => true,
                        Some((best_idx, best_tok, best_vram)) => {
                            match cap
                                .committed_tok_s
                                .total_cmp(&best_tok)
                                .then_with(|| cap.committed_vram.total_cmp(&best_vram))
                            {
                                std::cmp::Ordering::Greater => true,
                                std::cmp::Ordering::Less => false,
                                std::cmp::Ordering::Equal => {
                                    manifest.devices[best_idx].device_id
                                        >= manifest.devices[idx].device_id
                                }
                            }
                        }
                    };
                    if is_better {
                        best = Some((idx, cap.committed_tok_s, cap.committed_vram));
                    }
                }

                if let Some((idx, _, _)) = best {
                    let cap = &mut caps[idx];
                    let alloc = job.est_mins.min(cap.remaining_mins);
                    cap.remaining_mins = (cap.remaining_mins - alloc).max(0.0);
                    cap.assign_count += 1;
                    compact_assignments.push(CompactAssignment {
                        job_idx: job_idx_u32,
                        dev_idx: idx as u32,
                        assigned_units: job.total_units.max(1),
                        fraction: 1.0,
                        allocated_mins: alloc,
                        allocated_storage_gb: 0,
                    });
                } else {
                    unscheduled.push(UnscheduledJob {
                        job_id: job.job_id.clone(),
                        job_class: job.job_class,
                        reason: format!(
                            "no eligible online supports_128k=true device meeting committed VRAM >= {:.1}GB, mins >= {:.1}",
                            job.min_vram_gb, job.est_mins
                        ),
                    });
                }
            }
            FleetJobClass::EvalShard
            | FleetJobClass::RolloutShard
            | FleetJobClass::CmaEsTier1 => {
                eligible.clear();
                let mut total_cap = 0.0f64;
                let min_vram = job.min_vram_gb;

                match job.visibility {
                    JobVisibility::Private => {
                        for &idx in &compute_devs {
                            let cap = &caps[idx];
                            if cap.owner_idx == job_owner_idx
                                && cap.committed_vram + 1e-9 >= min_vram
                                && cap.remaining_mins > 0.0
                            {
                                let c = cap.committed_tok_s * cap.remaining_mins;
                                total_cap += c;
                                eligible.push((idx, c));
                            }
                        }
                    }
                    JobVisibility::OrgProject => {
                        for &idx in &compute_devs {
                            let cap = &caps[idx];
                            if (cap.owner_idx == job_owner_idx
                                || cap.share_policy != SharePolicy::LocalOnly)
                                && cap.committed_vram + 1e-9 >= min_vram
                                && cap.remaining_mins > 0.0
                            {
                                let c = cap.committed_tok_s * cap.remaining_mins;
                                total_cap += c;
                                eligible.push((idx, c));
                            }
                        }
                    }
                    JobVisibility::Public => {
                        for &idx in &compute_devs {
                            let cap = &caps[idx];
                            if (cap.owner_idx == job_owner_idx
                                || cap.share_policy == SharePolicy::PublicUniformSubspace)
                                && cap.committed_vram + 1e-9 >= min_vram
                                && cap.remaining_mins > 0.0
                            {
                                let c = cap.committed_tok_s * cap.remaining_mins;
                                total_cap += c;
                                eligible.push((idx, c));
                            }
                        }
                    }
                }

                if eligible.is_empty() || total_cap <= 0.0 {
                    unscheduled.push(UnscheduledJob {
                        job_id: job.job_id.clone(),
                        job_class: job.job_class,
                        reason: format!(
                            "no eligible online compute devices for {:?} (visibility={:?})",
                            job.job_class, job.visibility
                        ),
                    });
                    continue;
                }

                let units_total = job.total_units.max(1);
                let units_total_f64 = units_total as f64;
                let elig_len = eligible.len();
                let last_pos = elig_len - 1;
                let mut assigned_so_far: u64 = 0;
                compact_assignments.reserve(elig_len);
                for (pos, &(dev_idx, cap_val)) in eligible.iter().enumerate() {
                    let frac = cap_val / total_cap;
                    let units = if pos == last_pos {
                        units_total.saturating_sub(assigned_so_far)
                    } else {
                        (units_total_f64 * frac).round() as u64
                    };
                    assigned_so_far = assigned_so_far.saturating_add(units);

                    let cap = &mut caps[dev_idx];
                    let need_mins = (job.est_mins * frac).min(cap.remaining_mins);
                    cap.remaining_mins = (cap.remaining_mins - need_mins).max(0.0);
                    cap.assign_count += 1;
                    compact_assignments.push(CompactAssignment {
                        job_idx: job_idx_u32,
                        dev_idx: dev_idx as u32,
                        assigned_units: units,
                        fraction: frac,
                        allocated_mins: need_mins,
                        allocated_storage_gb: 0,
                    });
                }
            }
            FleetJobClass::StoragePin => {
                let mut best: Option<(usize, u32)> = None;
                for &idx in &storage_devs {
                    let cap = &caps[idx];
                    if !policy_permits(cap, job_owner_idx, job.visibility)
                        || cap.remaining_storage_gb < job.storage_gb
                    {
                        continue;
                    }
                    if let Some(ref p) = job.oss_project {
                        let dev_oss = &manifest.devices[idx].oss_projects;
                        if !dev_oss.is_empty() && !dev_oss.iter().any(|x| x == p) {
                            continue;
                        }
                    }
                    let is_better = match best {
                        None => true,
                        Some((best_idx, best_storage)) => {
                            match cap.remaining_storage_gb.cmp(&best_storage) {
                                std::cmp::Ordering::Greater => true,
                                std::cmp::Ordering::Less => false,
                                std::cmp::Ordering::Equal => {
                                    manifest.devices[best_idx].device_id
                                        >= manifest.devices[idx].device_id
                                }
                            }
                        }
                    };
                    if is_better {
                        best = Some((idx, cap.remaining_storage_gb));
                    }
                }

                if let Some((idx, _)) = best {
                    let cap = &mut caps[idx];
                    cap.remaining_storage_gb -= job.storage_gb;
                    cap.assign_count += 1;
                    compact_assignments.push(CompactAssignment {
                        job_idx: job_idx_u32,
                        dev_idx: idx as u32,
                        assigned_units: job.total_units.max(1),
                        fraction: 1.0,
                        allocated_mins: 0.0,
                        allocated_storage_gb: job.storage_gb,
                    });
                } else {
                    unscheduled.push(UnscheduledJob {
                        job_id: job.job_id.clone(),
                        job_class: job.job_class,
                        reason: format!(
                            "no eligible online storage device with provide_storage=true and available committed storage >= {}GB",
                            job.storage_gb
                        ),
                    });
                }
            }
        }
    }

    let mut total_committed_mins = 0.0f64;
    let mut total_used_mins = 0.0f64;
    let mut predicted_makespan_mins = 0.0f64;
    for c in &caps {
        total_committed_mins += c.committed_mins;
        let used = (c.committed_mins - c.remaining_mins).max(0.0);
        total_used_mins += used;
        if used > predicted_makespan_mins {
            predicted_makespan_mins = used;
        }
    }
    let utilization_pct = if total_committed_mins > 0.0 {
        (total_used_mins / total_committed_mins) * 100.0
    } else {
        0.0
    };

    // Build CSR index mapping each device `d` -> slice of `compact_assignments` indices
    // in exact scheduling order, enabling zero-contention parallel materialization.
    let mut dev_offsets: Vec<usize> = Vec::with_capacity(n_devs + 1);
    let mut running_offset = 0usize;
    dev_offsets.push(0);
    for c in &caps {
        running_offset += c.assign_count as usize;
        dev_offsets.push(running_offset);
    }
    let mut dev_cursors: Vec<usize> = dev_offsets[..n_devs].to_vec();
    let mut dev_ca_indices: Vec<u32> = vec![0u32; compact_assignments.len()];
    for (ca_idx, ca) in compact_assignments.iter().enumerate() {
        let d = ca.dev_idx as usize;
        let slot = dev_cursors[d];
        dev_ca_indices[slot] = ca_idx as u32;
        dev_cursors[d] = slot + 1;
    }

    let build_assign_chunk = |slice: &[CompactAssignment]| -> Vec<ShardAssignment> {
        let mut out = Vec::with_capacity(slice.len());
        for ca in slice {
            let job = &jobs[ca.job_idx as usize];
            let dev = &manifest.devices[ca.dev_idx as usize];
            out.push(ShardAssignment {
                job_id: job.job_id.clone(),
                job_class: job.job_class,
                device_id: dev.device_id.clone(),
                assigned_units: ca.assigned_units,
                fraction: ca.fraction,
                allocated_mins: ca.allocated_mins,
                allocated_storage_gb: ca.allocated_storage_gb,
                predicted_completion_mins: ca.allocated_mins,
            });
        }
        out
    };

    let build_dev_chunk = |range: std::ops::Range<usize>| -> Result<Vec<DeviceScheduleReport>> {
        let mut out = Vec::with_capacity(range.len());
        for idx in range {
            let dev = &manifest.devices[idx];
            let cap = &caps[idx];
            let alloc_storage_gb = cap.committed_storage_gb - cap.remaining_storage_gb;
            let used_mins = (cap.committed_mins - cap.remaining_mins).max(0.0);
            let dev_util = if cap.committed_mins > 0.0 {
                (used_mins / cap.committed_mins) * 100.0
            } else {
                0.0
            };
            let payout = estimate_device_fair_payout(
                dev,
                used_mins,
                alloc_storage_gb,
                cap.committed_vram,
                cap.committed_tok_s,
                rates,
            );
            let split = compute_daily_auto_stake_split(
                dev.reward_mode,
                payout.estimated_daily_payout_usd,
                ai_usd_price,
                dev.auto_stake_pct,
            )?;

            let (u_start, u_len) = utc_spans[idx];
            let u_slice = &utc_raw_intervals[u_start as usize..(u_start as usize + u_len as usize)];
            let mut utc_24h_windows = Vec::with_capacity(u_slice.len());
            for &[s, e] in u_slice {
                utc_24h_windows.push(UtcWindowSummary {
                    start_utc: format_hhmm(s),
                    end_utc: format_hhmm(e),
                    start_utc_min: s,
                    end_utc_min: e,
                    active_mins: e - s,
                });
            }

            let ca_slice = &dev_ca_indices[dev_offsets[idx]..dev_offsets[idx + 1]];
            let mut dev_assignments = Vec::with_capacity(ca_slice.len());
            for &ca_idx in ca_slice {
                let ca = &compact_assignments[ca_idx as usize];
                let job = &jobs[ca.job_idx as usize];
                dev_assignments.push(ShardAssignment {
                    job_id: job.job_id.clone(),
                    job_class: job.job_class,
                    device_id: dev.device_id.clone(),
                    assigned_units: ca.assigned_units,
                    fraction: ca.fraction,
                    allocated_mins: ca.allocated_mins,
                    allocated_storage_gb: ca.allocated_storage_gb,
                    predicted_completion_mins: ca.allocated_mins,
                });
            }

            out.push(DeviceScheduleReport {
                device_id: dev.device_id.clone(),
                owner_id: dev.owner_id.clone(),
                arch: dev.arch,
                status: dev.status,
                share_policy: dev.share_policy,
                reward_mode: dev.reward_mode,
                share_anonymous_learnings: dev.share_anonymous_learnings,
                provide_compute: dev.provide_compute,
                provide_storage: dev.provide_storage,
                paused_for_battery: dev.is_paused_for_battery(),
                poui_verified: dev.poui_verified,
                oss_projects: dev.oss_projects.clone(),
                auto_stake_pct: dev.auto_stake_pct,
                supports_training: dev.supports_training,
                supports_128k: dev.supports_128k,
                raw_vram_gb: dev.vram_gb,
                committed_vram_gb: cap.committed_vram,
                raw_tok_s: dev.measured_tok_s,
                committed_tok_s: cap.committed_tok_s,
                committed_usable_mins: cap.committed_mins,
                allocated_mins: used_mins,
                remaining_mins: cap.remaining_mins,
                utilization_pct: dev_util,
                committed_storage_gb: cap.committed_storage_gb,
                allocated_storage_gb: alloc_storage_gb,
                remaining_storage_gb: cap.remaining_storage_gb,
                resource_commit: dev.resource_commit.clone(),
                fair_market_payout: payout,
                daily_auto_stake_split: split,
                utc_24h_windows,
                assignments: dev_assignments,
            });
        }
        Ok(out)
    };

    let (all_assignments, device_timelines) =
        if compact_assignments.len() >= 4096 || n_devs >= 1024 {
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(2, 8);
            let assign_threads = (threads / 2).max(1);
            let dev_threads = (threads - assign_threads).max(1);
            let assign_chunk_len = compact_assignments.len().div_ceil(assign_threads).max(1);
            let dev_chunk_len = n_devs.div_ceil(dev_threads).max(1);

            std::thread::scope(|s| -> Result<(Vec<ShardAssignment>, Vec<DeviceScheduleReport>)> {
                let mut assign_handles = Vec::with_capacity(assign_threads);
                for chunk in compact_assignments.chunks(assign_chunk_len) {
                    assign_handles.push(s.spawn(move || build_assign_chunk(chunk)));
                }
                let mut dev_handles = Vec::with_capacity(dev_threads);
                let mut start = 0usize;
                while start < n_devs {
                    let end = (start + dev_chunk_len).min(n_devs);
                    dev_handles.push(s.spawn(move || build_dev_chunk(start..end)));
                    start = end;
                }

                let mut all_assignments = Vec::with_capacity(compact_assignments.len());
                for h in assign_handles {
                    all_assignments.extend(
                        h.join()
                            .expect("fleet assignment builder thread panicked"),
                    );
                }
                let mut device_timelines = Vec::with_capacity(n_devs);
                for h in dev_handles {
                    device_timelines.extend(
                        h.join()
                            .expect("fleet device timeline builder thread panicked")?,
                    );
                }
                Ok((all_assignments, device_timelines))
            })?
        } else {
            let all = build_assign_chunk(&compact_assignments);
            let devs = build_dev_chunk(0..n_devs)?;
            (all, devs)
        };

    // Deterministic exact left-to-right summary accumulation in canonical 0..n_devs order.
    let mut tier_counts = [0usize; 4];
    let mut free_plan_oss_storage_gb: u32 = 0;
    let mut anonymous_learning_contributors: usize = 0;
    let mut free_plan_higher_limits_devices: usize = 0;
    let mut total_committed_storage_gb: u32 = 0;
    let mut total_allocated_storage_gb: u32 = 0;
    let mut total_committed_vram_gb: f64 = 0.0;
    let mut total_committed_tok_s: f64 = 0.0;
    let mut total_estimated_daily_payout_usd: f64 = 0.0;
    let mut total_ai_micro: u64 = 0;
    let mut total_auto_staked_si_micro: u64 = 0;
    let mut total_liquid_ai_micro: u64 = 0;
    let mut total_dust_micro: u64 = 0;
    let mut total_platform_credits_usd: f64 = 0.0;

    for dt in &device_timelines {
        match dt.reward_mode {
            RewardMode::FreePlanCredits => {
                tier_counts[0] += 1;
                free_plan_oss_storage_gb =
                    free_plan_oss_storage_gb.saturating_add(dt.committed_storage_gb);
            }
            RewardMode::FreePlanHigherLimits => {
                tier_counts[1] += 1;
                free_plan_higher_limits_devices += 1;
            }
            RewardMode::MineAiAndAutoStakeSi => tier_counts[2] += 1,
            RewardMode::SplitCreditsAndAi => tier_counts[3] += 1,
        }
        if dt.share_anonymous_learnings {
            anonymous_learning_contributors += 1;
        }
        total_committed_storage_gb =
            total_committed_storage_gb.saturating_add(dt.committed_storage_gb);
        total_allocated_storage_gb =
            total_allocated_storage_gb.saturating_add(dt.allocated_storage_gb);
        total_committed_vram_gb += dt.committed_vram_gb;
        total_committed_tok_s += dt.committed_tok_s;
        total_estimated_daily_payout_usd += dt.fair_market_payout.estimated_daily_payout_usd;
        total_ai_micro = total_ai_micro.saturating_add(dt.daily_auto_stake_split.total_ai_micro);
        total_auto_staked_si_micro = total_auto_staked_si_micro
            .saturating_add(dt.daily_auto_stake_split.auto_staked_si_micro);
        total_liquid_ai_micro =
            total_liquid_ai_micro.saturating_add(dt.daily_auto_stake_split.liquid_ai_micro);
        total_dust_micro =
            total_dust_micro.saturating_add(dt.daily_auto_stake_split.dust_micro);
        total_platform_credits_usd += dt.daily_auto_stake_split.platform_credits_usd;
    }

    const TIER_NAMES: [&str; 4] = [
        "FreePlanCredits",
        "FreePlanHigherLimits",
        "MineAiAndAutoStakeSi",
        "SplitCreditsAndAi",
    ];
    let mut reward_tier_counts = BTreeMap::new();
    for (i, &cnt) in tier_counts.iter().enumerate() {
        if cnt > 0 {
            reward_tier_counts.insert(TIER_NAMES[i].to_string(), cnt);
        }
    }

    let capacity_summary = FleetCapacitySummary {
        total_committed_vram_gb,
        total_committed_tok_s,
        total_committed_mins,
        total_allocated_mins: total_used_mins,
        total_committed_storage_gb,
        total_allocated_storage_gb,
        free_plan_oss_storage_gb,
        anonymous_learning_contributors,
        free_plan_higher_limits_devices,
        total_estimated_daily_payout_usd,
        total_ai_micro,
        total_auto_staked_si_micro,
        total_liquid_ai_micro,
        total_dust_micro,
        total_platform_credits_usd,
        reward_tier_counts,
    };

    let follow_the_sun_utc =
        compute_follow_the_sun_coverage_from_merged(merge_utc_diff(&fts_diff, fts_min_s, fts_max_e));

    Ok(FleetScheduleReport {
        schema_version: FLEET_SCHEDULE_SCHEMA_VERSION.to_string(),
        generated_at_utc: Utc::now().to_rfc3339(),
        settlement_chain_id: HANZO_MAINNET_CHAIN_ID,
        poui_settlement_contract: POUI_SETTLEMENT_CONTRACT.to_string(),
        ai_usd_price,
        devices_total: n_devs,
        devices_schedulable,
        jobs_requested: jobs.len(),
        assignments_count: all_assignments.len(),
        unscheduled_count: unscheduled.len(),
        fleet_utilization_pct: utilization_pct,
        predicted_completion_mins: predicted_makespan_mins,
        follow_the_sun_utc,
        market_rate_schedule: rates.clone(),
        capacity_summary,
        device_timelines,
        assignments: all_assignments,
        unscheduled,
    })
}

/// CLI entrypoint helper for `hanzo-evo fleet`.
pub fn run_fleet(
    manifest_path: Option<&Path>,
    ai_usd_price: f64,
    out_path: Option<&Path>,
    sample_manifest: bool,
) -> Result<serde_json::Value> {
    if sample_manifest {
        let sample = FleetDevicesManifest::sample();
        let val = serde_json::to_value(&sample)?;
        if let Some(out) = out_path {
            let bytes = serde_json::to_vec_pretty(&sample)?;
            write_bytes_atomic(out, &bytes)?;
        }
        return Ok(val);
    }

    let Some(path) = manifest_path else {
        bail!("--manifest <fleet_devices.json> is required (or pass --sample-manifest)");
    };
    let manifest = FleetDevicesManifest::load(path)?;
    let jobs = if !manifest.jobs.is_empty() {
        manifest.jobs.clone()
    } else {
        let default_owner = manifest
            .devices
            .first()
            .map(|d| d.owner_id.as_str())
            .unwrap_or("hanzo-fleet");
        default_fleet_jobs(default_owner)
    };
    let report = plan_fleet_schedule_with_rates(
        &manifest,
        &jobs,
        &MarketRateSchedule::default(),
        ai_usd_price,
    )?;
    if let Some(out) = out_path {
        let bytes = serde_json::to_vec_pretty(&report)?;
        write_bytes_atomic(out, &bytes)?;
    }
    Ok(serde_json::to_value(&report)?)
}
