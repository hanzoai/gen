//! HIP-0310 §6.1 / §7.1–§7.3 / §8.2 7-Resource Fair Market-Rate Fleet Scheduler,
//! Multi-Timezone Follow-the-Sun UTC Coverage, Strict Private Job Isolation,
//! Fail-Closed `w_PoUI = 0`, and Zero-Dust Daily `AI -> Auto-Stake -> SI` Split
//! (`hanzo-evo fleet`).
//!
//! Pure Rust, zero external dependencies beyond workspace crates, zero env var reads.

use std::collections::BTreeMap;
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
pub fn parse_hhmm(s: &str) -> Result<u32> {
    let trimmed = s.trim();
    let Some((hh_str, mm_str)) = trimmed.split_once(':') else {
        bail!("invalid HH:MM time '{s}' (missing ':')");
    };
    if hh_str.len() != 2
        || mm_str.len() != 2
        || !hh_str.bytes().all(|b| b.is_ascii_digit())
        || !mm_str.bytes().all(|b| b.is_ascii_digit())
    {
        bail!("invalid HH:MM time '{s}'");
    }
    let hh: u32 = hh_str.parse()?;
    let mm: u32 = mm_str.parse()?;
    if hh == 24 && mm == 0 {
        return Ok(1440);
    }
    if hh > 23 || mm > 59 {
        bail!("out-of-range HH:MM time '{s}'");
    }
    Ok(hh * 60 + mm)
}

/// Format minutes from midnight (`0..=1440`) into `"HH:MM"` (`1440` -> `"24:00"`).
pub fn format_hhmm(mins: u32) -> String {
    if mins == 1440 {
        return "24:00".to_string();
    }
    let m = mins % 1440;
    format!("{:02}:{:02}", m / 60, m % 60)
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

    pub fn usable_mins(&self) -> Result<u32> {
        let dur = self.raw_duration_mins()?;
        Ok(dur.saturating_sub(self.winddown_mins))
    }

    /// Converts the active compute window (excluding winddown) into 1 or 2 `[start_utc, end_utc]`
    /// intervals within `0..=1440` UTC minutes, handling timezone & midnight wraps cleanly.
    pub fn utc_active_intervals(&self) -> Result<Vec<[u32; 2]>> {
        let usable = self.usable_mins()?;
        if usable == 0 {
            return Ok(Vec::new());
        }
        let s_local = parse_hhmm(&self.start_hhmm)? as i32;
        let s_utc = (s_local - self.tz_offset_mins).rem_euclid(1440) as u32;
        let usable_clamped = usable.min(1440);
        let e_utc_unwrapped = s_utc + usable_clamped;
        if e_utc_unwrapped <= 1440 {
            Ok(vec![[s_utc, e_utc_unwrapped]])
        } else {
            Ok(vec![[s_utc, 1440], [0, e_utc_unwrapped - 1440]])
        }
    }
}

/// Merge arbitrary `[start_min, end_min]` intervals in `0..=1440` UTC into sorted,
/// disjoint, coalesced intervals.
pub fn merge_utc_intervals(intervals: &[[u32; 2]]) -> Vec<[u32; 2]> {
    let mut cleaned: Vec<[u32; 2]> = intervals
        .iter()
        .filter_map(|&[s, e]| {
            let cs = s.min(1440);
            let ce = e.min(1440);
            (cs < ce).then_some([cs, ce])
        })
        .collect();
    cleaned.sort_by_key(|&[s, e]| (s, e));
    let mut merged: Vec<[u32; 2]> = Vec::new();
    for [s, e] in cleaned {
        if let Some(last) = merged.last_mut() {
            if s <= last[1] {
                last[1] = last[1].max(e);
                continue;
            }
        }
        merged.push([s, e]);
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
    let merged = merge_utc_intervals(intervals);
    let covered_mins: u32 = merged.iter().map(|&[s, e]| e - s).sum::<u32>().min(1440);
    let uncovered_mins = 1440u32.saturating_sub(covered_mins);
    let coverage_pct = (f64::from(covered_mins) / 1440.0) * 100.0;
    let merged_utc_intervals = merged
        .into_iter()
        .map(|[s, e]| UtcWindowSummary {
            start_utc: format_hhmm(s),
            end_utc: format_hhmm(e),
            start_utc_min: s,
            end_utc_min: e,
            active_mins: e - s,
        })
        .collect();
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
    pub fn validate(&self) -> Result<()> {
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
    manifest.validate()?;
    if !ai_usd_price.is_finite() || ai_usd_price <= 0.0 {
        bail!("--ai-usd-price must be finite and > 0.0, got {ai_usd_price}");
    }

    struct DevState {
        dev: LinkedDevice,
        committed_vram: f64,
        committed_tok_s: f64,
        committed_mins: f64,
        remaining_mins: f64,
        committed_storage_gb: u32,
        remaining_storage_gb: u32,
        utc_timeline: Vec<UtcWindowSummary>,
        assignments: Vec<ShardAssignment>,
    }

    let mut states: Vec<DevState> = Vec::with_capacity(manifest.devices.len());
    let mut active_compute_utc_intervals: Vec<[u32; 2]> = Vec::new();

    for dev in &manifest.devices {
        let committed_mins = dev.committed_usable_mins()?;
        let committed_storage = dev.committed_storage_gb();
        let utc_timeline = dev.utc_timeline_summaries()?;
        if dev.status.is_schedulable() && dev.provide_compute && !dev.is_paused_for_battery() {
            for w in &utc_timeline {
                active_compute_utc_intervals.push([w.start_utc_min, w.end_utc_min]);
            }
        }
        states.push(DevState {
            committed_vram: dev.committed_vram_gb(),
            committed_tok_s: dev.committed_tok_s(),
            committed_mins,
            remaining_mins: committed_mins,
            committed_storage_gb: committed_storage,
            remaining_storage_gb: committed_storage,
            utc_timeline,
            assignments: Vec::new(),
            dev: dev.clone(),
        });
    }

    let mut all_assignments: Vec<ShardAssignment> = Vec::new();
    let mut unscheduled: Vec<UnscheduledJob> = Vec::new();

    for job in jobs {
        match job.job_class {
            FleetJobClass::Train => {
                let best = states
                    .iter()
                    .enumerate()
                    .filter(|(_, st)| {
                        device_permits_job(&st.dev, job)
                            && st.dev.provide_compute
                            && st.dev.supports_training
                            && st.committed_vram + 1e-9 >= job.min_vram_gb
                            && st.remaining_mins + 1e-9 >= job.est_mins
                    })
                    .max_by(|(_, a), (_, b)| {
                        (a.committed_vram * a.committed_tok_s)
                            .total_cmp(&(b.committed_vram * b.committed_tok_s))
                            .then_with(|| b.dev.device_id.cmp(&a.dev.device_id))
                    })
                    .map(|(i, _)| i);

                if let Some(idx) = best {
                    let st = &mut states[idx];
                    let alloc = job.est_mins.min(st.remaining_mins);
                    st.remaining_mins = (st.remaining_mins - alloc).max(0.0);
                    let a = ShardAssignment {
                        job_id: job.job_id.clone(),
                        job_class: job.job_class,
                        device_id: st.dev.device_id.clone(),
                        assigned_units: job.total_units.max(1),
                        fraction: 1.0,
                        allocated_mins: alloc,
                        allocated_storage_gb: 0,
                        predicted_completion_mins: alloc,
                    };
                    st.assignments.push(a.clone());
                    all_assignments.push(a);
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
                let best = states
                    .iter()
                    .enumerate()
                    .filter(|(_, st)| {
                        device_permits_job(&st.dev, job)
                            && st.dev.provide_compute
                            && st.dev.supports_128k
                            && st.committed_vram + 1e-9 >= job.min_vram_gb
                            && st.remaining_mins + 1e-9 >= job.est_mins
                    })
                    .max_by(|(_, a), (_, b)| {
                        a.committed_tok_s
                            .total_cmp(&b.committed_tok_s)
                            .then_with(|| a.committed_vram.total_cmp(&b.committed_vram))
                            .then_with(|| b.dev.device_id.cmp(&a.dev.device_id))
                    })
                    .map(|(i, _)| i);

                if let Some(idx) = best {
                    let st = &mut states[idx];
                    let alloc = job.est_mins.min(st.remaining_mins);
                    st.remaining_mins = (st.remaining_mins - alloc).max(0.0);
                    let a = ShardAssignment {
                        job_id: job.job_id.clone(),
                        job_class: job.job_class,
                        device_id: st.dev.device_id.clone(),
                        assigned_units: job.total_units.max(1),
                        fraction: 1.0,
                        allocated_mins: alloc,
                        allocated_storage_gb: 0,
                        predicted_completion_mins: alloc,
                    };
                    st.assignments.push(a.clone());
                    all_assignments.push(a);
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
                let eligible: Vec<(usize, f64)> = states
                    .iter()
                    .enumerate()
                    .filter(|(_, st)| {
                        device_permits_job(&st.dev, job)
                            && st.dev.provide_compute
                            && st.committed_vram + 1e-9 >= job.min_vram_gb
                            && st.remaining_mins > 0.0
                            && st.committed_tok_s > 0.0
                    })
                    .map(|(i, st)| (i, st.committed_tok_s * st.remaining_mins))
                    .collect();

                let total_cap: f64 = eligible.iter().map(|(_, c)| *c).sum();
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
                let mut assigned_so_far: u64 = 0;
                for (pos, &(dev_idx, cap)) in eligible.iter().enumerate() {
                    let frac = cap / total_cap;
                    let units = if pos + 1 == eligible.len() {
                        units_total.saturating_sub(assigned_so_far)
                    } else {
                        ((units_total as f64) * frac).round() as u64
                    };
                    assigned_so_far = assigned_so_far.saturating_add(units);

                    let st = &mut states[dev_idx];
                    let need_mins = (job.est_mins * frac).min(st.remaining_mins);
                    st.remaining_mins = (st.remaining_mins - need_mins).max(0.0);
                    let a = ShardAssignment {
                        job_id: job.job_id.clone(),
                        job_class: job.job_class,
                        device_id: st.dev.device_id.clone(),
                        assigned_units: units,
                        fraction: frac,
                        allocated_mins: need_mins,
                        allocated_storage_gb: 0,
                        predicted_completion_mins: need_mins,
                    };
                    st.assignments.push(a.clone());
                    all_assignments.push(a);
                }
            }
            FleetJobClass::StoragePin => {
                let best = states
                    .iter()
                    .enumerate()
                    .filter(|(_, st)| {
                        device_permits_job(&st.dev, job)
                            && st.dev.provide_storage
                            && st.remaining_storage_gb >= job.storage_gb
                            && match &job.oss_project {
                                Some(p) if !st.dev.oss_projects.is_empty() => {
                                    st.dev.oss_projects.iter().any(|x| x == p)
                                }
                                _ => true,
                            }
                    })
                    .max_by(|(_, a), (_, b)| {
                        a.remaining_storage_gb
                            .cmp(&b.remaining_storage_gb)
                            .then_with(|| b.dev.device_id.cmp(&a.dev.device_id))
                    })
                    .map(|(i, _)| i);

                if let Some(idx) = best {
                    let st = &mut states[idx];
                    st.remaining_storage_gb -= job.storage_gb;
                    let a = ShardAssignment {
                        job_id: job.job_id.clone(),
                        job_class: job.job_class,
                        device_id: st.dev.device_id.clone(),
                        assigned_units: job.total_units.max(1),
                        fraction: 1.0,
                        allocated_mins: 0.0,
                        allocated_storage_gb: job.storage_gb,
                        predicted_completion_mins: 0.0,
                    };
                    st.assignments.push(a.clone());
                    all_assignments.push(a);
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

    let total_committed_mins: f64 = states.iter().map(|s| s.committed_mins).sum();
    let total_used_mins: f64 = states
        .iter()
        .map(|s| (s.committed_mins - s.remaining_mins).max(0.0))
        .sum();
    let utilization_pct = if total_committed_mins > 0.0 {
        (total_used_mins / total_committed_mins) * 100.0
    } else {
        0.0
    };
    let predicted_makespan_mins = states
        .iter()
        .map(|s| (s.committed_mins - s.remaining_mins).max(0.0))
        .fold(0.0f64, f64::max);

    let mut reward_tier_counts: BTreeMap<String, usize> = BTreeMap::new();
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

    let mut device_timelines = Vec::with_capacity(states.len());
    for st in states {
        let tier_key = format!("{:?}", st.dev.reward_mode);
        *reward_tier_counts.entry(tier_key).or_insert(0) += 1;
        if st.dev.reward_mode == RewardMode::FreePlanCredits {
            free_plan_oss_storage_gb =
                free_plan_oss_storage_gb.saturating_add(st.committed_storage_gb);
        }
        if st.dev.reward_mode == RewardMode::FreePlanHigherLimits {
            free_plan_higher_limits_devices += 1;
        }
        if st.dev.share_anonymous_learnings {
            anonymous_learning_contributors += 1;
        }
        total_committed_storage_gb =
            total_committed_storage_gb.saturating_add(st.committed_storage_gb);
        let alloc_storage_gb = st.committed_storage_gb - st.remaining_storage_gb;
        total_allocated_storage_gb = total_allocated_storage_gb.saturating_add(alloc_storage_gb);
        total_committed_vram_gb += st.committed_vram;
        total_committed_tok_s += st.committed_tok_s;

        let used_mins = (st.committed_mins - st.remaining_mins).max(0.0);
        let dev_util = if st.committed_mins > 0.0 {
            (used_mins / st.committed_mins) * 100.0
        } else {
            0.0
        };
        let payout = estimate_device_fair_payout(
            &st.dev,
            used_mins,
            alloc_storage_gb,
            st.committed_vram,
            st.committed_tok_s,
            rates,
        );
        let split = compute_daily_auto_stake_split(
            st.dev.reward_mode,
            payout.estimated_daily_payout_usd,
            ai_usd_price,
            st.dev.auto_stake_pct,
        )?;
        total_estimated_daily_payout_usd += payout.estimated_daily_payout_usd;
        total_ai_micro = total_ai_micro.saturating_add(split.total_ai_micro);
        total_auto_staked_si_micro =
            total_auto_staked_si_micro.saturating_add(split.auto_staked_si_micro);
        total_liquid_ai_micro = total_liquid_ai_micro.saturating_add(split.liquid_ai_micro);
        total_dust_micro = total_dust_micro.saturating_add(split.dust_micro);
        total_platform_credits_usd += split.platform_credits_usd;

        device_timelines.push(DeviceScheduleReport {
            device_id: st.dev.device_id.clone(),
            owner_id: st.dev.owner_id.clone(),
            arch: st.dev.arch,
            status: st.dev.status,
            share_policy: st.dev.share_policy,
            reward_mode: st.dev.reward_mode,
            share_anonymous_learnings: st.dev.share_anonymous_learnings,
            provide_compute: st.dev.provide_compute,
            provide_storage: st.dev.provide_storage,
            paused_for_battery: st.dev.is_paused_for_battery(),
            poui_verified: st.dev.poui_verified,
            oss_projects: st.dev.oss_projects.clone(),
            auto_stake_pct: st.dev.auto_stake_pct,
            supports_training: st.dev.supports_training,
            supports_128k: st.dev.supports_128k,
            raw_vram_gb: st.dev.vram_gb,
            committed_vram_gb: st.committed_vram,
            raw_tok_s: st.dev.measured_tok_s,
            committed_tok_s: st.committed_tok_s,
            committed_usable_mins: st.committed_mins,
            allocated_mins: used_mins,
            remaining_mins: st.remaining_mins,
            utilization_pct: dev_util,
            committed_storage_gb: st.committed_storage_gb,
            allocated_storage_gb: alloc_storage_gb,
            remaining_storage_gb: st.remaining_storage_gb,
            resource_commit: st.dev.resource_commit,
            fair_market_payout: payout,
            daily_auto_stake_split: split,
            utc_24h_windows: st.utc_timeline,
            assignments: st.assignments,
        });
    }

    let follow_the_sun_utc = compute_follow_the_sun_coverage(&active_compute_utc_intervals);

    Ok(FleetScheduleReport {
        schema_version: FLEET_SCHEDULE_SCHEMA_VERSION.to_string(),
        generated_at_utc: Utc::now().to_rfc3339(),
        settlement_chain_id: HANZO_MAINNET_CHAIN_ID,
        poui_settlement_contract: POUI_SETTLEMENT_CONTRACT.to_string(),
        ai_usd_price,
        devices_total: manifest.devices.len(),
        devices_schedulable: manifest
            .devices
            .iter()
            .filter(|d| d.status.is_schedulable())
            .count(),
        jobs_requested: jobs.len(),
        assignments_count: all_assignments.len(),
        unscheduled_count: unscheduled.len(),
        fleet_utilization_pct: utilization_pct,
        predicted_completion_mins: predicted_makespan_mins,
        follow_the_sun_utc,
        market_rate_schedule: rates.clone(),
        capacity_summary: FleetCapacitySummary {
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
        },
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
