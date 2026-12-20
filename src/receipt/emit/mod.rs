//! The receipts the harness writes for itself: `hanzo eval run` (`eval`) and `hanzo rsi run` (`rsi`).
//!
//! Both are the harness's own record of its own run. They are role `smoke` unless the run was given
//! a registered design, and nothing stands between the harness and the model to vouch for them.

pub mod eval;
pub mod rsi;

/// What the harness did not record, as a digest: the SHA-256 of these bytes.
pub const NOT_RECORDED: &[u8] = b"not recorded";

/// How the engine of a run was reached.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reach {
    Loopback,
    Lan,
    Gateway,
    Mock,
}

impl Reach {
    pub fn name(self) -> &'static str {
        match self {
            Reach::Loopback => "loopback",
            Reach::Lan => "lan",
            Reach::Gateway => "gateway",
            Reach::Mock => "mock",
        }
    }
}

/// Micro-dollars: a receipt holds no float.
pub fn micros(usd: f64) -> i64 {
    (usd * 1e6).round() as i64
}

/// The commit this harness was built from and whether its tree was dirty: null when the build knew
/// neither (`build.rs`).
pub fn built_from() -> (serde_json::Value, serde_json::Value) {
    (option_env!("HANZO_GEN_COMMIT").map_or(serde_json::Value::Null, |c| serde_json::json!(c)), option_env!("HANZO_GEN_DIRTY").map_or(serde_json::Value::Null, |d| serde_json::json!(d == "true")))
}
