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
