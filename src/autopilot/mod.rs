//! Native Rust `gen autopilot` (`surgical-1by1-autopilot-v1`):
//! 7-tuple deterministic evaluation cache, 13-gram + TF-IDF decontamination,
//! canonical 6-step surgical editing loop with `K = 5` watermark & unreadable
//! `P_reserved` gate, native HTTP control-plane client, and the improvement loop's two
//! commands: `propose` (file a candidate, pre-register its runs) and `gate` (judge them).

pub mod cache;
pub mod cli;
pub mod client;
pub mod decontam;
pub mod engine;
pub mod gate;
pub mod propose;
#[cfg(test)]
mod tests;

pub use cache::{CachedEvalOutcome, EvalCache, EvalCacheKey};
pub use client::{
    EvidenceRef, ExpectedRunReceipt, ExpectedRunRegistration, GpuActivityDispatch,
    GpuActivityReceipt, ResearchPlaneClient,
};
pub use decontam::{
    verify_decontamination, ContaminationHit, DecontamDocument, DecontamReport,
    DEFAULT_MAX_TFIDF_COSINE, DEFAULT_NGRAM_SIZE,
};
pub use engine::{
    run_surgical_autopilot, AutopilotConfig, AutopilotReport, DevEvaluator, DevItem, EvalResult,
    GateDecision, NegativeControlRecord, PatchProposer, ReservedGateOracle, ReservedGateVerdict,
    StepTrace, watermark_regressed, WatermarkCheck, AUTOPILOT_PROTOCOL_VERSION,
};
