//! Hanzo Gen evals.
//!
//! `hanzo eval run` and `hanzo eval show` are a thin client of the cloud (`remote.rs`): a score is
//! made by `POST /v1/eval/runs` on the cloud, never here. This module holds the placement guard and
//! the credential that client signs in with (`cloud.rs`) and the BFV key primitives (`fhe.rs`).

mod cloud;
pub mod fhe;
pub(crate) mod remote;

pub use cloud::{
    check_cloud_egress_env, check_cloud_egress_policy, resolve_cloud_auth, PlacementPolicyError,
};
pub use fhe::{BfvCiphertext, BfvKeyPair, BfvPublicKey, BfvSecretKey};
