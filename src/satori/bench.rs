//! ResidualBench (Arms A–F) and LexiconBench (iterated encode/decode transfer
//! over $k=1,5,10$ generations + cross-agent FinBij representation transfer).

use std::collections::BTreeMap;
use std::time::Instant;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::lexicon::{
    equiv, equiv_up_to_relabeling, hex_encode, ConceptId, EquivalenceReport, Lexicon,
    SemanticMorphism,
};
use super::witness::{
    concept_features_6d, decode_lexicon, encode_concept_cga, encode_lexicon, ResidualArm,
    WitnessPayload, WitnessedEncoding,
};

/// Measured numerical error between original 6D/CGA coordinates and decoded coordinates.
fn measure_numerical_errors(orig: &Lexicon, dec: &Lexicon, enc: &WitnessedEncoding) -> (f64, f64) {
    let mut l2_sq = 0.0f64;
    let mut mv_err_sq = 0.0f64;
    for (i, (id, ca)) in orig.concepts.iter().enumerate() {
        let fa = concept_features_6d(ca);
        let mva = encode_concept_cga(ca);
        if let Some(cb) = dec.concepts.get(id) {
            let fb = concept_features_6d(cb);
            for k in 0..6 {
                let d = fa[k] - fb[k];
                l2_sq += d * d;
            }
            let mvb = match &enc.witness {
                WitnessPayload::CgaMultivectorResidual { concept_multivectors, .. }
                | WitnessPayload::StructuredGeometric { concept_multivectors, .. }
                | WitnessPayload::EnrichedSpecies { concept_multivectors, .. } => {
                    concept_multivectors[i].clone()
                }
                _ => encode_concept_cga(cb),
            };
            let diff = mva.sub(&mvb).frobenius_norm();
            mv_err_sq += diff * diff;
        } else {
            l2_sq += fa.iter().map(|v| v * v).sum::<f64>();
            let n = mva.frobenius_norm();
            mv_err_sq += n * n;
        }
    }
    let count = orig.concepts.len().max(1) as f64;
    ((l2_sq / count).sqrt(), (mv_err_sq / count).sqrt())
}

/// Per-arm measured result from ResidualBench (Spec §21).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidualArmMetrics {
    pub arm: ResidualArm,
    pub arm_code: String,
    pub arm_label: String,
    pub equivalence: EquivalenceReport,
    pub l2_numerical_error: f64,
    pub multivector_residual_error: f64,
    pub unaccounted_info_loss: f64,
    pub memory_bytes: usize,
    pub encode_us: u64,
    pub decode_us: u64,
}

/// Complete ResidualBench report across Arms A–F.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidualBenchReport {
    pub lexicon_id: String,
    pub lexicon_sha256: String,
    pub arms: Vec<ResidualArmMetrics>,
}

/// Run ResidualBench across all 6 arms A–F with real wall-clock timing,
/// byte footprint, numerical errors, and exact semantic equivalence checks.
pub fn run_residual_bench(lex: &Lexicon) -> ResidualBenchReport {
    let mut arms = Vec::with_capacity(ResidualArm::ALL.len());
    for arm in ResidualArm::ALL {
        let t0 = Instant::now();
        let encoded = encode_lexicon(lex, arm);
        let encode_us = t0.elapsed().as_micros() as u64;

        let t1 = Instant::now();
        let decoded = decode_lexicon(&encoded);
        let decode_us = t1.elapsed().as_micros() as u64;

        let equivalence = equiv(lex, &decoded);
        let (l2_numerical_error, multivector_residual_error) =
            measure_numerical_errors(lex, &decoded, &encoded);
        let unaccounted_info_loss = (1.0 - equivalence.fidelity_score).max(0.0);

        arms.push(ResidualArmMetrics {
            arm,
            arm_code: arm.code().to_string(),
            arm_label: arm.label().to_string(),
            equivalence,
            l2_numerical_error,
            multivector_residual_error,
            unaccounted_info_loss,
            memory_bytes: encoded.memory_bytes(),
            encode_us,
            decode_us,
        });
    }
    ResidualBenchReport {
        lexicon_id: lex.id.clone(),
        lexicon_sha256: lex.content_sha256(),
        arms,
    }
}

/// Iterated encode/decode transfer metrics for one arm over generations $k \in \{1, 5, 10\}$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IteratedTransferArmResult {
    pub arm: ResidualArm,
    pub arm_code: String,
    pub fidelity_by_generation: BTreeMap<usize, f64>,
    pub drift_first_to_last: f64,
    pub cross_agent_transfer_fidelity: f64,
    pub cross_agent_equivariant_exact: bool,
}

/// Complete LexiconBench report (Spec §22).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LexiconBenchReport {
    pub lexicon_id: String,
    pub generations: Vec<usize>,
    pub cross_agent_bijection_sha256: String,
    pub results: Vec<IteratedTransferArmResult>,
}

/// Run LexiconBench: iterated encode/decode transfer over `generations`
/// (typically `[1, 5, 10]`) AND cross-agent representation transfer under a
/// non-trivial FinBij concept namespace permutation.
pub fn run_lexicon_bench(lex: &Lexicon, generations: &[usize]) -> Result<LexiconBenchReport> {
    let max_gen = generations.iter().copied().max().unwrap_or(1);
    let ids: Vec<ConceptId> = lex.concepts.keys().cloned().collect();
    let mut bijection = BTreeMap::new();
    for (i, id) in ids.iter().enumerate() {
        let rotated = (i + 3) % ids.len().max(1);
        bijection.insert(id.clone(), format!("agent2_slot{rotated:02}_{id}"));
    }
    let morph = SemanticMorphism {
        id: "agent1_to_agent2_sigma".to_string(),
        source_id: lex.id.clone(),
        target_id: format!("{}-agent2", lex.id),
        concept_map: bijection.clone(),
    };
    let agent2_ground_truth = morph.apply(lex, &format!("{}-agent2", lex.id))?;
    let bij_bytes = serde_json::to_vec(&bijection)?;
    let cross_agent_bijection_sha256 = hex_encode(&Sha256::digest(&bij_bytes));

    let mut results = Vec::with_capacity(ResidualArm::ALL.len());
    for arm in ResidualArm::ALL {
        let mut current = lex.clone();
        let mut fidelity_by_generation = BTreeMap::new();
        for step in 1..=max_gen {
            let enc = encode_lexicon(&current, arm);
            current = decode_lexicon(&enc);
            if generations.contains(&step) {
                let rep = equiv(lex, &current);
                fidelity_by_generation.insert(step, rep.fidelity_score);
            }
        }
        let first_gen = generations.first().copied().unwrap_or(1);
        let last_gen = generations.last().copied().unwrap_or(max_gen);
        let f_first = fidelity_by_generation.get(&first_gen).copied().unwrap_or(0.0);
        let f_last = fidelity_by_generation.get(&last_gen).copied().unwrap_or(0.0);
        let drift_first_to_last = (f_first - f_last).abs();

        let agent1_enc = encode_lexicon(lex, arm);
        let transported =
            agent1_enc.transport_under_bijection(&bijection, &agent2_ground_truth.id)?;
        let agent2_decoded = decode_lexicon(&transported);
        let direct_equiv = equiv(&agent2_ground_truth, &agent2_decoded);
        let relabeled_equiv = equiv_up_to_relabeling(lex, &agent2_decoded, &bijection)?;
        let cross_agent_equivariant_exact = direct_equiv.exact_semantic_property_match
            && relabeled_equiv.exact_semantic_property_match;

        results.push(IteratedTransferArmResult {
            arm,
            arm_code: arm.code().to_string(),
            fidelity_by_generation,
            drift_first_to_last,
            cross_agent_transfer_fidelity: direct_equiv.fidelity_score,
            cross_agent_equivariant_exact,
        });
    }

    Ok(LexiconBenchReport {
        lexicon_id: lex.id.clone(),
        generations: generations.to_vec(),
        cross_agent_bijection_sha256,
        results,
    })
}
