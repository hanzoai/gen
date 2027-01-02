//! ResidualBench (Arms A–F) and LexiconBench (iterated encode/decode transfer
//! over $k=1,5,10$ generations + cross-agent FinBij representation transfer).

use std::collections::BTreeMap;
use std::io::Write;
use std::time::Instant;

use anyhow::{bail, Result};
use flate2::write::GzEncoder;
use flate2::Compression;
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

// ---------------------------------------------------------------------------
// HIP-1521 §3.2 Adversarial E(x)-Coupling Probes (`hanzo.satori.residual_coupling_probe.v1`)
// ---------------------------------------------------------------------------

/// Canonical Science Ledger receipt schema for ResidualBench adversarial coupling probes (`HIP-1521` §4.2).
pub const RESIDUAL_COUPLING_PROBE_SCHEMA: &str = "hanzo.satori.residual_coupling_probe.v1";

/// Default calibrated encoder perturbation magnitudes `||delta||` (`HIP-1521` §4.2).
pub const DEFAULT_PERTURBATION_DELTA_NORMS: [f64; 3] = [0.05, 0.25, 1.0];

/// Verdict emitted by the HIP-1521 §3.2 adversarial `E(x)`-coupling probe suite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CouplingProbeVerdict {
    #[serde(rename = "PASSED")]
    Passed,
    #[serde(rename = "COUPLING_CHEAT_DETECTED")]
    CouplingCheatDetected,
    #[serde(rename = "NON_COMPRESSIVE_WITNESS")]
    NonCompressiveWitness,
}

/// Result of HIP-1521 §3.2 Probe 1: Encoder-Perturbation Sensitivity (`E(x) -> E(x) + delta`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EncoderPerturbationProbeResult {
    pub delta_norms: Vec<f64>,
    pub observed_drifts: Vec<f64>,
    pub degradation_or_reject_rate: f64,
    pub passed: bool,
}

/// Result of HIP-1521 §3.2 Probe 2: Cross-Instance Witness-Swap (`D(E(x_i), W(x_j))`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrossInstanceSwapProbeResult {
    pub swapped_pairs_n: usize,
    pub fail_closed_reject_rate: f64,
    pub passed: bool,
}

/// Result of HIP-1521 §3.2 Probe 3: Witness Payload & Raw-Codec Compression Ceiling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompressionCeilingProbeResult {
    pub raw_bytes: usize,
    pub encoder_bytes: usize,
    pub witness_bytes: usize,
    pub compressed_raw_bytes: usize,
    pub total_byte_ratio: f64,
    pub witness_to_raw_ratio: f64,
    /// Raw lossless baseline compression ratio (`compressed_raw_bytes / raw_bytes`, HIP-1521 §4.2).
    pub zstd_raw_ratio: f64,
    pub demonstrates_algebraic_transport_advantage: bool,
    pub non_compressive_flag: bool,
}

/// Canonical `hanzo.satori.residual_coupling_probe.v1` Science Ledger receipt (`HIP-1521` §4.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidualCouplingProbeReceipt {
    pub schema: String,
    pub receipt_id: String,
    pub bench_receipt_id: String,
    pub arm: ResidualArm,
    pub encoder_perturbation_probe: EncoderPerturbationProbeResult,
    pub cross_instance_swap_probe: CrossInstanceSwapProbeResult,
    pub compression_ceiling_probe: CompressionCeilingProbeResult,
    pub obstruction_codes: Vec<String>,
    pub verdict: CouplingProbeVerdict,
    pub payload_sha256: String,
}

impl ResidualCouplingProbeReceipt {
    /// Computes deterministic SHA-256 over the canonical receipt payload (excluding `payload_sha256`).
    pub fn compute_payload_sha256(&self) -> Result<String> {
        let mut stripped = self.clone();
        stripped.payload_sha256.clear();
        let bytes = serde_json::to_vec(&stripped)?;
        Ok(hex_encode(&Sha256::digest(&bytes)))
    }

    /// Verifies that `payload_sha256` matches the canonical receipt contents.
    pub fn verify_payload_sha256(&self) -> Result<bool> {
        Ok(self.payload_sha256 == self.compute_payload_sha256()?)
    }
}

/// Measures continuous reconstruction error (concept confidence + relation weight L2)
/// plus discrete semantic fidelity gap between `reference` and `candidate`.
fn continuous_and_semantic_drift(reference: &Lexicon, candidate: &Lexicon) -> f64 {
    let rep = equiv(reference, candidate);
    let semantic_gap = (1.0 - rep.fidelity_score).max(0.0);

    let mut conf_sq = 0.0_f64;
    let mut conf_count = 0usize;
    for (id, ca) in &reference.concepts {
        conf_count += 1;
        if let Some(cb) = candidate.concepts.get(id) {
            let d = ca.confidence - cb.confidence;
            conf_sq += d * d;
        } else {
            conf_sq += 1.0;
        }
    }
    let conf_rmse = if conf_count > 0 {
        (conf_sq / conf_count as f64).sqrt()
    } else {
        0.0
    };

    let mut rel_sq = 0.0_f64;
    let mut rel_count = 0usize;
    for ra in &reference.relations {
        rel_count += 1;
        let matched = candidate
            .relations
            .iter()
            .find(|rb| rb.source == ra.source && rb.target == ra.target && rb.kind == ra.kind);
        if let Some(rb) = matched {
            let d = ra.weight - rb.weight;
            rel_sq += d * d;
        } else {
            rel_sq += ra.weight * ra.weight;
        }
    }
    let rel_rmse = if rel_count > 0 {
        (rel_sq / rel_count as f64).sqrt()
    } else {
        0.0
    };

    semantic_gap + conf_rmse + rel_rmse
}

/// HIP-1521 §3.2 Probe 1: Encoder-Perturbation Sensitivity Probe.
///
/// Applies calibrated perturbations `E(x) -> E(x) + delta` across `delta_norms` while holding
/// `W(x)` strictly fixed. A genuinely coupled decoder MUST exhibit measurable reconstruction
/// degradation (`drift > baseline_drift + 1e-4`) or fail closed (`None`). Any trivial/uncoupled
/// decoder that ignores `E(x)` remains invariant and fails closed (`passed = false`).
pub fn encoder_perturbation_probe<F>(
    orig: &Lexicon,
    encoded: &WitnessedEncoding,
    delta_norms: &[f64],
    decoder: F,
) -> EncoderPerturbationProbeResult
where
    F: Fn(&WitnessedEncoding) -> Option<Lexicon>,
{
    if delta_norms.is_empty()
        || delta_norms
            .iter()
            .any(|&d| !d.is_finite() || d <= 0.0)
    {
        return EncoderPerturbationProbeResult {
            delta_norms: delta_norms.to_vec(),
            observed_drifts: Vec::new(),
            degradation_or_reject_rate: 0.0,
            passed: false,
        };
    }

    let baseline_drift = match decoder(encoded) {
        Some(dec) => continuous_and_semantic_drift(orig, &dec),
        None => {
            return EncoderPerturbationProbeResult {
                delta_norms: delta_norms.to_vec(),
                observed_drifts: Vec::new(),
                degradation_or_reject_rate: 0.0,
                passed: false,
            };
        }
    };

    const MIN_DEGRADATION_EPS: f64 = 1e-4;
    let inv_sqrt3 = 1.0_f64 / 3.0_f64.sqrt();
    let mut degraded_or_rejected = 0usize;
    let mut observed_drifts = Vec::with_capacity(delta_norms.len());

    for (idx, &delta) in delta_norms.iter().enumerate() {
        let mut perturbed = encoded.clone();
        // Apply deterministic calibrated perturbation of exact Euclidean norm `delta` per point
        // plus calibrated affinity perturbation while holding `perturbed.witness` strictly fixed.
        let sign = if idx % 2 == 0 { 1.0 } else { -1.0 };
        let step = delta * inv_sqrt3 * sign;
        for z in &mut perturbed.base_embeddings_3d {
            z[0] += step;
            z[1] -= step;
            z[2] += step;
        }
        for row in &mut perturbed.base_affinity {
            for cell in row.iter_mut() {
                *cell = (*cell + 0.5 * delta * sign).clamp(0.0, 1.0);
            }
        }

        match decoder(&perturbed) {
            None => {
                degraded_or_rejected += 1;
                observed_drifts.push(f64::INFINITY);
            }
            Some(dec) => {
                let drift = continuous_and_semantic_drift(orig, &dec);
                let delta_drift = (drift - baseline_drift).max(0.0);
                observed_drifts.push(delta_drift);
                if delta_drift > MIN_DEGRADATION_EPS {
                    degraded_or_rejected += 1;
                }
            }
        }
    }

    let rate = degraded_or_rejected as f64 / delta_norms.len() as f64;
    EncoderPerturbationProbeResult {
        delta_norms: delta_norms.to_vec(),
        observed_drifts,
        degradation_or_reject_rate: rate,
        passed: (rate - 1.0).abs() < 1e-12,
    }
}

/// HIP-1521 §3.2 Probe 2: Cross-Instance Witness-Swap Probe.
///
/// Evaluates `D(E(x_i), W(x_j))` across all ordered distinct pairs `i != j`.
/// The decoder MUST reject mismatched pairs fail-closed (`None`) or exhibit clear reconstruction
/// degradation relative to `x_j`; silently outputting `x_j` from `W(x_j)` alone fails closed.
pub fn cross_instance_swap_probe<F>(
    instances: &[(Lexicon, WitnessedEncoding)],
    decoder: F,
) -> CrossInstanceSwapProbeResult
where
    F: Fn(&WitnessedEncoding) -> Option<Lexicon>,
{
    if instances.len() < 2 {
        return CrossInstanceSwapProbeResult {
            swapped_pairs_n: 0,
            fail_closed_reject_rate: 0.0,
            passed: false,
        };
    }

    const MIN_SWAP_DEGRADATION_EPS: f64 = 1e-3;
    let mut swapped_pairs_n = 0usize;
    let mut rejected_or_degraded = 0usize;

    for i in 0..instances.len() {
        for j in 0..instances.len() {
            if i == j {
                continue;
            }
            swapped_pairs_n += 1;
            let (_lex_i, enc_i) = &instances[i];
            let (lex_j, enc_j) = &instances[j];

            if enc_i.base_embeddings_3d.len() != enc_j.concept_ids.len()
                || enc_i.base_affinity.len() != enc_j.concept_ids.len()
            {
                // Dimension mismatch between E(x_i) and W(x_j) fails closed directly.
                rejected_or_degraded += 1;
                continue;
            }

            // Pair E(x_i) (base_embeddings_3d + base_affinity from instance i) with W(x_j).
            let swapped = WitnessedEncoding {
                arm: enc_j.arm,
                lexicon_id: enc_j.lexicon_id.clone(),
                lexicon_version: enc_j.lexicon_version,
                concept_ids: enc_j.concept_ids.clone(),
                base_embeddings_3d: enc_i.base_embeddings_3d.clone(),
                base_affinity: enc_i.base_affinity.clone(),
                witness: enc_j.witness.clone(),
                source_sha256: enc_i.source_sha256.clone(),
            };

            match decoder(&swapped) {
                None => {
                    rejected_or_degraded += 1;
                }
                Some(dec) => {
                    let drift_vs_j = continuous_and_semantic_drift(lex_j, &dec);
                    if drift_vs_j > MIN_SWAP_DEGRADATION_EPS {
                        rejected_or_degraded += 1;
                    }
                }
            }
        }
    }

    let rate = if swapped_pairs_n > 0 {
        rejected_or_degraded as f64 / swapped_pairs_n as f64
    } else {
        0.0
    };
    CrossInstanceSwapProbeResult {
        swapped_pairs_n,
        fail_closed_reject_rate: rate,
        passed: swapped_pairs_n > 0 && (rate - 1.0).abs() < 1e-12,
    }
}

/// HIP-1521 §3.2 Probe 3: Witness Payload & Raw-Codec Compression Ceiling.
///
/// Computes exact `(|E(x)| + |W(x)|) / |x|`, `|W(x)| / |x|`, and lossless compressed raw ratio.
/// Flags `non_compressive_flag = true` whenever `|W(x)| > |compressed(x)|` without demonstrated
/// algebraic/multi-hop transport advantage.
pub fn compression_ceiling_probe(
    orig: &Lexicon,
    encoded: &WitnessedEncoding,
    demonstrates_algebraic_transport_advantage: bool,
) -> Result<CompressionCeilingProbeResult> {
    let raw_bytes_vec = serde_json::to_vec(orig)?;
    if raw_bytes_vec.is_empty() {
        bail!("compression_ceiling_probe requires non-empty serialized lexicon");
    }
    let raw_bytes = raw_bytes_vec.len();
    let encoder_bytes =
        serde_json::to_vec(&(&encoded.base_embeddings_3d, &encoded.base_affinity))?.len();
    let witness_bytes = serde_json::to_vec(&encoded.witness)?.len();

    let mut gz = GzEncoder::new(Vec::new(), Compression::best());
    gz.write_all(&raw_bytes_vec)?;
    let compressed_raw_bytes = gz.finish()?.len().max(1);

    let total_byte_ratio = (encoder_bytes + witness_bytes) as f64 / raw_bytes as f64;
    let witness_to_raw_ratio = witness_bytes as f64 / raw_bytes as f64;
    let zstd_raw_ratio = compressed_raw_bytes as f64 / raw_bytes as f64;
    let non_compressive_flag =
        witness_bytes > compressed_raw_bytes && !demonstrates_algebraic_transport_advantage;

    Ok(CompressionCeilingProbeResult {
        raw_bytes,
        encoder_bytes,
        witness_bytes,
        compressed_raw_bytes,
        total_byte_ratio,
        witness_to_raw_ratio,
        zstd_raw_ratio,
        demonstrates_algebraic_transport_advantage,
        non_compressive_flag,
    })
}

/// Runs all three HIP-1521 §3.2 adversarial `E(x)`-coupling probes and emits a content-addressed
/// `hanzo.satori.residual_coupling_probe.v1` receipt.
pub fn run_residual_coupling_probe<F>(
    receipt_id: impl Into<String>,
    bench_receipt_id: impl Into<String>,
    instances: &[(Lexicon, WitnessedEncoding)],
    delta_norms: &[f64],
    demonstrates_algebraic_transport_advantage: bool,
    decoder: F,
) -> Result<ResidualCouplingProbeReceipt>
where
    F: Fn(&WitnessedEncoding) -> Option<Lexicon> + Copy,
{
    if instances.is_empty() {
        bail!("run_residual_coupling_probe requires at least one encoded instance");
    }
    let (primary_lex, primary_enc) = &instances[0];
    let perturbation = encoder_perturbation_probe(primary_lex, primary_enc, delta_norms, decoder);
    let swap = cross_instance_swap_probe(instances, decoder);
    let ceiling = compression_ceiling_probe(
        primary_lex,
        primary_enc,
        demonstrates_algebraic_transport_advantage,
    )?;

    let (verdict, obstruction_codes) = if !perturbation.passed || !swap.passed {
        (
            CouplingProbeVerdict::CouplingCheatDetected,
            vec!["OBS-01".to_string(), "COUPLING_CHEAT_DETECTED".to_string()],
        )
    } else if ceiling.non_compressive_flag {
        (
            CouplingProbeVerdict::NonCompressiveWitness,
            vec!["NON_COMPRESSIVE_WITNESS".to_string()],
        )
    } else {
        (CouplingProbeVerdict::Passed, Vec::new())
    };

    let mut receipt = ResidualCouplingProbeReceipt {
        schema: RESIDUAL_COUPLING_PROBE_SCHEMA.to_string(),
        receipt_id: receipt_id.into(),
        bench_receipt_id: bench_receipt_id.into(),
        arm: primary_enc.arm,
        encoder_perturbation_probe: perturbation,
        cross_instance_swap_probe: swap,
        compression_ceiling_probe: ceiling,
        obstruction_codes,
        verdict,
        payload_sha256: String::new(),
    };
    receipt.payload_sha256 = receipt.compute_payload_sha256()?;
    Ok(receipt)
}

#[cfg(test)]
mod coupling_probe_tests {
    use super::*;
    use crate::satori::lexicon::{
        ClaimKind, CompositionalRule, Concept, Provenance, RelationKind, TypedRelation,
    };
    use std::collections::BTreeSet;

    fn make_test_lexicon(id: &str, conf_a: f64, conf_b: f64, edge_weight: f64) -> Lexicon {
        let prov = Provenance {
            source_id: format!("src:{id}"),
            author: "satori-test".into(),
            timestamp_utc: "2027-01-02T00:00:00Z".into(),
            claim_kind: ClaimKind::ModelAssertion,
            evidence_hash: None,
        };
        let mut concepts = BTreeMap::new();
        concepts.insert(
            "c0".into(),
            Concept {
                id: "c0".into(),
                label: format!("Alpha {id}"),
                definition: format!("Concept alpha in {id}"),
                domain: "algebra".into(),
                properties: BTreeMap::from([("grade".into(), "1".into())]),
                context_tags: BTreeSet::from(["cga".into()]),
                provenance: prov.clone(),
                confidence: conf_a,
            },
        );
        concepts.insert(
            "c1".into(),
            Concept {
                id: "c1".into(),
                label: format!("Beta {id}"),
                definition: format!("Concept beta in {id}"),
                domain: "algebra".into(),
                properties: BTreeMap::from([("grade".into(), "2".into())]),
                context_tags: BTreeSet::from(["cga".into()]),
                provenance: prov.clone(),
                confidence: conf_b,
            },
        );
        let mut lex = Lexicon {
            id: id.into(),
            version: 1,
            concepts,
            relations: vec![TypedRelation {
                source: "c0".into(),
                target: "c1".into(),
                kind: RelationKind::TransformsTo,
                weight: edge_weight,
                context_tags: BTreeSet::from(["edge".into()]),
                provenance: prov,
            }],
            rules: vec![CompositionalRule {
                id: format!("r0:{id}"),
                lhs: vec!["c0".into()],
                rhs: "c1".into(),
                operator: "lift".into(),
                preserves_invariants: vec!["norm".into()],
            }],
            context_tags: BTreeSet::from(["hip-1521".into()]),
        };
        lex.canonicalize();
        lex
    }

    #[test]
    fn coupled_cga_witness_passes_perturbation_and_swap_probes() {
        let lex1 = make_test_lexicon("inst-1", 0.92, 0.81, 0.88);
        let lex2 = make_test_lexicon("inst-2", 0.35, 0.64, 0.42);
        let enc1 = encode_lexicon(&lex1, ResidualArm::ArmE);
        let enc2 = encode_lexicon(&lex2, ResidualArm::ArmE);

        let receipt = run_residual_coupling_probe(
            "sci:satori:probe:0001",
            "sci:satori:bench:0001",
            &[(lex1, enc1), (lex2, enc2)],
            &DEFAULT_PERTURBATION_DELTA_NORMS,
            true,
            |e| Some(decode_lexicon(e)),
        )
        .expect("probe receipt generation");

        assert_eq!(receipt.schema, RESIDUAL_COUPLING_PROBE_SCHEMA);
        assert!(receipt.encoder_perturbation_probe.passed);
        assert!((receipt.encoder_perturbation_probe.degradation_or_reject_rate - 1.0).abs() < 1e-12);
        assert!(receipt.cross_instance_swap_probe.passed);
        assert_eq!(receipt.cross_instance_swap_probe.swapped_pairs_n, 2);
        assert!((receipt.cross_instance_swap_probe.fail_closed_reject_rate - 1.0).abs() < 1e-12);
        assert_eq!(receipt.verdict, CouplingProbeVerdict::Passed);
        assert!(receipt.obstruction_codes.is_empty());
        assert!(receipt.verify_payload_sha256().unwrap());
    }

    #[test]
    fn trivial_uncoupled_identity_copying_witness_fails_closed_as_cheat() {
        let lex1 = make_test_lexicon("inst-1", 0.92, 0.81, 0.88);
        let lex2 = make_test_lexicon("inst-2", 0.35, 0.64, 0.42);
        let enc1 = encode_lexicon(&lex1, ResidualArm::ArmE);
        let enc2 = encode_lexicon(&lex2, ResidualArm::ArmE);

        // Adversarial trivial decoder: ignores E(x) (`base_embeddings_3d`, `base_affinity`)
        // completely and reconstructs verbatim from `lexicon_id` (simulating a witness copying `x`).
        let cheat_decoder = |e: &WitnessedEncoding| -> Option<Lexicon> {
            if e.lexicon_id == "inst-1" {
                Some(lex1.clone())
            } else {
                Some(lex2.clone())
            }
        };

        let receipt = run_residual_coupling_probe(
            "sci:satori:probe:cheat",
            "sci:satori:bench:cheat",
            &[(lex1.clone(), enc1), (lex2.clone(), enc2)],
            &DEFAULT_PERTURBATION_DELTA_NORMS,
            true,
            cheat_decoder,
        )
        .expect("cheat probe receipt");

        assert!(!receipt.encoder_perturbation_probe.passed);
        assert!((receipt.encoder_perturbation_probe.degradation_or_reject_rate - 0.0).abs() < 1e-12);
        assert!(!receipt.cross_instance_swap_probe.passed);
        assert!((receipt.cross_instance_swap_probe.fail_closed_reject_rate - 0.0).abs() < 1e-12);
        assert_eq!(receipt.verdict, CouplingProbeVerdict::CouplingCheatDetected);
        assert!(receipt.obstruction_codes.contains(&"OBS-01".to_string()));
        assert!(receipt
            .obstruction_codes
            .contains(&"COUPLING_CHEAT_DETECTED".to_string()));
        assert!(receipt.verify_payload_sha256().unwrap());
    }

    #[test]
    fn non_compressive_witness_without_transport_advantage_is_flagged() {
        let lex1 = make_test_lexicon("inst-nc-1", 0.91, 0.77, 0.84);
        let lex2 = make_test_lexicon("inst-nc-2", 0.31, 0.59, 0.41);
        let enc1 = encode_lexicon(&lex1, ResidualArm::ArmF);
        let enc2 = encode_lexicon(&lex2, ResidualArm::ArmF);

        let receipt = run_residual_coupling_probe(
            "sci:satori:probe:nc",
            "sci:satori:bench:nc",
            &[(lex1, enc1), (lex2, enc2)],
            &DEFAULT_PERTURBATION_DELTA_NORMS,
            false,
            |e| Some(decode_lexicon(e)),
        )
        .expect("non-compressive probe receipt");

        assert!(receipt.encoder_perturbation_probe.passed);
        assert!(receipt.cross_instance_swap_probe.passed);
        assert!(receipt.compression_ceiling_probe.witness_bytes > receipt.compression_ceiling_probe.compressed_raw_bytes);
        assert!(receipt.compression_ceiling_probe.non_compressive_flag);
        assert_eq!(receipt.verdict, CouplingProbeVerdict::NonCompressiveWitness);
        assert!(receipt
            .obstruction_codes
            .contains(&"NON_COMPRESSIVE_WITNESS".to_string()));
    }
}
