use super::*;
use crate::learning::verify::verify_engine_hmem_file;

fn sample_facts() -> Vec<HmemFact> {
    vec![
        HmemFact {
            fact_id: "phys-001".into(),
            cue: "harmonic oscillator ground".into(),
            principle: "Zero-point energy of a 1D quantum harmonic oscillator is hbar*omega/2"
                .into(),
            equation_or_mechanism: "E_0 = (1/2) * hbar * omega".into(),
            domain_dimension: "science.physics".into(),
            l3_ptr: "corpus:phys#001".into(),
            source_repo: "nvidia/OpenScienceReasoning-2".into(),
            license: "cc-by-4.0".into(),
        },
        HmemFact {
            fact_id: "chem-001".into(),
            cue: "diels alder pericyclic".into(),
            principle: "Thermal [4+2] cycloaddition proceeds suprafacially with endo selectivity"
                .into(),
            equation_or_mechanism: "4pi_s + 2pi_s Woodward-Hoffmann allowed".into(),
            domain_dimension: "science.chemistry".into(),
            l3_ptr: "corpus:chem#001".into(),
            source_repo: "nvidia/OpenScienceReasoning-2".into(),
            license: "cc-by-4.0".into(),
        },
    ]
}

#[test]
fn exact_16_byte_header_and_engine_verifier_parity() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bank.hmem");
    let cfg = HmemCompileConfig {
        bank_id: "zen7-science-test".into(),
        namespace: "org/hanzo".into(),
        ..Default::default()
    };
    let (bank, report) = compile_hmem_from_facts(&sample_facts(), &cfg).unwrap();
    let written = save_hmem(&bank, &path).unwrap();

    let raw = std::fs::read(&path).unwrap();
    assert_eq!(raw.len(), written);
    assert_eq!(&raw[0..4], b"HMEM");
    assert_eq!(u32::from_le_bytes(raw[4..8].try_into().unwrap()), 1);
    let payload_len = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
    assert_eq!(payload_len, raw.len() - 16);

    let loaded = load_hmem(&path).unwrap();
    assert_eq!(loaded, bank);
    assert_eq!(loaded.content_sha256(), report.content_sha256);

    let engine_hdr = verify_engine_hmem_file(&path, Some("org/hanzo"), true).unwrap();
    assert_eq!(engine_hdr.bank_id, "zen7-science-test");
    assert_eq!(engine_hdr.head_width, DEFAULT_HEAD_WIDTH);

    let verified = verify_hmem(&path, Some("org/hanzo")).unwrap();
    assert_eq!(verified.entry_count, 2);
    assert_eq!(verified.content_sha256, report.content_sha256);
}

#[test]
fn row_quant_f32_int8_int4_roundtrip() {
    let vals: Vec<f32> = (0..17).map(|i| (i as f32 - 8.0) * 0.0125).collect();

    let f32_row = QuantizedDeltaRow::encode(&vals, RowQuant::F32);
    f32_row.validate(vals.len()).unwrap();
    assert_eq!(f32_row.payload.len(), vals.len() * 4);
    assert_eq!(f32_row.decode(), vals);

    let i8_row = QuantizedDeltaRow::encode(&vals, RowQuant::Int8);
    i8_row.validate(vals.len()).unwrap();
    assert_eq!(i8_row.payload.len(), vals.len());
    for (&a, &b) in vals.iter().zip(i8_row.decode().iter()) {
        assert!((a - b).abs() <= i8_row.scale + 1e-6);
    }

    let i4_row = QuantizedDeltaRow::encode(&vals, RowQuant::Int4);
    i4_row.validate(vals.len()).unwrap();
    assert_eq!(i4_row.payload.len(), vals.len().div_ceil(2));
    for (&a, &b) in vals.iter().zip(i4_row.decode().iter()) {
        assert!((a - b).abs() <= i4_row.scale + 1e-6);
    }
}

#[test]
fn ple_hash_fingerprint_and_rows_match_engine_spec() {
    let cfg = PleHashConfig {
        eos_token_id: 2,
        heads_per_ngram: 2,
        layer_multipliers: vec![3, 5, 7],
        head_offsets: vec![0, 11, 24, 41],
        head_vocab_sizes: vec![11, 13, 17, 19],
    };
    let fp1 = ple_hash_fingerprint(&cfg);
    let fp2 = ple_hash_fingerprint(&cfg);
    assert_eq!(fp1.len(), 16);
    assert_eq!(fp1, fp2);

    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in 2u32
        .to_le_bytes()
        .into_iter()
        .chain(2u64.to_le_bytes())
        .chain(3u64.to_le_bytes())
        .chain(5u64.to_le_bytes())
        .chain(7u64.to_le_bytes())
        .chain(0u64.to_le_bytes())
        .chain(11u64.to_le_bytes())
        .chain(24u64.to_le_bytes())
        .chain(41u64.to_le_bytes())
        .chain(11u64.to_le_bytes())
        .chain(13u64.to_le_bytes())
        .chain(17u64.to_le_bytes())
        .chain(19u64.to_le_bytes())
    {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    assert_eq!(fp1, format!("{h:016x}"));

    // EOS cut-off test: [10, 2, 20] -> token 20 sees back=2 (EOS), so order 3 reads EOS too.
    let rows = ple_hash_rows(&cfg, &[], &[10, 2, 20]).unwrap();
    assert_eq!(rows.len(), 3 * 4);
    let mixed2 = (20u64 * 3) ^ (2u64 * 5);
    let mixed3 = mixed2 ^ (2u64 * 7);
    assert_eq!(rows[8], (mixed2 % 11) as u32);
    assert_eq!(rows[9], (mixed2 % 13 + 11) as u32);
    assert_eq!(rows[10], (mixed3 % 17 + 24) as u32);
    assert_eq!(rows[11], (mixed3 % 19 + 41) as u32);
}

#[test]
fn collision_counting_and_reject_policy() {
    let mut facts = sample_facts();
    facts[1].cue = facts[0].cue.clone();

    let avg_cfg = HmemCompileConfig {
        collision_policy: CollisionPolicy::Average,
        ..Default::default()
    };
    let (bank, report) = compile_hmem_from_facts(&facts, &avg_cfg).unwrap();
    assert_eq!(report.full_sig_conflicts, 1);
    assert_eq!(report.collision_count, avg_cfg.ple.num_heads());
    assert_eq!(bank.provenance.collision_count, avg_cfg.ple.num_heads());

    let rej_cfg = HmemCompileConfig {
        collision_policy: CollisionPolicy::Reject,
        ..Default::default()
    };
    let err = compile_hmem_from_facts(&facts, &rej_cfg).unwrap_err();
    assert!(
        err.to_string().contains("full-signature colliding"),
        "{err}"
    );
}

#[test]
fn load_hmem_rejects_bad_magic_truncated_and_oversized_payloads() {
    let dir = tempfile::tempdir().unwrap();

    let bad_magic = dir.path().join("bad_magic.hmem");
    std::fs::write(
        &bad_magic,
        b"NOPE\x01\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00{}",
    )
    .unwrap();
    assert!(load_hmem(&bad_magic)
        .unwrap_err()
        .to_string()
        .contains("magic"));

    let oversized = dir.path().join("oversized.hmem");
    let mut buf = Vec::new();
    buf.extend_from_slice(b"HMEM");
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&((MAX_HMEM_PAYLOAD_BYTES as u64) + 1).to_le_bytes());
    std::fs::write(&oversized, &buf).unwrap();
    assert!(load_hmem(&oversized)
        .unwrap_err()
        .to_string()
        .contains("outside limit"));

    let truncated = dir.path().join("truncated.hmem");
    let mut tbuf = Vec::new();
    tbuf.extend_from_slice(b"HMEM");
    tbuf.extend_from_slice(&1u32.to_le_bytes());
    tbuf.extend_from_slice(&128u64.to_le_bytes());
    tbuf.extend_from_slice(b"{}");
    std::fs::write(&truncated, &tbuf).unwrap();
    assert!(load_hmem(&truncated)
        .unwrap_err()
        .to_string()
        .contains("only"));

    let mut empty_cue = sample_facts();
    empty_cue[0].cue = "   ".into();
    assert!(compile_hmem_from_facts(&empty_cue, &HmemCompileConfig::default()).is_err());

    let mut empty_pr = sample_facts();
    empty_pr[0].principle = "".into();
    assert!(compile_hmem_from_facts(&empty_pr, &HmemCompileConfig::default()).is_err());
}

#[tokio::test]
async fn weights_compile_hmem_subcommand_compiles_project_facts() {
    use crate::learning::cli::{execute, WeightsSubcommand};
    use crate::learning::ProjectLearning;

    let dir = tempfile::tempdir().unwrap();
    let learning = ProjectLearning::init(dir.path(), true).unwrap();
    learning
        .learn(
            "Zen 7 PLE overlay banks use 16-byte HMEM v1 headers",
            crate::learning::WeightScope::Project,
            vec!["hmem".into()],
        )
        .unwrap();

    let out = dir.path().join("compiled.hmem");
    let json_out = execute(
        dir.path(),
        WeightsSubcommand::CompileHmem {
            out: Some(out.clone()),
            input: None,
            bank_id: Some("proj-bank".into()),
            quant: "int4".into(),
            head_width: DEFAULT_HEAD_WIDTH,
            decontam_dir: None,
            agent: None,
            scope: None,
            json: true,
        },
    )
    .await
    .unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&json_out).unwrap();
    assert_eq!(parsed["report"]["bank_id"], "proj-bank");
    assert_eq!(parsed["report"]["entry_count"], 1);
    let verified = verify_hmem(&out, None).unwrap();
    assert_eq!(verified.quant, RowQuant::Int4);
    assert_eq!(verified.entry_count, 1);
}
