use std::path::PathBuf;

use serde_json::json;

use super::*;
use crate::learning::corpus::{load_decontam_references, read_local_corpus_rows};
use crate::learning::engine_identity;
use crate::learning::hmem::verify_hmem;
use crate::learning::runtime::EngineLearningIdentity;

#[test]
fn fail_closed_teacher_allowlist_and_checkpoint_pinning() {
    for ok in ALLOWED_OPEN_WEIGHT_TEACHERS {
        assert_eq!(validate_teacher_model(ok).unwrap(), *ok);
    }
    for closed in [
        "gpt-4o",
        "gpt-5",
        "claude-3-5-sonnet",
        "gemini-2.5-pro",
        "openai/gpt-4.1",
        "anthropic/claude-opus-4",
        "google/gemini-2.5-flash",
        "grok-3",
        "unknown-model",
    ] {
        assert!(
            validate_teacher_model(closed).is_err(),
            "expected `{closed}` refused"
        );
    }

    let valid_sha = "a1".repeat(32);
    assert!(validate_distill_routing(DEFAULT_HANZO_API_BASE, "kimi-k3.1-pro", None, None).is_ok());
    assert!(
        validate_distill_routing("https://api.openai.com/v1", "kimi-k3.1-pro", None, None).is_err()
    );
    assert!(validate_distill_routing(DEFAULT_HANZO_API_BASE, "zen7", None, None).is_err());
    assert!(validate_distill_routing(
        DEFAULT_HANZO_API_BASE,
        "zen7",
        Some("http://127.0.0.1:36900"),
        None
    )
    .is_err());
    assert!(validate_distill_routing(
        DEFAULT_HANZO_API_BASE,
        "zen7",
        Some("http://127.0.0.1:36900"),
        Some(&"0".repeat(64))
    )
    .is_err());
    assert!(validate_distill_routing(
        DEFAULT_HANZO_API_BASE,
        "zen7",
        Some("http://127.0.0.1:36900"),
        Some(&valid_sha)
    )
    .is_ok());

    let ident = EngineLearningIdentity {
        model_id: "zen7-35b".into(),
        loaded_models: vec!["zen7-35b".into()],
        base_model_sha256: Some(valid_sha.clone()),
        tokenizer_sha256: Some("b2".repeat(32)),
        ple_supported: Some(true),
        ple_head_width: Some(160),
        ple_hash_fingerprint: None,
        engine_version: Some("1.7.120".into()),
        git_rev: Some("deadbee".into()),
        active_projects: Vec::new(),
    };
    assert!(engine_identity::pin("http://127.0.0.1:36900", &ident, &valid_sha, None).is_ok());
    assert!(
        engine_identity::pin("http://127.0.0.1:36900", &ident, &"c3".repeat(32), None).is_err()
    );
}

#[test]
fn verified_pass_filtering_three_streams_decontam_and_hmem_verification() {
    let dir = tempfile::tempdir().unwrap();
    let ref_dir = dir.path().join("decontam");
    std::fs::create_dir_all(&ref_dir).unwrap();
    let sealed = "A spin half particle is in a linear superposition of spin up and spin down states along the z axis compute expectation";
    std::fs::write(
        ref_dir.join("sealed_ref.jsonl"),
        format!(
            "{{\"question\":{}}}\n",
            serde_json::to_string(sealed).unwrap()
        ),
    )
    .unwrap();

    let corpus_path = dir.path().join("problems.jsonl");
    let r1 = json!({
        "id": "p-pass",
        "repo_id": "nvidia/OpenScienceReasoning-2",
        "commit_sha": "2222222222222222222222222222222222222222",
        "spdx_licenses": ["apache-2.0"],
        "domain_slug": "science.physics",
        "payload_json": json!({
            "input": "Compute the ground state energy of a particle of mass m in a 1D infinite square well of width L.",
            "expected_answer": "h^2 / (8 m L^2)"
        }).to_string()
    });
    let r2 = json!({
        "id": "p-fail",
        "repo_id": "nvidia/OpenScienceReasoning-2",
        "commit_sha": "2222222222222222222222222222222222222222",
        "spdx_licenses": ["apache-2.0"],
        "domain_slug": "science.chemistry",
        "question": "Determine the hybridization of carbon in methane.",
        "expected_answer": "sp3"
    });
    let r3 = json!({
        "id": "p-dirty",
        "repo_id": "nvidia/OpenScienceReasoning-2",
        "commit_sha": "2222222222222222222222222222222222222222",
        "spdx_licenses": ["apache-2.0"],
        "domain_slug": "science.physics",
        "question": sealed,
        "expected_answer": "0"
    });
    std::fs::write(&corpus_path, format!("{r1}\n{r2}\n{r3}\n")).unwrap();

    let problems =
        read_local_corpus_rows(&corpus_path, LicensePartition::Permissive, None).unwrap();
    assert_eq!(problems.len(), 3);

    let attempts = vec![
        DistillAttempt {
            problem: problems[0].clone(),
            teacher_model: "kimi-k3.1-pro".into(),
            passed: true,
            outcome: "pass".into(),
            verify_exit_code: 0,
            host_contention_invalidated: false,
            final_answer: "h^2 / (8 m L^2)".into(),
            derivation: "<tool_call>python3 verify.py</tool_call>\n```bash\npython3 verify.py\n```\nQuantizing k = n*pi/L for n=1 gives E_1 = h^2 / (8 m L^2).".into(),
            option_elimination: String::new(),
            dimensional_check: "[h^2/(m L^2)] = J".into(),
            verification_code: "print('VERIFIED')".into(),
            verification_output: "VERIFIED".into(),
            hmem_facts: vec![RawDistillFact {
                cue_trigram_topic: "infinite square well".into(),
                principle: "1D infinite square well ground state energy scales inversely with m L^2".into(),
                equation_or_mechanism: "E_1 = h^2 / (8 m L^2)".into(),
            }],
        },
        DistillAttempt {
            problem: problems[1].clone(),
            teacher_model: "kimi-k3.1-pro".into(),
            passed: false,
            outcome: "fail".into(),
            verify_exit_code: 1,
            host_contention_invalidated: false,
            final_answer: "sp2".into(),
            derivation: "Wrong derivation".into(),
            option_elimination: String::new(),
            dimensional_check: String::new(),
            verification_code: String::new(),
            verification_output: "MISMATCH".into(),
            hmem_facts: vec![],
        },
        DistillAttempt {
            problem: problems[2].clone(),
            teacher_model: "kimi-k3.1-pro".into(),
            passed: true,
            outcome: "pass".into(),
            verify_exit_code: 0,
            host_contention_invalidated: false,
            final_answer: "0".into(),
            derivation: "Equal superposition yields zero expectation value along z.".into(),
            option_elimination: String::new(),
            dimensional_check: String::new(),
            verification_code: String::new(),
            verification_output: "VERIFIED".into(),
            hmem_facts: vec![],
        },
    ];

    let refs = load_decontam_references(Some(&ref_dir), None).unwrap();
    let bundle = distill_attempts(&attempts, &refs).unwrap();
    assert_eq!(bundle.attempts_total, 3);
    assert_eq!(bundle.attempts_verified_pass, 2);
    assert_eq!(bundle.attempts_rejected_unverified, 1);
    assert_eq!(bundle.agentic_trajectories.len(), 1);
    assert_eq!(bundle.closed_book_cot.len(), 1);
    assert_eq!(bundle.hmem_facts.len(), 1);
    assert_eq!(bundle.decontam_certificate.rows_dropped_decontam, 1);
    assert!(!bundle.closed_book_cot[0]
        .closed_book_derivation
        .contains("<tool_call>"));
    assert!(!bundle.closed_book_cot[0]
        .closed_book_derivation
        .contains("```bash"));

    let out_dir = dir.path().join("distill-out");
    let report = write_distill_outputs(
        &out_dir,
        &bundle,
        "kimi-k3.1-pro",
        None,
        "science-distill-bank",
        "org/hanzo",
        RowQuant::Int8,
    )
    .unwrap();

    assert!(out_dir.join("agentic_trajectories.jsonl").is_file());
    assert!(out_dir.join("closed_book_cot.jsonl").is_file());
    assert!(out_dir.join("hmem_facts.jsonl").is_file());
    assert!(out_dir.join("decontam_certificate.json").is_file());
    assert!(out_dir.join("eu_ai_act_gpai_summary.json").is_file());
    let verified = verify_hmem(
        &PathBuf::from(report.hmem_bank_path.unwrap()),
        Some("org/hanzo"),
    )
    .unwrap();
    assert_eq!(verified.bank_id, "science-distill-bank");
    assert_eq!(verified.entry_count, 1);
}
