//! Integration tests for native 4-tier hierarchical memory & provenance (`gen memory ...`).

use hanzo_gen::memory::cli::{execute, MemoryCli};
use hanzo_gen::memory::{MifBundle, RecallOutcome, VAULT_REDACTED_CONTENT};
use clap::Parser;
use serde_json::Value;

fn run_cli(root: &std::path::Path, args: &[&str]) -> anyhow::Result<String> {
    let mut full = vec!["memory"];
    full.extend_from_slice(args);
    let parsed = MemoryCli::try_parse_from(full)?;
    execute(root, parsed)
}

#[test]
fn end_to_end_cli_commit_dag_quote_gate_signed_recall_and_mif_interop() {
    let dir = tempfile::tempdir().unwrap();

    // 1. Commit v1 and v2 to Tier 2 `.mem` DAG.
    let c1_json = run_cli(
        dir.path(),
        &[
            "--qsa-unlimited-window",
            "--qsa-prefill-chunk",
            "8192",
            "commit",
            "Zen 7 enforces strict verbatim quote verification before skill compilation.",
            "--id",
            "mem_gate",
            "--tags",
            "zen7,security",
            "--json",
        ],
    )
    .unwrap();
    let c1: Value = serde_json::from_str(&c1_json).unwrap();
    assert_eq!(c1["version"], 1);
    let h1 = c1["commit_hash"].as_str().unwrap().to_string();

    let c2_json = run_cli(
        dir.path(),
        &[
            "commit",
            "Zen 7 enforces strict verbatim quote verification before skill compilation.\nRecall receipts are signed with Ed25519.",
            "--id",
            "mem_gate",
            "--tags",
            "zen7,security,ed25519",
            "--json",
        ],
    )
    .unwrap();
    let c2: Value = serde_json::from_str(&c2_json).unwrap();
    assert_eq!(c2["version"], 2);
    assert_eq!(c2["parent_hash"].as_str(), Some(h1.as_str()));
    let h2 = c2["commit_hash"].as_str().unwrap().to_string();

    // 2. Diff, checkout, revert, verify-dag.
    let diff_out = run_cli(dir.path(), &["diff", &h1[..10], &h2[..10]]).unwrap();
    assert!(diff_out.contains("+Recall receipts are signed with Ed25519."));

    let checked_out = run_cli(dir.path(), &["checkout", &h1[..10]]).unwrap();
    assert_eq!(
        checked_out,
        "Zen 7 enforces strict verbatim quote verification before skill compilation."
    );

    let rev_json = run_cli(dir.path(), &["revert", "mem_gate", &h1, "--json"]).unwrap();
    let rev: Value = serde_json::from_str(&rev_json).unwrap();
    assert_eq!(rev["version"], 3);
    assert_eq!(rev["reverted_from"].as_str(), Some(h1.as_str()));

    let dag_ok = run_cli(dir.path(), &["verify-dag", "--json"]).unwrap();
    let dag_v: Value = serde_json::from_str(&dag_ok).unwrap();
    assert_eq!(dag_v["valid"], true);
    assert_eq!(dag_v["total_commits"], 3);

    // 3. Tier 3 compile-skill: valid verbatim quote passes; fabricated quote fails closed.
    let good_draft = dir.path().join("good_skill.json");
    std::fs::write(
        &good_draft,
        serde_json::json!({
            "subject": "Verbatim Quote Gate",
            "gist": "Skill compilation requires verbatim quotes.",
            "body": "Zen 7 enforces verbatim quote verification prior to skill compilation.",
            "entities": ["Zen 7"],
            "confidence": 0.92,
            "claims": [{
                "text": "Zen 7 requires verbatim quote verification before compiling skills.",
                "source_memory_ids": ["mem_gate"],
                "quote": "strict verbatim quote verification before skill compilation"
            }]
        })
        .to_string(),
    )
    .unwrap();
    let skill_out = run_cli(
        dir.path(),
        &["compile-skill", good_draft.to_str().unwrap(), "--json"],
    )
    .unwrap();
    let skill_v: Value = serde_json::from_str(&skill_out).unwrap();
    assert_eq!(skill_v["slug"], "verbatim-quote-gate");

    let bad_draft = dir.path().join("bad_skill.json");
    std::fs::write(
        &bad_draft,
        serde_json::json!({
            "subject": "Hallucinated Skill",
            "confidence": 0.9,
            "claims": [{
                "text": "Fabricated claim.",
                "source_memory_ids": ["mem_gate"],
                "quote": "this exact string is nowhere in mem_gate"
            }]
        })
        .to_string(),
    )
    .unwrap();
    assert!(run_cli(
        dir.path(),
        &["compile-skill", bad_draft.to_str().unwrap()]
    )
    .is_err());

    // 4. Signed recall + offline verify-receipt + Science Ledger receipt + injection log.
    let recall_out = run_cli(
        dir.path(),
        &[
            "recall",
            "verbatim quote verification",
            "--principal",
            "reviewer",
            "--session-id",
            "sess_cli_1",
            "--turn-index",
            "2",
            "--science-study",
            "zen7-memory-provenance",
            "--json",
        ],
    )
    .unwrap();
    let recall_val: Value = serde_json::from_str(&recall_out).unwrap();
    assert_eq!(
        recall_val["science_ledger_receipt"]["schema"],
        "hanzo.science_recall_receipt/v1"
    );
    let outcome: RecallOutcome = serde_json::from_str(&recall_out).unwrap();
    assert!(!outcome.memories.is_empty());

    let rcpt_file = dir.path().join("recall_outcome.json");
    std::fs::write(&rcpt_file, &recall_out).unwrap();
    let ver_out = run_cli(
        dir.path(),
        &["verify-receipt", rcpt_file.to_str().unwrap(), "--json"],
    )
    .unwrap();
    let ver_v: Value = serde_json::from_str(&ver_out).unwrap();
    assert_eq!(ver_v["valid"], true);

    let inj_out = run_cli(
        dir.path(),
        &["injections", "--session-id", "sess_cli_1", "--json"],
    )
    .unwrap();
    let injs: Vec<Value> = serde_json::from_str(&inj_out).unwrap();
    assert_eq!(injs.len(), outcome.memories.len());

    // 5. MIF 1.0 export (with vault redaction) & import into a clean workspace.
    run_cli(
        dir.path(),
        &["commit", "Vault-only secret note", "--id", "mem_v", "--scope", "vault"],
    )
    .unwrap();
    let mif_path = dir.path().join("export.mif.json");
    run_cli(
        dir.path(),
        &[
            "export-mif",
            "--out",
            mif_path.to_str().unwrap(),
            "--zoo-bank",
            "zoo/zen7",
        ],
    )
    .unwrap();
    let bundle: MifBundle =
        serde_json::from_str(&std::fs::read_to_string(&mif_path).unwrap()).unwrap();
    assert_eq!(bundle.spec_version, "1.0");
    assert!(bundle
        .concepts
        .iter()
        .any(|c| c.namespace == "vault" && c.content == VAULT_REDACTED_CONTENT));

    let dir_import = tempfile::tempdir().unwrap();
    let imp_out = run_cli(
        dir_import.path(),
        &["import-mif", mif_path.to_str().unwrap(), "--json"],
    )
    .unwrap();
    let imp_v: Value = serde_json::from_str(&imp_out).unwrap();
    assert_eq!(imp_v["skipped_vault_redacted"], 1);
    assert!(imp_v["imported"].as_u64().unwrap() >= 2);
}
