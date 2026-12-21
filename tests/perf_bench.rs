//! Pure-Rust reproducible microbenchmarks (`#[ignore]`) and parity checks for
//! `autopilot::decontam`, `learning::hmem`, and `learning::corpus_io`.
//!
//! Run benchmarks:
//!   cargo test --release --locked --test perf_bench -- --ignored --nocapture

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use clap::Parser;
use hanzo_gen::autopilot::decontam::{
    verify_decontamination, ContaminationHit, DecontamDocument, DecontamReport,
    DEFAULT_MAX_TFIDF_COSINE, DEFAULT_NGRAM_SIZE,
};
use hanzo_gen::learning::corpus::{
    read_local_corpus_rows, CorpusCli, CorpusSubcommand, LicensePartition,
};
use hanzo_gen::learning::hmem::{
    compile_hmem_from_facts, HmemCompileConfig, HmemFact, DEFAULT_HEAD_WIDTH,
};
use hanzo_gen::learning::{contains_secret, redact_secrets};

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

const COMMON_WORDS: &[&str] = &[
    "the",
    "of",
    "and",
    "in",
    "to",
    "a",
    "for",
    "is",
    "with",
    "that",
    "by",
    "on",
    "as",
    "from",
    "at",
    "using",
    "under",
    "between",
    "given",
    "where",
    "when",
    "we",
    "derive",
    "compute",
    "evaluate",
    "consider",
    "system",
    "model",
    "function",
    "state",
    "energy",
    "field",
    "matrix",
    "operator",
    "bound",
    "limit",
    "rate",
    "order",
    "value",
    "solution",
    "equation",
    "method",
    "process",
    "structure",
    "density",
    "spectrum",
    "gradient",
    "tensor",
    "vector",
    "scalar",
];

const DOMAIN_WORDS: &[&str] = &[
    "hamiltonian",
    "lagrangian",
    "eigenvalue",
    "chebyshev",
    "toeplitz",
    "stabilizer",
    "syndrome",
    "thermodynamic",
    "partition",
    "paramagnetic",
    "electrocyclic",
    "woodward",
    "hoffmann",
    "disrotatory",
    "suprafacial",
    "cycloaddition",
    "stochastic",
    "martingale",
    "riemannian",
    "manifold",
    "geodesic",
    "cohomology",
    "homomorphism",
    "isomorphism",
    "topological",
    "renormalization",
    "perturbation",
    "propagator",
    "feynman",
    "dirac",
    "fermionic",
    "bosonic",
    "superconducting",
    "josephson",
    "bogoliubov",
    "kohn",
    "sham",
    "hartree",
    "fock",
    "brillouin",
    "phonon",
    "magnon",
    "exciton",
    "polariton",
    "plasmon",
    "soliton",
    "instanton",
    "monopole",
    "catalyst",
    "enantiomer",
    "diastereomer",
    "stereocenter",
    "nucleophile",
    "electrophile",
    "tautomer",
    "zwitterion",
    "metalloprotein",
    "cytochrome",
    "ribosome",
    "polymerase",
    "transcription",
    "methylation",
    "acetylation",
    "phosphorylation",
    "ubiquitination",
    "chromatin",
    "mitochondria",
    "chloroplast",
    "photosystem",
    "glycolysis",
    "krebs",
    "allosteric",
    "kinetics",
    "michaelis",
    "menten",
    "cooperativity",
    "diffusivity",
    "viscosity",
    "turbulence",
    "navier",
    "stokes",
    "reynolds",
    "bernoulli",
    "helmholtz",
    "maxwell",
    "boltzmann",
    "laplacian",
    "fourier",
    "wavelet",
    "kalman",
    "markov",
    "dirichlet",
    "neumann",
    "galerkin",
    "krylov",
    "lanczos",
    "arnoldi",
    "householder",
    "cholesky",
    "preconditioner",
    "sparse",
    "lockfree",
    "linearizable",
    "quorum",
    "consensus",
    "byzantine",
    "merkle",
    "lattice",
    "polynomial",
    "elliptic",
    "pairing",
    "homomorphic",
    "zkstark",
    "schnorr",
    "dilithium",
    "kyber",
    "keccak",
    "simd",
    "avx",
    "neon",
    "cacheline",
    "prefetch",
    "pipelined",
    "branchless",
    "arena",
    "slab",
    "epoll",
    "iouring",
    "futex",
    "spinlock",
    "rcu",
    "hazard",
    "epoch",
    "reclamation",
];

fn synth_vocab() -> Vec<String> {
    let mut v = Vec::with_capacity(4096);
    for (i, &w) in DOMAIN_WORDS.iter().enumerate() {
        v.push(w.to_string());
        for s in 0..24 {
            v.push(format!("{w}{s}k{}", (i * 7 + s) % 97));
        }
    }
    v
}

fn gen_doc_text(rng: &mut XorShift64, vocab: &[String], words: usize) -> String {
    let mut out = String::with_capacity(words * 8);
    let topic_base = rng.range(vocab.len().saturating_sub(128).max(1));
    for w in 0..words {
        if w > 0 {
            out.push(' ');
        }
        let r = rng.range(100);
        if r < 35 {
            out.push_str(COMMON_WORDS[rng.range(COMMON_WORDS.len())]);
        } else if r < 80 {
            let idx = (topic_base + rng.range(128)) % vocab.len();
            out.push_str(&vocab[idx]);
        } else {
            out.push_str(&vocab[rng.range(vocab.len())]);
        }
    }
    out
}

fn build_decontam_dataset(
    num_dev: usize,
    num_reserved: usize,
) -> (Vec<DecontamDocument>, Vec<DecontamDocument>, usize) {
    let vocab = synth_vocab();
    let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);

    let mut reserved = Vec::with_capacity(num_reserved);
    for j in 0..num_reserved {
        let len = if j % 50 == 0 {
            7 + rng.range(4)
        } else {
            55 + rng.range(35)
        };
        reserved.push(DecontamDocument {
            id: format!("res-{j:05}"),
            split: "P_reserved".into(),
            text: gen_doc_text(&mut rng, &vocab, len),
        });
    }

    let mut dev = Vec::with_capacity(num_dev);
    for i in 0..num_dev {
        let text = if i % 200 == 17 {
            // Verbatim 13-gram lexical leak from a long reserved doc.
            let src = &reserved[(i / 200 * 7 + 1) % num_reserved];
            let src_words: Vec<&str> = src.text.split_whitespace().collect();
            if src_words.len() >= 20 {
                format!(
                    "{} {} {}",
                    gen_doc_text(&mut rng, &vocab, 20),
                    src_words[3..18].join(" "),
                    gen_doc_text(&mut rng, &vocab, 20)
                )
            } else {
                src.text.clone()
            }
        } else if i % 200 == 53 {
            // High-overlap semantic paraphrase (reversed word order, no 13-gram).
            let src = &reserved[(i / 200 * 11 + 2) % num_reserved];
            let mut words: Vec<&str> = src.text.split_whitespace().collect();
            words.reverse();
            words.join(" ")
        } else if i % 100 == 99 {
            // Short doc (< 13 words) exercising char 13-gram fallback.
            if i % 500 == 99 {
                reserved[0].text.clone()
            } else {
                let len = 6 + rng.range(5);
                gen_doc_text(&mut rng, &vocab, len)
            }
        } else {
            let len = 60 + rng.range(40);
            gen_doc_text(&mut rng, &vocab, len)
        };
        dev.push(DecontamDocument {
            id: format!("dev-{i:06}"),
            split: "T_dev".into(),
            text,
        });
    }

    let total_bytes: usize = dev.iter().map(|d| d.text.len()).sum::<usize>()
        + reserved.iter().map(|d| d.text.len()).sum::<usize>();
    (dev, reserved, total_bytes)
}

fn build_hmem_facts(num_facts: usize) -> (Vec<HmemFact>, usize) {
    let vocab = synth_vocab();
    let mut rng = XorShift64(0xD1B5_4A32_D192_ED03);
    let mut facts: Vec<HmemFact> = Vec::with_capacity(num_facts);
    let mut bytes = 0usize;
    for i in 0..num_facts {
        let cue = if i > 10 && i % 64 == 0 {
            facts[i - 7].cue.clone()
        } else {
            format!(
                "{} {} {}",
                vocab[rng.range(vocab.len())],
                vocab[rng.range(vocab.len())],
                vocab[rng.range(vocab.len())]
            )
        };
        let p_len = 28 + rng.range(18);
        let principle = gen_doc_text(&mut rng, &vocab, p_len);
        let eq = format!("E_{i} = (1/2) * hbar * omega_{} + delta_{}", i % 97, i % 31);
        let dom = format!("science.domain_{}", i % 12);
        let l3 = format!("nvidia/OpenScienceReasoning-2@abcdef123456:{dom}#fact-{i:06}");
        bytes += cue.len() + principle.len() + eq.len() + dom.len() + l3.len();
        facts.push(HmemFact {
            fact_id: format!("fact-{i:06}"),
            cue,
            principle,
            equation_or_mechanism: eq,
            domain_dimension: dom,
            l3_ptr: l3,
            source_repo: "nvidia/OpenScienceReasoning-2".into(),
            license: "cc-by-4.0".into(),
        });
    }
    (facts, bytes)
}

fn write_corpus_jsonl(path: &std::path::Path, num_rows: usize) -> usize {
    let vocab = synth_vocab();
    let mut rng = XorShift64(0x94D0_49BB_1331_11EB);
    let f = File::create(path).unwrap();
    let mut w = BufWriter::new(f);
    let mut bytes = 0usize;
    for i in 0..num_rows {
        let q_len = 24 + rng.range(16);
        let q = gen_doc_text(&mut rng, &vocab, q_len);
        let s_len = 36 + rng.range(24);
        let sol = gen_doc_text(&mut rng, &vocab, s_len);
        let payload = serde_json::json!({
            "input": q,
            "expected_answer": format!("ans-{}", i % 1000),
            "output": sol,
            "options": {"A": "alpha", "B": "beta", "C": "gamma", "D": "delta"}
        })
        .to_string();
        let row = serde_json::json!({
            "id": format!("osr2-{i:06}"),
            "repo_id": "nvidia/OpenScienceReasoning-2",
            "commit_sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "spdx_licenses": ["cc-by-4.0"],
            "domain_slug": format!("science.sub{}", i % 8),
            "license_partition": "permissive",
            "payload_json": payload
        });
        let line = serde_json::to_string(&row).unwrap();
        bytes += line.len() + 1;
        writeln!(w, "{line}").unwrap();
    }
    w.flush().unwrap();
    bytes
}

#[test]
#[ignore]
fn bench_decontam_1k_and_10k() {
    for &n_dev in &[1_000usize, 10_000usize] {
        let (dev, reserved, total_bytes) = build_decontam_dataset(n_dev, 500);
        let t0 = Instant::now();
        let rep = verify_decontamination(
            &dev,
            &reserved,
            DEFAULT_NGRAM_SIZE,
            DEFAULT_MAX_TFIDF_COSINE,
        );
        let dt = t0.elapsed();
        let ms = dt.as_secs_f64() * 1_000.0;
        let docs_per_s = (n_dev as f64) / dt.as_secs_f64();
        let mib_per_s = (total_bytes as f64 / (1024.0 * 1024.0)) / dt.as_secs_f64();
        println!(
            "BENCH decontam n_dev={n_dev} n_res=500: {ms:.2} ms | {docs_per_s:.1} docs/s | {mib_per_s:.2} MiB/s | lex={} sem={} hits={} max_cos={:.12}",
            rep.lexical_hits, rep.semantic_hits, rep.hits.len(), rep.max_observed_cosine
        );
    }
}

#[test]
#[ignore]
fn bench_hmem_compile_1k_and_10k() {
    for &n_facts in &[1_000usize, 10_000usize] {
        let (facts, total_bytes) = build_hmem_facts(n_facts);
        let cfg = HmemCompileConfig {
            bank_id: format!("bench-bank-{n_facts}"),
            namespace: "org/hanzo".into(),
            head_width: DEFAULT_HEAD_WIDTH,
            ..Default::default()
        };
        let t0 = Instant::now();
        let (_bank, rep) = compile_hmem_from_facts(&facts, &cfg).unwrap();
        let dt = t0.elapsed();
        let ms = dt.as_secs_f64() * 1_000.0;
        let facts_per_s = (n_facts as f64) / dt.as_secs_f64();
        let mib_per_s = (total_bytes as f64 / (1024.0 * 1024.0)) / dt.as_secs_f64();
        println!(
            "BENCH hmem_compile n_facts={n_facts}: {ms:.2} ms | {facts_per_s:.1} facts/s | {mib_per_s:.2} MiB/s | rows={} coll={} full_conf={} corpus={} content={}",
            rep.unique_rows,
            rep.collision_count,
            rep.full_sig_conflicts,
            &rep.corpus_sha256[..16],
            &rep.content_sha256[..16],
        );
    }
}

#[test]
#[ignore]
fn bench_corpus_io_jsonl_1k_and_10k() {
    let dir = tempfile::tempdir().unwrap();
    for &n_rows in &[1_000usize, 10_000usize] {
        let path = dir.path().join(format!("shard_{n_rows}.jsonl"));
        let file_bytes = write_corpus_jsonl(&path, n_rows);
        let t0 = Instant::now();
        let rows = read_local_corpus_rows(&path, LicensePartition::Permissive, None).unwrap();
        let dt = t0.elapsed();
        let ms = dt.as_secs_f64() * 1_000.0;
        let rows_per_s = (rows.len() as f64) / dt.as_secs_f64();
        let mib_per_s = (file_bytes as f64 / (1024.0 * 1024.0)) / dt.as_secs_f64();
        let first_sha = &rows[0].content_sha256[..12];
        let last_sha = &rows[rows.len() - 1].content_sha256[..12];
        println!(
            "BENCH corpus_io_jsonl n_rows={n_rows}: {ms:.2} ms | {rows_per_s:.1} rows/s | {mib_per_s:.2} MiB/s | kept={} first={first_sha} last={last_sha}",
            rows.len(),
        );
    }
}

/// Independent brute-force reference matching the original `verify_decontamination` spec.
fn brute_force_decontam(
    dev_docs: &[DecontamDocument],
    reserved_docs: &[DecontamDocument],
    ngram_size: usize,
    max_tfidf_cosine: f64,
) -> DecontamReport {
    let n = if ngram_size == 0 {
        DEFAULT_NGRAM_SIZE
    } else {
        ngram_size
    };
    let tokenize = |text: &str| -> Vec<String> {
        let mut tokens = Vec::new();
        let mut cur = String::new();
        for ch in text.chars() {
            if ch.is_alphanumeric() {
                for lc in ch.to_lowercase() {
                    cur.push(lc);
                }
            } else if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
        }
        if !cur.is_empty() {
            tokens.push(cur);
        }
        tokens
    };
    let word_ngrams = |tokens: &[String]| -> BTreeSet<String> {
        if tokens.len() < n {
            BTreeSet::new()
        } else {
            tokens.windows(n).map(|w| w.join(" ")).collect()
        }
    };
    let char_ngrams = |text: &str| -> BTreeSet<String> {
        let norm: Vec<char> = text
            .chars()
            .filter(|c| !c.is_whitespace())
            .flat_map(char::to_lowercase)
            .collect();
        if norm.len() < n {
            BTreeSet::new()
        } else {
            norm.windows(n).map(|w| w.iter().collect()).collect()
        }
    };

    let dev_ids: BTreeSet<&str> = dev_docs.iter().map(|d| d.id.as_str()).collect();
    let mut duplicate_ids: Vec<String> = reserved_docs
        .iter()
        .filter(|r| dev_ids.contains(r.id.as_str()))
        .map(|r| r.id.clone())
        .collect();
    duplicate_ids.sort();
    duplicate_ids.dedup();

    let all_tokens: Vec<Vec<String>> = dev_docs
        .iter()
        .chain(reserved_docs.iter())
        .map(|d| tokenize(&d.text))
        .collect();
    let mut vocab: BTreeMap<String, usize> = BTreeMap::new();
    let mut df: Vec<usize> = Vec::new();
    let mut per_doc_tf: Vec<BTreeMap<usize, usize>> = Vec::with_capacity(all_tokens.len());
    for toks in &all_tokens {
        let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
        for tok in toks {
            let next_id = vocab.len();
            let id = *vocab.entry(tok.clone()).or_insert_with(|| {
                df.push(0);
                next_id
            });
            *counts.entry(id).or_default() += 1;
        }
        for &id in counts.keys() {
            df[id] += 1;
        }
        per_doc_tf.push(counts);
    }
    let num_docs = all_tokens.len().max(1) as f64;
    let tfidf_vecs: Vec<BTreeMap<usize, f64>> = per_doc_tf
        .into_iter()
        .map(|counts| {
            let total = counts.values().sum::<usize>().max(1) as f64;
            let mut m = BTreeMap::new();
            let mut norm_sq = 0.0_f64;
            for (id, c) in counts {
                let w =
                    (c as f64 / total) * (((num_docs + 1.0) / (df[id] as f64 + 1.0)).ln() + 1.0);
                norm_sq += w * w;
                m.insert(id, w);
            }
            let norm = norm_sq.sqrt().max(1e-12);
            for v in m.values_mut() {
                *v /= norm;
            }
            m
        })
        .collect();
    let (dev_vecs, res_vecs) = tfidf_vecs.split_at(dev_docs.len());
    let dev_wn: Vec<_> = all_tokens[..dev_docs.len()]
        .iter()
        .map(|t| word_ngrams(t))
        .collect();
    let res_wn: Vec<_> = all_tokens[dev_docs.len()..]
        .iter()
        .map(|t| word_ngrams(t))
        .collect();
    let dev_cn: Vec<_> = dev_docs
        .iter()
        .enumerate()
        .map(|(i, d)| (all_tokens[i].len() < n).then(|| char_ngrams(&d.text)))
        .collect();
    let res_cn: Vec<_> = reserved_docs
        .iter()
        .enumerate()
        .map(|(j, d)| (all_tokens[dev_docs.len() + j].len() < n).then(|| char_ngrams(&d.text)))
        .collect();

    let mut hits = Vec::new();
    let mut lexical_hits = 0usize;
    let mut semantic_hits = 0usize;
    let mut max_observed_cosine = 0.0_f64;
    for (i, d) in dev_docs.iter().enumerate() {
        for (j, r) in reserved_docs.iter().enumerate() {
            let mut lex = dev_wn[i].intersection(&res_wn[j]).count();
            if lex == 0 {
                if let (Some(dc), Some(rc)) = (&dev_cn[i], &res_cn[j]) {
                    let common = dc.intersection(rc).count();
                    if common > 0 && common >= dc.len().min(rc.len()) {
                        lex = common;
                    }
                }
            }
            let cos: f64 = dev_vecs[i]
                .iter()
                .filter_map(|(k, &v)| res_vecs[j].get(k).map(|&u| v * u))
                .sum::<f64>()
                .clamp(0.0, 1.0);
            if cos > max_observed_cosine {
                max_observed_cosine = cos;
            }
            let is_lex = lex > 0;
            let is_sem = cos >= max_tfidf_cosine;
            if is_lex || is_sem {
                if is_lex {
                    lexical_hits += 1;
                }
                if is_sem {
                    semantic_hits += 1;
                }
                let kind = match (is_lex, is_sem) {
                    (true, true) => "lexical_13gram+semantic_tfidf",
                    (true, false) => "lexical_13gram",
                    (false, true) => "semantic_tfidf",
                    (false, false) => unreachable!(),
                };
                hits.push(ContaminationHit {
                    dev_id: d.id.clone(),
                    reserved_id: r.id.clone(),
                    kind: kind.to_string(),
                    lexical_13gram_matches: lex,
                    tfidf_cosine: cos,
                });
            }
        }
    }
    DecontamReport {
        clean: duplicate_ids.is_empty() && hits.is_empty(),
        dev_count: dev_docs.len(),
        reserved_count: reserved_docs.len(),
        ngram_size: n,
        max_tfidf_cosine_threshold: max_tfidf_cosine,
        max_observed_cosine,
        duplicate_ids,
        lexical_hits,
        semantic_hits,
        hits,
    }
}

#[test]
fn inverted_index_decontam_matches_bruteforce_within_1e10_on_random_and_adversarial_docs() {
    let (mut dev, mut reserved, _) = build_decontam_dataset(320, 80);

    // Adversarial cases: repeated 13-grams within a doc, Unicode case-folding, empty doc, duplicate ID.
    let repeated_13 = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu";
    reserved.push(DecontamDocument {
        id: "res-adv-repeat".into(),
        split: "P_reserved".into(),
        text: format!("{repeated_13} filler {repeated_13}"),
    });
    dev.push(DecontamDocument {
        id: "dev-adv-repeat".into(),
        split: "T_dev".into(),
        text: format!("intro {repeated_13} middle {repeated_13} outro"),
    });
    reserved.push(DecontamDocument {
        id: "res-adv-unicode".into(),
        split: "P_reserved".into(),
        text: "Straße Größe Ωmega quantum Hamiltonian".into(),
    });
    dev.push(DecontamDocument {
        id: "dev-adv-unicode".into(),
        split: "T_dev".into(),
        text: "STRASSE GRÖSSE ωmega quantum hamiltonian".into(),
    });
    dev.push(DecontamDocument {
        id: "dev-adv-empty".into(),
        split: "T_dev".into(),
        text: "   !!!   ".into(),
    });
    reserved.push(DecontamDocument {
        id: "dev-000001".into(),
        split: "P_reserved".into(),
        text: "completely disjoint botanical notes".into(),
    });

    let fast = verify_decontamination(
        &dev,
        &reserved,
        DEFAULT_NGRAM_SIZE,
        DEFAULT_MAX_TFIDF_COSINE,
    );
    let ref_rep = brute_force_decontam(
        &dev,
        &reserved,
        DEFAULT_NGRAM_SIZE,
        DEFAULT_MAX_TFIDF_COSINE,
    );

    assert_eq!(fast.clean, ref_rep.clean);
    assert_eq!(fast.duplicate_ids, ref_rep.duplicate_ids);
    assert_eq!(fast.lexical_hits, ref_rep.lexical_hits);
    assert_eq!(fast.semantic_hits, ref_rep.semantic_hits);
    assert!(
        (fast.max_observed_cosine - ref_rep.max_observed_cosine).abs() < 1e-10,
        "max_observed_cosine drift: fast={} ref={}",
        fast.max_observed_cosine,
        ref_rep.max_observed_cosine
    );
    assert_eq!(fast.hits.len(), ref_rep.hits.len());
    for (a, b) in fast.hits.iter().zip(ref_rep.hits.iter()) {
        assert_eq!(a.dev_id, b.dev_id);
        assert_eq!(a.reserved_id, b.reserved_id);
        assert_eq!(a.kind, b.kind);
        assert_eq!(a.lexical_13gram_matches, b.lexical_13gram_matches);
        assert!(
            (a.tfidf_cosine - b.tfidf_cosine).abs() < 1e-10,
            "cosine drift on {} vs {}: fast={} ref={}",
            a.dev_id,
            a.reserved_id,
            a.tfidf_cosine,
            b.tfidf_cosine
        );
    }
}

#[test]
fn fast_contains_secret_matches_redact_secrets_parity() {
    let cases = [
        "",
        "Zero-point energy of a 1D quantum harmonic oscillator is hbar*omega/2",
        "-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----",
        "AKIAIOSFODNN7EXAMPLE",
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
        "postgres://admin:s3cr3tpass@db.internal:5432/app",
        "postgres://admin:placeholder@db.internal:5432/app",
        "Authorization: Bearer tok_live_abc123456",
        "Authorization: Bearer <redacted>",
        "db_password=supersecretvalue",
        "db_password=changeme",
        "api-key: $API_KEY",
        "api-key: realvalue12345",
        "sk-ant-api03-1234567890abcdef",
        "ghp_1234567890abcdef1234567890",
        "normal equation x=12345 y:67890",
    ];
    for text in cases {
        let (_, matches) = redact_secrets(text);
        assert_eq!(
            contains_secret(text),
            !matches.is_empty(),
            "contains_secret mismatch on `{text}`"
        );
    }
}

#[test]
fn corpus_cli_uses_filter_as_single_verb() {
    let cli =
        CorpusCli::try_parse_from(["corpus", "filter", "input.jsonl", "--out", "clean.jsonl"])
            .unwrap();
    assert!(matches!(cli.command, CorpusSubcommand::Filter { .. }));
    assert!(
        CorpusCli::try_parse_from(["corpus", "decontam", "input.jsonl", "--out", "clean.jsonl"])
            .is_err(),
        "old `decontam` CLI verb must not exist as duplicate alias"
    );
}
