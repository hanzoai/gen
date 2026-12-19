//! Pure-Rust lexical (13-gram) + semantic (TF-IDF cosine `< 0.55`)
//! decontamination and cross-split disjointness verifier.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

pub const DEFAULT_NGRAM_SIZE: usize = 13;
pub const DEFAULT_MAX_TFIDF_COSINE: f64 = 0.55;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecontamDocument {
    pub id: String,
    pub split: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContaminationHit {
    pub dev_id: String,
    pub reserved_id: String,
    pub kind: String,
    pub lexical_13gram_matches: usize,
    pub tfidf_cosine: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecontamReport {
    pub clean: bool,
    pub dev_count: usize,
    pub reserved_count: usize,
    pub ngram_size: usize,
    pub max_tfidf_cosine_threshold: f64,
    pub max_observed_cosine: f64,
    pub duplicate_ids: Vec<String>,
    pub lexical_hits: usize,
    pub semantic_hits: usize,
    pub hits: Vec<ContaminationHit>,
}

fn tokenize(text: &str) -> Vec<String> {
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
}

fn word_ngrams(tokens: &[String], n: usize) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    if n == 0 || tokens.len() < n {
        return set;
    }
    for window in tokens.windows(n) {
        set.insert(window.join(" "));
    }
    set
}

fn char_ngrams(text: &str, n: usize) -> BTreeSet<String> {
    let normalized: Vec<char> = text
        .chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(char::to_lowercase)
        .collect();
    let mut set = BTreeSet::new();
    if n == 0 || normalized.len() < n {
        return set;
    }
    for window in normalized.windows(n) {
        set.insert(window.iter().collect());
    }
    set
}

fn tfidf_sparse_vectors(docs_tokens: &[Vec<String>]) -> Vec<BTreeMap<usize, f64>> {
    let mut vocab: BTreeMap<String, usize> = BTreeMap::new();
    let mut df: Vec<usize> = Vec::new();

    let mut per_doc_tf: Vec<BTreeMap<usize, usize>> = Vec::with_capacity(docs_tokens.len());
    for toks in docs_tokens {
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

    let num_docs = docs_tokens.len().max(1) as f64;
    let mut out = Vec::with_capacity(docs_tokens.len());
    for counts in per_doc_tf {
        let total = counts.values().sum::<usize>().max(1) as f64;
        let mut vec_map = BTreeMap::new();
        let mut norm_sq = 0.0_f64;
        for (id, c) in counts {
            let tf = (c as f64) / total;
            let idf = ((num_docs + 1.0) / (df[id] as f64 + 1.0)).ln() + 1.0;
            let w = tf * idf;
            norm_sq += w * w;
            vec_map.insert(id, w);
        }
        let norm = norm_sq.sqrt().max(1e-12);
        for v in vec_map.values_mut() {
            *v /= norm;
        }
        out.push(vec_map);
    }
    out
}

fn sparse_cosine(a: &BTreeMap<usize, f64>, b: &BTreeMap<usize, f64>) -> f64 {
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let mut sum = 0.0_f64;
    for (k, &v) in small {
        if let Some(&u) = large.get(k) {
            sum += v * u;
        }
    }
    sum.clamp(0.0, 1.0)
}

/// Verify strict disjointness and lexical (13-gram) + semantic (TF-IDF cosine
/// `< max_tfidf_cosine`) decontamination between `dev_docs` (`T_dev`) and
/// `reserved_docs` (`P_reserved`).
pub fn verify_decontamination(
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
    let dev_ids: BTreeSet<&str> = dev_docs.iter().map(|d| d.id.as_str()).collect();
    let mut duplicate_ids: Vec<String> = reserved_docs
        .iter()
        .filter(|r| dev_ids.contains(r.id.as_str()))
        .map(|r| r.id.clone())
        .collect();
    duplicate_ids.sort();
    duplicate_ids.dedup();

    let mut all_tokens = Vec::with_capacity(dev_docs.len() + reserved_docs.len());
    for d in dev_docs.iter().chain(reserved_docs.iter()) {
        all_tokens.push(tokenize(&d.text));
    }
    let tfidf_vecs = tfidf_sparse_vectors(&all_tokens);
    let (dev_vecs, res_vecs) = tfidf_vecs.split_at(dev_docs.len());

    let dev_word_ngrams: Vec<BTreeSet<String>> = all_tokens[..dev_docs.len()]
        .iter()
        .map(|t| word_ngrams(t, n))
        .collect();
    let res_word_ngrams: Vec<BTreeSet<String>> = all_tokens[dev_docs.len()..]
        .iter()
        .map(|t| word_ngrams(t, n))
        .collect();

    // Character 13-gram fallback for short strings (< 13 words) so verbatim copies are caught.
    let dev_char_ngrams: Vec<Option<BTreeSet<String>>> = dev_docs
        .iter()
        .enumerate()
        .map(|(i, d)| {
            if all_tokens[i].len() < n {
                Some(char_ngrams(&d.text, n))
            } else {
                None
            }
        })
        .collect();
    let res_char_ngrams: Vec<Option<BTreeSet<String>>> = reserved_docs
        .iter()
        .enumerate()
        .map(|(j, d)| {
            if all_tokens[dev_docs.len() + j].len() < n {
                Some(char_ngrams(&d.text, n))
            } else {
                None
            }
        })
        .collect();

    let mut hits = Vec::new();
    let mut lexical_hits = 0usize;
    let mut semantic_hits = 0usize;
    let mut max_observed_cosine = 0.0_f64;

    for (i, d) in dev_docs.iter().enumerate() {
        for (j, r) in reserved_docs.iter().enumerate() {
            let mut lex_overlap = dev_word_ngrams[i]
                .intersection(&res_word_ngrams[j])
                .count();
            if lex_overlap == 0 {
                if let (Some(dc), Some(rc)) = (&dev_char_ngrams[i], &res_char_ngrams[j]) {
                    // For short texts, require exact full normalized substring overlap (all shingles).
                    let common = dc.intersection(rc).count();
                    if common > 0 && common >= dc.len().min(rc.len()) {
                        lex_overlap = common;
                    }
                }
            }
            let cos = sparse_cosine(&dev_vecs[i], &res_vecs[j]);
            if cos > max_observed_cosine {
                max_observed_cosine = cos;
            }
            let is_lex = lex_overlap > 0;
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
                    lexical_13gram_matches: lex_overlap,
                    tfidf_cosine: cos,
                });
            }
        }
    }

    let clean = duplicate_ids.is_empty() && hits.is_empty();
    DecontamReport {
        clean,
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
