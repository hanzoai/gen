//! Pure-Rust lexical (13-gram) + semantic (TF-IDF cosine `< 0.55`)
//! decontamination and cross-split disjointness verifier.
//!
//! Uses integer-interned tokenization, zero-allocation inverted 13-gram posting
//! lists with exact slice verification, CSR sparse inverted TF-IDF postings,
//! and scoped multi-threading (`std::thread::scope`) for exact parity with
//! brute-force all-pairs scoring at O(N · avg_postings) cost.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use serde::{Deserialize, Serialize};

pub const DEFAULT_NGRAM_SIZE: usize = 13;
pub const DEFAULT_MAX_TFIDF_COSINE: f64 = 0.55;

const PARALLEL_DOC_THRESHOLD: usize = 256;
const DENSE_SCORE_THRESHOLD: usize = 4096;
const FX_SEED: u64 = 0x517c_c1b7_2722_0a95;

#[derive(Default)]
struct FxHasher(u64);

impl FxHasher {
    #[inline]
    fn mix(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(FX_SEED);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let v = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.mix(v);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let v = u32::from_ne_bytes(bytes[..4].try_into().unwrap());
            self.mix(u64::from(v));
            bytes = &bytes[4..];
        }
        for &b in bytes {
            self.mix(u64::from(b));
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

type FxBuildHasher = BuildHasherDefault<FxHasher>;
type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
type FxHashSet<T> = HashSet<T, FxBuildHasher>;

#[inline]
fn hash_u32_slice(slice: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &x in slice {
        h = (h.rotate_left(5) ^ u64::from(x)).wrapping_mul(FX_SEED);
    }
    h
}

#[inline]
fn hash_char_slice(slice: &[char]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &c in slice {
        h = (h.rotate_left(5) ^ u64::from(c as u32)).wrapping_mul(FX_SEED);
    }
    h
}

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

fn worker_count(work_items: usize) -> usize {
    if work_items < PARALLEL_DOC_THRESHOLD {
        return 1;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16)
        .min((work_items / 128).max(1))
}

#[inline]
fn intern_token(
    tok: &str,
    vocab_map: &mut FxHashMap<String, u32>,
    vocab_words: &mut Vec<String>,
) -> u32 {
    if let Some(&id) = vocab_map.get(tok) {
        return id;
    }
    let id = vocab_words.len() as u32;
    let owned = tok.to_owned();
    vocab_words.push(owned.clone());
    vocab_map.insert(owned, id);
    id
}

fn tokenize_into_ids(
    text: &str,
    scratch: &mut String,
    vocab_map: &mut FxHashMap<String, u32>,
    vocab_words: &mut Vec<String>,
) -> Vec<u32> {
    let mut ids = Vec::with_capacity(text.len() / 6);
    scratch.clear();
    if text.is_ascii() {
        let bytes = text.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i].is_ascii_alphanumeric() {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                    i += 1;
                }
                let slice = &bytes[start..i];
                if slice.iter().all(|b| !b.is_ascii_uppercase()) {
                    // Safety: input is valid ASCII subset of UTF-8.
                    let s = unsafe { std::str::from_utf8_unchecked(slice) };
                    ids.push(intern_token(s, vocab_map, vocab_words));
                } else {
                    scratch.clear();
                    for &b in slice {
                        scratch.push(b.to_ascii_lowercase() as char);
                    }
                    ids.push(intern_token(scratch.as_str(), vocab_map, vocab_words));
                }
            } else {
                i += 1;
            }
        }
        return ids;
    }

    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                scratch.push(lc);
            }
        } else if !scratch.is_empty() {
            ids.push(intern_token(scratch.as_str(), vocab_map, vocab_words));
            scratch.clear();
        }
    }
    if !scratch.is_empty() {
        ids.push(intern_token(scratch.as_str(), vocab_map, vocab_words));
        scratch.clear();
    }
    ids
}

fn tokenize_corpus(
    dev_docs: &[DecontamDocument],
    reserved_docs: &[DecontamDocument],
) -> (Vec<Vec<u32>>, Vec<Vec<u32>>, usize) {
    let total = dev_docs.len() + reserved_docs.len();
    let threads = worker_count(total);
    if threads <= 1 {
        let mut vocab_map = FxHashMap::with_capacity_and_hasher(1024, FxBuildHasher::default());
        let mut vocab_words = Vec::with_capacity(1024);
        let mut scratch = String::with_capacity(64);
        let dev_tokens = dev_docs
            .iter()
            .map(|d| tokenize_into_ids(&d.text, &mut scratch, &mut vocab_map, &mut vocab_words))
            .collect();
        let res_tokens = reserved_docs
            .iter()
            .map(|d| tokenize_into_ids(&d.text, &mut scratch, &mut vocab_map, &mut vocab_words))
            .collect();
        return (dev_tokens, res_tokens, vocab_words.len());
    }

    let texts: Vec<&str> = dev_docs
        .iter()
        .chain(reserved_docs.iter())
        .map(|d| d.text.as_str())
        .collect();
    let chunk_size = total.div_ceil(threads);
    let mut partials: Vec<(Vec<String>, Vec<Vec<u32>>)> = std::thread::scope(|s| {
        let handles: Vec<_> = texts
            .chunks(chunk_size)
            .map(|chunk| {
                s.spawn(move || {
                    let mut vmap =
                        FxHashMap::with_capacity_and_hasher(2048, FxBuildHasher::default());
                    let mut vwords = Vec::with_capacity(2048);
                    let mut scratch = String::with_capacity(64);
                    let docs = chunk
                        .iter()
                        .map(|t| tokenize_into_ids(t, &mut scratch, &mut vmap, &mut vwords))
                        .collect();
                    (vwords, docs)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    // Merge per-thread vocabularies into one global ID space.
    let mut global_map = FxHashMap::with_capacity_and_hasher(4096, FxBuildHasher::default());
    let mut global_len = 0u32;
    let remaps: Vec<Vec<u32>> = partials
        .iter_mut()
        .map(|(vwords, _)| {
            vwords
                .drain(..)
                .map(|w| {
                    *global_map.entry(w).or_insert_with(|| {
                        let id = global_len;
                        global_len += 1;
                        id
                    })
                })
                .collect()
        })
        .collect();

    std::thread::scope(|s| {
        for ((_, docs), remap) in partials.iter_mut().zip(&remaps) {
            s.spawn(move || {
                for tok_vec in docs.iter_mut() {
                    for id in tok_vec.iter_mut() {
                        *id = remap[*id as usize];
                    }
                }
            });
        }
    });

    let mut all_tokens = Vec::with_capacity(total);
    for (_, mut docs) in partials {
        all_tokens.append(&mut docs);
    }
    let res_tokens = all_tokens.split_off(dev_docs.len());
    (all_tokens, res_tokens, global_len as usize)
}

fn build_tf_list(tokens: &[u32], scratch: &mut Vec<u32>) -> Vec<(u32, u32)> {
    if tokens.is_empty() {
        return Vec::new();
    }
    scratch.clear();
    scratch.extend_from_slice(tokens);
    scratch.sort_unstable();
    let mut out = Vec::with_capacity(scratch.len().min(64));
    let mut cur = scratch[0];
    let mut cnt = 1u32;
    for &id in &scratch[1..] {
        if id == cur {
            cnt += 1;
        } else {
            out.push((cur, cnt));
            cur = id;
            cnt = 1;
        }
    }
    out.push((cur, cnt));
    out
}

fn build_all_tf_lists(docs: &[Vec<u32>]) -> Vec<Vec<(u32, u32)>> {
    let threads = worker_count(docs.len());
    if threads <= 1 {
        let mut scratch = Vec::with_capacity(128);
        return docs
            .iter()
            .map(|t| build_tf_list(t, &mut scratch))
            .collect();
    }
    let chunk_size = docs.len().div_ceil(threads);
    let chunks: Vec<Vec<Vec<(u32, u32)>>> = std::thread::scope(|s| {
        let handles: Vec<_> = docs
            .chunks(chunk_size)
            .map(|chunk| {
                s.spawn(move || {
                    let mut scratch = Vec::with_capacity(128);
                    chunk
                        .iter()
                        .map(|t| build_tf_list(t, &mut scratch))
                        .collect()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = Vec::with_capacity(docs.len());
    for mut c in chunks {
        out.append(&mut c);
    }
    out
}

fn normalize_tfidf_into(
    tf_list: &[(u32, u32)],
    total_tokens: usize,
    idf: &[f64],
    out: &mut Vec<(u32, f64)>,
) {
    out.clear();
    if tf_list.is_empty() {
        return;
    }
    let total = total_tokens.max(1) as f64;
    let mut norm_sq = 0.0_f64;
    for &(id, c) in tf_list {
        let w = (f64::from(c) / total) * idf[id as usize];
        norm_sq += w * w;
        out.push((id, w));
    }
    let norm = norm_sq.sqrt().max(1e-12);
    for (_, w) in out.iter_mut() {
        *w /= norm;
    }
}

struct CsrPostings {
    offsets: Vec<usize>,
    entries: Vec<(u32, f64)>,
}

impl CsrPostings {
    fn build(
        res_tf: &[Vec<(u32, u32)>],
        res_tokens: &[Vec<u32>],
        idf: &[f64],
        vocab_size: usize,
    ) -> Self {
        let mut counts = vec![0usize; vocab_size];
        let mut total_entries = 0usize;
        for tf in res_tf {
            total_entries += tf.len();
            for &(id, _) in tf {
                counts[id as usize] += 1;
            }
        }
        let mut offsets = Vec::with_capacity(vocab_size + 1);
        let mut acc = 0usize;
        for c in counts {
            offsets.push(acc);
            acc += c;
        }
        offsets.push(acc);

        let mut cursor = offsets[..vocab_size].to_vec();
        let mut entries = vec![(0u32, 0.0f64); total_entries];
        let mut weights = Vec::with_capacity(128);
        for (j, (tf, toks)) in res_tf.iter().zip(res_tokens).enumerate() {
            normalize_tfidf_into(tf, toks.len(), idf, &mut weights);
            let doc_id = j as u32;
            for &(tid, w) in &weights {
                let slot = cursor[tid as usize];
                entries[slot] = (doc_id, w);
                cursor[tid as usize] = slot + 1;
            }
        }
        Self { offsets, entries }
    }

    #[inline]
    fn postings(&self, term_id: u32) -> &[(u32, f64)] {
        let i = term_id as usize;
        &self.entries[self.offsets[i]..self.offsets[i + 1]]
    }
}

fn normalized_chars(text: &str) -> Vec<char> {
    text.chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(char::to_lowercase)
        .collect()
}

struct ShortResCharIndex {
    docs: Vec<(u32, Vec<char>, usize)>,
    postings: FxHashMap<u64, Vec<(u32, u32)>>,
}

impl ShortResCharIndex {
    fn build(reserved_docs: &[DecontamDocument], res_tokens: &[Vec<u32>], n: usize) -> Self {
        let mut docs = Vec::new();
        let mut postings: FxHashMap<u64, Vec<(u32, u32)>> =
            FxHashMap::with_capacity_and_hasher(64, FxBuildHasher::default());

        for (j, r) in reserved_docs.iter().enumerate() {
            if res_tokens[j].len() >= n {
                continue;
            }
            let chars = normalized_chars(&r.text);
            if chars.len() < n {
                docs.push((j as u32, chars, 0));
                continue;
            }
            let short_idx = docs.len() as u32;
            let mut unique_cnt = 0usize;
            for pos in 0..=chars.len() - n {
                let win = &chars[pos..pos + n];
                let h = hash_char_slice(win);
                let bucket = postings.entry(h).or_default();
                let dup = bucket
                    .iter()
                    .any(|&(si, p)| si == short_idx && &chars[p as usize..p as usize + n] == win);
                if !dup {
                    bucket.push((short_idx, pos as u32));
                    unique_cnt += 1;
                }
            }
            docs.push((j as u32, chars, unique_cnt));
        }

        Self { docs, postings }
    }
}

fn build_word_ngram_index(res_tokens: &[Vec<u32>], n: usize) -> FxHashMap<u64, Vec<(u32, u32)>> {
    let est: usize = res_tokens
        .iter()
        .map(|t| t.len().saturating_sub(n.saturating_sub(1)))
        .sum();
    let mut map: FxHashMap<u64, Vec<(u32, u32)>> =
        FxHashMap::with_capacity_and_hasher(est, FxBuildHasher::default());
    for (j, toks) in res_tokens.iter().enumerate() {
        if toks.len() < n {
            continue;
        }
        let doc_j = j as u32;
        for pos in 0..=toks.len() - n {
            let win = &toks[pos..pos + n];
            let h = hash_u32_slice(win);
            let bucket = map.entry(h).or_default();
            let dup = bucket
                .iter()
                .any(|&(rj, p)| rj == doc_j && &toks[p as usize..p as usize + n] == win);
            if !dup {
                bucket.push((doc_j, pos as u32));
            }
        }
    }
    map
}

struct ChunkOutcome {
    hits: Vec<ContaminationHit>,
    lexical_hits: usize,
    semantic_hits: usize,
    max_observed_cosine: f64,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_dev_chunk(
    start_idx: usize,
    dev_docs: &[DecontamDocument],
    dev_tokens: &[Vec<u32>],
    dev_tf: &[Vec<(u32, u32)>],
    reserved_docs: &[DecontamDocument],
    res_tokens: &[Vec<u32>],
    idf: &[f64],
    csr: &CsrPostings,
    word_postings: &FxHashMap<u64, Vec<(u32, u32)>>,
    short_char_idx: Option<&ShortResCharIndex>,
    n: usize,
    max_tfidf_cosine: f64,
) -> ChunkOutcome {
    let m = reserved_docs.len();
    let use_dense = m <= DENSE_SCORE_THRESHOLD || max_tfidf_cosine <= 0.0;

    let mut scores = vec![0.0_f64; m];
    let mut touched: Vec<u32> = Vec::with_capacity(if use_dense { 0 } else { 512 });
    let mut lex_counts = vec![0u32; m];
    let mut lex_touched: Vec<u32> = Vec::with_capacity(16);
    let mut dev_weights: Vec<(u32, f64)> = Vec::with_capacity(128);
    let mut matched_word_wins: Vec<&[u32]> = Vec::new();
    let mut hit_js: Vec<u32> = Vec::new();

    let short_len = short_char_idx.map_or(0, |s| s.docs.len());
    let mut char_common = vec![0u32; short_len];
    let mut char_touched: Vec<u32> = Vec::new();

    let mut hits = Vec::new();
    let mut lexical_hits = 0usize;
    let mut semantic_hits = 0usize;
    let mut max_observed_cosine = 0.0_f64;

    for local_i in 0..dev_docs.len() {
        let d = &dev_docs[local_i];
        let d_toks = &dev_tokens[local_i];
        let _global_i = start_idx + local_i;

        // 1. Word n-gram matches via inverted posting table + exact slice verification.
        if d_toks.len() >= n && !word_postings.is_empty() {
            matched_word_wins.clear();
            for win in d_toks.windows(n) {
                let h = hash_u32_slice(win);
                if let Some(bucket) = word_postings.get(&h) {
                    if matched_word_wins.contains(&win) {
                        continue;
                    }
                    let mut matched_any = false;
                    for &(res_j, start) in bucket {
                        let rtoks = &res_tokens[res_j as usize];
                        let s = start as usize;
                        if &rtoks[s..s + n] == win {
                            matched_any = true;
                            let slot = &mut lex_counts[res_j as usize];
                            if *slot == 0 {
                                lex_touched.push(res_j);
                            }
                            *slot += 1;
                        }
                    }
                    if matched_any {
                        matched_word_wins.push(win);
                    }
                }
            }
        } else if d_toks.len() < n {
            // 2. Character n-gram fallback for short documents (< n words).
            if let Some(sidx) = short_char_idx {
                let dchars = normalized_chars(&d.text);
                if dchars.len() >= n {
                    let mut unique_starts: Vec<usize> = Vec::with_capacity(dchars.len() - n + 1);
                    let mut seen_hashes: FxHashMap<u64, Vec<usize>> =
                        FxHashMap::with_capacity_and_hasher(
                            dchars.len() - n + 1,
                            FxBuildHasher::default(),
                        );
                    for pos in 0..=dchars.len() - n {
                        let win = &dchars[pos..pos + n];
                        let h = hash_char_slice(win);
                        let entry = seen_hashes.entry(h).or_default();
                        if !entry.iter().any(|&p| &dchars[p..p + n] == win) {
                            entry.push(pos);
                            unique_starts.push(pos);
                        }
                    }
                    let dc_len = unique_starts.len();
                    for pos in unique_starts {
                        let win = &dchars[pos..pos + n];
                        let h = hash_char_slice(win);
                        if let Some(bucket) = sidx.postings.get(&h) {
                            for &(short_j, rpos) in bucket {
                                let (_, ref rchars, _) = sidx.docs[short_j as usize];
                                let rs = rpos as usize;
                                if &rchars[rs..rs + n] == win {
                                    let slot = &mut char_common[short_j as usize];
                                    if *slot == 0 {
                                        char_touched.push(short_j);
                                    }
                                    *slot += 1;
                                }
                            }
                        }
                    }
                    for &short_j in &char_touched {
                        let common = char_common[short_j as usize] as usize;
                        char_common[short_j as usize] = 0;
                        let (res_j, _, rc_len) = &sidx.docs[short_j as usize];
                        if lex_counts[*res_j as usize] == 0
                            && common > 0
                            && common >= dc_len.min(*rc_len)
                        {
                            lex_touched.push(*res_j);
                            lex_counts[*res_j as usize] = common as u32;
                        }
                    }
                    char_touched.clear();
                }
            }
        }

        // 3. Exact TF-IDF cosine via CSR inverted postings.
        normalize_tfidf_into(&dev_tf[local_i], d_toks.len(), idf, &mut dev_weights);
        if use_dense {
            for &(tid, w_dev) in &dev_weights {
                for &(res_j, w_res) in csr.postings(tid) {
                    scores[res_j as usize] += w_dev * w_res;
                }
            }
            for (j, score_slot) in scores.iter_mut().enumerate() {
                let raw = *score_slot;
                *score_slot = 0.0;
                let cos = raw.clamp(0.0, 1.0);
                if cos > max_observed_cosine {
                    max_observed_cosine = cos;
                }
                let lex_overlap = lex_counts[j] as usize;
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
                        reserved_id: reserved_docs[j].id.clone(),
                        kind: kind.to_string(),
                        lexical_13gram_matches: lex_overlap,
                        tfidf_cosine: cos,
                    });
                }
            }
        } else {
            for &(tid, w_dev) in &dev_weights {
                for &(res_j, w_res) in csr.postings(tid) {
                    let s = &mut scores[res_j as usize];
                    if *s == 0.0 {
                        touched.push(res_j);
                    }
                    *s += w_dev * w_res;
                }
            }
            hit_js.clear();
            for &res_j in &touched {
                let cos = scores[res_j as usize].clamp(0.0, 1.0);
                if cos > max_observed_cosine {
                    max_observed_cosine = cos;
                }
                if cos >= max_tfidf_cosine {
                    hit_js.push(res_j);
                }
            }
            if !lex_touched.is_empty() {
                hit_js.extend_from_slice(&lex_touched);
            }
            if !hit_js.is_empty() {
                hit_js.sort_unstable();
                hit_js.dedup();
                for &res_j in &hit_js {
                    let j = res_j as usize;
                    let cos = scores[j].clamp(0.0, 1.0);
                    let lex_overlap = lex_counts[j] as usize;
                    let is_lex = lex_overlap > 0;
                    let is_sem = cos >= max_tfidf_cosine;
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
                        reserved_id: reserved_docs[j].id.clone(),
                        kind: kind.to_string(),
                        lexical_13gram_matches: lex_overlap,
                        tfidf_cosine: cos,
                    });
                }
            }
            for &res_j in &touched {
                scores[res_j as usize] = 0.0;
            }
            touched.clear();
        }

        for &res_j in &lex_touched {
            lex_counts[res_j as usize] = 0;
        }
        lex_touched.clear();
    }

    ChunkOutcome {
        hits,
        lexical_hits,
        semantic_hits,
        max_observed_cosine,
    }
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

    let mut dev_ids: FxHashSet<&str> =
        FxHashSet::with_capacity_and_hasher(dev_docs.len(), FxBuildHasher::default());
    for d in dev_docs {
        dev_ids.insert(d.id.as_str());
    }
    let mut duplicate_ids: Vec<String> = reserved_docs
        .iter()
        .filter(|r| dev_ids.contains(r.id.as_str()))
        .map(|r| r.id.clone())
        .collect();
    duplicate_ids.sort();
    duplicate_ids.dedup();

    if dev_docs.is_empty() || reserved_docs.is_empty() {
        return DecontamReport {
            clean: duplicate_ids.is_empty(),
            dev_count: dev_docs.len(),
            reserved_count: reserved_docs.len(),
            ngram_size: n,
            max_tfidf_cosine_threshold: max_tfidf_cosine,
            max_observed_cosine: 0.0,
            duplicate_ids,
            lexical_hits: 0,
            semantic_hits: 0,
            hits: Vec::new(),
        };
    }

    let (dev_tokens, res_tokens, vocab_size) = tokenize_corpus(dev_docs, reserved_docs);
    let dev_tf = build_all_tf_lists(&dev_tokens);
    let res_tf = build_all_tf_lists(&res_tokens);

    let mut df = vec![0u32; vocab_size];
    for tf in dev_tf.iter().chain(res_tf.iter()) {
        for &(id, _) in tf {
            df[id as usize] += 1;
        }
    }
    let num_docs = (dev_docs.len() + reserved_docs.len()).max(1) as f64;
    let idf: Vec<f64> = df
        .into_iter()
        .map(|d| ((num_docs + 1.0) / (f64::from(d) + 1.0)).ln() + 1.0)
        .collect();

    let csr = CsrPostings::build(&res_tf, &res_tokens, &idf, vocab_size);
    let word_postings = build_word_ngram_index(&res_tokens, n);

    let has_short_dev = dev_tokens.iter().any(|t| t.len() < n);
    let has_short_res = res_tokens.iter().any(|t| t.len() < n);
    let short_char_idx = if has_short_dev && has_short_res {
        Some(ShortResCharIndex::build(reserved_docs, &res_tokens, n))
    } else {
        None
    };

    let threads = worker_count(dev_docs.len());
    let outcomes: Vec<ChunkOutcome> = if threads <= 1 {
        vec![evaluate_dev_chunk(
            0,
            dev_docs,
            &dev_tokens,
            &dev_tf,
            reserved_docs,
            &res_tokens,
            &idf,
            &csr,
            &word_postings,
            short_char_idx.as_ref(),
            n,
            max_tfidf_cosine,
        )]
    } else {
        let chunk_size = dev_docs.len().div_ceil(threads);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            let mut start = 0usize;
            while start < dev_docs.len() {
                let end = (start + chunk_size).min(dev_docs.len());
                let d_slice = &dev_docs[start..end];
                let t_slice = &dev_tokens[start..end];
                let tf_slice = &dev_tf[start..end];
                let idf_ref = &idf;
                let csr_ref = &csr;
                let wp_ref = &word_postings;
                let sc_ref = short_char_idx.as_ref();
                let res_toks_ref = &res_tokens;
                handles.push(s.spawn(move || {
                    evaluate_dev_chunk(
                        start,
                        d_slice,
                        t_slice,
                        tf_slice,
                        reserved_docs,
                        res_toks_ref,
                        idf_ref,
                        csr_ref,
                        wp_ref,
                        sc_ref,
                        n,
                        max_tfidf_cosine,
                    )
                }));
                start = end;
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    let mut hits = Vec::new();
    let mut lexical_hits = 0usize;
    let mut semantic_hits = 0usize;
    let mut max_observed_cosine = 0.0_f64;
    for mut o in outcomes {
        hits.append(&mut o.hits);
        lexical_hits += o.lexical_hits;
        semantic_hits += o.semantic_hits;
        if o.max_observed_cosine > max_observed_cosine {
            max_observed_cosine = o.max_observed_cosine;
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
