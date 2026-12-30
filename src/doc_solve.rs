//! Native Rust `hanzo-gen doc-solve` — Zero-Truncation Unlimited-Context Document,
//! Table, Legal-Carveout & Exact-Rational-Math Solver with Kai Epistemic Abstention.
//!
//! Architecture (100% pure Rust CPU core, zero extra crate dependencies):
//! 1. **Zero-Truncation Multi-Document & Table Indexer (`DocumentIndex`)**
//!    - Ingests `.txt`, `.md`, `.csv`, `.tsv`, `.pdf` (`pdftotext -layout` with pure-Rust
//!      `/FlateDecode` PDF stream fallback), `.xlsx` (OOXML workbooks with sharedStrings,
//!      inlineStr, styles/percentages/dates -> Markdown tables), `.docx` (OOXML paragraphs,
//!      headings, `<w:tbl>` tables, footnotes), `.eml` (RFC 2822/MIME multipart, base64,
//!      quoted-printable, RFC 2047 headers), `.json` (Slack exports + structured records),
//!      `.html`/`.htm` (tag/script/style stripping + HTML tables), `.ics` (iCalendar events),
//!      directories, and `.zip` archives.
//!    - Parses page markers (`\f`, `[Page N]`, `--- Page N ---`), Markdown/CSV/TSV and
//!      whitespace-aligned tables with automatic unit-scale detection (`in thousands`,
//!      `in millions`, `in billions`, `in trillions`), accounting negatives `($18.50)`,
//!      rare IDs, fiscal/calendar periods, and legal references.
//!    - Proves 100% byte/character coverage (`docs_dropped == 0`) via `verify_zero_truncation()`.
//! 2. **Hybrid BM25 + Exact-ID + Multi-Hop + Legal-Carveout Retriever (`HybridRetriever`)**
//!    - Okapi BM25 over inverted postings + exact rare-ID/quoted-phrase/entity boost +
//!      structured table-cell search fused via Reciprocal Rank Fusion (RRF).
//!    - Hop-2 cross-document code/entity bridging (`Project Kestrel` -> `KST-904` -> `doc_09`).
//!    - Dedicated legal/policy carveout & exception scan (`shall not apply`, `exempt`,
//!      `except`, `derogation`, `public authorities`, `third country`) surfacing clauses
//!      like EU AI Act Article 2(4) alongside Article 2(1).
//! 3. **Exact Rational Arithmetic Sandbox (`ExactRat` + Safe Recursive-Descent Parser)**
//!    - Pure-Rust `i128` reduced exact rationals (`ExactRat { num: i128, den: i128 }`) with
//!      ZERO IEEE-754 floating-point drift.
//!    - Evaluates `+`, `-`, `*`, `/`, `%`, `^`/`**`, parentheses, and financial primitives:
//!      `sum`, `mean`/`avg`, `min`, `max`, `abs`, `yoy`, `ratio`, `ratio_diff`, `pct_share`,
//!      `round_nearest`, `round`, `weighted_avg`, `bps`.
//!    - Automatic `<calc>...</calc>` extraction & verification round-trip.
//! 4. **Kai Epistemic Abstention Gate (`KaiAbstentionGate`)**
//!    - Verifies required rare IDs, explicit periods/years, and named entity anchors against
//!      indexed documents BEFORE any LLM call; short-circuits with `NOT_ATTEMPTED` + explicit
//!      missing evidence gaps when absent (0 hallucination, 0 wasted tokens).
//! 5. **OpenAI-Compatible Streaming Client + `<calc>` Verification Loop**
//!    - Streams `/v1/chat/completions`, evaluates any `<calc>...</calc>` blocks in exact
//!      Rust rational arithmetic, and runs 1 concise verification pass when calculations
//!      were emitted, outputting structured `--report-json` and `--output`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use chrono::{DateTime, Duration as ChronoDuration, NaiveDate};
use clap::{Parser, ValueEnum};
use flate2::read::{DeflateDecoder, ZlibDecoder};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::embedded::minimal::transport::build_http_client;

// ---------------------------------------------------------------------------
// CLI Surface
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DocSolveEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
}

impl DocSolveEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

#[derive(Parser, Debug, Clone)]
#[command(
    name = "doc-solve",
    about = "Native Rust zero-truncation multi-document, table, legal-carveout, and exact-rational-math solver with Kai epistemic abstention"
)]
pub struct DocSolveCli {
    /// Document path(s) to index (repeatable: .txt, .md, .csv, .tsv, .pdf, .xlsx, .docx, .eml, .json, .html, .htm, .ics, directory, or .zip)
    #[arg(long = "docs", value_name = "DOC_PATH", required = true, action = clap::ArgAction::Append)]
    pub docs: Vec<PathBuf>,

    /// Question text to answer from the indexed documents
    #[arg(long)]
    pub question: Option<String>,

    /// Path to a UTF-8 file containing the question text
    #[arg(long)]
    pub question_file: Option<PathBuf>,

    /// OpenAI-compatible inference base URL
    #[arg(
        long,
        env = "HANZO_GEN_BASE_URL",
        default_value = "http://127.0.0.1:36900"
    )]
    pub base_url: String,

    /// Model identifier for `/v1/chat/completions`
    #[arg(long, env = "HANZO_GEN_MODEL", default_value = "default")]
    pub model: String,

    /// Optional Bearer API key (omitted if empty)
    #[arg(long, env = "OPENAI_API_KEY", default_value = "")]
    pub api_key: String,

    /// Reasoning effort level
    #[arg(long, value_enum, default_value_t = DocSolveEffort::Medium)]
    pub effort: DocSolveEffort,

    /// Maximum completion tokens per LLM call
    #[arg(long, default_value_t = 2048)]
    pub max_tokens: u32,

    /// Request timeout in seconds per LLM call
    #[arg(long, default_value_t = 120)]
    pub timeout_secs: u64,

    /// Top-K verbatim spans to retrieve across all documents
    #[arg(long, default_value_t = 32)]
    pub top_k: usize,

    /// Maximum character budget for the initial evidence packet (default 120000 chars ~ 30K tokens)
    #[arg(long, default_value_t = 120_000)]
    pub context_chars: usize,

    /// Max pure-Rust `<search>` / auto-rescue retrieval rounds before finalizing
    #[arg(long, default_value_t = 2)]
    pub max_search_rounds: usize,

    /// Run full indexing + retrieval + exact-math + Kai gate with ZERO LLM call
    #[arg(long, default_value_t = false)]
    pub offline_retrieve_only: bool,

    /// Hard-abstain before any LLM call on soft entity/period gaps as well as missing hard identifiers
    #[arg(long, default_value_t = false)]
    pub strict_abstain: bool,

    /// Optional exact-math expression(s) to pre-verify in the pure-Rust rational sandbox
    #[arg(long = "calc", value_name = "EXPR", action = clap::ArgAction::Append)]
    pub calc: Vec<String>,

    /// Optional path to write the final answer text
    #[arg(long)]
    pub output: Option<PathBuf>,

    /// Optional path to write structured JSON telemetry report
    #[arg(long)]
    pub report_json: Option<PathBuf>,

    /// Print the full structured JSON report to stdout
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

// ---------------------------------------------------------------------------
// Component 3 (Foundation): Exact Rational Arithmetic (`ExactRat` on `i128`)
// ---------------------------------------------------------------------------

/// Exact reduced rational number `num / den` (`den > 0`, `gcd(|num|, den) == 1`).
/// Zero IEEE-754 floating-point drift.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExactRat {
    pub num: i128,
    pub den: i128,
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

impl ExactRat {
    pub const ZERO: Self = Self { num: 0, den: 1 };
    pub const ONE: Self = Self { num: 1, den: 1 };

    pub fn from_i128(n: i128) -> Self {
        Self { num: n, den: 1 }
    }

    pub fn new(num: i128, den: i128) -> Result<Self> {
        if den == 0 {
            bail!("division by zero in ExactRat");
        }
        if num == 0 {
            return Ok(Self::ZERO);
        }
        let sign: i128 = if (num < 0) ^ (den < 0) { -1 } else { 1 };
        let an = num.unsigned_abs();
        let ad = den.unsigned_abs();
        let g = gcd_u128(an, ad);
        let rn = an / g;
        let rd = ad / g;
        let rn_i = i128::try_from(rn).map_err(|_| anyhow!("ExactRat numerator overflow"))?;
        let rd_i = i128::try_from(rd).map_err(|_| anyhow!("ExactRat denominator overflow"))?;
        let signed_num = if sign < 0 {
            rn_i.checked_neg()
                .ok_or_else(|| anyhow!("ExactRat numerator sign overflow"))?
        } else {
            rn_i
        };
        Ok(Self {
            num: signed_num,
            den: rd_i,
        })
    }

    /// Parse exact decimal/integer string (supports `_` separators, optional sign, scientific `e`/`E`).
    pub fn parse_decimal(raw: &str) -> Result<Self> {
        let s = raw.trim().replace('_', "");
        if s.is_empty() {
            bail!("empty decimal literal");
        }
        let bytes = s.as_bytes();
        let mut idx = 0;
        let mut neg = false;
        if bytes[idx] == b'+' {
            idx += 1;
        } else if bytes[idx] == b'-' {
            neg = true;
            idx += 1;
        }
        let rest = &s[idx..];
        let (mantissa, exp10): (&str, i32) = if let Some(epos) = rest.find(['e', 'E']) {
            let m = &rest[..epos];
            let e_str = &rest[epos + 1..];
            let e: i32 = e_str
                .parse()
                .with_context(|| format!("invalid exponent in decimal literal {raw:?}"))?;
            (m, e)
        } else {
            (rest, 0)
        };

        let (int_part, frac_part) = if let Some(dot) = mantissa.find('.') {
            (&mantissa[..dot], &mantissa[dot + 1..])
        } else {
            (mantissa, "")
        };
        if int_part.is_empty() && frac_part.is_empty() {
            bail!("invalid decimal literal {raw:?}");
        }
        if !int_part.bytes().all(|b| b.is_ascii_digit())
            || !frac_part.bytes().all(|b| b.is_ascii_digit())
        {
            bail!("non-digit in decimal literal {raw:?}");
        }

        // Trim trailing zeros from fractional part to keep denominator minimal
        let frac_trimmed = frac_part.trim_end_matches('0');
        let digits = format!("{int_part}{frac_trimmed}");
        let raw_num: i128 = if digits.is_empty() || digits.bytes().all(|b| b == b'0') {
            0
        } else {
            digits
                .parse()
                .with_context(|| format!("decimal literal exceeds i128 range: {raw:?}"))?
        };
        let signed = if neg { -raw_num } else { raw_num };
        let net_exp = exp10 - (frac_trimmed.len() as i32);

        if signed == 0 {
            return Ok(Self::ZERO);
        }
        if net_exp >= 0 {
            let pow = 10i128
                .checked_pow(net_exp as u32)
                .ok_or_else(|| anyhow!("decimal power-of-10 overflow for {raw:?}"))?;
            let num = signed
                .checked_mul(pow)
                .ok_or_else(|| anyhow!("decimal scaling overflow for {raw:?}"))?;
            Ok(Self { num, den: 1 })
        } else {
            let pow = 10i128
                .checked_pow((-net_exp) as u32)
                .ok_or_else(|| anyhow!("decimal denominator overflow for {raw:?}"))?;
            Self::new(signed, pow)
        }
    }

    pub fn is_zero(self) -> bool {
        self.num == 0
    }

    pub fn is_integer(self) -> bool {
        self.den == 1
    }

    pub fn abs(self) -> Result<Self> {
        let n = self
            .num
            .checked_abs()
            .ok_or_else(|| anyhow!("ExactRat abs overflow"))?;
        Ok(Self {
            num: n,
            den: self.den,
        })
    }

    #[allow(clippy::should_implement_trait)]
    pub fn neg(self) -> Result<Self> {
        let n = self
            .num
            .checked_neg()
            .ok_or_else(|| anyhow!("ExactRat neg overflow"))?;
        Ok(Self {
            num: n,
            den: self.den,
        })
    }

    #[allow(clippy::should_implement_trait)]
    pub fn add(self, rhs: Self) -> Result<Self> {
        let g = gcd_u128(self.den as u128, rhs.den as u128) as i128;
        let d1 = self.den / g;
        let d2 = rhs.den / g;
        let a = self
            .num
            .checked_mul(d2)
            .ok_or_else(|| anyhow!("ExactRat add overflow (lhs)"))?;
        let b = rhs
            .num
            .checked_mul(d1)
            .ok_or_else(|| anyhow!("ExactRat add overflow (rhs)"))?;
        let num = a
            .checked_add(b)
            .ok_or_else(|| anyhow!("ExactRat add overflow (sum)"))?;
        let den = self
            .den
            .checked_mul(d2)
            .ok_or_else(|| anyhow!("ExactRat add overflow (den)"))?;
        Self::new(num, den)
    }

    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, rhs: Self) -> Result<Self> {
        self.add(rhs.neg()?)
    }

    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, rhs: Self) -> Result<Self> {
        if self.num == 0 || rhs.num == 0 {
            return Ok(Self::ZERO);
        }
        let g1 = gcd_u128(self.num.unsigned_abs(), rhs.den as u128) as i128;
        let g2 = gcd_u128(rhs.num.unsigned_abs(), self.den as u128) as i128;
        let n1 = self.num / g1;
        let d2 = rhs.den / g1;
        let n2 = rhs.num / g2;
        let d1 = self.den / g2;
        let num = n1
            .checked_mul(n2)
            .ok_or_else(|| anyhow!("ExactRat mul overflow (num)"))?;
        let den = d1
            .checked_mul(d2)
            .ok_or_else(|| anyhow!("ExactRat mul overflow (den)"))?;
        Self::new(num, den)
    }

    #[allow(clippy::should_implement_trait)]
    pub fn div(self, rhs: Self) -> Result<Self> {
        if rhs.num == 0 {
            bail!("division by zero");
        }
        let inv = Self::new(rhs.den, rhs.num)?;
        self.mul(inv)
    }

    #[allow(clippy::should_implement_trait)]
    pub fn rem(self, rhs: Self) -> Result<Self> {
        if rhs.num == 0 {
            bail!("modulo by zero");
        }
        let q = self.div(rhs)?;
        let trunc = q.num / q.den;
        self.sub(rhs.mul(Self::from_i128(trunc))?)
    }

    pub fn pow_i32(self, exp: i32) -> Result<Self> {
        if exp.abs() > 64 {
            bail!("exponent {exp} exceeds safety bound 64");
        }
        if exp == 0 {
            return Ok(Self::ONE);
        }
        let (mut base, mut e) = if exp < 0 {
            (Self::ONE.div(self)?, (-exp) as u32)
        } else {
            (self, exp as u32)
        };
        let mut acc = Self::ONE;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc.mul(base)?;
            }
            e >>= 1;
            if e > 0 {
                base = base.mul(base)?;
            }
        }
        Ok(acc)
    }

    /// Round to nearest integer using HALF_UP (ties away from zero).
    pub fn round_half_up_i128(self) -> Result<i128> {
        if self.num == 0 {
            return Ok(0);
        }
        let neg = self.num < 0;
        let an = self.num.unsigned_abs();
        let ad = self.den as u128;
        let quot = an / ad;
        let rem = an % ad;
        let rounded = if rem >= ad - rem { quot + 1 } else { quot };
        let r_i = i128::try_from(rounded).map_err(|_| anyhow!("round overflow"))?;
        if neg {
            r_i.checked_neg()
                .ok_or_else(|| anyhow!("round neg overflow"))
        } else {
            Ok(r_i)
        }
    }

    /// Exact HALF_UP rounding to nearest `unit` (e.g., `unit = 1000` -> `5000`).
    pub fn round_nearest(self, unit: Self) -> Result<Self> {
        if unit.num <= 0 {
            bail!("round_nearest unit must be positive");
        }
        let q = self.div(unit)?;
        let k = q.round_half_up_i128()?;
        Self::from_i128(k).mul(unit)
    }

    /// Exact HALF_UP rounding to `decimals` decimal places (supports negative `decimals`).
    pub fn round_dec(self, decimals: i32) -> Result<Self> {
        if decimals.abs() > 18 {
            bail!("decimals {decimals} out of supported range [-18, 18]");
        }
        if decimals >= 0 {
            let scale = 10i128
                .checked_pow(decimals as u32)
                .ok_or_else(|| anyhow!("scale overflow"))?;
            let unit = Self::new(1, scale)?;
            self.round_nearest(unit)
        } else {
            let scale = 10i128
                .checked_pow((-decimals) as u32)
                .ok_or_else(|| anyhow!("scale overflow"))?;
            let unit = Self::from_i128(scale);
            self.round_nearest(unit)
        }
    }

    pub fn cmp_exact(self, rhs: Self) -> Result<std::cmp::Ordering> {
        let diff = self.sub(rhs)?;
        Ok(diff.num.cmp(&0))
    }

    pub fn to_fraction_string(self) -> String {
        if self.den == 1 {
            self.num.to_string()
        } else {
            format!("{}/{}", self.num, self.den)
        }
    }

    /// Format as an exact decimal string up to `max_decimals` places (HALF_UP at last digit),
    /// trimming insignificant trailing fractional zeros.
    pub fn to_decimal_string(self, max_decimals: usize) -> String {
        if self.num == 0 {
            return "0".to_string();
        }
        if self.den == 1 {
            return self.num.to_string();
        }
        let neg = self.num < 0;
        let an = self.num.unsigned_abs();
        let ad = self.den as u128;
        let mut int_part = an / ad;
        let mut rem = an % ad;
        if max_decimals == 0 {
            if rem >= ad - rem {
                int_part += 1;
            }
            return if neg && int_part > 0 {
                format!("-{int_part}")
            } else {
                int_part.to_string()
            };
        }

        let mut digits = Vec::with_capacity(max_decimals);
        for _ in 0..max_decimals {
            if rem == 0 {
                break;
            }
            // Safe digit extraction using quotient/remainder avoiding overflow when rem is large
            let d = (rem.saturating_mul(10)) / ad;
            if rem <= u128::MAX / 10 {
                let r10 = rem * 10;
                digits.push((r10 / ad) as u8);
                rem = r10 % ad;
            } else {
                // Fallback for astronomically large denominators (> 1e37)
                let _ = d;
                break;
            }
        }

        // HALF_UP carry if remaining fraction >= 0.5 of last digit
        if rem > 0 && rem >= ad - rem {
            let mut carry = 1u8;
            for dig in digits.iter_mut().rev() {
                let s = *dig + carry;
                if s >= 10 {
                    *dig = 0;
                    carry = 1;
                } else {
                    *dig = s;
                    carry = 0;
                    break;
                }
            }
            if carry > 0 {
                int_part += 1;
            }
        }

        while matches!(digits.last(), Some(0)) {
            digits.pop();
        }

        let mut out = String::new();
        if neg && (int_part > 0 || !digits.is_empty()) {
            out.push('-');
        }
        out.push_str(&int_part.to_string());
        if !digits.is_empty() {
            out.push('.');
            for d in digits {
                out.push((b'0' + d) as char);
            }
        }
        out
    }
}

impl std::fmt::Display for ExactRat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_decimal_string(10))
    }
}

// ---------------------------------------------------------------------------
// Safe Exact-Arithmetic Expression Parser & Evaluator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum MathTok {
    Number(String),
    Ident(String),
    Plus,
    Minus,
    Star,
    StarStar,
    Slash,
    Percent,
    Caret,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
}

fn tokenize_math_expr(expr: &str) -> Result<Vec<MathTok>> {
    if expr.len() > 2048 {
        bail!("expression exceeds maximum length (2048 chars)");
    }
    let bytes = expr.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    let mut toks = Vec::new();
    while i < n {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Allow optional currency prefix `$` immediately preceding a digit
        if b == b'$' && i + 1 < n && (bytes[i + 1].is_ascii_digit() || bytes[i + 1] == b'.') {
            i += 1;
            continue;
        }
        if b.is_ascii_digit() || (b == b'.' && i + 1 < n && bytes[i + 1].is_ascii_digit()) {
            let start = i;
            let mut seen_dot = b == b'.';
            i += 1;
            while i < n {
                let c = bytes[i];
                if c.is_ascii_digit() || c == b'_' {
                    i += 1;
                } else if c == b'.' && !seen_dot {
                    seen_dot = true;
                    i += 1;
                } else if (c == b'e' || c == b'E')
                    && i + 1 < n
                    && (bytes[i + 1].is_ascii_digit()
                        || ((bytes[i + 1] == b'+' || bytes[i + 1] == b'-')
                            && i + 2 < n
                            && bytes[i + 2].is_ascii_digit()))
                {
                    i += 1;
                    if bytes[i] == b'+' || bytes[i] == b'-' {
                        i += 1;
                    }
                    while i < n && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    break;
                } else {
                    break;
                }
            }
            toks.push(MathTok::Number(expr[start..i].to_string()));
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            toks.push(MathTok::Ident(expr[start..i].to_string()));
            continue;
        }
        match b {
            b'+' => {
                toks.push(MathTok::Plus);
                i += 1;
            }
            b'-' => {
                toks.push(MathTok::Minus);
                i += 1;
            }
            b'*' => {
                if i + 1 < n && bytes[i + 1] == b'*' {
                    toks.push(MathTok::StarStar);
                    i += 2;
                } else {
                    toks.push(MathTok::Star);
                    i += 1;
                }
            }
            b'/' => {
                toks.push(MathTok::Slash);
                i += 1;
            }
            b'%' => {
                toks.push(MathTok::Percent);
                i += 1;
            }
            b'^' => {
                toks.push(MathTok::Caret);
                i += 1;
            }
            b'(' => {
                toks.push(MathTok::LParen);
                i += 1;
            }
            b')' => {
                toks.push(MathTok::RParen);
                i += 1;
            }
            b'[' => {
                toks.push(MathTok::LBracket);
                i += 1;
            }
            b']' => {
                toks.push(MathTok::RBracket);
                i += 1;
            }
            b',' => {
                toks.push(MathTok::Comma);
                i += 1;
            }
            _ => bail!(
                "disallowed character {:?} in exact-math expression",
                b as char
            ),
        }
    }
    Ok(toks)
}

#[derive(Debug, Clone)]
enum MathArg {
    Scalar(ExactRat),
    List(Vec<ExactRat>),
}

impl MathArg {
    fn as_scalar(&self, fn_name: &str) -> Result<ExactRat> {
        match self {
            Self::Scalar(v) => Ok(*v),
            Self::List(_) => bail!("{fn_name}() expects scalar argument, got list"),
        }
    }

    fn flatten_args(args: &[MathArg]) -> Vec<ExactRat> {
        let mut out = Vec::new();
        for a in args {
            match a {
                Self::Scalar(v) => out.push(*v),
                Self::List(vs) => out.extend_from_slice(vs),
            }
        }
        out
    }
}

struct MathParser<'a> {
    toks: &'a [MathTok],
    pos: usize,
    vars: &'a HashMap<String, ExactRat>,
    depth: usize,
}

impl<'a> MathParser<'a> {
    fn peek(&self) -> Option<&MathTok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<&MathTok> {
        let t = self.toks.get(self.pos);
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn enter(&mut self) -> Result<()> {
        self.depth += 1;
        if self.depth > 64 {
            bail!("expression recursion depth limit exceeded");
        }
        Ok(())
    }

    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn parse_expr(&mut self) -> Result<ExactRat> {
        self.enter()?;
        let res = self.parse_add();
        self.leave();
        res
    }

    fn parse_add(&mut self) -> Result<ExactRat> {
        let mut left = self.parse_mul()?;
        while let Some(tok) = self.peek() {
            match tok {
                MathTok::Plus => {
                    self.next();
                    let right = self.parse_mul()?;
                    left = left.add(right)?;
                }
                MathTok::Minus => {
                    self.next();
                    let right = self.parse_mul()?;
                    left = left.sub(right)?;
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_mul(&mut self) -> Result<ExactRat> {
        let mut left = self.parse_unary()?;
        while let Some(tok) = self.peek() {
            match tok {
                MathTok::Star => {
                    self.next();
                    let right = self.parse_unary()?;
                    left = left.mul(right)?;
                }
                MathTok::Slash => {
                    self.next();
                    let right = self.parse_unary()?;
                    left = left.div(right)?;
                }
                MathTok::Percent => {
                    self.next();
                    let right = self.parse_unary()?;
                    left = left.rem(right)?;
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<ExactRat> {
        match self.peek() {
            Some(MathTok::Plus) => {
                self.next();
                self.parse_unary()
            }
            Some(MathTok::Minus) => {
                self.next();
                self.parse_unary()?.neg()
            }
            _ => self.parse_pow(),
        }
    }

    fn parse_pow(&mut self) -> Result<ExactRat> {
        let base = self.parse_primary()?;
        if matches!(self.peek(), Some(MathTok::Caret | MathTok::StarStar)) {
            self.next();
            let exp_rat = self.parse_unary()?;
            if !exp_rat.is_integer() {
                bail!("exact rational exponentiation requires an integer exponent");
            }
            let exp =
                i32::try_from(exp_rat.num).map_err(|_| anyhow!("exponent out of i32 range"))?;
            return base.pow_i32(exp);
        }
        Ok(base)
    }

    fn parse_primary(&mut self) -> Result<ExactRat> {
        match self.next().cloned() {
            Some(MathTok::Number(raw)) => ExactRat::parse_decimal(&raw),
            Some(MathTok::LParen) => {
                let v = self.parse_expr()?;
                match self.next() {
                    Some(MathTok::RParen) => Ok(v),
                    _ => bail!("expected closing ')'"),
                }
            }
            Some(MathTok::Ident(name)) => {
                if matches!(self.peek(), Some(MathTok::LParen)) {
                    self.next(); // consume '('
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(MathTok::RParen)) {
                        loop {
                            if matches!(self.peek(), Some(MathTok::LBracket)) {
                                self.next();
                                let mut list = Vec::new();
                                if !matches!(self.peek(), Some(MathTok::RBracket)) {
                                    loop {
                                        list.push(self.parse_expr()?);
                                        if matches!(self.peek(), Some(MathTok::Comma)) {
                                            self.next();
                                        } else {
                                            break;
                                        }
                                    }
                                }
                                match self.next() {
                                    Some(MathTok::RBracket) => {}
                                    _ => bail!("expected closing ']' in list argument"),
                                }
                                args.push(MathArg::List(list));
                            } else {
                                args.push(MathArg::Scalar(self.parse_expr()?));
                            }
                            if matches!(self.peek(), Some(MathTok::Comma)) {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    match self.next() {
                        Some(MathTok::RParen) => {}
                        _ => bail!("expected closing ')' for {name}()"),
                    }
                    eval_builtin_func(&name, &args)
                } else if let Some(&v) = self.vars.get(&name) {
                    Ok(v)
                } else {
                    bail!("unknown identifier {name:?} in exact-math expression")
                }
            }
            other => bail!("unexpected token {other:?} in exact-math expression"),
        }
    }
}

fn eval_builtin_func(name: &str, args: &[MathArg]) -> Result<ExactRat> {
    match name.to_ascii_lowercase().as_str() {
        "sum" | "exact_sum" => {
            let vals = MathArg::flatten_args(args);
            let mut acc = ExactRat::ZERO;
            for v in vals {
                acc = acc.add(v)?;
            }
            Ok(acc)
        }
        "mean" | "avg" | "exact_mean" => {
            let vals = MathArg::flatten_args(args);
            if vals.is_empty() {
                bail!("mean() requires at least 1 value");
            }
            let mut acc = ExactRat::ZERO;
            for v in &vals {
                acc = acc.add(*v)?;
            }
            acc.div(ExactRat::from_i128(vals.len() as i128))
        }
        "min" => {
            let vals = MathArg::flatten_args(args);
            let mut it = vals.into_iter();
            let mut best = it
                .next()
                .ok_or_else(|| anyhow!("min() requires at least 1 value"))?;
            for v in it {
                if v.cmp_exact(best)? == std::cmp::Ordering::Less {
                    best = v;
                }
            }
            Ok(best)
        }
        "max" => {
            let vals = MathArg::flatten_args(args);
            let mut it = vals.into_iter();
            let mut best = it
                .next()
                .ok_or_else(|| anyhow!("max() requires at least 1 value"))?;
            for v in it {
                if v.cmp_exact(best)? == std::cmp::Ordering::Greater {
                    best = v;
                }
            }
            Ok(best)
        }
        "abs" => {
            if args.len() != 1 {
                bail!("abs() requires exactly 1 argument");
            }
            args[0].as_scalar("abs")?.abs()
        }
        "yoy" | "yoy_growth" | "exact_yoy_growth" => {
            if args.len() != 2 {
                bail!("yoy(new, old) requires exactly 2 arguments");
            }
            let cur = args[0].as_scalar("yoy")?;
            let old = args[1].as_scalar("yoy")?;
            if old.is_zero() {
                bail!("yoy() denominator (old value) cannot be zero");
            }
            cur.sub(old)?.div(old.abs()?)?.mul(ExactRat::from_i128(100))
        }
        "ratio" | "exact_ratio" => {
            if args.len() != 2 {
                bail!("ratio(num, den) requires exactly 2 arguments");
            }
            let num = args[0].as_scalar("ratio")?;
            let den = args[1].as_scalar("ratio")?;
            num.div(den)
        }
        "ratio_diff" | "exact_ratio_diff" => {
            if args.len() != 4 {
                bail!("ratio_diff(n1, d1, n2, d2) requires exactly 4 arguments");
            }
            let n1 = args[0].as_scalar("ratio_diff")?;
            let d1 = args[1].as_scalar("ratio_diff")?;
            let n2 = args[2].as_scalar("ratio_diff")?;
            let d2 = args[3].as_scalar("ratio_diff")?;
            n1.div(d1)?.sub(n2.div(d2)?)
        }
        "pct_share" | "percent_share" | "exact_percent_share" => {
            if args.len() != 2 {
                bail!("pct_share(part, whole) requires exactly 2 arguments");
            }
            let part = args[0].as_scalar("pct_share")?;
            let whole = args[1].as_scalar("pct_share")?;
            part.div(whole)?.mul(ExactRat::from_i128(100))
        }
        "round_nearest" | "round_to_nearest" => {
            if args.len() != 2 {
                bail!("round_nearest(val, unit) requires exactly 2 arguments");
            }
            let val = args[0].as_scalar("round_nearest")?;
            let unit = args[1].as_scalar("round_nearest")?;
            val.round_nearest(unit)
        }
        "round" | "round_dec" | "exact_round" => {
            if args.is_empty() || args.len() > 2 {
                bail!("round(val [, decimals]) requires 1 or 2 arguments");
            }
            let val = args[0].as_scalar("round")?;
            let dec = if args.len() == 2 {
                let d = args[1].as_scalar("round")?;
                if !d.is_integer() {
                    bail!("round() decimals must be an integer");
                }
                i32::try_from(d.num).map_err(|_| anyhow!("round() decimals out of range"))?
            } else {
                0
            };
            val.round_dec(dec)
        }
        "weighted_avg" | "weighted_average" => {
            let (vals, weights): (Vec<ExactRat>, Vec<ExactRat>) = if args.len() == 2
                && matches!(args[0], MathArg::List(_))
                && matches!(args[1], MathArg::List(_))
            {
                match (&args[0], &args[1]) {
                    (MathArg::List(v), MathArg::List(w)) => (v.clone(), w.clone()),
                    _ => unreachable!(),
                }
            } else {
                let flat = MathArg::flatten_args(args);
                if flat.len() < 2 || !flat.len().is_multiple_of(2) {
                    bail!("weighted_avg() requires pairs (v1, w1, ...) or two equal lists");
                }
                let mut vs = Vec::with_capacity(flat.len() / 2);
                let mut ws = Vec::with_capacity(flat.len() / 2);
                for pair in flat.as_chunks::<2>().0 {
                    vs.push(pair[0]);
                    ws.push(pair[1]);
                }
                (vs, ws)
            };
            if vals.is_empty() || vals.len() != weights.len() {
                bail!("weighted_avg() values and weights must be non-empty and equal length");
            }
            let mut num = ExactRat::ZERO;
            let mut w_sum = ExactRat::ZERO;
            for (v, w) in vals.into_iter().zip(weights) {
                num = num.add(v.mul(w)?)?;
                w_sum = w_sum.add(w)?;
            }
            num.div(w_sum)
        }
        "bps" => {
            if args.len() != 1 {
                bail!("bps() requires exactly 1 argument");
            }
            args[0].as_scalar("bps")?.mul(ExactRat::from_i128(10_000))
        }
        other => bail!("unsupported function {other:?} in exact-math sandbox"),
    }
}

/// Safely evaluate an exact arithmetic expression using pure-Rust `i128` rationals.
pub fn eval_exact_expr(expr: &str, vars: &HashMap<String, ExactRat>) -> Result<ExactRat> {
    let toks = tokenize_math_expr(expr)?;
    if toks.is_empty() {
        bail!("empty exact-math expression");
    }
    let mut parser = MathParser {
        toks: &toks,
        pos: 0,
        vars,
        depth: 0,
    };
    let val = parser.parse_expr()?;
    if parser.pos != toks.len() {
        bail!(
            "unexpected trailing token {:?} at position {}",
            toks[parser.pos],
            parser.pos
        );
    }
    Ok(val)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalcResult {
    pub expression: String,
    pub ok: bool,
    pub exact_fraction: Option<String>,
    pub decimal_value: Option<String>,
    pub integer_value: Option<i128>,
    pub error: Option<String>,
}

pub fn evaluate_calc_expression(expr: &str) -> CalcResult {
    let empty = HashMap::new();
    match eval_exact_expr(expr, &empty) {
        Ok(rat) => CalcResult {
            expression: expr.trim().to_string(),
            ok: true,
            exact_fraction: Some(rat.to_fraction_string()),
            decimal_value: Some(rat.to_decimal_string(10)),
            integer_value: rat.is_integer().then_some(rat.num),
            error: None,
        },
        Err(err) => CalcResult {
            expression: expr.trim().to_string(),
            ok: false,
            exact_fraction: None,
            decimal_value: None,
            integer_value: None,
            error: Some(err.to_string()),
        },
    }
}

/// Extract all `<calc>...</calc>` expressions (case-insensitive) from text,
/// including native `<tool_call><function=calc>...</function></tool_call>` variants
/// and uppercase function-call syntax `CALC(...)`.
pub fn extract_calc_blocks(text: &str) -> Vec<String> {
    let mut out = extract_xml_tag_blocks(text, "calc");
    for extra in extract_tool_call_function_blocks(text, "calc") {
        if !out.contains(&extra) {
            out.push(extra);
        }
    }
    for extra in extract_func_call_args(text, "CALC", false, false) {
        if !out.contains(&extra) {
            out.push(extra);
        }
    }
    out
}

/// Extract all `<search>...</search>` queries (case-insensitive) from text,
/// including native `<tool_call><function=search>...</search></tool_call>`,
/// `<tool_call><function=search>...</function></tool_call>` XML variants,
/// and uppercase `SEARCH("...")` function-call syntax.
pub fn extract_search_blocks(text: &str) -> Vec<String> {
    let mut out = extract_xml_tag_blocks(text, "search");
    for extra in extract_tool_call_function_blocks(text, "search") {
        if !out.contains(&extra) {
            out.push(extra);
        }
    }
    for extra in extract_func_call_args(text, "SEARCH", true, false) {
        if !out.contains(&extra) {
            out.push(extra);
        }
    }
    out
}

/// Extract all whole-corpus exact scan calls from text:
/// - `<scan_docs>...</scan_docs>` (case-insensitive)
/// - `<tool_call><function=scan_docs>...</function></tool_call>` / JSON tool calls
/// - `SCAN_DOCS("literal_or_term")` / `SCAN_DOCS('literal_or_term')` / `SCAN_DOCS(term)`
pub fn extract_scan_docs_blocks(text: &str) -> Vec<String> {
    let mut out = extract_xml_tag_blocks(text, "scan_docs");
    for extra in extract_tool_call_function_blocks(text, "scan_docs") {
        if !out.contains(&extra) {
            out.push(extra);
        }
    }
    for extra in extract_func_call_args(text, "SCAN_DOCS", false, true) {
        if !out.contains(&extra) {
            out.push(extra);
        }
    }
    out
}

/// Find the byte span `(start_of_name, end_after_rparen)` and extracted argument of a
/// function-style tool call such as `SCAN_DOCS("133BXF")`, `CALC(120 - 100)`, or `SEARCH("Q3")`.
fn find_next_func_call(
    text: &str,
    from: usize,
    name: &str,
    require_quoted: bool,
    case_insensitive: bool,
) -> Option<(usize, usize, String)> {
    let bytes = text.as_bytes();
    let name_bytes = name.as_bytes();
    let n_len = name_bytes.len();
    if n_len == 0 || from >= bytes.len() {
        return None;
    }

    let mut i = from;
    while i + n_len < bytes.len() {
        // Boundary check: must not be preceded by ASCII alphanumeric or `_`
        if i > 0 {
            let prev = bytes[i - 1];
            if prev.is_ascii_alphanumeric() || prev == b'_' {
                i += 1;
                continue;
            }
        }
        let matched = if case_insensitive {
            bytes[i..i + n_len].eq_ignore_ascii_case(name_bytes)
        } else {
            &bytes[i..i + n_len] == name_bytes
        };
        if !matched {
            i += 1;
            continue;
        }
        // Optional horizontal spaces before `(`
        let mut lp = i + n_len;
        while lp < bytes.len() && (bytes[lp] == b' ' || bytes[lp] == b'\t') {
            lp += 1;
        }
        if lp >= bytes.len() || bytes[lp] != b'(' {
            i += n_len;
            continue;
        }

        // Parse argument inside `(...)`
        let mut p = lp + 1;
        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
            p += 1;
        }
        if p >= bytes.len() {
            return None;
        }

        let first = bytes[p];
        if first == b'"' || first == b'\'' {
            let quote = first;
            p += 1;
            let mut arg = String::new();
            let mut closed_quote = false;
            while p < bytes.len() {
                if bytes[p] == b'\\' && p + 1 < bytes.len() {
                    let esc = bytes[p + 1] as char;
                    arg.push(esc);
                    p += 2;
                    continue;
                }
                if bytes[p] == quote {
                    closed_quote = true;
                    p += 1;
                    break;
                }
                let ch = text[p..].chars().next().unwrap();
                arg.push(ch);
                p += ch.len_utf8();
            }
            if !closed_quote {
                i += n_len;
                continue;
            }
            while p < bytes.len() && bytes[p].is_ascii_whitespace() {
                p += 1;
            }
            if p < bytes.len() && bytes[p] == b')' {
                let cleaned = arg.trim().to_string();
                if !cleaned.is_empty() {
                    return Some((i, p + 1, cleaned));
                }
            }
            i += n_len;
            continue;
        }

        if require_quoted {
            i += n_len;
            continue;
        }

        // Unquoted balanced-parenthesis argument (e.g. `CALC(round_nearest(a / b, 1000))`)
        let arg_start = p;
        let mut depth = 1usize;
        let mut in_q: Option<u8> = None;
        let mut end_pos: Option<usize> = None;
        while p < bytes.len() {
            let b = bytes[p];
            if let Some(q) = in_q {
                if b == b'\\' && p + 1 < bytes.len() {
                    p += 2;
                    continue;
                }
                if b == q {
                    in_q = None;
                }
                p += 1;
                continue;
            }
            match b {
                b'"' | b'\'' => {
                    in_q = Some(b);
                    p += 1;
                }
                b'(' => {
                    depth += 1;
                    p += 1;
                }
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        end_pos = Some(p);
                        break;
                    }
                    p += 1;
                }
                b'\n' if depth == 1 => {
                    // Reject runaway unclosed multiline spans
                    break;
                }
                _ => {
                    p += 1;
                }
            }
        }
        if let Some(rp) = end_pos {
            let cleaned = text[arg_start..rp].trim().to_string();
            if !cleaned.is_empty() {
                return Some((i, rp + 1, cleaned));
            }
        }
        i += n_len;
    }
    None
}

fn extract_func_call_args(
    text: &str,
    name: &str,
    require_quoted: bool,
    case_insensitive: bool,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some((_, end, arg)) =
        find_next_func_call(text, cursor, name, require_quoted, case_insensitive)
    {
        if !out.contains(&arg) {
            out.push(arg);
        }
        cursor = end;
    }
    out
}

fn strip_func_call_blocks(
    text: &str,
    name: &str,
    require_quoted: bool,
    case_insensitive: bool,
) -> String {
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    while let Some((start, end, _)) =
        find_next_func_call(text, cursor, name, require_quoted, case_insensitive)
    {
        out.push_str(&text[cursor..start]);
        cursor = end;
    }
    if cursor < text.len() {
        out.push_str(&text[cursor..]);
    }
    out.trim().to_string()
}

fn has_func_call_syntax(
    text: &str,
    name: &str,
    require_quoted: bool,
    case_insensitive: bool,
) -> bool {
    find_next_func_call(text, 0, name, require_quoted, case_insensitive).is_some()
}

/// Extract queries/expressions from native `<function=TAG>...</TAG>`, `<function=TAG>...</function>`,
/// `<parameter=...>...</parameter>`, or JSON inside `<tool_call>...</tool_call>`.
fn extract_tool_call_function_blocks(text: &str, func_name: &str) -> Vec<String> {
    let mut out = Vec::new();
    let lower = text.to_ascii_lowercase();
    let fn_open = format!("<function={func_name}>");
    let tag_close = format!("</{func_name}>");
    let mut cursor = 0usize;

    while let Some(rel) = lower[cursor..].find(&fn_open) {
        let start = cursor + rel + fn_open.len();
        let rest_low = &lower[start..];
        let end_rel = [
            rest_low.find(&tag_close),
            rest_low.find("</function>"),
            rest_low.find("</tool_call>"),
        ]
        .into_iter()
        .flatten()
        .min();
        let Some(rel_end) = end_rel else {
            break;
        };
        let raw_inner = text[start..start + rel_end].trim();
        let cleaned = extract_parameter_value_or_plain(raw_inner);
        if !cleaned.is_empty() {
            out.push(cleaned);
        }
        cursor = start + rel_end;
    }

    // Also inspect `<tool_call>...</tool_call>` blocks for JSON payloads like
    // `{"name":"search","arguments":{"query":"Baum"}}`.
    for tc in extract_xml_tag_blocks(text, "tool_call") {
        let trimmed = tc.trim();
        if trimmed.starts_with('{') {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
                let name_ok = val
                    .get("name")
                    .and_then(|v| v.as_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case(func_name));
                if name_ok {
                    if let Some(args) = val.get("arguments") {
                        if let Some(s) = args.as_str() {
                            if !s.trim().is_empty() {
                                out.push(s.trim().to_string());
                            }
                        } else if let Some(obj) = args.as_object() {
                            for key in ["query", "keywords", "q", "expr", "expression", "input"] {
                                if let Some(s) = obj.get(key).and_then(|v| v.as_str()) {
                                    if !s.trim().is_empty() {
                                        out.push(s.trim().to_string());
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

fn extract_parameter_value_or_plain(raw: &str) -> String {
    let lower = raw.to_ascii_lowercase();
    if let Some(p_start) = lower.find("<parameter=") {
        if let Some(gt_rel) = raw[p_start..].find('>') {
            let val_start = p_start + gt_rel + 1;
            let val_end = lower[val_start..]
                .find("</parameter>")
                .map(|r| val_start + r)
                .unwrap_or(raw.len());
            let inner = raw[val_start..val_end].trim();
            if !inner.is_empty() {
                return inner.to_string();
            }
        }
    }
    // Strip any leftover inline XML tags cleanly
    let mut out = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.trim().to_string()
}

/// Remove all `<tag>...</tag>` blocks (case-insensitive, including any unclosed trailing `<tag>...`).
pub fn strip_xml_tag_blocks(text: &str, tag: &str) -> String {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let lower = text.to_ascii_lowercase();
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    while let Some(rel_start) = lower[cursor..].find(&open) {
        let tag_start = cursor + rel_start;
        out.push_str(&text[cursor..tag_start]);
        let after_open = tag_start + open.len();
        if let Some(rel_end) = lower[after_open..].find(&close) {
            cursor = after_open + rel_end + close.len();
        } else {
            cursor = text.len();
            break;
        }
    }
    if cursor < text.len() {
        out.push_str(&text[cursor..]);
    }
    out.trim().to_string()
}

/// Remove dangling `<function=...` blocks (including unclosed trailing ones).
fn strip_function_tag_blocks(text: &str) -> String {
    let lower = text.to_ascii_lowercase();
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    while let Some(rel_start) = lower[cursor..].find("<function=") {
        let tag_start = cursor + rel_start;
        out.push_str(&text[cursor..tag_start]);
        let after_open = tag_start + "<function=".len();
        if let Some(rel_end) = lower[after_open..].find("</function>") {
            cursor = after_open + rel_end + "</function>".len();
        } else {
            cursor = text.len();
            break;
        }
    }
    if cursor < text.len() {
        out.push_str(&text[cursor..]);
    }
    out.trim().to_string()
}

/// Strip stray `<tool_call>`, `<search>`, `<scan_docs>`, `<calc>`, `<function=...>` tags,
/// and raw `SCAN_DOCS(...)` / `CALC(...)` / `SEARCH("...")` function-call tool syntax from final answers.
pub fn strip_stray_tool_blocks(text: &str) -> String {
    let s1 = strip_xml_tag_blocks(text, "tool_call");
    let s2 = strip_xml_tag_blocks(&s1, "search");
    let s3 = strip_xml_tag_blocks(&s2, "scan_docs");
    let s4 = strip_xml_tag_blocks(&s3, "calc");
    let s5 = strip_function_tag_blocks(&s4);
    let s6 = strip_func_call_blocks(&s5, "SCAN_DOCS", false, true);
    let s7 = strip_func_call_blocks(&s6, "CALC", false, false);
    strip_func_call_blocks(&s7, "SEARCH", true, false)
}

/// Returns true if `text` still contains `<search>`, `<scan_docs>`, `<calc>`, `<tool_call`,
/// `<function=`, or raw `SCAN_DOCS(...)` / `CALC(...)` / `SEARCH("...")` tool-call syntax.
pub fn has_tool_tags(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("<search>")
        || lower.contains("<scan_docs>")
        || lower.contains("<calc>")
        || lower.contains("<tool_call")
        || lower.contains("<function=")
        || has_func_call_syntax(text, "SCAN_DOCS", false, true)
        || has_func_call_syntax(text, "CALC", false, false)
        || has_func_call_syntax(text, "SEARCH", true, false)
}

fn extract_xml_tag_blocks(text: &str, tag: &str) -> Vec<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let lower = text.to_ascii_lowercase();
    let mut out = Vec::new();
    let mut search_from = 0usize;
    while let Some(rel_start) = lower[search_from..].find(&open) {
        let start = search_from + rel_start + open.len();
        if let Some(rel_end) = lower[start..].find(&close) {
            let end = start + rel_end;
            let body = text[start..end].trim();
            if !body.is_empty() {
                out.push(body.to_string());
            }
            search_from = end + close.len();
        } else {
            break;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Fast Zero-Regex Text Tokenization, Scale, Numeric, ID & Entity Scanners
// ---------------------------------------------------------------------------

// Sorted ASCII slice for O(log N) binary_search with zero heap allocations
const STOPWORDS_SORTED: &[&str] = &[
    "a",
    "about",
    "above",
    "according",
    "after",
    "all",
    "also",
    "amount",
    "an",
    "and",
    "answer",
    "any",
    "are",
    "as",
    "at",
    "average",
    "based",
    "be",
    "been",
    "before",
    "being",
    "between",
    "both",
    "but",
    "by",
    "calculate",
    "can",
    "change",
    "compare",
    "compute",
    "could",
    "determine",
    "did",
    "difference",
    "do",
    "document",
    "documents",
    "does",
    "during",
    "each",
    "exact",
    "exactly",
    "explain",
    "figure",
    "figures",
    "find",
    "following",
    "for",
    "from",
    "give",
    "growth",
    "had",
    "has",
    "have",
    "her",
    "here",
    "his",
    "how",
    "i",
    "identify",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "just",
    "list",
    "many",
    "may",
    "mean",
    "might",
    "more",
    "most",
    "much",
    "must",
    "no",
    "not",
    "number",
    "of",
    "on",
    "only",
    "or",
    "other",
    "our",
    "out",
    "over",
    "per",
    "percent",
    "percentage",
    "please",
    "proportion",
    "provide",
    "provided",
    "question",
    "ratio",
    "report",
    "reports",
    "shall",
    "she",
    "should",
    "show",
    "so",
    "some",
    "state",
    "such",
    "sum",
    "summarize",
    "than",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "total",
    "under",
    "up",
    "using",
    "value",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "will",
    "with",
    "within",
    "would",
    "year",
    "years",
    "you",
    "your",
];

fn is_stopword(low: &str) -> bool {
    STOPWORDS_SORTED.binary_search(&low).is_ok()
}

fn normalize_newlines(text: &str) -> String {
    if !text.contains('\r') {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\r' {
            out.push('\n');
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 2;
            } else {
                i += 1;
            }
        } else {
            // Preserve valid UTF-8 char
            let ch = text[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Normalize text for search, tokenization, anchor scanning, and table-row matching while
/// keeping raw document text untouched for verbatim citations:
/// - Folds Unicode smart single/double quotes & apostrophes (`’`/`‘` -> `'`, `“`/`”` -> `"`)
/// - Folds Unicode dashes/minus (`–`/`—`/`−`/hyphens -> `-`)
/// - Folds Unicode non-breaking/figure/thin spaces (`\u{00A0}`, etc. -> `' '`) and drops zero-width chars
/// - Strips Markdown bold/emphasis wrappers (`**` and `__`) while preserving `\n` 1-to-1.
pub fn normalize_search_text(s: &str) -> String {
    if s.is_ascii() && !s.contains("**") && !s.contains("__") {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '*' if chars.peek() == Some(&'*') => {
                chars.next();
            }
            '_' if chars.peek() == Some(&'_') => {
                chars.next();
            }
            '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' | '\u{2032}' | '\u{02BC}'
            | '\u{FF07}' => {
                out.push('\'');
            }
            '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' | '\u{2033}' | '\u{FF02}' => {
                out.push('"');
            }
            '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2013}' | '\u{2014}' | '\u{2015}'
            | '\u{2212}' => {
                out.push('-');
            }
            '\u{00A0}' | '\u{2007}' | '\u{2008}' | '\u{2009}' | '\u{200A}' | '\u{202F}'
            | '\u{205F}' | '\u{3000}' => {
                out.push(' ');
            }
            '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}' => {}
            _ => out.push(ch),
        }
    }
    out
}

/// Domain-aware tokenizer retaining compound IDs (`kst-904`, `2.1`), numbers, and sub-parts.
fn tokenize_bm25(text: &str) -> Vec<String> {
    let owned: String;
    let src: &str = if text.is_ascii() && !text.contains("**") && !text.contains("__") {
        text
    } else {
        owned = normalize_search_text(text);
        &owned
    };
    let mut toks = Vec::new();
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n {
        if !bytes[i].is_ascii_alphanumeric() {
            i += 1;
            continue;
        }
        let start = i;
        let mut has_sep = false;
        while i < n {
            let b = bytes[i];
            if b.is_ascii_alphanumeric() {
                i += 1;
            } else if (b == b'-' || b == b'_' || b == b'.')
                && i + 1 < n
                && bytes[i + 1].is_ascii_alphanumeric()
            {
                has_sep = true;
                i += 1;
            } else {
                break;
            }
        }
        let raw = &src[start..i];
        let tok = raw.to_ascii_lowercase();
        if (tok.len() > 1 || tok.bytes().all(|b| b.is_ascii_digit())) && !is_stopword(&tok) {
            toks.push(tok.clone());
        }
        if has_sep {
            for part in tok.split(['-', '_', '.']) {
                if part != tok
                    && (part.len() > 1
                        || (!part.is_empty() && part.bytes().all(|b| b.is_ascii_digit())))
                    && !is_stopword(part)
                {
                    toks.push(part.to_string());
                }
            }
        }
    }
    toks
}

fn tokenize_keywords_unique(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for t in tokenize_bm25(text) {
        if seen.insert(t.clone()) {
            out.push(t);
        }
    }
    out
}

/// Detect unit scale hints in table captions/headers/lines (`in millions`, `($ in thousands)`, etc.).
pub fn detect_unit_scale(text: &str) -> (ExactRat, &'static str) {
    let low = normalize_search_text(text).to_ascii_lowercase();
    if low.contains("trillion") || low.contains("($t)") || low.contains("(t)") {
        return (ExactRat::from_i128(1_000_000_000_000), "trillions");
    }
    if low.contains("billion")
        || low.contains("($b)")
        || low.contains("($bn)")
        || low.contains("(bn)")
        || low.contains("(b)")
    {
        return (ExactRat::from_i128(1_000_000_000), "billions");
    }
    if low.contains("million")
        || low.contains("($m)")
        || low.contains("($mn)")
        || low.contains("(mn)")
        || low.contains("(m)")
    {
        return (ExactRat::from_i128(1_000_000), "millions");
    }
    if low.contains("thousand")
        || low.contains("000s")
        || low.contains("($k)")
        || low.contains("(k)")
        || low.contains("(000)")
    {
        return (ExactRat::from_i128(1_000), "thousands");
    }
    (ExactRat::ONE, "ones")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedNumeric {
    pub raw: String,
    pub unscaled: String,
    pub scaled: String,
    pub unit_scale: String,
    pub currency: String,
    pub is_percent: bool,
    pub is_negative_paren: bool,
    pub line_no: usize,
    pub context: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractedIdentifier {
    pub raw: String,
    pub kind: String, // "code" | "legal_ref" | "footnote" | "period"
    pub line_no: usize,
}

/// Parse a single numeric token / table cell into `(unscaled_rat, scaled_rat, currency, is_pct, is_neg_paren)`.
/// Handles currency prefixes (`$`, `US$`, `€`, `£`, `¥`), commas (`1,234.50`), accounting negatives
/// `($18.50)` / `(1,234.50)`, inline suffixes (`$944M`, `12.5B`, `500K`, `million`, `billion`, `bps`),
/// percentages (`%` — never scaled by table dollar scale!), and trailing footnote markers (`*`, `[1]`).
pub fn parse_exact_cell(
    raw: &str,
    table_scale: ExactRat,
) -> Option<(ExactRat, ExactRat, String, bool, bool)> {
    let owned: String;
    let mut s: &str = if raw.is_ascii() && !raw.contains("**") && !raw.contains("__") {
        raw.trim()
    } else {
        owned = normalize_search_text(raw);
        owned.trim()
    };
    if s.is_empty() {
        return None;
    }
    if matches!(
        s,
        "-" | "--" | "—" | "–" | "N/A" | "n/a" | "NA" | "nil" | "None" | "*"
    ) {
        return None;
    }
    // Strip trailing footnote markers (`*`, `†`, `‡`, `[1]`)
    loop {
        if let Some(stripped) = s
            .strip_suffix('*')
            .or_else(|| s.strip_suffix('†'))
            .or_else(|| s.strip_suffix('‡'))
        {
            s = stripped.trim_end();
            continue;
        }
        if s.ends_with(']') {
            if let Some(open) = s.rfind('[') {
                let inner = &s[open + 1..s.len() - 1];
                if !inner.is_empty() && inner.bytes().all(|b| b.is_ascii_digit()) {
                    s = s[..open].trim_end();
                    continue;
                }
            }
        }
        break;
    }
    if s.is_empty() {
        return None;
    }

    // Reject ISO or US dates (`2023-05-01`, `05/01/2023`)
    if looks_like_date(s) {
        return None;
    }

    let mut is_neg_paren = false;
    if s.starts_with('(') && s.ends_with(')') && s.len() >= 3 {
        is_neg_paren = true;
        s = s[1..s.len() - 1].trim();
    }

    let mut explicit_neg = false;
    if let Some(rest) = s.strip_prefix('-') {
        explicit_neg = true;
        s = rest.trim_start();
    } else if let Some(rest) = s.strip_prefix('+') {
        s = rest.trim_start();
    }

    let mut currency = String::new();
    for cur in [
        "US$", "A$", "C$", "HK$", "NZ$", "S$", "[$]", "$", "€", "£", "¥",
    ] {
        if let Some(rest) = s.strip_prefix(cur) {
            currency = if cur == "[$]" {
                "$".to_string()
            } else {
                cur.to_string()
            };
            s = rest.trim_start();
            break;
        }
    }
    // Handle currency-before-paren accounting negatives such as `$(61,468)` or `$ (61,468)`
    if !is_neg_paren && s.starts_with('(') && s.ends_with(')') && s.len() >= 3 {
        is_neg_paren = true;
        s = s[1..s.len() - 1].trim();
    }
    // Also handle `-$18.50` vs `$-18.50`
    if let Some(rest) = s.strip_prefix('-') {
        explicit_neg = true;
        s = rest.trim_start();
    }

    let mut is_percent = false;
    let mut inline_scale = ExactRat::ONE;
    let mut has_inline_scale = false;

    if let Some(rest) = s.strip_suffix('%') {
        is_percent = true;
        s = rest.trim_end();
    } else {
        let low = s.to_ascii_lowercase();
        for (suf, mult) in [
            ("trillion", ExactRat::from_i128(1_000_000_000_000)),
            ("billion", ExactRat::from_i128(1_000_000_000)),
            ("million", ExactRat::from_i128(1_000_000)),
            ("thousand", ExactRat::from_i128(1_000)),
            ("basis points", ExactRat::new(1, 10_000).ok()?),
            ("bps", ExactRat::new(1, 10_000).ok()?),
            ("tn", ExactRat::from_i128(1_000_000_000_000)),
            ("bn", ExactRat::from_i128(1_000_000_000)),
            ("mn", ExactRat::from_i128(1_000_000)),
        ] {
            if low.ends_with(suf) && s.len() > suf.len() {
                let prefix = s[..s.len() - suf.len()].trim_end();
                if prefix.bytes().last().is_some_and(|b| b.is_ascii_digit()) {
                    s = prefix;
                    inline_scale = mult;
                    has_inline_scale = true;
                    break;
                }
            }
        }
        if !has_inline_scale && s.len() >= 2 {
            let last = s.as_bytes()[s.len() - 1];
            let prev = s.as_bytes()[s.len() - 2];
            if prev.is_ascii_digit() {
                match last {
                    b'T' | b't' => {
                        s = &s[..s.len() - 1];
                        inline_scale = ExactRat::from_i128(1_000_000_000_000);
                        has_inline_scale = true;
                    }
                    b'B' | b'b' => {
                        s = &s[..s.len() - 1];
                        inline_scale = ExactRat::from_i128(1_000_000_000);
                        has_inline_scale = true;
                    }
                    b'M' | b'm' => {
                        s = &s[..s.len() - 1];
                        inline_scale = ExactRat::from_i128(1_000_000);
                        has_inline_scale = true;
                    }
                    b'K' | b'k' => {
                        s = &s[..s.len() - 1];
                        inline_scale = ExactRat::from_i128(1_000);
                        has_inline_scale = true;
                    }
                    _ => {}
                }
            }
        }
    }

    // Validate digits/commas/single decimal point (reject leading/trailing commas like `30,` in dates)
    if s.is_empty()
        || s.starts_with(',')
        || s.ends_with(',')
        || s.contains(",,")
        || s.contains(",.")
        || s.contains(".,")
    {
        return None;
    }
    let mut cleaned = String::with_capacity(s.len());
    let mut dot_count = 0usize;
    let mut digit_count = 0usize;
    for b in s.bytes() {
        if b.is_ascii_digit() {
            cleaned.push(b as char);
            digit_count += 1;
        } else if b == b',' {
            // skip thousand separator
        } else if b == b'.' && dot_count == 0 {
            dot_count += 1;
            cleaned.push('.');
        } else {
            return None;
        }
    }
    if digit_count == 0 {
        return None;
    }

    let mut val = ExactRat::parse_decimal(&cleaned).ok()?;
    if is_neg_paren || explicit_neg {
        val = val.abs().ok()?.neg().ok()?;
    }
    let eff_scale = if is_percent {
        ExactRat::ONE
    } else if has_inline_scale {
        inline_scale
    } else {
        table_scale
    };
    let scaled = val.mul(eff_scale).ok()?;
    Some((val, scaled, currency, is_percent, is_neg_paren))
}

fn looks_like_date(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b[0..4].iter().all(u8::is_ascii_digit)
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[8..10].iter().all(u8::is_ascii_digit)
    {
        return true;
    }
    if b.len() >= 8 && b.len() <= 10 && b.iter().filter(|&&c| c == b'/').count() == 2 {
        return b.iter().all(|&c| c.is_ascii_digit() || c == b'/');
    }
    false
}

fn extract_numerics_from_lines(
    lines: &[&str],
    base_line_no: usize,
    default_scale: ExactRat,
) -> Vec<ExtractedNumeric> {
    let mut out = Vec::new();
    for (offset, ln) in lines.iter().enumerate() {
        if !ln.bytes().any(|b| b.is_ascii_digit()) {
            continue;
        }
        let ln_no = base_line_no + offset;
        let norm_ln = normalize_search_text(ln);
        let (ln_scale, _) = detect_unit_scale(&norm_ln);
        let eff_scale = if ln_scale != ExactRat::ONE {
            ln_scale
        } else {
            default_scale
        };
        // Fast token scan over whitespace-separated words (plus optional surrounding parens)
        for raw_tok in norm_ln.split_whitespace() {
            let trimmed = raw_tok.trim_matches(|c: char| matches!(c, ',' | ';' | ':' | '.'));
            if trimmed.is_empty() || !trimmed.bytes().any(|b| b.is_ascii_digit()) {
                continue;
            }
            // Strip unmatched trailing/leading paren if not accounting pair
            let cand = if trimmed.starts_with('(') && trimmed.ends_with(')') {
                trimmed
            } else {
                trimmed.trim_matches(|c: char| c == '(' || c == ')')
            };
            // Skip bare 4-digit calendar years 1900..=2099
            if cand.len() == 4
                && cand.bytes().all(|b| b.is_ascii_digit())
                && cand
                    .parse::<u16>()
                    .is_ok_and(|y| (1900..=2099).contains(&y))
            {
                continue;
            }
            if let Some((val, scaled, currency, is_pct, is_neg_paren)) =
                parse_exact_cell(cand, eff_scale)
            {
                let unit_s = if is_pct {
                    ExactRat::ONE
                } else if !val.is_zero() {
                    scaled.div(val).unwrap_or(eff_scale)
                } else {
                    eff_scale
                };
                out.push(ExtractedNumeric {
                    raw: cand.to_string(),
                    unscaled: val.to_decimal_string(6),
                    scaled: scaled.to_decimal_string(6),
                    unit_scale: unit_s.to_decimal_string(6),
                    currency,
                    is_percent: is_pct,
                    is_negative_paren: is_neg_paren,
                    line_no: ln_no,
                    context: truncate_str(ln.trim(), 120),
                });
            }
        }
    }
    out
}

const LEGAL_PREFIXES: &[&str] = &[
    "article", "art.", "section", "sec.", "clause", "annex", "schedule", "exhibit", "appendix",
    "note", "table", "figure", "footnote",
];

fn is_rare_code_token(tok: &str) -> bool {
    let b = tok.as_bytes();
    if b.len() < 4 || b.len() > 28 {
        return false;
    }
    // Pattern A: `KST-904`, `ISO-27001`, `HYPR-999` (2+ uppercase letters, '-', alnum/digits)
    if let Some(dash) = b.iter().position(|&c| c == b'-') {
        if dash >= 2
            && dash + 1 < b.len()
            && b[..dash].iter().all(|c| c.is_ascii_uppercase())
            && b[dash + 1..]
                .iter()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == b'-')
            && b[dash + 1..].iter().any(|c| c.is_ascii_digit())
        {
            return true;
        }
    }
    // Pattern B: `ABC1234`, `FY2023` excluded (handled as period) — 1..=4 uppercase + >=3 digits
    let mut upper = 0usize;
    while upper < b.len() && b[upper].is_ascii_uppercase() {
        upper += 1;
    }
    if (1..=4).contains(&upper) && upper < b.len() {
        let rest = &b[upper..];
        let digits = rest.iter().take_while(|c| c.is_ascii_digit()).count();
        if digits >= 3
            && rest
                .iter()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == b'-')
        {
            // Exclude plain FY2023
            if &b[..upper] == b"FY" && digits == 4 && rest.len() == 4 {
                return false;
            }
            return true;
        }
    }
    // Pattern C: Statutory/regulatory section codes like `133BXF`, `28HAD` (>=2 digits + >=3 uppercase letters)
    let lead_digits = b.iter().take_while(|c| c.is_ascii_digit()).count();
    if lead_digits >= 2 && lead_digits < b.len() {
        let rest = &b[lead_digits..];
        if rest.len() >= 3 && rest.iter().all(|c| c.is_ascii_uppercase()) {
            return true;
        }
    }
    false
}

fn is_year_token(s: &str) -> bool {
    s.len() == 4
        && s.bytes().all(|b| b.is_ascii_digit())
        && (s.starts_with("19") || s.starts_with("20"))
}

fn is_quarter_token(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 2 && (b[0] == b'Q' || b[0] == b'q') && matches!(b[1], b'1'..=b'4')
}

fn is_fy_token(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() == 4 || b.len() == 6 {
        (b[0] == b'F' || b[0] == b'f')
            && (b[1] == b'Y' || b[1] == b'y')
            && b[2..].iter().all(|c| c.is_ascii_digit())
    } else {
        false
    }
}

fn clean_edge_punct(tok: &str) -> &str {
    let mut s = tok.trim_matches(|c: char| {
        matches!(
            c,
            ',' | ';' | ':' | '?' | '!' | '"' | '\'' | '`' | '.' | '(' | ')' | '[' | ']'
        )
    });
    // Preserve legal ref trailing paren like `2(4)` when original had balanced parens
    if tok.contains('(') && tok.contains(')') {
        let stripped = tok.trim_matches(|c: char| {
            matches!(c, ',' | ';' | ':' | '?' | '!' | '"' | '\'' | '`' | '.')
        });
        if stripped.ends_with(')') && !stripped.starts_with('(') {
            s = stripped;
        }
    }
    s
}

fn extract_identifiers_from_lines(lines: &[&str], base_line_no: usize) -> Vec<ExtractedIdentifier> {
    let mut out = Vec::new();
    let mut seen: HashSet<(String, usize)> = HashSet::new();

    for (offset, ln) in lines.iter().enumerate() {
        let ln_no = base_line_no + offset;
        let norm_ln = normalize_search_text(ln);
        let words: Vec<&str> = norm_ln.split_whitespace().collect();
        let mut wi = 0usize;
        while wi < words.len() {
            let raw_w = words[wi];
            let clean_w = clean_edge_punct(raw_w);
            let low_w = clean_w.to_ascii_lowercase();

            // 1. Legal refs: `Article 2(4)`, `Section 12.1`, `Annex III`, `Exhibit B`
            let raw_low = raw_w
                .trim_matches(|c: char| matches!(c, '(' | '[' | '"' | '\'' | ',' | ';'))
                .to_ascii_lowercase();
            if wi + 1 < words.len()
                && (LEGAL_PREFIXES.contains(&low_w.as_str())
                    || LEGAL_PREFIXES.contains(&raw_low.as_str()))
            {
                let nxt = clean_edge_punct(words[wi + 1]);
                if !nxt.is_empty()
                    && nxt.len() <= 20
                    && nxt.bytes().any(|b| {
                        b.is_ascii_digit() || matches!(b, b'I' | b'V' | b'X' | b'A'..=b'F')
                    })
                    && nxt.bytes().all(|b| {
                        b.is_ascii_alphanumeric() || matches!(b, b'.' | b'(' | b')' | b'-')
                    })
                {
                    let val = format!("{clean_w} {nxt}");
                    let key = (val.to_ascii_lowercase(), ln_no);
                    if seen.insert(key) {
                        out.push(ExtractedIdentifier {
                            raw: val,
                            kind: "legal_ref".to_string(),
                            line_no: ln_no,
                        });
                    }
                    // Also record base legal ref without subclause parens (e.g. `Article 2` for `Article 2(4)`)
                    // AND bare alphanumeric statutory code suffix (e.g. `133BXF` from `section 133BXF(4)`)
                    // so `s133BXF`, `sections 133BXF`, and `subsection 133BXF(4)` all match cleanly!
                    let base_num = nxt.split('(').next().unwrap_or(nxt);
                    if let Some(p) = nxt.find('(') {
                        let base_ref_num = &nxt[..p];
                        if !base_ref_num.is_empty() {
                            let base_val = format!("{clean_w} {base_ref_num}");
                            let bkey = (base_val.to_ascii_lowercase(), ln_no);
                            if seen.insert(bkey) {
                                out.push(ExtractedIdentifier {
                                    raw: base_val,
                                    kind: "legal_ref".to_string(),
                                    line_no: ln_no,
                                });
                            }
                        }
                    }
                    if base_num.len() >= 4
                        && base_num.bytes().any(|b| b.is_ascii_digit())
                        && base_num.bytes().any(|b| b.is_ascii_alphabetic())
                        && !is_fy_token(base_num)
                        && !is_quarter_token(base_num)
                    {
                        let ckey = (base_num.to_ascii_lowercase(), ln_no);
                        if seen.insert(ckey) {
                            out.push(ExtractedIdentifier {
                                raw: base_num.to_string(),
                                kind: "code".to_string(),
                                line_no: ln_no,
                            });
                        }
                    }
                }
            }

            // 2. Symbol section `§ 101` or `§101(a)`
            if let Some(after) = raw_w.strip_prefix('§') {
                let target = if after.is_empty() && wi + 1 < words.len() {
                    clean_edge_punct(words[wi + 1])
                } else {
                    clean_edge_punct(after)
                };
                if !target.is_empty() && target.bytes().next().is_some_and(|b| b.is_ascii_digit()) {
                    let val = format!("§{target}");
                    let key = (val.to_ascii_lowercase(), ln_no);
                    if seen.insert(key) {
                        out.push(ExtractedIdentifier {
                            raw: val,
                            kind: "legal_ref".to_string(),
                            line_no: ln_no,
                        });
                    }
                }
            }

            // 3. Rare alphanumeric codes (`KST-904`, `HYPR-999`, `ABC1234`)
            if is_rare_code_token(clean_w) {
                let key = (clean_w.to_ascii_lowercase(), ln_no);
                if seen.insert(key) {
                    out.push(ExtractedIdentifier {
                        raw: clean_w.to_string(),
                        kind: "code".to_string(),
                        line_no: ln_no,
                    });
                }
            }

            // 4. Footnotes `[1]`, `(*)`
            if raw_w.starts_with('[')
                && raw_w.ends_with(']')
                && raw_w.len() >= 3
                && raw_w.len() <= 5
            {
                let inner = &raw_w[1..raw_w.len() - 1];
                if inner.bytes().all(|b| b.is_ascii_digit()) {
                    let key = (raw_w.to_ascii_lowercase(), ln_no);
                    if seen.insert(key) {
                        out.push(ExtractedIdentifier {
                            raw: raw_w.to_string(),
                            kind: "footnote".to_string(),
                            line_no: ln_no,
                        });
                    }
                }
            }

            // 5. Fiscal/calendar periods (`Q1 2023`, `Q3 FY24`, `FY2023`, `2023`)
            if is_quarter_token(clean_w) && wi + 1 < words.len() {
                let nxt = clean_edge_punct(words[wi + 1]);
                if is_year_token(nxt) || is_fy_token(nxt) {
                    let val = format!("{clean_w} {nxt}");
                    let key = (val.to_ascii_lowercase(), ln_no);
                    if seen.insert(key) {
                        out.push(ExtractedIdentifier {
                            raw: val,
                            kind: "period".to_string(),
                            line_no: ln_no,
                        });
                    }
                }
            } else if is_fy_token(clean_w) || is_year_token(clean_w) {
                let key = (clean_w.to_ascii_lowercase(), ln_no);
                if seen.insert(key) {
                    out.push(ExtractedIdentifier {
                        raw: clean_w.to_string(),
                        kind: "period".to_string(),
                        line_no: ln_no,
                    });
                }
            }

            wi += 1;
        }
    }
    out
}

/// Extract proper-noun entities (e.g. `Equinix`, `Project Kestrel`, `EU AI Act`) cleanly,
/// stripping leading stopwords/interrogatives so `"Does EU AI Act"` yields `"EU AI Act"`.
pub fn extract_entities(text: &str) -> Vec<String> {
    let owned: String;
    let src: &str = if text.is_ascii() && !text.contains("**") && !text.contains("__") {
        text
    } else {
        owned = normalize_search_text(text);
        &owned
    };
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut words: Vec<&str> = Vec::with_capacity(32);

    for segment in src.split(|c: char| {
        matches!(
            c,
            '\n' | '.' | '?' | '!' | ';' | ':' | ',' | '|' | '(' | ')'
        )
    }) {
        if !segment.bytes().any(|b| b.is_ascii_uppercase()) {
            continue;
        }
        words.clear();
        words.extend(segment.split_whitespace());
        let mut i = 0usize;
        while i < words.len() {
            let w = clean_edge_punct(words[i]);
            if !is_capitalized_entity_word(w) {
                i += 1;
                continue;
            }
            // Do not start an entity phrase with a stopword (e.g. sentence-initial "What", "Does", "In")
            if is_stopword(&w.to_ascii_lowercase()) {
                i += 1;
                continue;
            }
            let mut phrase = vec![w];
            let mut j = i + 1;
            while j < words.len() && phrase.len() < 5 {
                let nxt = clean_edge_punct(words[j]);
                if (is_capitalized_entity_word(nxt) && !is_stopword(&nxt.to_ascii_lowercase()))
                    || (matches!(nxt, "of" | "and" | "for" | "the" | "&")
                        && j + 1 < words.len()
                        && is_capitalized_entity_word(clean_edge_punct(words[j + 1])))
                {
                    phrase.push(nxt);
                    j += 1;
                } else {
                    break;
                }
            }
            let ent = phrase.join(" ");
            let low = ent.to_ascii_lowercase();
            if ent.len() >= 2
                && !is_stopword(&low)
                && !is_year_token(&ent)
                && !is_quarter_token(&ent)
                && !is_fy_token(&ent)
                && seen.insert(low)
            {
                out.push(ent);
            }
            i = j;
        }
    }
    out
}

fn is_capitalized_entity_word(w: &str) -> bool {
    let b = w.as_bytes();
    if b.len() < 2 {
        return false;
    }
    if !b[0].is_ascii_uppercase() {
        return false;
    }
    // Either acronym (`EU`, `AI`, `GDP`) or TitleCase (`Equinix`, `Kestrel`, `Act`)
    if b.iter().all(|c| c.is_ascii_uppercase() || *c == b'.') {
        return b.iter().filter(|c| c.is_ascii_uppercase()).count() >= 2;
    }
    b[1..].iter().any(|c| c.is_ascii_lowercase())
        && b.iter()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'&' | b'.' | b'\''))
}

fn is_heading_line(line: &str) -> bool {
    let s = line.trim();
    if s.is_empty() || s.len() > 120 {
        return false;
    }
    if s.starts_with('#') {
        let hashes = s.bytes().take_while(|&b| b == b'#').count();
        if (1..=6).contains(&hashes) && s.as_bytes().get(hashes) == Some(&b' ') {
            return true;
        }
    }
    let upper_prefix = s.split_whitespace().next().unwrap_or("");
    if matches!(
        upper_prefix,
        "ARTICLE"
            | "SECTION"
            | "CHAPTER"
            | "PART"
            | "ANNEX"
            | "SCHEDULE"
            | "EXHIBIT"
            | "APPENDIX"
            | "NOTE"
            | "TABLE"
            | "Article"
            | "Section"
    ) && s.split_whitespace().count() >= 2
    {
        return true;
    }
    // Numbered heading like `1.2 Revenue Breakdown`
    if let Some((num, rest)) = s.split_once(' ') {
        if !num.is_empty()
            && num.len() <= 10
            && num.bytes().all(|b| b.is_ascii_digit() || b == b'.')
            && num.bytes().next().is_some_and(|b| b.is_ascii_digit())
            && rest
                .trim_start()
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_uppercase())
            && rest.len() <= 80
        {
            return true;
        }
    }
    false
}

fn parse_page_marker(line: &str) -> Option<usize> {
    let s = line.trim();
    let low = s.to_ascii_lowercase();
    // `[Page N]`
    if low.starts_with("[page ") && low.ends_with(']') {
        let mid = s[6..s.len() - 1].trim();
        if let Ok(p) = mid.parse::<usize>() {
            return Some(p);
        }
    }
    // `--- Page N ---`
    if s.starts_with("---") && s.ends_with("---") {
        let mid = s.trim_matches('-').trim();
        let mid_low = mid.to_ascii_lowercase();
        if let Some(rest) = mid_low.strip_prefix("page ") {
            if let Ok(p) = rest.trim().parse::<usize>() {
                return Some(p);
            }
        }
    }
    // `Page N of M`
    if let Some(rest) = low.strip_prefix("page ") {
        let mut parts = rest.split_whitespace();
        if let (Some(n_s), Some("of"), Some(m_s), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        {
            if m_s.bytes().all(|b| b.is_ascii_digit()) {
                if let Ok(p) = n_s.parse::<usize>() {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    s.chars().take(max_chars).collect()
}

// ---------------------------------------------------------------------------
// Input Loaders: PDF (`pdftotext -layout` + pure-Rust fallback), ZIP, Dir
// ---------------------------------------------------------------------------

fn unescape_pdf_literal(raw: &[u8]) -> String {
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    let n = raw.len();
    while i < n {
        let b = raw[i];
        if b == b'\\' && i + 1 < n {
            let nxt = raw[i + 1];
            match nxt {
                b'n' => {
                    out.push(b'\n');
                    i += 2;
                }
                b'r' => {
                    out.push(b'\r');
                    i += 2;
                }
                b't' => {
                    out.push(b'\t');
                    i += 2;
                }
                b'b' => {
                    out.push(8);
                    i += 2;
                }
                b'f' => {
                    out.push(12);
                    i += 2;
                }
                b'(' | b')' | b'\\' => {
                    out.push(nxt);
                    i += 2;
                }
                b'0'..=b'7' => {
                    let mut val = (nxt - b'0') as u16;
                    let mut j = i + 2;
                    let mut cnt = 1;
                    while j < n && cnt < 3 && (b'0'..=b'7').contains(&raw[j]) {
                        val = val * 8 + (raw[j] - b'0') as u16;
                        j += 1;
                        cnt += 1;
                    }
                    out.push((val & 0xFF) as u8);
                    i = j;
                }
                _ => {
                    out.push(nxt);
                    i += 2;
                }
            }
        } else {
            out.push(b);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn extract_text_from_pdf_stream(stream: &[u8]) -> String {
    let mut lines: Vec<String> = Vec::new();
    let mut cur = String::new();
    let n = stream.len();
    let mut i = 0;
    while i < n {
        if stream[i] == b'(' {
            let start = i + 1;
            let mut j = start;
            let mut depth = 1usize;
            while j < n && depth > 0 {
                if stream[j] == b'\\' && j + 1 < n {
                    j += 2;
                    continue;
                }
                if stream[j] == b'(' {
                    depth += 1;
                } else if stream[j] == b')' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                j += 1;
            }
            if depth == 0 {
                cur.push_str(&unescape_pdf_literal(&stream[start..j]));
                i = j + 1;
                continue;
            }
        }
        // Check line break operators `T*`, `Td`, `TD`, `ET`
        if i + 2 <= n {
            let two = &stream[i..i + 2];
            let prev_ok = i == 0 || !stream[i - 1].is_ascii_alphanumeric();
            let next_ok = i + 2 == n || !stream[i + 2].is_ascii_alphanumeric();
            if prev_ok && next_ok && matches!(two, b"T*" | b"Td" | b"TD" | b"ET") {
                if !cur.trim().is_empty() {
                    lines.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
                i += 2;
                continue;
            }
        }
        i += 1;
    }
    if !cur.trim().is_empty() {
        lines.push(cur);
    }
    lines.join("\n")
}

fn find_bytes(haystack: &[u8], needle: &[u8], start: usize) -> Option<usize> {
    if needle.is_empty() || start + needle.len() > haystack.len() {
        return None;
    }
    haystack[start..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|pos| start + pos)
}

fn extract_pdf_pages_pure_rust(pdf_bytes: &[u8]) -> Vec<String> {
    let mut pages = Vec::new();
    let mut pos = 0usize;
    while let Some(s_pos) = find_bytes(pdf_bytes, b"stream", pos) {
        let mut data_start = s_pos + 6;
        if data_start < pdf_bytes.len() && pdf_bytes[data_start] == b'\r' {
            data_start += 1;
        }
        if data_start < pdf_bytes.len() && pdf_bytes[data_start] == b'\n' {
            data_start += 1;
        } else {
            pos = s_pos + 6;
            continue;
        }
        let Some(e_pos) = find_bytes(pdf_bytes, b"endstream", data_start) else {
            break;
        };
        let mut data_end = e_pos;
        if data_end > data_start && pdf_bytes[data_end - 1] == b'\n' {
            data_end -= 1;
        }
        if data_end > data_start && pdf_bytes[data_end - 1] == b'\r' {
            data_end -= 1;
        }
        let hdr_start = s_pos.saturating_sub(256);
        let hdr = &pdf_bytes[hdr_start..s_pos];
        let raw_stream = &pdf_bytes[data_start..data_end];
        let decoded: Vec<u8> = if find_bytes(hdr, b"/FlateDecode", 0).is_some() {
            let mut z = ZlibDecoder::new(raw_stream);
            let mut buf = Vec::new();
            if z.read_to_end(&mut buf).is_ok() {
                buf
            } else {
                raw_stream.to_vec()
            }
        } else {
            raw_stream.to_vec()
        };
        let txt = extract_text_from_pdf_stream(&decoded);
        if !txt.trim().is_empty() {
            pages.push(normalize_newlines(&txt));
        }
        pos = e_pos + 9;
    }
    if pages.is_empty() {
        pages.push(String::new());
    }
    pages
}

/// Extract per-page text from PDF bytes/path (`pdftotext -layout` first, pure-Rust fallback).
pub fn extract_pdf_pages(path: &Path) -> Result<(Vec<String>, String)> {
    if !path.is_file() {
        bail!("PDF file not found: {}", path.display());
    }
    if let Some(pdftotext) = crate::exe::find("pdftotext") {
        if let Ok(out) = crate::exe::command(pdftotext)
            .arg("-layout")
            .arg(path)
            .arg("-")
            .output()
        {
            if out.status.success() {
                let raw = normalize_newlines(&String::from_utf8_lossy(&out.stdout));
                let mut parts: Vec<String> = raw.split('\x0c').map(ToString::to_string).collect();
                if parts.len() > 1 && parts.last().is_some_and(|p| p.trim().is_empty()) {
                    parts.pop();
                }
                if parts.is_empty() {
                    parts.push(String::new());
                }
                return Ok((parts, "pdftotext".to_string()));
            }
        }
    }
    let bytes = std::fs::read(path).with_context(|| format!("reading PDF {}", path.display()))?;
    Ok((
        extract_pdf_pages_pure_rust(&bytes),
        "pure_rust_pdf".to_string(),
    ))
}

fn read_le_u16(b: &[u8], off: usize) -> Result<u16> {
    let slice: [u8; 2] = b
        .get(off..off + 2)
        .ok_or_else(|| anyhow!("ZIP truncated reading u16 at {off}"))?
        .try_into()?;
    Ok(u16::from_le_bytes(slice))
}

fn read_le_u32(b: &[u8], off: usize) -> Result<u32> {
    let slice: [u8; 4] = b
        .get(off..off + 4)
        .ok_or_else(|| anyhow!("ZIP truncated reading u32 at {off}"))?
        .try_into()?;
    Ok(u32::from_le_bytes(slice))
}

/// Pure-Rust ZIP archive reader (supports compression methods 0 = Stored and 8 = Deflate).
pub fn read_zip_entries(zip_bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>> {
    if zip_bytes.len() < 22 {
        bail!("ZIP archive too small ({} bytes)", zip_bytes.len());
    }
    let search_lo = zip_bytes.len().saturating_sub(65_557);
    let mut eocd_off = None;
    for pos in (search_lo..=zip_bytes.len() - 22).rev() {
        if &zip_bytes[pos..pos + 4] == b"PK\x05\x06" {
            eocd_off = Some(pos);
            break;
        }
    }
    let eocd = eocd_off.ok_or_else(|| anyhow!("ZIP End of Central Directory not found"))?;
    let total_entries = read_le_u16(zip_bytes, eocd + 10)? as usize;
    let cd_offset = read_le_u32(zip_bytes, eocd + 16)? as usize;

    let mut entries = Vec::with_capacity(total_entries);
    let mut cur = cd_offset;
    for _ in 0..total_entries {
        if zip_bytes.get(cur..cur + 4) != Some(b"PK\x01\x02") {
            bail!("invalid ZIP Central Directory header at offset {cur}");
        }
        let method = read_le_u16(zip_bytes, cur + 10)?;
        let comp_size = read_le_u32(zip_bytes, cur + 20)? as usize;
        let fname_len = read_le_u16(zip_bytes, cur + 28)? as usize;
        let extra_len = read_le_u16(zip_bytes, cur + 30)? as usize;
        let comment_len = read_le_u16(zip_bytes, cur + 32)? as usize;
        let local_off = read_le_u32(zip_bytes, cur + 42)? as usize;

        let fname_bytes = zip_bytes
            .get(cur + 46..cur + 46 + fname_len)
            .ok_or_else(|| anyhow!("ZIP filename truncated"))?;
        let name = String::from_utf8_lossy(fname_bytes).into_owned();
        cur += 46 + fname_len + extra_len + comment_len;

        if name.ends_with('/') || name.starts_with("__MACOSX/") {
            continue;
        }
        if let Some(base) = Path::new(&name).file_name().and_then(|s| s.to_str()) {
            if base.starts_with('.') {
                continue;
            }
        }
        if zip_bytes.get(local_off..local_off + 4) != Some(b"PK\x03\x04") {
            bail!("invalid ZIP Local File Header at offset {local_off} for {name}");
        }
        let l_fname_len = read_le_u16(zip_bytes, local_off + 26)? as usize;
        let l_extra_len = read_le_u16(zip_bytes, local_off + 28)? as usize;
        let data_start = local_off + 30 + l_fname_len + l_extra_len;
        let comp_data = zip_bytes
            .get(data_start..data_start + comp_size)
            .ok_or_else(|| anyhow!("ZIP compressed payload truncated for {name}"))?;

        let raw_data = match method {
            0 => comp_data.to_vec(),
            8 => {
                let mut dec = DeflateDecoder::new(comp_data);
                let mut buf = Vec::new();
                dec.read_to_end(&mut buf)
                    .with_context(|| format!("deflate decompress failed for {name}"))?;
                buf
            }
            other => bail!("unsupported ZIP compression method {other} for {name}"),
        };
        entries.push((name, raw_data));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(entries)
}

// ---------------------------------------------------------------------------
// Enterprise Dataroom Parsers (Pure-Rust CPU-Only: XLSX, DOCX, EML, JSON, HTML, ICS)
// ---------------------------------------------------------------------------

/// Unescape XML and common HTML entities (named, decimal `&#NNN;`, and hex `&#xHHH;`).
pub fn unescape_xml_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < n {
        if bytes[i] == b'&' {
            if let Some(semi_rel) = s[i + 1..].find(';') {
                if semi_rel > 0 && semi_rel <= 12 {
                    let ent = &s[i + 1..i + 1 + semi_rel];
                    let decoded: Option<char> = if let Some(num_str) = ent.strip_prefix('#') {
                        let cp = if let Some(hex) = num_str
                            .strip_prefix('x')
                            .or_else(|| num_str.strip_prefix('X'))
                        {
                            u32::from_str_radix(hex, 16).ok()
                        } else {
                            num_str.parse::<u32>().ok()
                        };
                        cp.and_then(char::from_u32)
                    } else {
                        match ent {
                            "amp" => Some('&'),
                            "lt" => Some('<'),
                            "gt" => Some('>'),
                            "quot" => Some('"'),
                            "apos" => Some('\''),
                            "nbsp" | "ensp" | "emsp" | "thinsp" => Some(' '),
                            "ndash" => Some('\u{2013}'),
                            "mdash" => Some('\u{2014}'),
                            "lsquo" => Some('\u{2018}'),
                            "rsquo" => Some('\u{2019}'),
                            "ldquo" => Some('\u{201C}'),
                            "rdquo" => Some('\u{201D}'),
                            "bull" => Some('\u{2022}'),
                            "middot" => Some('\u{00B7}'),
                            "hellip" => Some('\u{2026}'),
                            "copy" => Some('\u{00A9}'),
                            "reg" => Some('\u{00AE}'),
                            "trade" => Some('\u{2122}'),
                            "plusmn" => Some('\u{00B1}'),
                            "times" => Some('\u{00D7}'),
                            "divide" => Some('\u{00F7}'),
                            "euro" => Some('\u{20AC}'),
                            "pound" => Some('\u{00A3}'),
                            "yen" => Some('\u{00A5}'),
                            "cent" => Some('\u{00A2}'),
                            "deg" => Some('\u{00B0}'),
                            "sect" => Some('\u{00A7}'),
                            "para" => Some('\u{00B6}'),
                            "laquo" => Some('\u{00AB}'),
                            "raquo" => Some('\u{00BB}'),
                            _ => None,
                        }
                    };
                    if let Some(ch) = decoded {
                        out.push(ch);
                        i += semi_rel + 2;
                        continue;
                    }
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Extract an XML/HTML attribute value from a tag header slice (e.g., `name="..."` or `r:id='...'`).
fn xml_attr(tag_inner: &str, attr_name: &str) -> Option<String> {
    let bytes = tag_inner.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    // Skip leading tag name
    while i < n && !bytes[i].is_ascii_whitespace() && bytes[i] != b'>' && bytes[i] != b'/' {
        i += 1;
    }
    while i < n {
        while i < n && (bytes[i].is_ascii_whitespace() || bytes[i] == b'/') {
            i += 1;
        }
        if i >= n || bytes[i] == b'>' {
            break;
        }
        let name_start = i;
        while i < n
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'='
            && bytes[i] != b'>'
            && bytes[i] != b'/'
        {
            i += 1;
        }
        let found_name = &tag_inner[name_start..i];
        while i < n && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n || bytes[i] != b'=' {
            continue;
        }
        i += 1; // skip '='
        while i < n && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        let val = if bytes[i] == b'"' || bytes[i] == b'\'' {
            let quote = bytes[i];
            i += 1;
            let vstart = i;
            while i < n && bytes[i] != quote {
                i += 1;
            }
            let slice = &tag_inner[vstart..i];
            if i < n {
                i += 1;
            }
            slice
        } else {
            let vstart = i;
            while i < n && !bytes[i].is_ascii_whitespace() && bytes[i] != b'>' {
                i += 1;
            }
            &tag_inner[vstart..i]
        };
        if found_name == attr_name || found_name.eq_ignore_ascii_case(attr_name) {
            return Some(unescape_xml_entities(val));
        }
    }
    None
}

/// Find the byte offset of the matching `>` closing a tag starting at `<` (respecting quotes).
fn find_tag_end(s: &str, lt_pos: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut i = lt_pos + 1;
    let mut quote: Option<u8> = None;
    while i < n {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == q {
                quote = None;
            }
        } else if b == b'"' || b == b'\'' {
            quote = Some(b);
        } else if b == b'>' {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Find the next opening tag matching `tag_name` (exact or with prefix boundary, e.g. `<w:p>` or `<w:p ...>`).
/// Returns `(lt_pos, gt_pos, is_self_closing)`.
fn find_next_open_tag(s: &str, from: usize, tag_name: &str) -> Option<(usize, usize, bool)> {
    let bytes = s.as_bytes();
    let needle = tag_name.as_bytes();
    let n = bytes.len();
    let m = needle.len();
    let mut i = from;
    while i + 1 + m < n {
        let rel = s[i..].find('<')?;
        let lt = i + rel;
        let after = lt + 1;
        if after + m <= n && &bytes[after..after + m] == needle {
            let next_b = bytes.get(after + m).copied().unwrap_or(b'>');
            if next_b == b'>' || next_b == b'/' || next_b.is_ascii_whitespace() {
                if let Some(gt) = find_tag_end(s, lt) {
                    let self_closing = gt > lt + 1 && bytes[gt - 1] == b'/';
                    return Some((lt, gt, self_closing));
                }
            }
        }
        i = lt + 1;
    }
    None
}

/// Find matching closing tag `</tag_name>` given the start byte right after the opening `>`,
/// correctly tracking nested `<tag_name ...>` elements. Returns `(close_lt, close_gt)`.
fn find_matching_close_tag(s: &str, after_open: usize, tag_name: &str) -> Option<(usize, usize)> {
    let bytes = s.as_bytes();
    let needle = tag_name.as_bytes();
    let n = bytes.len();
    let m = needle.len();
    let mut depth = 1usize;
    let mut i = after_open;
    while i < n {
        let rel = s[i..].find('<')?;
        let lt = i + rel;
        let after = lt + 1;
        if after < n && bytes[after] == b'/' {
            let cname = after + 1;
            if cname + m <= n && &bytes[cname..cname + m] == needle {
                let nb = bytes.get(cname + m).copied().unwrap_or(b'>');
                if nb == b'>' || nb.is_ascii_whitespace() {
                    if let Some(gt) = find_tag_end(s, lt) {
                        depth -= 1;
                        if depth == 0 {
                            return Some((lt, gt));
                        }
                        i = gt + 1;
                        continue;
                    }
                }
            }
        } else if after + m <= n && &bytes[after..after + m] == needle {
            let nb = bytes.get(after + m).copied().unwrap_or(b'>');
            if nb == b'>' || nb == b'/' || nb.is_ascii_whitespace() {
                if let Some(gt) = find_tag_end(s, lt) {
                    let self_closing = gt > lt + 1 && bytes[gt - 1] == b'/';
                    if !self_closing {
                        depth += 1;
                    }
                    i = gt + 1;
                    continue;
                }
            }
        }
        i = lt + 1;
    }
    None
}

fn sanitize_md_cell(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = true;
    for ch in raw.chars() {
        if ch == '|' {
            if !prev_space && !out.is_empty() {
                out.push(' ');
            }
            out.push('/');
            out.push(' ');
            prev_space = true;
        } else if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out.trim().to_string()
}

fn format_markdown_table(rows: &[Vec<String>]) -> String {
    if rows.is_empty() {
        return String::new();
    }
    let max_cols = rows.iter().map(Vec::len).max().unwrap_or(0);
    if max_cols == 0 {
        return String::new();
    }
    if rows.len() < 2 || max_cols < 2 {
        return rows
            .iter()
            .map(|r| {
                r.iter()
                    .map(|c| sanitize_md_cell(c))
                    .filter(|c| !c.is_empty())
                    .collect::<Vec<_>>()
                    .join(" | ")
            })
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
    }

    let mut out = String::new();
    let header_cells: Vec<String> = (0..max_cols)
        .map(|ci| {
            rows[0]
                .get(ci)
                .map(|s| sanitize_md_cell(s))
                .unwrap_or_default()
        })
        .collect();
    out.push_str("| ");
    out.push_str(&header_cells.join(" | "));
    out.push_str(" |\n|");
    for _ in 0..max_cols {
        out.push_str(" --- |");
    }
    out.push('\n');
    for r in &rows[1..] {
        let cells: Vec<String> = (0..max_cols)
            .map(|ci| r.get(ci).map(|s| sanitize_md_cell(s)).unwrap_or_default())
            .collect();
        if cells.iter().all(|c| c.is_empty()) {
            continue;
        }
        out.push_str("| ");
        out.push_str(&cells.join(" | "));
        out.push_str(" |\n");
    }
    out.trim_end().to_string()
}

// ---- 1. Pure-Rust XLSX Spreadsheet Parser ----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum XlsxStyleKind {
    General,
    Percent,
    Date,
}

fn xlsx_col_ref_to_index(cell_ref: &str) -> Option<usize> {
    let mut col = 0usize;
    let mut seen = false;
    for b in cell_ref.bytes() {
        if b.is_ascii_alphabetic() {
            seen = true;
            let v = (b.to_ascii_uppercase() - b'A') as usize + 1;
            col = col.checked_mul(26)?.checked_add(v)?;
        } else {
            break;
        }
    }
    seen.then(|| col - 1)
}

fn extract_xlsx_text_runs(xml_fragment: &str) -> String {
    // Strip phonetic runs <rPh>...</rPh> if present
    let mut cleaned = String::with_capacity(xml_fragment.len());
    let mut cursor = 0usize;
    while let Some((lt, gt, sc)) = find_next_open_tag(xml_fragment, cursor, "rPh") {
        cleaned.push_str(&xml_fragment[cursor..lt]);
        if sc {
            cursor = gt + 1;
        } else if let Some((_, close_gt)) = find_matching_close_tag(xml_fragment, gt + 1, "rPh") {
            cursor = close_gt + 1;
        } else {
            cursor = gt + 1;
        }
    }
    cleaned.push_str(&xml_fragment[cursor..]);

    let mut out = String::new();
    let mut pos = 0usize;
    while let Some((_, gt, sc)) = find_next_open_tag(&cleaned, pos, "t") {
        if sc {
            pos = gt + 1;
            continue;
        }
        if let Some((close_lt, close_gt)) = find_matching_close_tag(&cleaned, gt + 1, "t") {
            out.push_str(&unescape_xml_entities(&cleaned[gt + 1..close_lt]));
            pos = close_gt + 1;
        } else {
            pos = gt + 1;
        }
    }
    out
}

fn parse_xlsx_shared_strings(xml: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while let Some((_, gt, sc)) = find_next_open_tag(xml, pos, "si") {
        if sc {
            out.push(String::new());
            pos = gt + 1;
            continue;
        }
        if let Some((close_lt, close_gt)) = find_matching_close_tag(xml, gt + 1, "si") {
            out.push(extract_xlsx_text_runs(&xml[gt + 1..close_lt]));
            pos = close_gt + 1;
        } else {
            break;
        }
    }
    out
}

fn classify_xlsx_format_code(num_fmt_id: u32, custom_fmts: &HashMap<u32, String>) -> XlsxStyleKind {
    if matches!(num_fmt_id, 9 | 10) {
        return XlsxStyleKind::Percent;
    }
    if matches!(num_fmt_id, 14..=22 | 45..=47) {
        return XlsxStyleKind::Date;
    }
    if let Some(code) = custom_fmts.get(&num_fmt_id) {
        // Strip quoted literal sections and [Bracketed] locale/color codes
        let mut bare = String::with_capacity(code.len());
        let mut in_q = false;
        let mut in_b = false;
        let mut esc = false;
        for ch in code.chars() {
            if esc {
                esc = false;
                continue;
            }
            if ch == '\\' {
                esc = true;
                continue;
            }
            if ch == '"' {
                in_q = !in_q;
                continue;
            }
            if !in_q && ch == '[' {
                in_b = true;
                continue;
            }
            if !in_q && ch == ']' {
                in_b = false;
                continue;
            }
            if !in_q && !in_b {
                bare.push(ch.to_ascii_lowercase());
            }
        }
        if bare.contains('%') {
            return XlsxStyleKind::Percent;
        }
        if bare.contains("yy") || (bare.contains("mm") && bare.contains("dd")) {
            return XlsxStyleKind::Date;
        }
    }
    XlsxStyleKind::General
}

fn parse_xlsx_styles(xml: &str) -> Vec<XlsxStyleKind> {
    let mut custom_fmts: HashMap<u32, String> = HashMap::new();
    let mut pos = 0usize;
    while let Some((lt, gt, _)) = find_next_open_tag(xml, pos, "numFmt") {
        let tag = &xml[lt + 1..gt];
        if let (Some(id_s), Some(code)) = (xml_attr(tag, "numFmtId"), xml_attr(tag, "formatCode")) {
            if let Ok(id) = id_s.parse::<u32>() {
                custom_fmts.insert(id, code);
            }
        }
        pos = gt + 1;
    }

    let mut styles = Vec::new();
    if let Some((_, xfs_gt, sc)) = find_next_open_tag(xml, 0, "cellXfs") {
        if !sc {
            if let Some((xfs_end, _)) = find_matching_close_tag(xml, xfs_gt + 1, "cellXfs") {
                let block = &xml[xfs_gt + 1..xfs_end];
                let mut xpos = 0usize;
                while let Some((lt, gt, xf_sc)) = find_next_open_tag(block, xpos, "xf") {
                    let tag = &block[lt + 1..gt];
                    let fmt_id = xml_attr(tag, "numFmtId")
                        .and_then(|v| v.parse::<u32>().ok())
                        .unwrap_or(0);
                    styles.push(classify_xlsx_format_code(fmt_id, &custom_fmts));
                    if xf_sc {
                        xpos = gt + 1;
                    } else if let Some((_, cgt)) = find_matching_close_tag(block, gt + 1, "xf") {
                        xpos = cgt + 1;
                    } else {
                        xpos = gt + 1;
                    }
                }
            }
        }
    }
    styles
}

fn format_xlsx_numeric(raw: &str, style: XlsxStyleKind, date1904: bool) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    match style {
        XlsxStyleKind::Percent => {
            if let Ok(rat) = ExactRat::parse_decimal(trimmed) {
                if let Ok(pct) = rat.mul(ExactRat::from_i128(100)) {
                    return format!("{}%", pct.to_decimal_string(4));
                }
            }
            trimmed.to_string()
        }
        XlsxStyleKind::Date => {
            if let Ok(serial_f) = trimmed.parse::<f64>() {
                let days = serial_f.floor() as i64;
                if (1..=120_000).contains(&days) {
                    let base = if date1904 {
                        NaiveDate::from_ymd_opt(1904, 1, 1)
                    } else {
                        NaiveDate::from_ymd_opt(1899, 12, 30)
                    };
                    if let Some(d0) = base {
                        if let Some(d) = d0.checked_add_signed(ChronoDuration::days(days)) {
                            return d.format("%Y-%m-%d").to_string();
                        }
                    }
                }
            }
            trimmed.to_string()
        }
        XlsxStyleKind::General => {
            // Clean classic Excel IEEE-754 noise (e.g. `0.15000000000000002` -> `0.15`) using exact rationals
            if let Some(dot) = trimmed.find('.') {
                let frac = &trimmed[dot + 1..];
                if frac.len() >= 10
                    && !trimmed.contains('e')
                    && !trimmed.contains('E')
                    && (frac.contains("00000") || frac.contains("99999"))
                {
                    if let Ok(rat) = ExactRat::parse_decimal(trimmed) {
                        if let Ok(rounded) = rat.round_dec(10) {
                            return rounded.to_decimal_string(10);
                        }
                    }
                }
            }
            trimmed.to_string()
        }
    }
}

fn normalize_ooxml_target(target: &str, base_dir: &str) -> String {
    let norm = target.replace('\\', "/");
    let stripped = norm.trim_start_matches('/');
    if norm.starts_with('/') || stripped.to_ascii_lowercase().starts_with(base_dir) {
        stripped.to_ascii_lowercase()
    } else {
        format!("{base_dir}{stripped}").to_ascii_lowercase()
    }
}

fn parse_xlsx_worksheet_rows(
    sheet_xml: &str,
    shared_strings: &[String],
    styles: &[XlsxStyleKind],
    date1904: bool,
) -> Vec<(usize, BTreeMap<usize, String>)> {
    let mut rows_out: Vec<(usize, BTreeMap<usize, String>)> = Vec::new();
    let scan_slice = if let Some((_, gt, sc)) = find_next_open_tag(sheet_xml, 0, "sheetData") {
        if sc {
            return rows_out;
        }
        if let Some((end_lt, _)) = find_matching_close_tag(sheet_xml, gt + 1, "sheetData") {
            &sheet_xml[gt + 1..end_lt]
        } else {
            &sheet_xml[gt + 1..]
        }
    } else {
        sheet_xml
    };

    let mut pos = 0usize;
    let mut next_row_num = 1usize;
    while let Some((lt, gt, sc)) = find_next_open_tag(scan_slice, pos, "row") {
        let rtag = &scan_slice[lt + 1..gt];
        let row_num = xml_attr(rtag, "r")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(next_row_num);
        next_row_num = row_num + 1;
        if sc {
            pos = gt + 1;
            continue;
        }
        let Some((close_lt, close_gt)) = find_matching_close_tag(scan_slice, gt + 1, "row") else {
            break;
        };
        let row_body = &scan_slice[gt + 1..close_lt];
        pos = close_gt + 1;

        let mut row_cells: BTreeMap<usize, String> = BTreeMap::new();
        let mut cpos = 0usize;
        let mut cur_col = 0usize;
        while let Some((clt, cgt, csc)) = find_next_open_tag(row_body, cpos, "c") {
            let ctag = &row_body[clt + 1..cgt];
            let col_idx = xml_attr(ctag, "r")
                .and_then(|r| xlsx_col_ref_to_index(&r))
                .unwrap_or(cur_col);
            cur_col = col_idx + 1;
            if csc {
                cpos = cgt + 1;
                continue;
            }
            let Some((c_close_lt, c_close_gt)) = find_matching_close_tag(row_body, cgt + 1, "c")
            else {
                break;
            };
            let cell_body = &row_body[cgt + 1..c_close_lt];
            cpos = c_close_gt + 1;

            let cell_type = xml_attr(ctag, "t").unwrap_or_default();
            let style_idx = xml_attr(ctag, "s")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0);
            let style = styles
                .get(style_idx)
                .copied()
                .unwrap_or(XlsxStyleKind::General);

            let extract_child = |tag: &str| -> Option<String> {
                let (_, vgt, vsc) = find_next_open_tag(cell_body, 0, tag)?;
                if vsc {
                    return Some(String::new());
                }
                let (vclose_lt, _) = find_matching_close_tag(cell_body, vgt + 1, tag)?;
                Some(unescape_xml_entities(&cell_body[vgt + 1..vclose_lt]))
            };

            let val = match cell_type.as_str() {
                "s" => extract_child("v")
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .and_then(|idx| shared_strings.get(idx))
                    .cloned()
                    .unwrap_or_default(),
                "inlineStr" => {
                    if let Some((_, is_gt, is_sc)) = find_next_open_tag(cell_body, 0, "is") {
                        if !is_sc {
                            if let Some((is_end, _)) =
                                find_matching_close_tag(cell_body, is_gt + 1, "is")
                            {
                                extract_xlsx_text_runs(&cell_body[is_gt + 1..is_end])
                            } else {
                                String::new()
                            }
                        } else {
                            String::new()
                        }
                    } else {
                        extract_xlsx_text_runs(cell_body)
                    }
                }
                "str" | "e" => extract_child("v").unwrap_or_default(),
                "b" => match extract_child("v").as_deref().map(str::trim) {
                    Some("1") => "TRUE".to_string(),
                    Some("0") => "FALSE".to_string(),
                    Some(other) => other.to_string(),
                    None => String::new(),
                },
                _ => {
                    if let Some(raw_v) = extract_child("v") {
                        if raw_v.trim().is_empty() {
                            extract_child("f")
                                .filter(|f| !f.trim().is_empty())
                                .map(|f| format!("={}", f.trim()))
                                .unwrap_or_default()
                        } else {
                            format_xlsx_numeric(&raw_v, style, date1904)
                        }
                    } else {
                        extract_child("f")
                            .filter(|f| !f.trim().is_empty())
                            .map(|f| format!("={}", f.trim()))
                            .unwrap_or_default()
                    }
                }
            };
            let trimmed = val.trim().to_string();
            if !trimmed.is_empty() {
                row_cells.insert(col_idx, trimmed);
            }
        }
        if !row_cells.is_empty() {
            rows_out.push((row_num, row_cells));
        }
    }
    rows_out
}

fn render_xlsx_sheet_markdown(
    sheet_name: &str,
    rows: &[(usize, BTreeMap<usize, String>)],
) -> String {
    let mut out = format!("# Sheet: {sheet_name}\n");
    if rows.is_empty() {
        return out;
    }

    // Split non-empty rows into contiguous blocks whenever a blank row gap occurs
    // OR when transitioning between single-cell narrative/title lines and multi-column tables.
    let mut idx = 0usize;
    let n = rows.len();
    while idx < n {
        if rows[idx].1.len() <= 1 {
            // Single-cell title, caption, or methodology note line
            for val in rows[idx].1.values() {
                out.push_str(val.trim());
                out.push('\n');
            }
            if idx + 1 < n && rows[idx + 1].0 > rows[idx].0 + 1 {
                out.push('\n');
            }
            idx += 1;
            continue;
        }

        // Collect contiguous multi-column table block (allowing at most 0 blank row gaps)
        let start = idx;
        let mut end = idx + 1;
        while end < n && rows[end].0 <= rows[end - 1].0 + 1 {
            // Stop table block if a single-cell row appears and is followed by a blank row or another single-cell row
            if rows[end].1.len() <= 1 {
                let next_is_multi =
                    end + 1 < n && rows[end + 1].0 == rows[end].0 + 1 && rows[end + 1].1.len() >= 2;
                if !next_is_multi {
                    break;
                }
            }
            end += 1;
        }

        let block = &rows[start..end];
        let multi_rows = block.iter().filter(|(_, m)| m.len() >= 2).count();
        if block.len() >= 2 && multi_rows >= 2 {
            let min_col = block
                .iter()
                .flat_map(|(_, m)| m.keys().copied())
                .min()
                .unwrap_or(0);
            let max_col = block
                .iter()
                .flat_map(|(_, m)| m.keys().copied())
                .max()
                .unwrap_or(min_col);
            let width = max_col - min_col + 1;
            let mut table_rows: Vec<Vec<String>> = Vec::with_capacity(block.len());
            for (_, cmap) in block {
                let mut rvec = vec![String::new(); width];
                for (&c, v) in cmap {
                    rvec[c - min_col] = v.clone();
                }
                table_rows.push(rvec);
            }
            out.push_str(&format_markdown_table(&table_rows));
            out.push_str("\n\n");
        } else {
            for (_, cmap) in block {
                let line = cmap
                    .values()
                    .map(|v| sanitize_md_cell(v))
                    .collect::<Vec<_>>()
                    .join(" | ");
                out.push_str(&line);
                out.push('\n');
            }
            out.push('\n');
        }
        idx = end;
    }
    out.trim_end().to_string()
}

/// Pure-Rust `.xlsx` OOXML spreadsheet extractor.
/// Emits each worksheet as a page (`\x0c`-delimited) with `# Sheet: <name>` and Markdown pipe tables
/// fed directly into `DocumentIndex`'s structured table indexer.
pub fn extract_xlsx_text(bytes: &[u8]) -> Result<String> {
    let entries = read_zip_entries(bytes).context("reading .xlsx ZIP container")?;
    let mut map: HashMap<String, &[u8]> = HashMap::with_capacity(entries.len());
    for (name, data) in &entries {
        let norm = name
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_ascii_lowercase();
        map.insert(norm, data.as_slice());
    }

    let shared_strings: Vec<String> = map
        .get("xl/sharedstrings.xml")
        .map(|b| parse_xlsx_shared_strings(&String::from_utf8_lossy(b)))
        .unwrap_or_default();

    let styles: Vec<XlsxStyleKind> = map
        .get("xl/styles.xml")
        .map(|b| parse_xlsx_styles(&String::from_utf8_lossy(b)))
        .unwrap_or_default();

    // Parse workbook relationships (rId -> xl/worksheets/sheetN.xml)
    let mut rels: HashMap<String, String> = HashMap::new();
    if let Some(rel_bytes) = map.get("xl/_rels/workbook.xml.rels") {
        let rel_xml = String::from_utf8_lossy(rel_bytes);
        let mut pos = 0usize;
        while let Some((lt, gt, _)) = find_next_open_tag(&rel_xml, pos, "Relationship") {
            let tag = &rel_xml[lt + 1..gt];
            if let (Some(id), Some(target)) = (xml_attr(tag, "Id"), xml_attr(tag, "Target")) {
                rels.insert(id, normalize_ooxml_target(&target, "xl/"));
            }
            pos = gt + 1;
        }
    }

    // Parse sheet order & names from xl/workbook.xml
    let mut date1904 = false;
    let mut sheets: Vec<(String, String)> = Vec::new();
    if let Some(wb_bytes) = map.get("xl/workbook.xml") {
        let wb_xml = String::from_utf8_lossy(wb_bytes);
        if let Some((lt, gt, _)) = find_next_open_tag(&wb_xml, 0, "workbookPr") {
            let tag = &wb_xml[lt + 1..gt];
            if matches!(
                xml_attr(tag, "date1904").as_deref(),
                Some("1" | "true" | "TRUE")
            ) {
                date1904 = true;
            }
        }
        let mut pos = 0usize;
        let mut fallback_idx = 1usize;
        while let Some((lt, gt, _)) = find_next_open_tag(&wb_xml, pos, "sheet") {
            let tag = &wb_xml[lt + 1..gt];
            let name = xml_attr(tag, "name").unwrap_or_else(|| format!("Sheet{fallback_idx}"));
            let target = xml_attr(tag, "r:id")
                .or_else(|| xml_attr(tag, "id"))
                .and_then(|rid| rels.get(&rid).cloned())
                .unwrap_or_else(|| format!("xl/worksheets/sheet{fallback_idx}.xml"));
            sheets.push((name, target));
            fallback_idx += 1;
            pos = gt + 1;
        }
    }

    // Fallback if workbook.xml didn't list sheets
    if sheets.is_empty() {
        let mut ws_paths: Vec<String> = map
            .keys()
            .filter(|k| k.starts_with("xl/worksheets/sheet") && k.ends_with(".xml"))
            .cloned()
            .collect();
        ws_paths.sort();
        for (i, p) in ws_paths.into_iter().enumerate() {
            sheets.push((format!("Sheet{}", i + 1), p));
        }
    }

    let mut pages = Vec::with_capacity(sheets.len());
    for (sheet_name, sheet_path) in sheets {
        let Some(sheet_bytes) = map.get(&sheet_path) else {
            continue;
        };
        let sheet_xml = String::from_utf8_lossy(sheet_bytes);
        let rows = parse_xlsx_worksheet_rows(&sheet_xml, &shared_strings, &styles, date1904);
        pages.push(render_xlsx_sheet_markdown(&sheet_name, &rows));
    }

    if pages.is_empty() {
        bail!("no worksheets found inside .xlsx archive");
    }
    Ok(pages.join("\x0c"))
}

// ---- 2. Pure-Rust DOCX Word Document Parser ----

fn extract_docx_paragraph(p_xml: &str) -> (Option<usize>, String) {
    let mut heading_level: Option<usize> = None;
    if let Some((lt, gt, _)) = find_next_open_tag(p_xml, 0, "w:pStyle") {
        let tag = &p_xml[lt + 1..gt];
        if let Some(val) = xml_attr(tag, "w:val").or_else(|| xml_attr(tag, "val")) {
            let low = val.to_ascii_lowercase();
            if low == "title" {
                heading_level = Some(1);
            } else if let Some(rest) = low.strip_prefix("heading") {
                if let Ok(lvl) = rest.trim().parse::<usize>() {
                    heading_level = Some(lvl.clamp(1, 6));
                }
            }
        }
    }

    let mut out = String::new();
    let bytes = p_xml.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        let Some(rel) = p_xml[i..].find('<') else {
            break;
        };
        let lt = i + rel;
        let Some(gt) = find_tag_end(p_xml, lt) else {
            break;
        };
        let tag = &p_xml[lt + 1..gt];
        let tag_name = tag
            .split(|c: char| c.is_ascii_whitespace() || c == '/')
            .next()
            .unwrap_or("");
        match tag_name {
            "w:t" | "w:delText" | "w:instrText" if tag_name == "w:t" => {
                let sc = gt > lt + 1 && bytes[gt - 1] == b'/';
                if !sc {
                    if let Some((clt, cgt)) = find_matching_close_tag(p_xml, gt + 1, "w:t") {
                        out.push_str(&unescape_xml_entities(&p_xml[gt + 1..clt]));
                        i = cgt + 1;
                        continue;
                    }
                }
            }
            "w:tab" => out.push('\t'),
            "w:br" | "w:cr" => out.push('\n'),
            _ => {}
        }
        i = gt + 1;
    }
    (heading_level, out.trim().to_string())
}

fn extract_docx_table_markdown(tbl_xml: &str) -> String {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut rpos = 0usize;
    while let Some((_, rgt, rsc)) = find_next_open_tag(tbl_xml, rpos, "w:tr") {
        if rsc {
            rpos = rgt + 1;
            continue;
        }
        let Some((r_end, r_cgt)) = find_matching_close_tag(tbl_xml, rgt + 1, "w:tr") else {
            break;
        };
        let row_xml = &tbl_xml[rgt + 1..r_end];
        rpos = r_cgt + 1;

        let mut cells: Vec<String> = Vec::new();
        let mut cpos = 0usize;
        while let Some((_, cgt, csc)) = find_next_open_tag(row_xml, cpos, "w:tc") {
            if csc {
                cells.push(String::new());
                cpos = cgt + 1;
                continue;
            }
            let Some((c_end, c_cgt)) = find_matching_close_tag(row_xml, cgt + 1, "w:tc") else {
                break;
            };
            let cell_xml = &row_xml[cgt + 1..c_end];
            cpos = c_cgt + 1;

            let mut paras: Vec<String> = Vec::new();
            let mut ppos = 0usize;
            while let Some((_, pgt, psc)) = find_next_open_tag(cell_xml, ppos, "w:p") {
                if psc {
                    ppos = pgt + 1;
                    continue;
                }
                let Some((p_end, p_cgt)) = find_matching_close_tag(cell_xml, pgt + 1, "w:p") else {
                    break;
                };
                let (_, ptxt) = extract_docx_paragraph(&cell_xml[pgt + 1..p_end]);
                if !ptxt.is_empty() {
                    paras.push(ptxt);
                }
                ppos = p_cgt + 1;
            }
            cells.push(paras.join("; "));
        }
        if !cells.is_empty() {
            rows.push(cells);
        }
    }
    format_markdown_table(&rows)
}

fn extract_docx_body_blocks(body_xml: &str, out: &mut Vec<String>) {
    let bytes = body_xml.as_bytes();
    let n = bytes.len();
    let mut pos = 0usize;
    while pos < n {
        let Some(rel) = body_xml[pos..].find('<') else {
            break;
        };
        let lt = pos + rel;
        let Some(gt) = find_tag_end(body_xml, lt) else {
            break;
        };
        let tag = &body_xml[lt + 1..gt];
        let sc = gt > lt + 1 && bytes[gt - 1] == b'/';
        let tag_name = tag
            .split(|c: char| c.is_ascii_whitespace() || c == '/')
            .next()
            .unwrap_or("");
        match tag_name {
            "w:tbl" if !sc => {
                if let Some((end_lt, end_gt)) = find_matching_close_tag(body_xml, gt + 1, "w:tbl") {
                    let md = extract_docx_table_markdown(&body_xml[gt + 1..end_lt]);
                    if !md.is_empty() {
                        out.push(format!("\n{md}\n"));
                    }
                    pos = end_gt + 1;
                    continue;
                }
            }
            "w:p" if !sc => {
                if let Some((end_lt, end_gt)) = find_matching_close_tag(body_xml, gt + 1, "w:p") {
                    let (hlvl, txt) = extract_docx_paragraph(&body_xml[gt + 1..end_lt]);
                    if !txt.is_empty() {
                        if let Some(lvl) = hlvl {
                            out.push(format!("{} {txt}", "#".repeat(lvl)));
                        } else {
                            out.push(txt);
                        }
                    }
                    pos = end_gt + 1;
                    continue;
                }
            }
            "w:sdtContent" if !sc => {
                if let Some((end_lt, end_gt)) =
                    find_matching_close_tag(body_xml, gt + 1, "w:sdtContent")
                {
                    extract_docx_body_blocks(&body_xml[gt + 1..end_lt], out);
                    pos = end_gt + 1;
                    continue;
                }
            }
            _ => {}
        }
        pos = gt + 1;
    }
}

/// Pure-Rust `.docx` OOXML Word document extractor.
/// Extracts headings, paragraphs, `<w:tbl>` tables (as Markdown pipe tables), and footnotes.
pub fn extract_docx_text(bytes: &[u8]) -> Result<String> {
    let entries = read_zip_entries(bytes).context("reading .docx ZIP container")?;
    let mut map: HashMap<String, &[u8]> = HashMap::with_capacity(entries.len());
    for (name, data) in &entries {
        let norm = name
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_ascii_lowercase();
        map.insert(norm, data.as_slice());
    }

    let doc_bytes = map
        .get("word/document.xml")
        .ok_or_else(|| anyhow!("missing word/document.xml inside .docx archive"))?;
    let doc_xml = String::from_utf8_lossy(doc_bytes);
    let body_slice = if let Some((_, bgt, sc)) = find_next_open_tag(&doc_xml, 0, "w:body") {
        if sc {
            ""
        } else if let Some((bend, _)) = find_matching_close_tag(&doc_xml, bgt + 1, "w:body") {
            &doc_xml[bgt + 1..bend]
        } else {
            &doc_xml[bgt + 1..]
        }
    } else {
        doc_xml.as_ref()
    };

    let mut blocks: Vec<String> = Vec::new();
    extract_docx_body_blocks(body_slice, &mut blocks);

    // Append non-empty footnotes if present
    if let Some(fn_bytes) = map.get("word/footnotes.xml") {
        let fn_xml = String::from_utf8_lossy(fn_bytes);
        let mut fn_blocks: Vec<String> = Vec::new();
        let mut pos = 0usize;
        while let Some((lt, gt, sc)) = find_next_open_tag(&fn_xml, pos, "w:footnote") {
            let tag = &fn_xml[lt + 1..gt];
            let ftype = xml_attr(tag, "w:type").unwrap_or_default();
            if sc {
                pos = gt + 1;
                continue;
            }
            let Some((end_lt, end_gt)) = find_matching_close_tag(&fn_xml, gt + 1, "w:footnote")
            else {
                break;
            };
            if ftype != "separator" && ftype != "continuationSeparator" {
                let mut inner = Vec::new();
                extract_docx_body_blocks(&fn_xml[gt + 1..end_lt], &mut inner);
                let joined = inner.join(" ");
                if !joined.trim().is_empty() {
                    let fid = xml_attr(tag, "w:id").unwrap_or_default();
                    if fid.is_empty() {
                        fn_blocks.push(joined);
                    } else {
                        fn_blocks.push(format!("[{fid}] {joined}"));
                    }
                }
            }
            pos = end_gt + 1;
        }
        if !fn_blocks.is_empty() {
            blocks.push("\n## Footnotes".to_string());
            blocks.extend(fn_blocks);
        }
    }

    Ok(blocks.join("\n"))
}

// ---- 3. Pure-Rust HTML / HTM Parser (tag/script/style stripping + HTML tables) ----

fn strip_html_tag_pair_ci(html: &str, tag: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let open = format!("<{tag}");
    let close = format!("</{tag}");
    let mut out = String::with_capacity(html.len());
    let mut cursor = 0usize;
    let bytes = lower.as_bytes();
    while let Some(rel) = lower[cursor..].find(&open) {
        let start = cursor + rel;
        let after = start + open.len();
        let nb = bytes.get(after).copied().unwrap_or(b'>');
        if nb != b'>' && nb != b'/' && !nb.is_ascii_whitespace() {
            out.push_str(&html[cursor..after]);
            cursor = after;
            continue;
        }
        out.push_str(&html[cursor..start]);
        if let Some(gt) = find_tag_end(html, start) {
            if gt > start + 1 && html.as_bytes()[gt - 1] == b'/' {
                cursor = gt + 1;
                continue;
            }
            if let Some(crel) = lower[gt + 1..].find(&close) {
                let clt = gt + 1 + crel;
                if let Some(cgt) = find_tag_end(html, clt) {
                    cursor = cgt + 1;
                    continue;
                }
            }
            cursor = html.len();
            break;
        } else {
            cursor = html.len();
            break;
        }
    }
    if cursor < html.len() {
        out.push_str(&html[cursor..]);
    }
    out
}

fn strip_html_comments(html: &str) -> String {
    if !html.contains("<!--") {
        return html.to_string();
    }
    let mut out = String::with_capacity(html.len());
    let mut cursor = 0usize;
    while let Some(rel) = html[cursor..].find("<!--") {
        let start = cursor + rel;
        out.push_str(&html[cursor..start]);
        if let Some(erel) = html[start + 4..].find("-->") {
            cursor = start + 4 + erel + 3;
        } else {
            cursor = html.len();
            break;
        }
    }
    if cursor < html.len() {
        out.push_str(&html[cursor..]);
    }
    out
}

fn strip_html_inline_tags(frag: &str) -> String {
    let mut out = String::with_capacity(frag.len());
    let mut i = 0usize;
    let bytes = frag.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if let Some(gt) = find_tag_end(frag, i) {
                let tname = frag[i + 1..gt]
                    .trim_start_matches('/')
                    .split(|c: char| c.is_ascii_whitespace() || c == '/')
                    .next()
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if matches!(tname.as_str(), "br" | "p" | "div" | "li") {
                    out.push(' ');
                }
                i = gt + 1;
                continue;
            }
        }
        let ch = frag[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    unescape_xml_entities(&out)
}

fn find_next_html_tag_ci(
    lower: &str,
    orig: &str,
    from: usize,
    tag_low: &str,
) -> Option<(usize, usize, bool)> {
    let bytes = lower.as_bytes();
    let needle = tag_low.as_bytes();
    let n = bytes.len();
    let m = needle.len();
    let mut i = from;
    while i + 1 + m < n {
        let rel = lower[i..].find('<')?;
        let lt = i + rel;
        let after = lt + 1;
        if after + m <= n && &bytes[after..after + m] == needle {
            let nb = bytes.get(after + m).copied().unwrap_or(b'>');
            if nb == b'>' || nb == b'/' || nb.is_ascii_whitespace() {
                if let Some(gt) = find_tag_end(orig, lt) {
                    let sc = gt > lt + 1 && orig.as_bytes()[gt - 1] == b'/';
                    return Some((lt, gt, sc));
                }
            }
        }
        i = lt + 1;
    }
    None
}

fn find_matching_html_close_ci(
    lower: &str,
    orig: &str,
    after_open: usize,
    tag_low: &str,
) -> Option<(usize, usize)> {
    let bytes = lower.as_bytes();
    let needle = tag_low.as_bytes();
    let n = bytes.len();
    let m = needle.len();
    let mut depth = 1usize;
    let mut i = after_open;
    while i < n {
        let rel = lower[i..].find('<')?;
        let lt = i + rel;
        let after = lt + 1;
        if after < n && bytes[after] == b'/' {
            let cname = after + 1;
            if cname + m <= n && &bytes[cname..cname + m] == needle {
                let nb = bytes.get(cname + m).copied().unwrap_or(b'>');
                if nb == b'>' || nb.is_ascii_whitespace() {
                    if let Some(gt) = find_tag_end(orig, lt) {
                        depth -= 1;
                        if depth == 0 {
                            return Some((lt, gt));
                        }
                        i = gt + 1;
                        continue;
                    }
                }
            }
        } else if after + m <= n && &bytes[after..after + m] == needle {
            let nb = bytes.get(after + m).copied().unwrap_or(b'>');
            if nb == b'>' || nb == b'/' || nb.is_ascii_whitespace() {
                if let Some(gt) = find_tag_end(orig, lt) {
                    let sc = gt > lt + 1 && orig.as_bytes()[gt - 1] == b'/';
                    if !sc {
                        depth += 1;
                    }
                    i = gt + 1;
                    continue;
                }
            }
        }
        i = lt + 1;
    }
    None
}

fn parse_html_table_to_markdown(table_html: &str) -> String {
    let low = table_html.to_ascii_lowercase();
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut rpos = 0usize;
    while let Some((_, rgt, rsc)) = find_next_html_tag_ci(&low, table_html, rpos, "tr") {
        if rsc {
            rpos = rgt + 1;
            continue;
        }
        let Some((r_end, r_cgt)) = find_matching_html_close_ci(&low, table_html, rgt + 1, "tr")
        else {
            break;
        };
        let row_orig = &table_html[rgt + 1..r_end];
        let row_low = &low[rgt + 1..r_end];
        rpos = r_cgt + 1;

        let mut cells: Vec<String> = Vec::new();
        let mut cpos = 0usize;
        while cpos < row_orig.len() {
            let next_th = find_next_html_tag_ci(row_low, row_orig, cpos, "th");
            let next_td = find_next_html_tag_ci(row_low, row_orig, cpos, "td");
            let chosen = match (next_th, next_td) {
                (Some(a), Some(b)) => {
                    if a.0 < b.0 {
                        Some(("th", a))
                    } else {
                        Some(("td", b))
                    }
                }
                (Some(a), None) => Some(("th", a)),
                (None, Some(b)) => Some(("td", b)),
                (None, None) => None,
            };
            let Some((cname, (_, cgt, csc))) = chosen else {
                break;
            };
            if csc {
                cells.push(String::new());
                cpos = cgt + 1;
                continue;
            }
            if let Some((c_end, c_cgt)) =
                find_matching_html_close_ci(row_low, row_orig, cgt + 1, cname)
            {
                cells.push(
                    strip_html_inline_tags(&row_orig[cgt + 1..c_end])
                        .trim()
                        .to_string(),
                );
                cpos = c_cgt + 1;
            } else {
                break;
            }
        }
        if !cells.is_empty() {
            rows.push(cells);
        }
    }
    format_markdown_table(&rows)
}

/// Pure-Rust HTML/HTM text & table extractor.
/// Strips `<script>`, `<style>`, `<noscript>`, `<svg>`, comments; preserves `<title>`,
/// `<meta name="description">`, headings, paragraphs, lists, and HTML `<table>` as Markdown tables.
pub fn extract_html_text(raw_html: &str) -> String {
    let mut header_lines: Vec<String> = Vec::new();
    let raw_low = raw_html.to_ascii_lowercase();
    if let Some((_, gt, sc)) = find_next_html_tag_ci(&raw_low, raw_html, 0, "title") {
        if !sc {
            if let Some((end_lt, _)) =
                find_matching_html_close_ci(&raw_low, raw_html, gt + 1, "title")
            {
                let title = strip_html_inline_tags(&raw_html[gt + 1..end_lt])
                    .trim()
                    .to_string();
                if !title.is_empty() {
                    header_lines.push(format!("# {title}"));
                }
            }
        }
    }
    // Extract meta description if present
    let mut mpos = 0usize;
    while let Some((lt, gt, _)) = find_next_html_tag_ci(&raw_low, raw_html, mpos, "meta") {
        let tag = &raw_html[lt + 1..gt];
        let is_desc = xml_attr(tag, "name").is_some_and(|v| v.eq_ignore_ascii_case("description"));
        if is_desc {
            if let Some(content) = xml_attr(tag, "content") {
                let c = content.trim();
                if !c.is_empty() {
                    header_lines.push(c.to_string());
                }
            }
            break;
        }
        mpos = gt + 1;
    }

    let s0 = strip_html_comments(raw_html);
    let s1 = strip_html_tag_pair_ci(&s0, "script");
    let s2 = strip_html_tag_pair_ci(&s1, "style");
    let s3 = strip_html_tag_pair_ci(&s2, "noscript");
    let s4 = strip_html_tag_pair_ci(&s3, "svg");
    let s5 = strip_html_tag_pair_ci(&s4, "head");

    let low = s5.to_ascii_lowercase();
    let bytes = s5.as_bytes();
    let n = bytes.len();
    let mut body = String::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if bytes[i] == b'<' {
            if let Some(gt) = find_tag_end(&s5, i) {
                let tag_raw = s5[i + 1..gt].trim();
                let is_close = tag_raw.starts_with('/');
                let tname = tag_raw
                    .trim_start_matches('/')
                    .split(|c: char| c.is_ascii_whitespace() || c == '/')
                    .next()
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let sc = gt > i + 1 && bytes[gt - 1] == b'/';

                if !is_close && !sc && tname == "table" {
                    if let Some((end_lt, end_gt)) =
                        find_matching_html_close_ci(&low, &s5, gt + 1, "table")
                    {
                        let md = parse_html_table_to_markdown(&s5[gt + 1..end_lt]);
                        if !md.is_empty() {
                            body.push_str("\n\n");
                            body.push_str(&md);
                            body.push_str("\n\n");
                        }
                        i = end_gt + 1;
                        continue;
                    }
                }

                if !is_close {
                    match tname.as_str() {
                        "h1" => body.push_str("\n\n# "),
                        "h2" => body.push_str("\n\n## "),
                        "h3" => body.push_str("\n\n### "),
                        "h4" => body.push_str("\n\n#### "),
                        "h5" => body.push_str("\n\n##### "),
                        "h6" => body.push_str("\n\n###### "),
                        "li" => body.push_str("\n- "),
                        "br" | "hr" => body.push('\n'),
                        "p" | "div" | "section" | "article" | "header" | "footer" | "nav"
                        | "blockquote" | "pre" | "tr" => body.push('\n'),
                        _ => {}
                    }
                } else if matches!(
                    tname.as_str(),
                    "h1" | "h2"
                        | "h3"
                        | "h4"
                        | "h5"
                        | "h6"
                        | "p"
                        | "div"
                        | "li"
                        | "section"
                        | "article"
                        | "header"
                        | "footer"
                        | "nav"
                        | "blockquote"
                        | "pre"
                        | "tr"
                ) {
                    body.push('\n');
                }
                i = gt + 1;
                continue;
            }
        }
        let ch = s5[i..].chars().next().unwrap();
        body.push(ch);
        i += ch.len_utf8();
    }

    let decoded = unescape_xml_entities(&body);
    let mut clean_lines: Vec<String> = Vec::new();
    for h in header_lines {
        clean_lines.push(h);
    }
    let mut prev_blank = false;
    for raw_ln in decoded.lines() {
        // Collapse internal horizontal whitespace except inside markdown pipe table lines
        let trimmed = raw_ln.trim();
        if trimmed.is_empty() {
            if !prev_blank && !clean_lines.is_empty() {
                clean_lines.push(String::new());
                prev_blank = true;
            }
            continue;
        }
        prev_blank = false;
        if trimmed.starts_with('|') && trimmed.ends_with('|') {
            clean_lines.push(trimmed.to_string());
        } else {
            let collapsed = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
            clean_lines.push(collapsed);
        }
    }
    clean_lines.join("\n").trim().to_string()
}

// ---- 4. Pure-Rust EML / RFC 2822 + MIME Parser ----

fn decode_quoted_printable(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len());
    let n = input.len();
    let mut i = 0usize;
    while i < n {
        if input[i] == b'=' {
            if i + 1 < n && input[i + 1] == b'\n' {
                i += 2;
                continue;
            }
            if i + 2 < n && input[i + 1] == b'\r' && input[i + 2] == b'\n' {
                i += 3;
                continue;
            }
            if i + 2 < n {
                if let (Some(hi), Some(lo)) = (hex_nibble(input[i + 1]), hex_nibble(input[i + 2])) {
                    out.push((hi << 4) | lo);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(input[i]);
        i += 1;
    }
    out
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn decode_base64_lenient(input: &[u8]) -> Vec<u8> {
    let cleaned: Vec<u8> = input
        .iter()
        .copied()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    base64::engine::general_purpose::STANDARD
        .decode(&cleaned)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(&cleaned))
        .unwrap_or_else(|_| input.to_vec())
}

fn decode_rfc2047_header(raw: &str) -> String {
    if !raw.contains("=?") {
        return raw.to_string();
    }
    let mut out = String::with_capacity(raw.len());
    let mut pos = 0usize;
    while let Some(rel) = raw[pos..].find("=?") {
        let start = pos + rel;
        out.push_str(&raw[pos..start]);
        let rest = &raw[start + 2..];
        let Some(q1) = rest.find('?') else {
            out.push_str(&raw[start..]);
            return out;
        };
        let after_cs = &rest[q1 + 1..];
        let Some(q2) = after_cs.find('?') else {
            out.push_str(&raw[start..]);
            return out;
        };
        let enc = &after_cs[..q2];
        let payload_rest = &after_cs[q2 + 1..];
        let Some(end_rel) = payload_rest.find("?=") else {
            out.push_str(&raw[start..]);
            return out;
        };
        let payload = &payload_rest[..end_rel];
        let decoded_bytes = if enc.eq_ignore_ascii_case("B") {
            decode_base64_lenient(payload.as_bytes())
        } else if enc.eq_ignore_ascii_case("Q") {
            let underscored = payload.replace('_', " ");
            decode_quoted_printable(underscored.as_bytes())
        } else {
            payload.as_bytes().to_vec()
        };
        out.push_str(&String::from_utf8_lossy(&decoded_bytes));
        pos = start + 2 + q1 + 1 + q2 + 1 + end_rel + 2;
        // Skip whitespace between adjacent RFC 2047 encoded words
        let ws_end = raw[pos..]
            .find(|c: char| !c.is_ascii_whitespace())
            .map(|r| pos + r)
            .unwrap_or(raw.len());
        if raw[ws_end..].starts_with("=?") {
            pos = ws_end;
        }
    }
    out.push_str(&raw[pos..]);
    out
}

fn split_mime_headers_and_body(raw: &[u8]) -> (HashMap<String, String>, &[u8]) {
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|p| (p, 4usize))
        .or_else(|| {
            raw.windows(2)
                .position(|w| w == b"\n\n")
                .map(|p| (p, 2usize))
        });

    let (hdr_bytes, body_bytes) = match sep {
        Some((p, slen)) => (&raw[..p], &raw[p + slen..]),
        None => (raw, &raw[raw.len()..]),
    };

    let hdr_str = normalize_newlines(&String::from_utf8_lossy(hdr_bytes));
    let mut unfolded: Vec<String> = Vec::new();
    for ln in hdr_str.lines() {
        if (ln.starts_with(' ') || ln.starts_with('\t')) && !unfolded.is_empty() {
            if let Some(last) = unfolded.last_mut() {
                last.push(' ');
                last.push_str(ln.trim());
            }
        } else if !ln.trim().is_empty() {
            unfolded.push(ln.to_string());
        }
    }

    let mut map: HashMap<String, String> = HashMap::new();
    for ln in unfolded {
        if let Some((k, v)) = ln.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            map.entry(key).or_insert(val);
        }
    }
    (map, body_bytes)
}

fn parse_mime_content_type(ct_header: &str) -> (String, Option<String>) {
    let mut parts = ct_header.split(';');
    let media = parts
        .next()
        .unwrap_or("text/plain")
        .trim()
        .to_ascii_lowercase();
    let mut boundary = None;
    for param in parts {
        let p = param.trim();
        if let Some((k, v)) = p.split_once('=') {
            if k.trim().eq_ignore_ascii_case("boundary") {
                let b = v.trim().trim_matches('"').trim_matches('\'').to_string();
                if !b.is_empty() {
                    boundary = Some(b);
                }
            }
        }
    }
    (media, boundary)
}

fn decode_mime_transfer(body: &[u8], cte: &str) -> Vec<u8> {
    let low = cte.trim().to_ascii_lowercase();
    if low == "base64" {
        decode_base64_lenient(body)
    } else if low == "quoted-printable" {
        decode_quoted_printable(body)
    } else {
        body.to_vec()
    }
}

fn extract_mime_body_recursive(
    headers: &HashMap<String, String>,
    body: &[u8],
    depth: usize,
) -> String {
    if depth > 8 {
        return String::new();
    }
    let ct_raw = headers
        .get("content-type")
        .map(String::as_str)
        .unwrap_or("text/plain");
    let (media, boundary) = parse_mime_content_type(ct_raw);
    let cte = headers
        .get("content-transfer-encoding")
        .map(String::as_str)
        .unwrap_or("");

    if media.starts_with("multipart/") {
        if let Some(bnd) = boundary {
            let marker = format!("--{bnd}");
            let marker_bytes = marker.as_bytes();
            let mut part_slices: Vec<&[u8]> = Vec::new();
            let mut pos = 0usize;
            while let Some(found) = find_bytes(body, marker_bytes, pos) {
                let after = found + marker_bytes.len();
                if body.get(after..after + 2) == Some(b"--") {
                    break;
                }
                let mut part_start = after;
                if body.get(part_start) == Some(&b'\r') {
                    part_start += 1;
                }
                if body.get(part_start) == Some(&b'\n') {
                    part_start += 1;
                }
                let next_bnd = find_bytes(body, marker_bytes, part_start).unwrap_or(body.len());
                let mut part_end = next_bnd;
                if part_end > part_start && body[part_end - 1] == b'\n' {
                    part_end -= 1;
                }
                if part_end > part_start && body[part_end - 1] == b'\r' {
                    part_end -= 1;
                }
                if part_end > part_start {
                    part_slices.push(&body[part_start..part_end]);
                }
                pos = next_bnd;
            }

            if media == "multipart/alternative" {
                let mut plain_text = String::new();
                let mut html_text = String::new();
                for slice in part_slices {
                    let (sh, sb) = split_mime_headers_and_body(slice);
                    let (sm, _) = parse_mime_content_type(
                        sh.get("content-type")
                            .map(String::as_str)
                            .unwrap_or("text/plain"),
                    );
                    let extracted = extract_mime_body_recursive(&sh, sb, depth + 1);
                    if extracted.trim().is_empty() {
                        continue;
                    }
                    if sm == "text/plain" && plain_text.is_empty() {
                        plain_text = extracted;
                    } else if sm == "text/html" && html_text.is_empty() {
                        html_text = extracted;
                    } else if plain_text.is_empty() {
                        plain_text = extracted;
                    }
                }
                if !plain_text.is_empty() {
                    return plain_text;
                }
                return html_text;
            }

            let mut collected: Vec<String> = Vec::new();
            for slice in part_slices {
                let (sh, sb) = split_mime_headers_and_body(slice);
                let extracted = extract_mime_body_recursive(&sh, sb, depth + 1);
                if !extracted.trim().is_empty() {
                    collected.push(extracted);
                }
            }
            return collected.join("\n\n");
        }
    }

    if media == "message/rfc822" {
        let decoded = decode_mime_transfer(body, cte);
        return extract_eml_text(&decoded).unwrap_or_default();
    }

    if media == "text/plain" || media.is_empty() {
        let decoded = decode_mime_transfer(body, cte);
        return normalize_newlines(&String::from_utf8_lossy(&decoded))
            .trim()
            .to_string();
    }

    if media == "text/html" {
        let decoded = decode_mime_transfer(body, cte);
        let html = String::from_utf8_lossy(&decoded);
        return extract_html_text(&html);
    }

    if media.starts_with("text/") {
        let decoded = decode_mime_transfer(body, cte);
        return normalize_newlines(&String::from_utf8_lossy(&decoded))
            .trim()
            .to_string();
    }

    // Skip binary image/application payloads cleanly (no base64 noise in the index!)
    String::new()
}

/// Pure-Rust `.eml` RFC 2822 + MIME email extractor.
/// Extracts decoded `Subject`/`From`/`To`/`Cc`/`Date` headers and decoded `text/plain` or `text/html` body.
pub fn extract_eml_text(bytes: &[u8]) -> Result<String> {
    let (headers, body) = split_mime_headers_and_body(bytes);
    let mut out = String::new();
    for (label, key) in [
        ("Subject", "subject"),
        ("From", "from"),
        ("To", "to"),
        ("Cc", "cc"),
        ("Date", "date"),
    ] {
        if let Some(val) = headers.get(key) {
            let dec = decode_rfc2047_header(val);
            if !dec.trim().is_empty() {
                out.push_str(label);
                out.push_str(": ");
                out.push_str(dec.trim());
                out.push('\n');
            }
        }
    }
    let body_text = extract_mime_body_recursive(&headers, body, 0);
    if !out.is_empty() && !body_text.is_empty() {
        out.push('\n');
    }
    out.push_str(&body_text);
    Ok(out.trim().to_string())
}

// ---- 5. Pure-Rust JSON / Slack Export Parser ----

fn parse_slack_users_map(bytes: &[u8]) -> Option<HashMap<String, String>> {
    let val: Value = serde_json::from_slice(bytes).ok()?;
    let arr = val.as_array()?;
    let mut map = HashMap::new();
    for item in arr {
        let obj = item.as_object()?;
        let id = obj.get("id").and_then(Value::as_str)?;
        let name = obj
            .get("real_name")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                obj.get("profile")
                    .and_then(Value::as_object)
                    .and_then(|p| p.get("real_name").or_else(|| p.get("display_name")))
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
            })
            .or_else(|| obj.get("name").and_then(Value::as_str))?;
        map.insert(id.to_string(), name.to_string());
    }
    (!map.is_empty()).then_some(map)
}

fn format_unix_ts_utc(ts_str: &str) -> String {
    let sec_part = ts_str.split('.').next().unwrap_or(ts_str).trim();
    if let Ok(secs) = sec_part.parse::<i64>() {
        if let Some(dt) = DateTime::from_timestamp(secs, 0) {
            return dt.format("%Y-%m-%d %H:%M:%S UTC").to_string();
        }
    }
    ts_str.to_string()
}

fn resolve_slack_markup(text: &str, users: Option<&HashMap<String, String>>) -> String {
    let mut out = String::with_capacity(text.len());
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].find('<') {
        let lt = pos + rel;
        out.push_str(&text[pos..lt]);
        if let Some(gt_rel) = text[lt + 1..].find('>') {
            let inner = &text[lt + 1..lt + 1 + gt_rel];
            if let Some(uid_raw) = inner.strip_prefix('@') {
                let uid = uid_raw.split('|').next().unwrap_or(uid_raw);
                if let Some(name) = users.and_then(|m| m.get(uid)) {
                    out.push('@');
                    out.push_str(name);
                } else if let Some((_, alias)) = uid_raw.split_once('|') {
                    out.push('@');
                    out.push_str(alias);
                } else {
                    out.push('@');
                    out.push_str(uid);
                }
            } else if let Some(ch_raw) = inner.strip_prefix('#') {
                if let Some((_, cname)) = ch_raw.split_once('|') {
                    out.push('#');
                    out.push_str(cname);
                } else {
                    out.push('#');
                    out.push_str(ch_raw);
                }
            } else if let Some((url, label)) = inner.split_once('|') {
                if url.starts_with("http://")
                    || url.starts_with("https://")
                    || url.starts_with("mailto:")
                {
                    out.push_str(label);
                    out.push_str(" (");
                    out.push_str(url);
                    out.push(')');
                } else {
                    out.push_str(label);
                }
            } else {
                out.push_str(inner);
            }
            pos = lt + 1 + gt_rel + 1;
            continue;
        }
        out.push('<');
        pos = lt + 1;
    }
    out.push_str(&text[pos..]);
    unescape_xml_entities(&out)
}

fn format_json_scalar(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        Value::Array(arr) => arr
            .iter()
            .map(format_json_scalar)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(", "),
        Value::Object(map) => map
            .iter()
            .filter_map(|(k, val)| {
                let sv = format_json_scalar(val);
                (!sv.is_empty()).then(|| format!("{k}: {sv}"))
            })
            .collect::<Vec<_>>()
            .join("; "),
    }
}

fn render_generic_json(val: &Value, indent: usize, out: &mut String) {
    let pad = "  ".repeat(indent);
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                match v {
                    Value::Null => {}
                    Value::Bool(_) | Value::Number(_) | Value::String(_) => {
                        let sv = format_json_scalar(v);
                        if !sv.is_empty() {
                            out.push_str(&format!("{pad}{k}: {sv}\n"));
                        }
                    }
                    Value::Array(arr) if arr.is_empty() => {}
                    Value::Array(arr)
                        if arr.iter().all(|x| {
                            matches!(x, Value::Bool(_) | Value::Number(_) | Value::String(_))
                        }) =>
                    {
                        out.push_str(&format!("{pad}{k}: {}\n", format_json_scalar(v)));
                    }
                    Value::Object(sub) if sub.is_empty() => {}
                    _ => {
                        out.push_str(&format!("{pad}{k}:\n"));
                        render_generic_json(v, indent + 1, out);
                    }
                }
            }
        }
        Value::Array(arr) => {
            for (idx, item) in arr.iter().enumerate() {
                match item {
                    Value::Bool(_) | Value::Number(_) | Value::String(_) => {
                        let sv = format_json_scalar(item);
                        if !sv.is_empty() {
                            out.push_str(&format!("{pad}- {sv}\n"));
                        }
                    }
                    Value::Object(_) => {
                        out.push_str(&format!("{pad}Record {}:\n", idx + 1));
                        render_generic_json(item, indent + 1, out);
                    }
                    _ => render_generic_json(item, indent + 1, out),
                }
            }
        }
        _ => {
            let sv = format_json_scalar(val);
            if !sv.is_empty() {
                out.push_str(&format!("{pad}{sv}\n"));
            }
        }
    }
}

/// Pure-Rust `.json` Slack export & structured record extractor.
/// Renders Slack message logs with resolved timestamps/authors, Slack `users.json` & `channels.json`
/// directories as Markdown tables, flat object arrays as Markdown tables, and nested JSON compactly.
pub fn extract_json_text(
    bytes: &[u8],
    channel_hint: Option<&str>,
    date_hint: Option<&str>,
    slack_users: Option<&HashMap<String, String>>,
) -> Result<String> {
    let val: Value = match serde_json::from_slice(bytes) {
        Ok(v) => v,
        Err(_) => return Ok(normalize_newlines(&String::from_utf8_lossy(bytes))),
    };

    if let Some(arr) = val.as_array() {
        // Case 1: Slack message export array
        let is_slack_messages = !arr.is_empty()
            && arr.iter().take(5).any(|item| {
                item.as_object().is_some_and(|o| {
                    o.get("type").and_then(Value::as_str) == Some("message")
                        || (o.contains_key("text") && o.contains_key("ts"))
                })
            });
        if is_slack_messages {
            let mut out = String::new();
            match (channel_hint, date_hint) {
                (Some(ch), Some(dt)) => out.push_str(&format!("# Slack Channel: #{ch} ({dt})\n")),
                (Some(ch), None) => out.push_str(&format!("# Slack Channel: #{ch}\n")),
                (None, Some(dt)) => out.push_str(&format!("# Slack Messages ({dt})\n")),
                (None, None) => out.push_str("# Slack Messages\n"),
            }
            for item in arr {
                let Some(obj) = item.as_object() else {
                    continue;
                };
                let ts = obj
                    .get("ts")
                    .and_then(Value::as_str)
                    .map(format_unix_ts_utc)
                    .unwrap_or_default();
                let uid = obj
                    .get("user")
                    .and_then(Value::as_str)
                    .or_else(|| obj.get("username").and_then(Value::as_str))
                    .or_else(|| obj.get("bot_id").and_then(Value::as_str))
                    .unwrap_or("unknown");
                let author = if let Some(real_name) = slack_users.and_then(|m| m.get(uid)) {
                    format!("{real_name} ({uid})")
                } else {
                    uid.to_string()
                };
                let thread_tag = match (
                    obj.get("thread_ts").and_then(Value::as_str),
                    obj.get("ts").and_then(Value::as_str),
                ) {
                    (Some(tts), Some(mts)) if tts != mts => " [thread reply]",
                    _ => "",
                };
                let raw_text = obj.get("text").and_then(Value::as_str).unwrap_or("");
                let resolved_text = resolve_slack_markup(raw_text, slack_users);
                if !resolved_text.trim().is_empty() {
                    if ts.is_empty() {
                        out.push_str(&format!("{author}{thread_tag}: {}\n", resolved_text.trim()));
                    } else {
                        out.push_str(&format!(
                            "[{ts}] {author}{thread_tag}: {}\n",
                            resolved_text.trim()
                        ));
                    }
                }
                if let Some(atts) = obj.get("attachments").and_then(Value::as_array) {
                    for att in atts {
                        if let Some(ao) = att.as_object() {
                            let title = ao.get("title").and_then(Value::as_str).unwrap_or("");
                            let atext = ao
                                .get("text")
                                .or_else(|| ao.get("fallback"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let combined = format!("{title} {atext}").trim().to_string();
                            if !combined.is_empty() {
                                out.push_str(&format!("  Attachment: {combined}\n"));
                            }
                        }
                    }
                }
            }
            return Ok(out.trim_end().to_string());
        }

        // Case 2: Slack users.json directory
        let is_slack_users = !arr.is_empty()
            && arr.iter().take(3).all(|item| {
                item.as_object().is_some_and(|o| {
                    o.contains_key("id")
                        && (o.contains_key("real_name") || o.contains_key("profile"))
                })
            });
        if is_slack_users {
            let mut rows = vec![vec![
                "User ID".to_string(),
                "Name".to_string(),
                "Title".to_string(),
                "Email".to_string(),
                "Timezone".to_string(),
            ]];
            for item in arr {
                let Some(o) = item.as_object() else {
                    continue;
                };
                let id = o
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let prof = o.get("profile").and_then(Value::as_object);
                let name = o
                    .get("real_name")
                    .and_then(Value::as_str)
                    .or_else(|| {
                        prof.and_then(|p| p.get("real_name"))
                            .and_then(Value::as_str)
                    })
                    .or_else(|| o.get("name").and_then(Value::as_str))
                    .unwrap_or("")
                    .to_string();
                let title = prof
                    .and_then(|p| p.get("title"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let email = prof
                    .and_then(|p| p.get("email"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let tz = o
                    .get("tz")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                rows.push(vec![id, name, title, email, tz]);
            }
            return Ok(format!(
                "# Slack Users Directory\n{}",
                format_markdown_table(&rows)
            ));
        }

        // Case 3: Slack channels.json directory
        let is_slack_channels = !arr.is_empty()
            && arr.iter().take(3).all(|item| {
                item.as_object().is_some_and(|o| {
                    o.contains_key("id")
                        && o.contains_key("name")
                        && (o.contains_key("purpose") || o.contains_key("topic"))
                })
            });
        if is_slack_channels {
            let mut rows = vec![vec![
                "Channel ID".to_string(),
                "Name".to_string(),
                "Purpose".to_string(),
                "Topic".to_string(),
                "Members".to_string(),
            ]];
            for item in arr {
                let Some(o) = item.as_object() else {
                    continue;
                };
                let id = o
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let name = o
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let purpose = o
                    .get("purpose")
                    .and_then(Value::as_object)
                    .and_then(|p| p.get("value"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let topic = o
                    .get("topic")
                    .and_then(Value::as_object)
                    .and_then(|t| t.get("value"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let members = o
                    .get("members")
                    .and_then(Value::as_array)
                    .map(|m| {
                        m.iter()
                            .filter_map(Value::as_str)
                            .map(|uid| {
                                slack_users
                                    .and_then(|u| u.get(uid))
                                    .map(|rn| format!("{rn} ({uid})"))
                                    .unwrap_or_else(|| uid.to_string())
                            })
                            .collect::<Vec<_>>()
                            .join(", ")
                    })
                    .unwrap_or_default();
                rows.push(vec![id, name, purpose, topic, members]);
            }
            return Ok(format!(
                "# Slack Channels Directory\n{}",
                format_markdown_table(&rows)
            ));
        }

        // Case 4: Generic flat array of objects (<= 12 columns) -> Markdown table
        if arr.len() >= 2 && arr.iter().all(Value::is_object) {
            let mut col_set: Vec<String> = Vec::new();
            let mut all_scalar = true;
            for item in arr {
                if let Some(o) = item.as_object() {
                    for (k, v) in o {
                        if v.is_object() || v.is_array() {
                            all_scalar = false;
                            break;
                        }
                        if !col_set.contains(k) {
                            col_set.push(k.clone());
                        }
                    }
                }
                if !all_scalar || col_set.len() > 12 {
                    break;
                }
            }
            if all_scalar && col_set.len() >= 2 && col_set.len() <= 12 {
                let mut rows = Vec::with_capacity(arr.len() + 1);
                rows.push(col_set.clone());
                for item in arr {
                    let o = item.as_object().unwrap();
                    rows.push(
                        col_set
                            .iter()
                            .map(|k| o.get(k).map(format_json_scalar).unwrap_or_default())
                            .collect(),
                    );
                }
                return Ok(format_markdown_table(&rows));
            }
        }
    }

    let mut out = String::new();
    render_generic_json(&val, 0, &mut out);
    Ok(out.trim_end().to_string())
}

// ---- 6. Pure-Rust ICS iCalendar Parser ----

fn unescape_ics_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n' | 'N') => out.push('\n'),
                Some(',') => out.push(','),
                Some(';') => out.push(';'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn format_ics_datetime(raw_val: &str, tzid: Option<&str>) -> String {
    let v = raw_val.trim();
    let formatted = if v.len() >= 15 && v.as_bytes()[8] == b'T' {
        let date = format!("{}-{}-{}", &v[0..4], &v[4..6], &v[6..8]);
        let time = format!("{}:{}", &v[9..11], &v[11..13]);
        if v.ends_with('Z') {
            format!("{date} {time} UTC")
        } else {
            format!("{date} {time}")
        }
    } else if v.len() == 8 && v.bytes().all(|b| b.is_ascii_digit()) {
        format!("{}-{}-{}", &v[0..4], &v[4..6], &v[6..8])
    } else {
        v.to_string()
    };
    if let Some(tz) = tzid {
        if !formatted.ends_with("UTC") {
            return format!("{formatted} ({tz})");
        }
    }
    formatted
}

fn extract_ics_param(params: &str, key: &str) -> Option<String> {
    for part in params.split(';') {
        if let Some((k, v)) = part.split_once('=') {
            if k.trim().eq_ignore_ascii_case(key) {
                return Some(v.trim().trim_matches('"').to_string());
            }
        }
    }
    None
}

fn format_ics_person(params: &str, val: &str) -> String {
    let email = val
        .trim()
        .strip_prefix("mailto:")
        .or_else(|| val.trim().strip_prefix("MAILTO:"))
        .unwrap_or(val.trim());
    if let Some(cn) = extract_ics_param(params, "CN") {
        if !email.is_empty() && !cn.eq_ignore_ascii_case(email) {
            return format!("{cn} <{email}>");
        }
        return cn;
    }
    email.to_string()
}

/// Pure-Rust `.ics` RFC 5545 iCalendar extractor.
/// Unfolds continuation lines and renders calendar metadata + each `VEVENT` cleanly.
pub fn extract_ics_text(raw_ics: &str) -> String {
    let norm = normalize_newlines(raw_ics);
    let mut unfolded: Vec<String> = Vec::new();
    for ln in norm.lines() {
        if (ln.starts_with(' ') || ln.starts_with('\t')) && !unfolded.is_empty() {
            if let Some(last) = unfolded.last_mut() {
                last.push_str(&ln[1..]);
            }
        } else {
            unfolded.push(ln.to_string());
        }
    }

    let mut cal_name = String::new();
    let mut cal_tz = String::new();
    let mut events: Vec<String> = Vec::new();
    let mut in_event = false;
    let mut summary = String::new();
    let mut dtstart = String::new();
    let mut dtend = String::new();
    let mut location = String::new();
    let mut description = String::new();
    let mut organizer = String::new();
    let mut rrule = String::new();
    let mut status = String::new();
    let mut attendees: Vec<String> = Vec::new();

    for ln in &unfolded {
        let trimmed = ln.trim();
        if trimmed.eq_ignore_ascii_case("BEGIN:VEVENT") {
            in_event = true;
            summary.clear();
            dtstart.clear();
            dtend.clear();
            location.clear();
            description.clear();
            organizer.clear();
            rrule.clear();
            status.clear();
            attendees.clear();
            continue;
        }
        if trimmed.eq_ignore_ascii_case("END:VEVENT") {
            in_event = false;
            let mut ev = String::new();
            if !summary.is_empty() {
                ev.push_str(&format!("## Event: {summary}\n"));
            } else {
                ev.push_str("## Event\n");
            }
            if !dtstart.is_empty() {
                ev.push_str(&format!("Start: {dtstart}\n"));
            }
            if !dtend.is_empty() {
                ev.push_str(&format!("End: {dtend}\n"));
            }
            if !location.is_empty() {
                ev.push_str(&format!("Location: {location}\n"));
            }
            if !organizer.is_empty() {
                ev.push_str(&format!("Organizer: {organizer}\n"));
            }
            if !attendees.is_empty() {
                ev.push_str(&format!("Attendees: {}\n", attendees.join(", ")));
            }
            if !rrule.is_empty() {
                ev.push_str(&format!("Recurrence: {rrule}\n"));
            }
            if !status.is_empty() {
                ev.push_str(&format!("Status: {status}\n"));
            }
            if !description.is_empty() {
                ev.push_str(&format!("Description: {description}\n"));
            }
            events.push(ev.trim_end().to_string());
            continue;
        }

        let Some((lhs, rhs)) = trimmed.split_once(':') else {
            continue;
        };
        let (prop_name, params) = lhs.split_once(';').unwrap_or((lhs, ""));
        let prop_up = prop_name.trim().to_ascii_uppercase();
        if !in_event {
            if prop_up == "X-WR-CALNAME" && cal_name.is_empty() {
                cal_name = unescape_ics_text(rhs.trim());
            } else if prop_up == "X-WR-TIMEZONE" && cal_tz.is_empty() {
                cal_tz = rhs.trim().to_string();
            }
            continue;
        }
        match prop_up.as_str() {
            "SUMMARY" => summary = unescape_ics_text(rhs.trim()),
            "DTSTART" => {
                let tz = extract_ics_param(params, "TZID");
                dtstart = format_ics_datetime(rhs, tz.as_deref());
            }
            "DTEND" => {
                let tz = extract_ics_param(params, "TZID");
                dtend = format_ics_datetime(rhs, tz.as_deref());
            }
            "LOCATION" => location = unescape_ics_text(rhs.trim()),
            "DESCRIPTION" => description = unescape_ics_text(rhs.trim()),
            "ORGANIZER" => organizer = format_ics_person(params, rhs),
            "ATTENDEE" => attendees.push(format_ics_person(params, rhs)),
            "RRULE" => rrule = rhs.trim().to_string(),
            "STATUS" => status = rhs.trim().to_string(),
            _ => {}
        }
    }

    if events.is_empty() {
        return unfolded.join("\n");
    }

    let mut out = String::new();
    if !cal_name.is_empty() {
        out.push_str(&format!("# Calendar: {cal_name}\n"));
        if !cal_tz.is_empty() {
            out.push_str(&format!("Timezone: {cal_tz}\n"));
        }
        out.push('\n');
    }
    out.push_str(&events.join("\n\n"));
    out
}

fn is_bare_iso_date_stem(stem: &str) -> bool {
    let b = stem.as_bytes();
    b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b[0..4].iter().all(u8::is_ascii_digit)
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[8..10].iter().all(u8::is_ascii_digit)
}

pub(crate) fn is_supported_doc_ext(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref(),
        Some(
            "txt"
                | "md"
                | "markdown"
                | "csv"
                | "tsv"
                | "pdf"
                | "xlsx"
                | "docx"
                | "eml"
                | "json"
                | "html"
                | "htm"
                | "ics"
        )
    )
}

fn walk_dir_sorted(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("reading directory {}", dir.display()))?
        .filter_map(|e| e.ok().map(|d| d.path()))
        .collect();
    entries.sort();
    for p in entries {
        if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
            if name.starts_with('.') || name == "__MACOSX" {
                continue;
            }
        }
        if p.is_dir() {
            walk_dir_sorted(&p, out)?;
        } else if p.is_file() && is_supported_doc_ext(&p) {
            out.push(p);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Component 1: Zero-Truncation Multi-Document & Table Indexer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Citation {
    pub doc_id: String,
    pub source_name: String,
    pub page: usize,
    pub section: String,
    pub line_start: usize,
    pub line_end: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub verbatim_quote: String,
}

impl Citation {
    pub fn format_tag(&self) -> String {
        if self.section.is_empty() {
            format!(
                "[{} | p.{} | L{}-{}]",
                self.doc_id, self.page, self.line_start, self.line_end
            )
        } else {
            format!(
                "[{} | p.{} | L{}-{} | {}]",
                self.doc_id, self.page, self.line_start, self.line_end, self.section
            )
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableLookupHit {
    pub table_id: String,
    pub doc_id: String,
    pub source_name: String,
    pub page: usize,
    pub section: String,
    pub row_index: usize,
    pub col_index: usize,
    pub row_label: String,
    pub col_header: String,
    pub raw_value: String,
    pub exact_unscaled: Option<String>,
    pub exact_scaled: Option<String>,
    pub unit_scale: String,
    pub unit_label: String,
    pub citation: Citation,
}

#[derive(Debug, Clone)]
pub struct ParsedTable {
    pub table_id: String,
    pub doc_id: String,
    pub source_name: String,
    pub page: usize,
    pub section: String,
    pub caption: String,
    pub table_format: String,
    pub unit_scale: ExactRat,
    pub unit_label: String,
    pub headers: Vec<String>,
    pub rows: Vec<Vec<String>>,
    pub numeric_rows: Vec<Vec<Option<ExactRat>>>,
    pub scaled_rows: Vec<Vec<Option<ExactRat>>>,
    pub line_start: usize,
    pub line_end: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub raw_lines: Vec<String>,
    pub row_line_numbers: Vec<usize>,
}

impl ParsedTable {
    fn row_citation(&self, row_idx: usize) -> Citation {
        let ln_no = self
            .row_line_numbers
            .get(row_idx)
            .copied()
            .unwrap_or_else(|| self.line_start + row_idx + usize::from(!self.headers.is_empty()));
        let quote = self
            .raw_lines
            .get(row_idx)
            .cloned()
            .unwrap_or_else(|| self.rows[row_idx].join(" | "));
        Citation {
            doc_id: self.doc_id.clone(),
            source_name: self.source_name.clone(),
            page: self.page,
            section: if self.section.is_empty() {
                self.caption.clone()
            } else {
                self.section.clone()
            },
            line_start: ln_no,
            line_end: ln_no,
            byte_start: self.byte_start,
            byte_end: self.byte_end,
            verbatim_quote: truncate_str(quote.trim(), 300),
        }
    }
}

fn parse_csv_line(line: &str, delim: char) -> Vec<String> {
    let mut cells = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if in_quotes {
            if c == '"' {
                if i + 1 < chars.len() && chars[i + 1] == '"' {
                    cur.push('"');
                    i += 2;
                    continue;
                }
                in_quotes = false;
            } else {
                cur.push(c);
            }
        } else if c == '"' && cur.trim().is_empty() {
            in_quotes = true;
        } else if c == delim {
            cells.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
        i += 1;
    }
    cells.push(cur.trim().to_string());
    cells
}

fn is_md_separator_line(line: &str) -> bool {
    let s = line.trim();
    if !s.contains('|') {
        return false;
    }
    let trimmed = s.trim_matches('|');
    let mut any = false;
    for cell in trimmed.split('|') {
        let c = cell.trim();
        if c.len() < 2 {
            return false;
        }
        let body = c.trim_start_matches(':').trim_end_matches(':');
        if body.len() < 2 || !body.bytes().all(|b| b == b'-') {
            return false;
        }
        any = true;
    }
    any
}

fn split_md_row(line: &str) -> Vec<String> {
    line.trim()
        .trim_matches('|')
        .split('|')
        .map(|c| c.trim().to_string())
        .collect()
}

fn split_aligned_cols(line: &str) -> Vec<String> {
    let s = line.trim();
    if s.is_empty() {
        return Vec::new();
    }
    let mut cols = Vec::new();
    let mut cur = String::new();
    let mut space_run = 0usize;
    for ch in s.chars() {
        if ch == ' ' || ch == '\t' {
            space_run += if ch == '\t' { 2 } else { 1 };
        } else {
            if space_run >= 2 {
                if !cur.is_empty() {
                    cols.push(std::mem::take(&mut cur));
                }
            } else if space_run == 1 && !cur.is_empty() {
                cur.push(' ');
            }
            space_run = 0;
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        cols.push(cur);
    }
    cols
}

#[allow(clippy::too_many_arguments)]
fn build_parsed_table(
    table_id: String,
    doc_id: &str,
    source_name: &str,
    page: usize,
    section: &str,
    caption: &str,
    table_format: &str,
    headers: Vec<String>,
    rows: Vec<Vec<String>>,
    line_start: usize,
    line_end: usize,
    byte_start: usize,
    byte_end: usize,
    raw_lines: Vec<String>,
    row_line_numbers: Vec<usize>,
) -> ParsedTable {
    let scale_hint = format!("{caption} {}", headers.join(" "));
    let (unit_scale, unit_label) = detect_unit_scale(&scale_hint);
    let col_scales: Vec<ExactRat> = headers
        .iter()
        .map(|h| {
            let (cs, _) = detect_unit_scale(h);
            if cs != ExactRat::ONE {
                cs
            } else {
                unit_scale
            }
        })
        .collect();

    let mut numeric_rows = Vec::with_capacity(rows.len());
    let mut scaled_rows = Vec::with_capacity(rows.len());
    for row in &rows {
        let mut n_row = Vec::with_capacity(row.len());
        let mut s_row = Vec::with_capacity(row.len());
        for (ci, cell) in row.iter().enumerate() {
            let eff_scale = col_scales.get(ci).copied().unwrap_or(unit_scale);
            if let Some((dv, sv, _, _, _)) = parse_exact_cell(cell, eff_scale) {
                n_row.push(Some(dv));
                s_row.push(Some(sv));
            } else {
                n_row.push(None);
                s_row.push(None);
            }
        }
        numeric_rows.push(n_row);
        scaled_rows.push(s_row);
    }

    ParsedTable {
        table_id,
        doc_id: doc_id.to_string(),
        source_name: source_name.to_string(),
        page,
        section: section.to_string(),
        caption: caption.to_string(),
        table_format: table_format.to_string(),
        unit_scale,
        unit_label: unit_label.to_string(),
        headers,
        rows,
        numeric_rows,
        scaled_rows,
        line_start,
        line_end,
        byte_start,
        byte_end,
        raw_lines,
        row_line_numbers,
    }
}

fn is_horizontal_divider_line(line: &str) -> bool {
    let s = line.trim();
    s.len() >= 3
        && (s.bytes().all(|b| b == b'-')
            || s.bytes().all(|b| b == b'=')
            || s.bytes().all(|b| b == b'_')
            || s.bytes().all(|b| b == b'*'))
}

fn is_currency_prefix_token(tok: &str) -> bool {
    matches!(
        tok,
        "$" | "[$]" | "US$" | "A$" | "C$" | "HK$" | "NZ$" | "S$" | "€" | "£" | "¥"
    )
}

fn is_placeholder_cell_token(tok: &str) -> bool {
    matches!(
        tok,
        "-" | "--" | "N/A" | "n/a" | "NA" | "NM" | "N/M" | "nil"
    )
}

fn is_bare_calendar_year_cell(tok: &str) -> bool {
    tok.len() == 4
        && tok.bytes().all(|b| b.is_ascii_digit())
        && (tok.starts_with("19") || tok.starts_with("20"))
}

fn is_strict_table_numeric_token(tok: &str) -> bool {
    if tok.is_empty() || tok.ends_with(',') || tok.starts_with(',') {
        return false;
    }
    // Reject trailing sentence period on plain integers like `2023.` unless decimal like `0.19`
    if tok.ends_with('.') {
        return false;
    }
    // Reject plain footnote brackets `[1]` or pure alphabetic tokens
    if tok.starts_with('[') && tok.ends_with(']') {
        return false;
    }
    parse_exact_cell(tok, ExactRat::ONE).is_some()
}

/// Parse a single PDF-extracted financial/numeric table row (no `|` pipes, optional `**` bolding)
/// into `(clean_label, data_cells, real_numeric_count)`.
/// Guards against prose paragraphs (>220 chars, bullets, URLs, multi-sentence labels, year-only headers).
fn parse_pdf_numeric_row(raw_line: &str) -> Option<(String, Vec<String>, usize)> {
    let trimmed = raw_line.trim();
    if trimmed.is_empty() || trimmed.len() > 220 || trimmed.contains('|') {
        return None;
    }
    if is_horizontal_divider_line(trimmed) {
        return None;
    }
    let norm = normalize_search_text(trimmed);
    let norm_trim = norm.trim();
    if norm_trim.is_empty()
        || norm_trim.starts_with("- ")
        || norm_trim.starts_with("* ")
        || norm_trim.starts_with('•')
        || norm_trim.starts_with('◦')
        || norm_trim.contains("http://")
        || norm_trim.contains("https://")
        || norm_trim.contains("](")
    {
        return None;
    }

    let toks: Vec<&str> = norm_trim.split_whitespace().collect();
    if toks.len() < 3 {
        return None;
    }

    let mut cells_rev: Vec<String> = Vec::new();
    let mut num_count = 0usize;
    let mut non_year_num_count = 0usize;
    let mut idx = toks.len();

    while idx > 0 {
        let t = toks[idx - 1];
        // Handle split percentage token `45 %`
        if t == "%" && idx >= 2 && is_strict_table_numeric_token(toks[idx - 2]) {
            let num_t = toks[idx - 2];
            cells_rev.push(format!("{num_t}%"));
            num_count += 1;
            non_year_num_count += 1;
            idx -= 2;
            continue;
        }
        if is_strict_table_numeric_token(t) {
            let is_bare_yr = is_bare_calendar_year_cell(t);
            if idx >= 2 && is_currency_prefix_token(toks[idx - 2]) {
                let cur = if toks[idx - 2] == "[$]" {
                    "$"
                } else {
                    toks[idx - 2]
                };
                cells_rev.push(format!("{cur}{t}"));
                num_count += 1;
                non_year_num_count += 1;
                idx -= 2;
            } else {
                cells_rev.push(t.to_string());
                num_count += 1;
                if !is_bare_yr {
                    non_year_num_count += 1;
                }
                idx -= 1;
            }
            continue;
        }
        if is_placeholder_cell_token(t) {
            cells_rev.push("-".to_string());
            idx -= 1;
            continue;
        }
        break;
    }

    // Must have >= 2 cells, >= 1 real numeric cell, and not ALL bare 4-digit calendar years
    if cells_rev.len() < 2 || num_count == 0 || non_year_num_count == 0 {
        return None;
    }
    // Must have a descriptive label prefix before the cells
    if idx == 0 {
        return None;
    }
    let label = toks[..idx].join(" ");
    let alpha_count = label.bytes().filter(u8::is_ascii_alphabetic).count();
    if alpha_count < 2
        || label.len() > 110
        || label.contains(". ")
        || label.contains("? ")
        || label.contains("! ")
    {
        return None;
    }

    cells_rev.reverse();
    Some((label, cells_rev, num_count))
}

fn is_month_prefix_line(s: &str) -> bool {
    let low = s.to_ascii_lowercase();
    let first = low.split_whitespace().next().unwrap_or("");
    matches!(
        first,
        "jan"
            | "jan."
            | "january"
            | "feb"
            | "feb."
            | "february"
            | "mar"
            | "mar."
            | "march"
            | "apr"
            | "apr."
            | "april"
            | "may"
            | "jun"
            | "jun."
            | "june"
            | "jul"
            | "jul."
            | "july"
            | "aug"
            | "aug."
            | "august"
            | "sep"
            | "sep."
            | "sept"
            | "sept."
            | "september"
            | "oct"
            | "oct."
            | "october"
            | "nov"
            | "nov."
            | "november"
            | "dec"
            | "dec."
            | "december"
    )
}

fn split_bold_or_aligned_header_cells(raw_line: &str) -> Vec<String> {
    let trimmed = raw_line.trim();
    // 1. Bold-group separated headers like `**June 30, 2023** **December 31, 2022**`
    if trimmed.contains("** **") || trimmed.contains("**  **") {
        let parts: Vec<String> = trimmed
            .split("**")
            .map(|p| normalize_search_text(p).trim().to_string())
            .filter(|p| !p.is_empty())
            .collect();
        if parts.len() >= 2 {
            return parts;
        }
    }
    // 2. Whitespace-aligned header cells
    let aligned = split_aligned_cols(&normalize_search_text(trimmed));
    if aligned.len() >= 2 {
        return aligned;
    }
    Vec::new()
}

/// Extract caption (including `(in thousands)` / statement title) and column headers from the
/// preceding 3–8 non-empty lines before a PDF-extracted financial table.
fn extract_pdf_table_headers_and_caption(
    lines: &[&str],
    used: &[bool],
    first_row_idx: usize,
    n_val_cols: usize,
    cur_section: &str,
) -> (Vec<String>, String) {
    // Collect up to 16 non-empty preceding lines (stopping at horizontal dividers or already-used lines)
    let mut prev_raw: Vec<&str> = Vec::new();
    let mut prev_norm: Vec<String> = Vec::new();
    let mut k = first_row_idx;
    let mut lines_walked = 0usize;
    while k > 0 && lines_walked < 40 && prev_raw.len() < 16 {
        k -= 1;
        lines_walked += 1;
        if used[k] {
            break;
        }
        let t = lines[k].trim();
        if t.is_empty() {
            continue;
        }
        if is_horizontal_divider_line(t) {
            break;
        }
        // Stop if we hit a long prose paragraph
        if t.len() > 160 {
            break;
        }
        prev_raw.push(t);
        prev_norm.push(normalize_search_text(t).trim().to_string());
    }
    prev_raw.reverse();
    prev_norm.reverse();

    // Strategy 1a: Nearest 1–3 non-empty lines splitting cleanly into `n_val_cols` segments
    // (e.g. `**June 30, 2023** **December 31, 2022**` directly above `**Assets**` or row 0)
    let mut col_headers: Option<Vec<String>> = None;
    for raw in prev_raw.iter().rev().take(3) {
        let segs = split_bold_or_aligned_header_cells(raw);
        if segs.len() == n_val_cols {
            col_headers = Some(segs);
            break;
        }
    }

    // Strategy 2: Stacked date/period header lines (e.g. `June 30,` / `2023` x N columns),
    // checked BEFORE higher spanning period headers like `Three Months Ended | Six Months Ended`
    if col_headers.is_none() && prev_norm.len() >= n_val_cols {
        let mut stacked: Vec<String> = Vec::new();
        let mut idx = 0usize;
        while idx < prev_norm.len() {
            let cur = prev_norm[idx].as_str();
            if is_month_prefix_line(cur) && cur.len() <= 24 {
                if idx + 1 < prev_norm.len()
                    && is_bare_calendar_year_cell(prev_norm[idx + 1].as_str())
                {
                    stacked.push(format!("{cur} {}", prev_norm[idx + 1]));
                    idx += 2;
                    continue;
                } else if cur.split_whitespace().any(is_bare_calendar_year_cell) {
                    stacked.push(cur.to_string());
                    idx += 1;
                    continue;
                }
            } else if is_bare_calendar_year_cell(cur) || is_fy_token(cur) || is_quarter_token(cur) {
                stacked.push(cur.to_string());
                idx += 1;
                continue;
            }
            idx += 1;
        }
        if stacked.len() == n_val_cols {
            col_headers = Some(stacked);
        } else if stacked.len() > n_val_cols {
            col_headers = Some(stacked[stacked.len() - n_val_cols..].to_vec());
        }
    }

    // Strategy 1b: Higher multi-column header lines (4–6 non-empty lines above row 0) if stacked dates didn't match
    if col_headers.is_none() {
        for raw in prev_raw.iter().rev().skip(3).take(3) {
            let segs = split_bold_or_aligned_header_cells(raw);
            if segs.len() == n_val_cols {
                col_headers = Some(segs);
                break;
            }
        }
    }

    let mut headers = Vec::with_capacity(n_val_cols + 1);
    headers.push("Metric".to_string());
    if let Some(ch) = col_headers {
        headers.extend(ch);
    } else {
        for c in 1..=n_val_cols {
            headers.push(format!("Col_{c}"));
        }
    }

    // Build caption prioritizing title/unit-scale lines from the preceding non-empty lines
    let mut cap_parts: Vec<String> = Vec::new();
    for norm in &prev_norm {
        if norm.is_empty()
            || is_bare_calendar_year_cell(norm)
            || (is_month_prefix_line(norm) && norm.len() <= 16)
        {
            continue;
        }
        if !cap_parts.contains(norm) {
            cap_parts.push(norm.clone());
        }
    }
    // Keep up to 8 title/unit lines (ensuring unit scale hints are never dropped)
    if cap_parts.len() > 8 {
        let mut kept: Vec<String> = cap_parts
            .iter()
            .filter(|s| detect_unit_scale(s).0 != ExactRat::ONE)
            .cloned()
            .collect();
        for s in &cap_parts {
            if kept.len() >= 8 {
                break;
            }
            if !kept.contains(s) {
                kept.push(s.clone());
            }
        }
        cap_parts = kept;
    }
    let caption = if cap_parts.is_empty() {
        cur_section.to_string()
    } else {
        truncate_str(&cap_parts.join(" | "), 320)
    };
    (headers, caption)
}

#[allow(clippy::too_many_arguments)]
fn extract_tables_from_page(
    doc_id: &str,
    source_name: &str,
    doc_type: &str,
    page: usize,
    page_text: &str,
    line_offset: usize,
    byte_offset: usize,
    table_counter_start: usize,
) -> Vec<ParsedTable> {
    let mut tables = Vec::new();
    let lines: Vec<&str> = page_text.split('\n').collect();
    if lines.is_empty() {
        return tables;
    }

    let mut line_byte_starts = Vec::with_capacity(lines.len());
    let mut pos = byte_offset;
    for ln in &lines {
        line_byte_starts.push(pos);
        pos += ln.len() + 1;
    }

    let mut t_idx = table_counter_start;

    // 1. Whole-page CSV / TSV
    if doc_type == "csv" || doc_type == "tsv" {
        let delim = if doc_type == "tsv" { '\t' } else { ',' };
        let parsed: Vec<(Vec<String>, &str)> = lines
            .iter()
            .filter(|ln| !ln.trim().is_empty())
            .map(|&ln| (parse_csv_line(ln, delim), ln))
            .collect();
        if parsed.len() >= 2 {
            let headers = parsed[0].0.clone();
            let rows: Vec<Vec<String>> = parsed[1..].iter().map(|(r, _)| r.clone()).collect();
            let raw_lines: Vec<String> =
                parsed[1..].iter().map(|(_, l)| (*l).to_string()).collect();
            let row_line_numbers: Vec<usize> = lines
                .iter()
                .enumerate()
                .filter(|(_, ln)| !ln.trim().is_empty())
                .skip(1)
                .map(|(li, _)| line_offset + li + 1)
                .collect();
            tables.push(build_parsed_table(
                format!("{doc_id}:p{page}:t{t_idx}"),
                doc_id,
                source_name,
                page,
                source_name,
                source_name,
                doc_type,
                headers,
                rows,
                line_offset + 1,
                line_offset + lines.len(),
                byte_offset,
                byte_offset + page_text.len(),
                raw_lines,
                row_line_numbers,
            ));
            return tables;
        }
    }

    let mut used = vec![false; lines.len()];
    let mut cur_section = String::new();

    // 2. Markdown pipe tables
    let mut i = 0usize;
    while i < lines.len() {
        let ln = lines[i];
        if is_heading_line(ln) {
            cur_section = ln.trim().trim_start_matches('#').trim().to_string();
        }
        if i + 1 < lines.len() && ln.contains('|') && is_md_separator_line(lines[i + 1]) {
            let headers = split_md_row(ln);
            let mut j = i + 2;
            let mut data_rows = Vec::new();
            let mut raw_data = Vec::new();
            while j < lines.len() && lines[j].contains('|') && !lines[j].trim().is_empty() {
                let mut cells = split_md_row(lines[j]);
                if cells.len() < headers.len() {
                    cells.resize(headers.len(), String::new());
                } else {
                    cells.truncate(headers.len());
                }
                data_rows.push(cells);
                raw_data.push(lines[j].to_string());
                j += 1;
            }
            if !data_rows.is_empty() {
                let cap_lines: Vec<&str> = (i.saturating_sub(3)..i)
                    .map(|k| lines[k].trim())
                    .filter(|s| !s.is_empty())
                    .collect();
                let caption = if cap_lines.is_empty() {
                    cur_section.clone()
                } else {
                    let start = cap_lines.len().saturating_sub(2);
                    cap_lines[start..].join(" | ")
                };
                let b_start = line_byte_starts[i];
                let b_end = line_byte_starts[j - 1] + lines[j - 1].len();
                let row_line_numbers: Vec<usize> =
                    ((i + 2)..j).map(|li| line_offset + li + 1).collect();
                tables.push(build_parsed_table(
                    format!("{doc_id}:p{page}:t{t_idx}"),
                    doc_id,
                    source_name,
                    page,
                    &cur_section,
                    &caption,
                    "markdown",
                    headers,
                    data_rows,
                    line_offset + i + 1,
                    line_offset + j,
                    b_start,
                    b_end,
                    raw_data,
                    row_line_numbers,
                ));
                t_idx += 1;
                for u in &mut used[i..j] {
                    *u = true;
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }

    // 3. Whitespace-aligned layout tables (`pdftotext -layout` / financial filings)
    cur_section.clear();
    let mut i = 0usize;
    while i < lines.len() {
        if used[i] {
            i += 1;
            continue;
        }
        let ln = lines[i];
        if is_heading_line(ln) {
            cur_section = ln.trim().trim_start_matches('#').trim().to_string();
        }
        if !ln.contains("  ") && !ln.contains('\t') {
            i += 1;
            continue;
        }
        let cols = split_aligned_cols(ln);
        if cols.len() >= 2 {
            let mut block_indices = vec![i];
            let mut block_cols = vec![cols];
            let mut j = i + 1;
            while j < lines.len() && !used[j] {
                if lines[j].trim().is_empty() {
                    break;
                }
                let nxt_cols = split_aligned_cols(lines[j]);
                if nxt_cols.len() >= 2 && nxt_cols.len().abs_diff(block_cols[0].len()) <= 2 {
                    block_indices.push(j);
                    block_cols.push(nxt_cols);
                    j += 1;
                } else {
                    break;
                }
            }
            if block_indices.len() >= 3 {
                let mut num_rows = 0usize;
                for rc in &block_cols[1..] {
                    if rc[1..]
                        .iter()
                        .any(|c| parse_exact_cell(c, ExactRat::ONE).is_some())
                    {
                        num_rows += 1;
                    }
                }
                if num_rows >= 2 {
                    let max_cols = block_cols.iter().map(Vec::len).max().unwrap_or(2);
                    let mut headers = if block_cols[0].len() + 1 == max_cols {
                        let mut h = Vec::with_capacity(max_cols);
                        h.push("Metric".to_string());
                        h.extend(block_cols[0].iter().cloned());
                        h
                    } else {
                        let mut h = block_cols[0].clone();
                        for k in h.len()..max_cols {
                            h.push(format!("Col_{k}"));
                        }
                        h
                    };
                    headers.truncate(max_cols);

                    let mut data_rows = Vec::with_capacity(block_indices.len() - 1);
                    let mut raw_data = Vec::with_capacity(block_indices.len() - 1);
                    for (&bi, rc) in block_indices[1..].iter().zip(block_cols[1..].iter()) {
                        let mut row = rc.clone();
                        row.resize(max_cols, String::new());
                        data_rows.push(row);
                        raw_data.push(lines[bi].to_string());
                    }
                    let cap_lines: Vec<&str> = (block_indices[0].saturating_sub(3)
                        ..block_indices[0])
                        .map(|k| lines[k].trim())
                        .filter(|s| !s.is_empty())
                        .collect();
                    let caption = if cap_lines.is_empty() {
                        cur_section.clone()
                    } else {
                        let start = cap_lines.len().saturating_sub(2);
                        cap_lines[start..].join(" | ")
                    };
                    let b_start = line_byte_starts[block_indices[0]];
                    let last_bi = *block_indices.last().unwrap();
                    let b_end = line_byte_starts[last_bi] + lines[last_bi].len();
                    let row_line_numbers: Vec<usize> = block_indices[1..]
                        .iter()
                        .map(|&bi| line_offset + bi + 1)
                        .collect();
                    tables.push(build_parsed_table(
                        format!("{doc_id}:p{page}:t{t_idx}"),
                        doc_id,
                        source_name,
                        page,
                        &cur_section,
                        &caption,
                        "aligned_text",
                        headers,
                        data_rows,
                        line_offset + block_indices[0] + 1,
                        line_offset + last_bi + 1,
                        b_start,
                        b_end,
                        raw_data,
                        row_line_numbers,
                    ));
                    t_idx += 1;
                    for &bi in &block_indices {
                        used[bi] = true;
                    }
                    i = j;
                    continue;
                }
            }
        }
        i += 1;
    }

    // 4. PDF-extracted blank-line financial / numeric tables (`\n\n` between rows, optional `**` bolding, no `|` pipes)
    cur_section.clear();
    let mut i = 0usize;
    while i < lines.len() {
        if used[i] {
            i += 1;
            continue;
        }
        let ln = lines[i];
        if is_heading_line(ln) {
            cur_section = normalize_search_text(ln)
                .trim()
                .trim_start_matches('#')
                .trim()
                .to_string();
        }
        let Some((first_label, first_cells, first_num_cnt)) = parse_pdf_numeric_row(ln) else {
            i += 1;
            continue;
        };
        // Start blocks on rows with >= 2 real numeric cells (or >= 2 total cells with >= 1 numeric cell)
        let expected_val_cols = first_cells.len();
        let mut block_rows: Vec<(usize, String, Vec<String>, usize)> =
            vec![(i, first_label, first_cells, first_num_cnt)];
        let mut j = i + 1;
        let mut pending_label_prefix: Option<String> = None;

        while j < lines.len() && !used[j] {
            // Skip at most 1 blank line between consecutive table rows
            let mut k = j;
            let mut blanks = 0usize;
            while k < lines.len() && !used[k] && lines[k].trim().is_empty() {
                blanks += 1;
                k += 1;
            }
            if blanks > 1 || k >= lines.len() || used[k] {
                break;
            }
            if is_horizontal_divider_line(lines[k]) {
                break;
            }

            if let Some((mut lbl, cells, ncnt)) = parse_pdf_numeric_row(lines[k]) {
                let compat = cells.len().abs_diff(expected_val_cols) <= 2
                    && (ncnt >= 2 || cells.len() == expected_val_cols);
                if compat {
                    if let Some(prefix) = pending_label_prefix.take() {
                        // Prepend wrapped label continuation (e.g. `Net (income) loss attributable to non-controlling` + `interests`)
                        let starts_lower =
                            lbl.bytes().next().is_some_and(|b| b.is_ascii_lowercase());
                        let prefix_continues = !prefix.ends_with(':')
                            && (prefix.ends_with(" and")
                                || prefix.ends_with(" of")
                                || prefix.ends_with(" to")
                                || prefix.ends_with(" for")
                                || prefix.ends_with(" on")
                                || prefix.ends_with(" in")
                                || prefix.ends_with('-')
                                || prefix.ends_with(','));
                        if starts_lower || prefix_continues {
                            lbl = format!("{prefix} {lbl}");
                        }
                    }
                    block_rows.push((k, lbl, cells, ncnt));
                    j = k + 1;
                    continue;
                } else {
                    break;
                }
            }

            // Allow a single short subheading / wrapped-label line inside the same financial table
            // (e.g. `Operating expenses:`, `**Equinix stockholders’ equity:**`, or a wrapped line item)
            let mid_trim = lines[k].trim();
            let mid_norm = normalize_search_text(mid_trim);
            let mid_clean = mid_norm.trim();
            if !mid_clean.is_empty()
                && mid_clean.len() <= 90
                && !mid_clean.contains('|')
                && !mid_clean.bytes().any(|b| b.is_ascii_digit())
            {
                // Peek ahead (skipping at most 1 blank line) for a compatible numeric row
                let mut m = k + 1;
                let mut m_blanks = 0usize;
                while m < lines.len() && !used[m] && lines[m].trim().is_empty() {
                    m_blanks += 1;
                    m += 1;
                }
                if m_blanks <= 1
                    && m < lines.len()
                    && !used[m]
                    && !is_horizontal_divider_line(lines[m])
                {
                    if let Some((_, nxt_cells, nxt_ncnt)) = parse_pdf_numeric_row(lines[m]) {
                        let compat = nxt_cells.len().abs_diff(expected_val_cols) <= 2
                            && (nxt_ncnt >= 2 || nxt_cells.len() == expected_val_cols);
                        if compat {
                            pending_label_prefix = Some(mid_clean.to_string());
                            j = m;
                            continue;
                        }
                    }
                }
            }
            break;
        }

        let multi_num_rows = block_rows.iter().filter(|(_, _, _, nc)| *nc >= 2).count();
        if multi_num_rows >= 3 {
            let max_val_cols = block_rows
                .iter()
                .map(|(_, _, c, _)| c.len())
                .max()
                .unwrap_or(2);
            let max_cols = max_val_cols + 1;
            let first_bi = block_rows[0].0;
            let last_bi = block_rows.last().unwrap().0;
            let (mut headers, caption) = extract_pdf_table_headers_and_caption(
                &lines,
                &used,
                first_bi,
                max_val_cols,
                &cur_section,
            );
            headers.truncate(max_cols);

            let mut data_rows = Vec::with_capacity(block_rows.len());
            let mut raw_data = Vec::with_capacity(block_rows.len());
            let mut row_line_numbers = Vec::with_capacity(block_rows.len());
            for (bi, lbl, cells, _) in &block_rows {
                let mut row = Vec::with_capacity(max_cols);
                row.push(lbl.clone());
                row.extend(cells.iter().cloned());
                row.resize(max_cols, String::new());
                data_rows.push(row);
                raw_data.push(lines[*bi].to_string());
                row_line_numbers.push(line_offset + *bi + 1);
            }

            let b_start = line_byte_starts[first_bi];
            let b_end = line_byte_starts[last_bi] + lines[last_bi].len();
            tables.push(build_parsed_table(
                format!("{doc_id}:p{page}:t{t_idx}"),
                doc_id,
                source_name,
                page,
                &cur_section,
                &caption,
                "pdf_numeric",
                headers,
                data_rows,
                line_offset + first_bi + 1,
                line_offset + last_bi + 1,
                b_start,
                b_end,
                raw_data,
                row_line_numbers,
            ));
            t_idx += 1;
            for (bi, _, _, _) in &block_rows {
                used[*bi] = true;
            }
            i = last_bi + 1;
            continue;
        }
        i += 1;
    }

    tables
}

#[derive(Debug, Clone)]
pub struct DocumentChunk {
    pub chunk_id: String,
    pub doc_id: String,
    pub source_name: String,
    pub doc_type: String,
    pub page: usize,
    pub section: String,
    pub line_start: usize,
    pub line_end: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub text: String,
    pub text_search_low: String,
    pub table_ids: Vec<String>,
    pub extracted_numbers: Vec<ExtractedNumeric>,
    pub extracted_identifiers: Vec<ExtractedIdentifier>,
    pub extracted_entities: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexedDocument {
    pub doc_id: String,
    pub source_name: String,
    pub doc_type: String,
    pub page_count: usize,
    pub line_count: usize,
    pub char_count: usize,
    pub byte_count: usize,
    pub sha256: String,
    pub pdf_backend: Option<String>,
    pub headings: Vec<String>,
    #[serde(default)]
    pub header_preview: String,
    pub chunk_count: usize,
    pub table_count: usize,
}

fn extract_document_header_preview(full_text: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(max_chars.min(320));
    let mut prev_space = true;
    for ch in full_text.chars() {
        let mapped = if ch.is_whitespace() { ' ' } else { ch };
        if mapped == ' ' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(mapped);
            prev_space = false;
        }
        if out.chars().count() >= max_chars {
            break;
        }
    }
    out.trim().to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZeroTruncationReport {
    pub docs_indexed: usize,
    pub docs_dropped: usize,
    pub total_chars: usize,
    pub total_bytes: usize,
    pub total_chunks: usize,
    pub total_tables: usize,
    pub all_docs_100pct_covered: bool,
}

fn split_text_into_pages(text: &str) -> Vec<(usize, String, usize)> {
    // Returns `(page_no, page_text, byte_offset_in_full_text)`
    if text.contains('\x0c') {
        let mut out = Vec::new();
        let mut offset = 0usize;
        let parts: Vec<&str> = text.split('\x0c').collect();
        for (idx, pg) in parts.iter().enumerate() {
            out.push((idx + 1, (*pg).to_string(), offset));
            offset += pg.len() + 1;
        }
        return out;
    }

    let lines: Vec<&str> = text.split('\n').collect();
    let mut markers: Vec<(usize, usize)> = Vec::new();
    for (li, ln) in lines.iter().enumerate() {
        if let Some(pno) = parse_page_marker(ln) {
            markers.push((li, pno));
        }
    }
    if markers.is_empty() {
        return vec![(1, text.to_string(), 0)];
    }

    let mut line_starts = Vec::with_capacity(lines.len());
    let mut off = 0usize;
    for ln in &lines {
        line_starts.push(off);
        off += ln.len() + 1;
    }

    let mut pages = Vec::new();
    if markers[0].0 > 0 {
        let prefix = lines[..markers[0].0].join("\n");
        if !prefix.is_empty() {
            pages.push((1, prefix, 0));
        }
    }
    for (idx, &(li, pno)) in markers.iter().enumerate() {
        let end_li = if idx + 1 < markers.len() {
            markers[idx + 1].0
        } else {
            lines.len()
        };
        let pg_txt = lines[li..end_li].join("\n");
        pages.push((pno, pg_txt, line_starts[li]));
    }
    pages
}

fn floor_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn ceil_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

/// Pure-Rust zero-truncation multi-document chunk, table, and inverted-index store.
pub struct DocumentIndex {
    pub chunk_chars: usize,
    pub chunk_overlap_chars: usize,
    pub documents: BTreeMap<String, IndexedDocument>,
    pub doc_chunk_indices: HashMap<String, Vec<usize>>,
    pub chunks: Vec<DocumentChunk>,
    pub tables: Vec<ParsedTable>,
    pub docs_dropped: usize,

    // Inverted indexes for O(postings) retrieval
    pub postings: HashMap<String, Vec<(usize, u32)>>,
    pub chunk_lengths: Vec<usize>,
    pub chunk_term_counts: Vec<HashMap<String, u32>>,
    pub id_to_chunks: HashMap<String, Vec<usize>>,
    pub entity_to_chunks: HashMap<String, Vec<usize>>,
    total_token_len: usize,
}

impl Default for DocumentIndex {
    fn default() -> Self {
        Self::new(1600, 240)
    }
}

impl DocumentIndex {
    pub fn new(chunk_chars: usize, chunk_overlap_chars: usize) -> Self {
        assert!(
            chunk_chars > chunk_overlap_chars,
            "chunk_chars must exceed overlap"
        );
        Self {
            chunk_chars,
            chunk_overlap_chars,
            documents: BTreeMap::new(),
            doc_chunk_indices: HashMap::new(),
            chunks: Vec::new(),
            tables: Vec::new(),
            docs_dropped: 0,
            postings: HashMap::new(),
            chunk_lengths: Vec::new(),
            chunk_term_counts: Vec::new(),
            id_to_chunks: HashMap::new(),
            entity_to_chunks: HashMap::new(),
            total_token_len: 0,
        }
    }

    pub fn avg_chunk_len(&self) -> f64 {
        if self.chunks.is_empty() {
            1.0
        } else {
            self.total_token_len as f64 / self.chunks.len() as f64
        }
    }

    /// Add one in-memory document with zero silent truncation.
    pub fn add_text_document(
        &mut self,
        doc_id_hint: &str,
        source_name: &str,
        doc_type_hint: Option<&str>,
        raw_text: &str,
        pdf_backend: Option<String>,
    ) -> IndexedDocument {
        let doc_type = doc_type_hint
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_else(|| infer_doc_type(source_name));
        let full_text = normalize_newlines(raw_text);
        let pages = split_text_into_pages(&full_text);

        // Ensure unique doc_id
        let mut doc_id = doc_id_hint.to_string();
        if self.documents.contains_key(&doc_id) {
            let mut suffix = 2usize;
            while self.documents.contains_key(&format!("{doc_id}_{suffix}")) {
                suffix += 1;
            }
            doc_id = format!("{doc_id}_{suffix}");
        }

        let mut hasher = Sha256::new();
        hasher.update(full_text.as_bytes());
        let sha256 = format!("{:x}", hasher.finalize());

        let mut doc_chunk_idx_list = Vec::new();
        let mut headings: Vec<String> = Vec::new();
        let mut heading_set: HashSet<String> = HashSet::new();
        let mut running_line_offset = 0usize;
        let mut last_section = String::new();
        let mut chunk_seq = 0usize;
        let mut table_seq = 1usize;
        let mut doc_table_count = 0usize;

        for (page_no, page_text, page_byte_offset) in &pages {
            let page_tables = extract_tables_from_page(
                &doc_id,
                source_name,
                &doc_type,
                *page_no,
                page_text,
                running_line_offset,
                *page_byte_offset,
                table_seq,
            );
            table_seq += page_tables.len();
            doc_table_count += page_tables.len();
            let page_table_ranges: Vec<(String, usize, usize)> = page_tables
                .iter()
                .map(|tb| (tb.table_id.clone(), tb.line_start, tb.line_end))
                .collect();
            self.tables.extend(page_tables);

            let page_lines: Vec<&str> = page_text.split('\n').collect();
            let mut page_line_starts = Vec::with_capacity(page_lines.len());
            let mut line_sections: Vec<String> = Vec::with_capacity(page_lines.len());
            let mut bpos = *page_byte_offset;
            for &ln in &page_lines {
                page_line_starts.push(bpos);
                if is_heading_line(ln) {
                    let h = ln.trim().trim_start_matches('#').trim().to_string();
                    if !h.is_empty() {
                        last_section = h.clone();
                        if headings.len() < 40 && heading_set.insert(h.clone()) {
                            headings.push(h);
                        }
                    }
                }
                line_sections.push(last_section.clone());
                bpos += ln.len() + 1;
            }

            let n_lines = page_lines.len();
            let mut start_li = 0usize;
            while start_li < n_lines {
                let sec = line_sections[start_li].clone();
                let mut cur_bytes = 0usize;
                let mut end_li = start_li;
                while end_li < n_lines {
                    let ln_len = page_lines[end_li].len() + usize::from(end_li > start_li);
                    if end_li > start_li && cur_bytes + ln_len > self.chunk_chars {
                        break;
                    }
                    cur_bytes += ln_len;
                    end_li += 1;
                }

                // Single ultra-long line > chunk_chars: split at UTF-8 char boundaries without dropping 1 byte
                if end_li == start_li + 1 && page_lines[start_li].len() > self.chunk_chars {
                    let long_ln = page_lines[start_li];
                    let line_abs_start = page_line_starts[start_li];
                    let step = self.chunk_chars - self.chunk_overlap_chars;
                    let mut sub_pos = 0usize;
                    while sub_pos < long_ln.len() {
                        let raw_end = (sub_pos + self.chunk_chars).min(long_ln.len());
                        let mut sub_end = floor_char_boundary(long_ln, raw_end);
                        if sub_end <= sub_pos {
                            sub_end = ceil_char_boundary(long_ln, sub_pos + 1);
                        }
                        let sub_txt = &long_ln[sub_pos..sub_end];
                        chunk_seq += 1;
                        let c_idx = self.register_chunk(
                            format!("{doc_id}:p{page_no}:c{chunk_seq}"),
                            &doc_id,
                            source_name,
                            &doc_type,
                            *page_no,
                            &sec,
                            running_line_offset + start_li + 1,
                            running_line_offset + start_li + 1,
                            line_abs_start + sub_pos,
                            line_abs_start + sub_end,
                            sub_txt.to_string(),
                            &page_table_ranges,
                        );
                        doc_chunk_idx_list.push(c_idx);
                        if sub_end >= long_ln.len() {
                            break;
                        }
                        let next_pos = floor_char_boundary(long_ln, sub_pos + step);
                        sub_pos = if next_pos > sub_pos {
                            next_pos
                        } else {
                            sub_end
                        };
                    }
                    start_li = end_li;
                    continue;
                }

                let seg_text = page_lines[start_li..end_li].join("\n");
                let b_start = page_line_starts[start_li];
                let b_end = page_line_starts[end_li - 1] + page_lines[end_li - 1].len();
                chunk_seq += 1;
                let c_idx = self.register_chunk(
                    format!("{doc_id}:p{page_no}:c{chunk_seq}"),
                    &doc_id,
                    source_name,
                    &doc_type,
                    *page_no,
                    &sec,
                    running_line_offset + start_li + 1,
                    running_line_offset + end_li,
                    b_start,
                    b_end,
                    seg_text,
                    &page_table_ranges,
                );
                doc_chunk_idx_list.push(c_idx);

                if end_li >= n_lines {
                    break;
                }

                // Overlap lines while guaranteeing strict forward progress
                let mut ov_bytes = 0usize;
                let mut next_start = end_li;
                while next_start > start_li + 1 && ov_bytes < self.chunk_overlap_chars {
                    next_start -= 1;
                    ov_bytes += page_lines[next_start].len() + 1;
                }
                start_li = if next_start > start_li {
                    next_start
                } else {
                    end_li
                };
            }

            running_line_offset += n_lines;
        }

        let header_preview = extract_document_header_preview(&full_text, 260);
        let indexed = IndexedDocument {
            doc_id: doc_id.clone(),
            source_name: source_name.to_string(),
            doc_type,
            page_count: pages.len(),
            line_count: running_line_offset,
            char_count: full_text.chars().count(),
            byte_count: full_text.len(),
            sha256,
            pdf_backend,
            headings,
            header_preview,
            chunk_count: doc_chunk_idx_list.len(),
            table_count: doc_table_count,
        };
        self.doc_chunk_indices
            .insert(doc_id.clone(), doc_chunk_idx_list);
        self.documents.insert(doc_id, indexed.clone());
        indexed
    }

    /// Ingest a file, directory, or `.zip` archive from disk.
    pub fn add_path(&mut self, path: &Path) -> Result<Vec<IndexedDocument>> {
        if !path.exists() {
            bail!("document path does not exist: {}", path.display());
        }
        if path.is_dir() {
            let mut files = Vec::new();
            walk_dir_sorted(path, &mut files)?;
            if files.is_empty() {
                bail!(
                    "no supported documents found in directory {}",
                    path.display()
                );
            }
            // Pre-load any Slack `users.json` directories so channel exports resolve user IDs to real names
            let mut slack_user_dirs: HashMap<PathBuf, HashMap<String, String>> = HashMap::new();
            for f in &files {
                if f.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case("users.json"))
                {
                    if let Ok(raw) = std::fs::read(f) {
                        if let Some(umap) = parse_slack_users_map(&raw) {
                            if let Some(dir) = f.parent() {
                                slack_user_dirs.insert(dir.to_path_buf(), umap);
                            }
                        }
                    }
                }
            }
            let mut docs = Vec::with_capacity(files.len());
            for f in files {
                let umap = f.parent().and_then(|p| {
                    slack_user_dirs
                        .get(p)
                        .or_else(|| p.parent().and_then(|gp| slack_user_dirs.get(gp)))
                });
                docs.extend(self.add_single_file(&f, umap)?);
            }
            return Ok(docs);
        }

        // Single-file Slack user lookup if adjacent/parent `users.json` exists
        let local_users = path.parent().and_then(|p| {
            let cand1 = p.join("users.json");
            let cand2 = p.parent().map(|gp| gp.join("users.json"));
            [Some(cand1), cand2]
                .into_iter()
                .flatten()
                .find(|c| c.is_file())
                .and_then(|c| std::fs::read(c).ok())
                .and_then(|b| parse_slack_users_map(&b))
        });
        self.add_single_file(path, local_users.as_ref())
    }

    fn add_single_file(
        &mut self,
        path: &Path,
        slack_users: Option<&HashMap<String, String>>,
    ) -> Result<Vec<IndexedDocument>> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();

        if ext == "zip" {
            let zip_bytes =
                std::fs::read(path).with_context(|| format!("reading ZIP {}", path.display()))?;
            let entries = read_zip_entries(&zip_bytes)?;
            let mut zip_users: Option<HashMap<String, String>> = None;
            for (name, data) in &entries {
                if Path::new(name)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case("users.json"))
                {
                    if let Some(umap) = parse_slack_users_map(data) {
                        zip_users = Some(umap);
                        break;
                    }
                }
            }
            let eff_users = zip_users.as_ref().or(slack_users);
            let mut docs = Vec::new();
            for (name, data) in entries {
                let entry_path = Path::new(&name);
                if !is_supported_doc_ext(entry_path) {
                    continue;
                }
                let e_ext = entry_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_lowercase())
                    .unwrap_or_default();
                let stem = entry_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&name);
                let parent_dir = entry_path
                    .parent()
                    .and_then(|p| p.file_name())
                    .and_then(|s| s.to_str());
                let (doc_id_hint, channel_hint, date_hint) =
                    if e_ext == "json" && is_bare_iso_date_stem(stem) {
                        if let Some(ch) = parent_dir {
                            (format!("{ch}_{stem}"), Some(ch), Some(stem))
                        } else {
                            (stem.to_string(), None, Some(stem))
                        }
                    } else {
                        (stem.to_string(), parent_dir, None)
                    };
                docs.push(self.add_extracted_bytes(
                    &e_ext,
                    &doc_id_hint,
                    &name,
                    &data,
                    None,
                    channel_hint,
                    date_hint,
                    eff_users,
                )?);
            }
            if docs.is_empty() {
                bail!(
                    "no supported documents inside ZIP archive {}",
                    path.display()
                );
            }
            return Ok(docs);
        }

        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("doc");
        let file_name = path.file_name().and_then(|s| s.to_str()).unwrap_or(stem);
        let parent_dir = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str());

        let (doc_id_hint, source_name, channel_hint, date_hint) =
            if ext == "json" && is_bare_iso_date_stem(stem) {
                if let Some(ch) = parent_dir {
                    (
                        format!("{ch}_{stem}"),
                        format!("{ch}/{file_name}"),
                        Some(ch),
                        Some(stem),
                    )
                } else {
                    (stem.to_string(), file_name.to_string(), None, Some(stem))
                }
            } else {
                (stem.to_string(), file_name.to_string(), parent_dir, None)
            };

        if ext == "pdf" {
            let (pages, backend) = extract_pdf_pages(path)?;
            let joined = pages.join("\x0c");
            return Ok(vec![self.add_text_document(
                &doc_id_hint,
                &source_name,
                Some("pdf"),
                &joined,
                Some(backend),
            )]);
        }

        let raw_bytes =
            std::fs::read(path).with_context(|| format!("reading document {}", path.display()))?;
        Ok(vec![self.add_extracted_bytes(
            &ext,
            &doc_id_hint,
            &source_name,
            &raw_bytes,
            Some(path),
            channel_hint,
            date_hint,
            slack_users,
        )?])
    }

    #[allow(clippy::too_many_arguments)]
    fn add_extracted_bytes(
        &mut self,
        ext: &str,
        doc_id_hint: &str,
        source_name: &str,
        data: &[u8],
        _disk_path: Option<&Path>,
        channel_hint: Option<&str>,
        date_hint: Option<&str>,
        slack_users: Option<&HashMap<String, String>>,
    ) -> Result<IndexedDocument> {
        match ext {
            "pdf" => {
                let pages = extract_pdf_pages_pure_rust(data);
                let joined = pages.join("\x0c");
                Ok(self.add_text_document(
                    doc_id_hint,
                    source_name,
                    Some("pdf"),
                    &joined,
                    Some("pure_rust_pdf".to_string()),
                ))
            }
            "xlsx" => {
                let text = extract_xlsx_text(data)
                    .with_context(|| format!("parsing XLSX spreadsheet {source_name}"))?;
                Ok(self.add_text_document(doc_id_hint, source_name, Some("xlsx"), &text, None))
            }
            "docx" => {
                let text = extract_docx_text(data)
                    .with_context(|| format!("parsing DOCX document {source_name}"))?;
                Ok(self.add_text_document(doc_id_hint, source_name, Some("docx"), &text, None))
            }
            "eml" => {
                let text = extract_eml_text(data)
                    .with_context(|| format!("parsing EML email {source_name}"))?;
                Ok(self.add_text_document(doc_id_hint, source_name, Some("eml"), &text, None))
            }
            "json" => {
                let text = extract_json_text(data, channel_hint, date_hint, slack_users)
                    .with_context(|| format!("parsing JSON document {source_name}"))?;
                Ok(self.add_text_document(doc_id_hint, source_name, Some("json"), &text, None))
            }
            "html" | "htm" => {
                let raw = String::from_utf8_lossy(data);
                let text = extract_html_text(&raw);
                Ok(self.add_text_document(doc_id_hint, source_name, Some("html"), &text, None))
            }
            "ics" => {
                let raw = String::from_utf8_lossy(data);
                let text = extract_ics_text(&raw);
                Ok(self.add_text_document(doc_id_hint, source_name, Some("ics"), &text, None))
            }
            _ => {
                let text = String::from_utf8_lossy(data);
                Ok(self.add_text_document(doc_id_hint, source_name, None, &text, None))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn register_chunk(
        &mut self,
        chunk_id: String,
        doc_id: &str,
        source_name: &str,
        doc_type: &str,
        page: usize,
        section: &str,
        line_start: usize,
        line_end: usize,
        byte_start: usize,
        byte_end: usize,
        text: String,
        page_table_ranges: &[(String, usize, usize)],
    ) -> usize {
        let seg_lines: Vec<&str> = text.split('\n').collect();
        let (sec_scale, _) = detect_unit_scale(section);
        let table_ids: Vec<String> = page_table_ranges
            .iter()
            .filter(|(_, ts, te)| !(*te < line_start || *ts > line_end))
            .map(|(tid, _, _)| tid.clone())
            .collect();

        let extracted_numbers = extract_numerics_from_lines(&seg_lines, line_start, sec_scale);
        let extracted_identifiers = extract_identifiers_from_lines(&seg_lines, line_start);
        let extracted_entities = extract_entities(&text);

        let c_idx = self.chunks.len();

        // Update inverted index
        let mut combined_for_tok = String::with_capacity(section.len() + 1 + text.len());
        if !section.is_empty() {
            combined_for_tok.push_str(section);
            combined_for_tok.push('\n');
        }
        combined_for_tok.push_str(&text);
        let toks = tokenize_bm25(&combined_for_tok);
        let tok_len = toks.len();
        let mut tf_map: HashMap<String, u32> = HashMap::new();
        for tok in toks {
            *tf_map.entry(tok).or_insert(0) += 1;
        }
        for (tok, &freq) in &tf_map {
            self.postings
                .entry(tok.clone())
                .or_default()
                .push((c_idx, freq));
        }
        self.chunk_lengths.push(tok_len);
        self.chunk_term_counts.push(tf_map);
        self.total_token_len += tok_len;

        for ident in &extracted_identifiers {
            let entry = self
                .id_to_chunks
                .entry(ident.raw.to_ascii_lowercase())
                .or_default();
            if entry.last() != Some(&c_idx) {
                entry.push(c_idx);
            }
        }
        for ent in &extracted_entities {
            let entry = self
                .entity_to_chunks
                .entry(ent.to_ascii_lowercase())
                .or_default();
            if entry.last() != Some(&c_idx) {
                entry.push(c_idx);
            }
        }

        let text_search_low = normalize_search_text(&text).to_ascii_lowercase();
        self.chunks.push(DocumentChunk {
            chunk_id,
            doc_id: doc_id.to_string(),
            source_name: source_name.to_string(),
            doc_type: doc_type.to_string(),
            page,
            section: section.to_string(),
            line_start,
            line_end,
            byte_start,
            byte_end,
            text,
            text_search_low,
            table_ids,
            extracted_numbers,
            extracted_identifiers,
            extracted_entities,
        });
        c_idx
    }

    /// Prove 100% byte/character coverage across every indexed document (zero silent truncation).
    pub fn verify_zero_truncation(&self) -> Result<ZeroTruncationReport> {
        if self.docs_dropped != 0 {
            bail!(
                "zero-truncation check failed: docs_dropped={}",
                self.docs_dropped
            );
        }
        for (doc_id, doc) in &self.documents {
            if doc.byte_count == 0 {
                continue;
            }
            let c_indices = self
                .doc_chunk_indices
                .get(doc_id)
                .ok_or_else(|| anyhow!("missing chunk index list for {doc_id}"))?;
            if c_indices.is_empty() {
                bail!(
                    "document {doc_id} has {} bytes but 0 chunks",
                    doc.byte_count
                );
            }
            let mut intervals: Vec<(usize, usize)> = c_indices
                .iter()
                .map(|&ci| (self.chunks[ci].byte_start, self.chunks[ci].byte_end))
                .collect();
            intervals.sort_unstable();
            let (cur_s, mut cur_e) = intervals[0];
            if cur_s > 0 {
                bail!("document {doc_id} truncated at start: first chunk starts at byte {cur_s}");
            }
            for &(s, e) in &intervals[1..] {
                if s > cur_e + 1 {
                    bail!(
                        "document {doc_id} uncovered byte gap [{cur_e}, {s}) in {} bytes",
                        doc.byte_count
                    );
                }
                if e > cur_e {
                    cur_e = e;
                }
            }
            if cur_e < doc.byte_count {
                bail!(
                    "document {doc_id} truncated at end: covered up to {cur_e} < {}",
                    doc.byte_count
                );
            }
        }
        Ok(ZeroTruncationReport {
            docs_indexed: self.documents.len(),
            docs_dropped: self.docs_dropped,
            total_chars: self.documents.values().map(|d| d.char_count).sum(),
            total_bytes: self.documents.values().map(|d| d.byte_count).sum(),
            total_chunks: self.chunks.len(),
            total_tables: self.tables.len(),
            all_docs_100pct_covered: true,
        })
    }
}

fn infer_doc_type(source_name: &str) -> String {
    let low = source_name.to_ascii_lowercase();
    if low.ends_with(".pdf") {
        "pdf".to_string()
    } else if low.ends_with(".csv") {
        "csv".to_string()
    } else if low.ends_with(".tsv") {
        "tsv".to_string()
    } else if low.ends_with(".md") || low.ends_with(".markdown") {
        "markdown".to_string()
    } else if low.ends_with(".xlsx") {
        "xlsx".to_string()
    } else if low.ends_with(".docx") {
        "docx".to_string()
    } else if low.ends_with(".eml") {
        "eml".to_string()
    } else if low.ends_with(".json") {
        "json".to_string()
    } else if low.ends_with(".html") || low.ends_with(".htm") {
        "html".to_string()
    } else if low.ends_with(".ics") {
        "ics".to_string()
    } else {
        "text".to_string()
    }
}

// ---------------------------------------------------------------------------
// Component 2: Hybrid BM25 + Exact-ID + Multi-Hop + Legal-Carveout Retriever
// ---------------------------------------------------------------------------

const CARVEOUT_CUES: &[&str] = &[
    "does not apply",
    "shall not apply",
    "not apply",
    "except",
    "exception",
    "exempt",
    "exemption",
    "carve-out",
    "carve out",
    "exclude",
    "excluded",
    "excluding",
    "derogate",
    "derogation",
    "unless",
    "notwithstanding",
    "subject to",
    "prohibited",
    "prohibition",
    "provided that",
    "third-country",
    "third country",
    "third countries",
    "public authority",
    "public authorities",
    "outside the scope",
];

const QUANT_CUES: &[&str] = &[
    "how many",
    "how much",
    "sum",
    "total",
    "average",
    "mean",
    "weighted",
    "cagr",
    "yoy",
    "year-over-year",
    "growth",
    "ratio",
    "proportion",
    "percent",
    "difference",
    "delta",
    "increase",
    "decrease",
    "margin",
    "revenue",
    "ebitda",
    "gdp",
    "headcount",
    "per employee",
    "calculate",
    "compute",
    "convert",
    "basis points",
    "bps",
];

const CROSSREF_PREFIXES: &[&str] = &[
    "see ",
    "refer to ",
    "pursuant to ",
    "detailed in ",
    "disclosed in ",
    "in accordance with ",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievedSpan {
    pub chunk_id: String,
    pub doc_id: String,
    pub page: usize,
    pub section: String,
    pub line_start: usize,
    pub line_end: usize,
    pub score: f64,
    pub bm25_score: f64,
    pub exact_score: f64,
    pub numeric_score: f64,
    pub hop: u8,
    pub match_reasons: Vec<String>,
    pub matched_terms: Vec<String>,
    pub verbatim_quote: String,
    pub citation: Citation,
    #[serde(skip)]
    pub chunk_idx: usize,
}

const QUANT_ARITHMETIC_PHRASES: &[&str] = &[
    "how much more",
    "how much less",
    "how much higher",
    "how much lower",
    "how much",
    "how many",
    "year-over-year",
    "quarter-over-quarter",
    "per employee",
    "per share",
    "per unit",
    "basis points",
    "trailing 12",
    "trailing twelve",
    "percentage change",
    "percent change",
];

const QUANT_ARITHMETIC_WORDS: &[&str] = &[
    "difference",
    "percentage",
    "percent",
    "ratio",
    "growth",
    "increase",
    "increased",
    "decrease",
    "decreased",
    "trailing",
    "ttm",
    "sum",
    "total",
    "rank",
    "ranking",
    "ranked",
    "proportion",
    "estimate",
    "estimated",
    "margin",
    "margins",
    "spread",
    "yoy",
    "qoq",
    "cagr",
    "average",
    "mean",
    "weighted",
    "bps",
    "calculate",
    "compute",
    "convert",
    "delta",
    "exceed",
    "exceeds",
    "exceeded",
];

const EXHAUSTIVE_LISTING_PHRASES: &[&str] = &[
    "which submissions",
    "which documents",
    "which organizations",
    "which organisations",
    "which companies",
    "which reports",
    "which papers",
    "which filings",
    "which entities",
    "which respondents",
    "list all",
    "identify all",
    "name all",
    "all submissions",
    "all documents",
    "all organizations",
    "all organisations",
    "explicitly mention",
    "mention by name",
    "by name",
    "how many submissions",
    "how many documents",
    "how many reports",
    "how many organizations",
    "how many organisations",
    "every document",
    "every submission",
    "across all documents",
    "across all submissions",
];

fn contains_ascii_word(haystack_low: &str, word: &str) -> bool {
    let hb = haystack_low.as_bytes();
    let wb = word.as_bytes();
    let wlen = wb.len();
    if wlen == 0 || wlen > hb.len() {
        return false;
    }
    let mut pos = 0usize;
    while let Some(rel) = haystack_low[pos..].find(word) {
        let start = pos + rel;
        let end = start + wlen;
        let left_ok = start == 0 || !hb[start - 1].is_ascii_alphanumeric();
        let right_ok = end == hb.len() || !hb[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        pos = start + 1;
    }
    false
}

/// Returns `true` when `question` asks for quantitative comparison, difference, ratio,
/// percentage change, trailing-12-month sum, estimate, margin, spread, or ranking where
/// exact Rust rational verification (`CALC`) prevents mental-arithmetic drift.
pub fn is_quantitative_query(question: &str) -> bool {
    let low = question.to_ascii_lowercase();
    if QUANT_ARITHMETIC_PHRASES.iter().any(|p| low.contains(p)) {
        return true;
    }
    QUANT_ARITHMETIC_WORDS
        .iter()
        .any(|w| contains_ascii_word(&low, w))
}

/// Returns `true` when `question` asks for an exhaustive cross-document listing or count
/// (e.g., "which submissions/documents/organizations mention X").
pub fn is_exhaustive_listing_query(question: &str) -> bool {
    let low = question.to_ascii_lowercase();
    EXHAUSTIVE_LISTING_PHRASES.iter().any(|p| low.contains(p))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocAnchorMatch {
    pub doc_id: String,
    pub source_name: String,
    pub hit_count: usize,
    pub snippets: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnchorScanEntry {
    pub anchor: String,
    pub anchor_kind: String, // "code" | "number" | "quoted" | "legal_ref" | "entity" | "tool_scan"
    pub total_docs_scanned: usize,
    pub matched_docs: Vec<DocAnchorMatch>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CorpusAnchorScanResult {
    pub total_docs_scanned: usize,
    pub is_exhaustive_query: bool,
    pub entries: Vec<AnchorScanEntry>,
}

/// Returns `true` if `tok` is a high-specificity alphanumeric code/section token matching
/// `[A-Za-z0-9]{2,}[-]?[0-9]+[A-Za-z]*` (or digits+letters like `133BXF`, `KST-904`, `ISO-27001`),
/// excluding generic fiscal/quarter boilerplate (`FY2023`, `Q1`, `2Q23`, `H1`).
fn is_scan_anchor_code(tok: &str) -> bool {
    let base = tok.split('(').next().unwrap_or(tok);
    let b = base.as_bytes();
    if b.len() < 3 || b.len() > 28 {
        return false;
    }
    if !b
        .iter()
        .all(|&c| c.is_ascii_alphanumeric() || c == b'-' || c == b'/')
    {
        return false;
    }
    let has_alpha = b.iter().any(u8::is_ascii_alphabetic);
    let has_digit = b.iter().any(u8::is_ascii_digit);
    if !(has_alpha && has_digit) {
        return false;
    }
    if is_fy_token(base) || is_quarter_token(base) {
        return false;
    }
    // Exclude compact quarter/half tags like `1Q23`, `2Q2023`, `4Q24`, `H1`, `H2`, `Q123`, `1H24`
    let low = base.to_ascii_lowercase();
    let lb = low.as_bytes();
    if lb.len() == 2 && (lb[0] == b'h' || lb[0] == b'q') && lb[1].is_ascii_digit() {
        return false;
    }
    if (lb.len() == 4 || lb.len() == 6)
        && matches!(lb[0], b'1'..=b'4')
        && (lb[1] == b'q' || lb[1] == b'h')
        && lb[2..].iter().all(u8::is_ascii_digit)
    {
        return false;
    }
    if (lb.len() == 4 || lb.len() == 6)
        && (lb[0] == b'q' || lb[0] == b'h')
        && matches!(lb[1], b'1'..=b'4')
        && lb[2..].iter().all(u8::is_ascii_digit)
    {
        return false;
    }
    // Exclude ordinals like `1st`, `2nd`, `3rd`, `4th`, `12th`, `2024s`
    if low.ends_with("st") || low.ends_with("nd") || low.ends_with("rd") || low.ends_with("th") {
        let prefix = &low[..low.len() - 2];
        if !prefix.is_empty() && prefix.bytes().all(|c| c.is_ascii_digit()) {
            return false;
        }
    }
    if low.ends_with('s') && low.len() == 5 && is_year_token(&low[..4]) {
        return false;
    }
    // Exclude plain numeric+unit suffixes like `5m`, `10k`, `3mw`, `24h`, `12mo` unless >= 4 chars with 2+ letters & 2+ digits or `-`
    let alpha_cnt = b.iter().filter(|c| c.is_ascii_alphabetic()).count();
    let digit_cnt = b.iter().filter(|c| c.is_ascii_digit()).count();
    let has_dash_or_slash = b.contains(&b'-') || b.contains(&b'/');
    if has_dash_or_slash {
        return true;
    }
    (digit_cnt >= 2 && alpha_cnt >= 2) || (digit_cnt >= 3 && alpha_cnt >= 1)
}

/// Extract currency, decimal, or percentage figure anchor from a single token
/// (e.g. `$886.96` -> `886.96`, `13.5%` -> `13.5%`, `1.2%` -> `1.2%`, `$2,000` -> `2,000`).
fn extract_numeric_anchor_token(raw_tok: &str) -> Option<String> {
    let mut s = raw_tok.trim_matches(|c: char| {
        matches!(
            c,
            ',' | ';' | ':' | '?' | '!' | '"' | '\'' | '`' | '(' | ')' | '[' | ']'
        )
    });
    s = s.trim_end_matches('.');
    if s.is_empty() || !s.bytes().any(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut had_currency = false;
    for cur in ["US$", "A$", "C$", "HK$", "NZ$", "S$", "$", "€", "£", "¥"] {
        if let Some(rest) = s.strip_prefix(cur) {
            had_currency = true;
            s = rest;
            break;
        }
    }
    let is_pct = s.ends_with('%');
    let body = if is_pct { &s[..s.len() - 1] } else { s };
    if body.is_empty() {
        return None;
    }
    // Strip optional trailing scale letter (`M`, `B`, `K`) only if currency was present
    let num_core = if had_currency && !is_pct && body.len() >= 2 {
        let last = body.as_bytes()[body.len() - 1];
        if matches!(last, b'M' | b'm' | b'B' | b'b' | b'K' | b'k' | b'T' | b't')
            && body.as_bytes()[body.len() - 2].is_ascii_digit()
        {
            &body[..body.len() - 1]
        } else {
            body
        }
    } else {
        body
    };
    if !num_core
        .bytes()
        .all(|b| b.is_ascii_digit() || b == b'.' || b == b',')
        || !num_core.bytes().any(|b| b.is_ascii_digit())
    {
        return None;
    }
    let dot_count = num_core.bytes().filter(|&b| b == b'.').count();
    if dot_count > 1 {
        return None;
    }
    let has_decimal = dot_count == 1
        && num_core
            .split_once('.')
            .is_some_and(|(a, b)| !a.is_empty() && !b.is_empty());
    let has_comma = num_core.contains(',');
    // Skip plain bare integers (including calendar years 1900..=2099) unless currency or percentage
    if !had_currency && !is_pct && !has_decimal && !has_comma {
        return None;
    }
    if !is_pct && !has_decimal && is_year_token(num_core) {
        return None;
    }
    if is_pct {
        Some(format!("{num_core}%"))
    } else {
        Some(num_core.to_string())
    }
}

/// Extract high-specificity query anchors for whole-corpus exact scanning:
/// quoted phrases, alphanumeric codes/sections (`133BXF`, `KST-904`), currency/decimal/percent
/// figures (`886.96`, `13.5%`, `1.2%`), legal refs, and capitalized proper-noun targets.
pub fn extract_corpus_scan_anchors(query: &str) -> Vec<(String, &'static str)> {
    let q_norm = normalize_search_text(query);
    let query = q_norm.as_str();
    let mut anchors: Vec<(String, &'static str)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    fn push_anchor(
        anchors: &mut Vec<(String, &'static str)>,
        seen: &mut HashSet<String>,
        val: String,
        kind: &'static str,
    ) {
        let trimmed = val.trim();
        if trimmed.len() < 2 {
            return;
        }
        let key = trimmed.to_ascii_lowercase();
        if seen.insert(key) {
            anchors.push((trimmed.to_string(), kind));
        }
    }

    // 1. Quoted phrases `"..."` or `'...'`
    for quote_ch in ['"', '\''] {
        let mut rest = query;
        while let Some(s) = rest.find(quote_ch) {
            let after = &rest[s + 1..];
            if let Some(e) = after.find(quote_ch) {
                let inner = after[..e].trim();
                if inner.len() >= 2 && inner.len() <= 80 {
                    push_anchor(&mut anchors, &mut seen, inner.to_string(), "quoted");
                }
                rest = &after[e + 1..];
            } else {
                break;
            }
        }
    }

    // 2. High-specificity alphanumeric codes / section IDs AND currency/decimal/percent numbers
    for raw_w in query.split_whitespace() {
        let clean = clean_edge_punct(raw_w);
        if is_scan_anchor_code(clean) {
            let base = clean.split('(').next().unwrap_or(clean);
            // If statutory `s133BXF` prefix (single 's'/'S' + digits + letters), also anchor bare `133BXF`
            let b = base.as_bytes();
            if b.len() >= 5
                && (b[0] == b's' || b[0] == b'S')
                && b[1].is_ascii_digit()
                && b[1..].iter().any(u8::is_ascii_alphabetic)
            {
                push_anchor(&mut anchors, &mut seen, base[1..].to_string(), "code");
            }
            push_anchor(&mut anchors, &mut seen, base.to_string(), "code");
            continue;
        }
        if let Some(num_anchor) = extract_numeric_anchor_token(raw_w) {
            push_anchor(&mut anchors, &mut seen, num_anchor, "number");
        }
    }

    // 3. Legal references (e.g. `Article 2(4)`, `§101`) — skip if a contained code anchor already covers it
    for ident in extract_identifiers_from_lines(&[query], 1) {
        if ident.kind == "legal_ref" {
            let low = ident.raw.to_ascii_lowercase();
            let covered_by_code = anchors
                .iter()
                .any(|(a, k)| *k == "code" && low.contains(&a.to_ascii_lowercase()));
            if !covered_by_code {
                push_anchor(&mut anchors, &mut seen, ident.raw, "legal_ref");
            }
        } else if ident.kind == "code" {
            push_anchor(&mut anchors, &mut seen, ident.raw, "code");
        }
    }

    // 4. Capitalized proper-noun targets (e.g. organizations, companies, projects, laws)
    for ent in extract_entities(query) {
        if ent.len() >= 3 {
            push_anchor(&mut anchors, &mut seen, ent, "entity");
        }
    }

    anchors.truncate(10);
    anchors
}

fn is_numeric_anchor_str(s: &str) -> bool {
    let core = s.strip_suffix('%').unwrap_or(s);
    !core.is_empty()
        && core.bytes().any(|b| b.is_ascii_digit())
        && core
            .bytes()
            .all(|b| b.is_ascii_digit() || b == b'.' || b == b',')
}

/// Count exact occurrences of `needle` inside `haystack` with optional numeric-boundary
/// enforcement so `"1.2"` never falsely matches `"21.25"` or `"1.25"`.
fn find_term_matches_in_line(
    line_low: &str,
    needle_low: &str,
    numeric_boundary: bool,
) -> Vec<usize> {
    let mut hits = Vec::new();
    if needle_low.is_empty() || needle_low.len() > line_low.len() {
        return hits;
    }
    let hb = line_low.as_bytes();
    let nlen = needle_low.len();
    let mut pos = 0usize;
    while let Some(rel) = line_low[pos..].find(needle_low) {
        let start = pos + rel;
        let end = start + nlen;
        let ok = if numeric_boundary {
            let left_ok = start == 0
                || !(hb[start - 1].is_ascii_digit()
                    || hb[start - 1] == b'.'
                    || hb[start - 1] == b',');
            let right_ok = end == hb.len()
                || !(hb[end].is_ascii_digit() || hb[end] == b'.' || hb[end] == b',');
            left_ok && right_ok
        } else {
            true
        };
        if ok {
            hits.push(start);
            pos = end;
        } else {
            pos = start + 1;
        }
    }
    hits
}

fn match_positions_for_scan_term(line_low: &str, term_low: &str) -> Vec<usize> {
    if term_low.is_empty() {
        return Vec::new();
    }
    if let Some(pct_num) = term_low.strip_suffix('%') {
        if is_numeric_anchor_str(pct_num) {
            let mut hits = find_term_matches_in_line(line_low, term_low, false);
            if hits.is_empty() {
                let spaced = format!("{pct_num} %");
                hits = find_term_matches_in_line(line_low, &spaced, false);
            }
            if hits.is_empty() {
                let word = format!("{pct_num} percent");
                hits = find_term_matches_in_line(line_low, &word, false);
            }
            // For decimal percentages like `13.5%`, also match boundary-checked `13.5` (e.g. table cell under `%` header)
            if hits.is_empty() && pct_num.contains('.') {
                hits = find_term_matches_in_line(line_low, pct_num, true);
            }
            return hits;
        }
    }
    if is_numeric_anchor_str(term_low) {
        let mut hits = find_term_matches_in_line(line_low, term_low, true);
        if hits.is_empty() && term_low.contains(',') {
            let no_comma = term_low.replace(',', "");
            hits = find_term_matches_in_line(line_low, &no_comma, true);
        }
        return hits;
    }
    find_term_matches_in_line(line_low, term_low, false)
}

fn extract_centered_line_snippet(line: &str, match_byte_pos: usize, max_chars: usize) -> String {
    let trimmed = line.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let half = max_chars / 2;
    let raw_start = match_byte_pos.saturating_sub(half);
    let start = floor_char_boundary(line, raw_start);
    let raw_end = (start + max_chars).min(line.len());
    let end = floor_char_boundary(line, raw_end);
    let slice = line[start..end].trim();
    let prefix = if start > 0 { "..." } else { "" };
    let suffix = if end < line.len() { "..." } else { "" };
    format!("{prefix}{slice}{suffix}")
}

/// Deterministic 100%-recall pure-Rust scan of EVERY document in `index` (zero dropped docs!)
/// for an exact literal, alphanumeric code, number, or phrase.
pub fn scan_corpus_for_term(
    index: &DocumentIndex,
    term: &str,
    anchor_kind: &str,
    max_snippets_per_doc: usize,
) -> AnchorScanEntry {
    let clean_term = term.trim();
    let term_low = normalize_search_text(clean_term).to_ascii_lowercase();
    let total_docs_scanned = index.documents.len();
    let mut matched_docs = Vec::new();

    if term_low.is_empty() {
        return AnchorScanEntry {
            anchor: clean_term.to_string(),
            anchor_kind: anchor_kind.to_string(),
            total_docs_scanned,
            matched_docs,
        };
    }

    for (doc_id, doc) in &index.documents {
        let Some(c_indices) = index.doc_chunk_indices.get(doc_id) else {
            continue;
        };
        let mut seen_lines: HashSet<(usize, usize)> = HashSet::new();
        let mut hit_count = 0usize;
        let mut snippets: Vec<String> = Vec::new();

        for &ci in c_indices {
            let ch = &index.chunks[ci];
            for (offset, (line, line_low)) in ch
                .text
                .split('\n')
                .zip(ch.text_search_low.split('\n'))
                .enumerate()
            {
                let line_no = ch.line_start + offset;
                if !seen_lines.insert((ch.page, line_no)) {
                    continue;
                }
                let positions = match_positions_for_scan_term(line_low, &term_low);
                if positions.is_empty() {
                    continue;
                }
                hit_count += positions.len();
                if snippets.len() < max_snippets_per_doc {
                    let approx_pos = if line_low.is_empty() {
                        0
                    } else {
                        (positions[0].saturating_mul(line.len())) / line_low.len().max(1)
                    };
                    let snip = extract_centered_line_snippet(line, approx_pos, 150);
                    snippets.push(format!(
                        "[{} | p.{} | L{}] \"{}\"",
                        ch.doc_id, ch.page, line_no, snip
                    ));
                }
            }
        }

        if hit_count > 0 {
            matched_docs.push(DocAnchorMatch {
                doc_id: doc.doc_id.clone(),
                source_name: doc.source_name.clone(),
                hit_count,
                snippets,
            });
        }
    }

    AnchorScanEntry {
        anchor: clean_term.to_string(),
        anchor_kind: anchor_kind.to_string(),
        total_docs_scanned,
        matched_docs,
    }
}

/// Automatically extract high-specificity query anchors and scan 100% of indexed documents
/// (zero dropped docs) to build an Exhaustive Document-Match Table.
pub fn corpus_anchor_scan(index: &DocumentIndex, query: &str) -> CorpusAnchorScanResult {
    let total_docs_scanned = index.documents.len();
    let is_exhaustive = is_exhaustive_listing_query(query);
    if total_docs_scanned == 0 {
        return CorpusAnchorScanResult {
            total_docs_scanned: 0,
            is_exhaustive_query: is_exhaustive,
            entries: Vec::new(),
        };
    }

    let extracted = extract_corpus_scan_anchors(query);
    let mut entries = Vec::new();
    let max_snips = if total_docs_scanned > 12 { 1 } else { 2 };

    for (anchor, kind) in extracted {
        let entry = scan_corpus_for_term(index, &anchor, kind, max_snips);
        let keep = match kind {
            "code" | "quoted" | "number" | "legal_ref" => {
                !entry.matched_docs.is_empty() || is_exhaustive
            }
            "entity" => {
                !entry.matched_docs.is_empty()
                    && (is_exhaustive
                        || entry.matched_docs.len() < total_docs_scanned
                        || total_docs_scanned <= 6)
            }
            _ => !entry.matched_docs.is_empty(),
        };
        if keep {
            entries.push(entry);
        }
    }

    CorpusAnchorScanResult {
        total_docs_scanned,
        is_exhaustive_query: is_exhaustive,
        entries,
    }
}

/// Format a single `AnchorScanEntry` or full `CorpusAnchorScanResult` into a compact,
/// strictly budget-bounded Exhaustive Document-Match Table that preserves 100% of
/// matching document filenames even when snippets must be trimmed.
pub fn format_anchor_scan_entry(entry: &AnchorScanEntry, max_chars: usize) -> String {
    let non_matching = entry
        .total_docs_scanned
        .saturating_sub(entry.matched_docs.len());
    let mut out = format!(
        "Anchor {:?} ({}) — matched {}/{} docs ({} docs had 0 matches):",
        entry.anchor,
        entry.anchor_kind,
        entry.matched_docs.len(),
        entry.total_docs_scanned,
        non_matching
    );
    if entry.matched_docs.is_empty() {
        return out;
    }

    // Reserve minimal compact budget for every remaining matched doc filename so 0 matching docs are dropped
    let total_m = entry.matched_docs.len();
    for (idx, dm) in entry.matched_docs.iter().enumerate() {
        let remaining_docs = total_m.saturating_sub(idx + 1);
        let reserve_for_rest = remaining_docs * 52;
        let compact_line = format!("\n  - {} (hits={})", dm.source_name, dm.hit_count);
        let full_line = if dm.snippets.is_empty() {
            compact_line.clone()
        } else {
            format!("{} | {}", compact_line, dm.snippets.join(" ; "))
        };
        if out.len() + full_line.len() + reserve_for_rest <= max_chars {
            out.push_str(&full_line);
        } else if out.len() + compact_line.len() <= max_chars {
            out.push_str(&compact_line);
        } else {
            // Even in extreme tiny budgets, emit terse doc_id so recall stays maximal
            let terse = format!("\n  - {} ({})", dm.doc_id, dm.hit_count);
            if out.len() + terse.len() <= max_chars {
                out.push_str(&terse);
            } else {
                break;
            }
        }
    }
    out
}

pub fn format_corpus_anchor_scan_table(scan: &CorpusAnchorScanResult, max_chars: usize) -> String {
    if scan.entries.is_empty() || max_chars < 120 {
        return String::new();
    }
    let mut out = format!(
        "=== EXHAUSTIVE WHOLE-CORPUS ANCHOR SCAN ({}/{} docs scanned, 0 dropped) ===",
        scan.total_docs_scanned, scan.total_docs_scanned
    );
    let n_entries = scan.entries.len().max(1);
    for (idx, entry) in scan.entries.iter().enumerate() {
        let rem_budget = max_chars.saturating_sub(out.len() + 2);
        if rem_budget < 80 {
            break;
        }
        let entries_left = n_entries - idx;
        let per_entry_cap = (rem_budget / entries_left).max(400).min(rem_budget);
        let block = format_anchor_scan_entry(entry, per_entry_cap);
        out.push('\n');
        out.push_str(&block);
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalResult {
    pub query: String,
    pub spans: Vec<RetrievedSpan>,
    pub table_hits: Vec<TableLookupHit>,
    pub carveout_spans: Vec<RetrievedSpan>,
    #[serde(default)]
    pub anchor_scan: CorpusAnchorScanResult,
    pub hop2_terms: Vec<String>,
    pub docs_covered: Vec<String>,
    pub total_docs_indexed: usize,
    pub total_chunks_searched: usize,
    pub elapsed_ms: f64,
}

/// Extract quoted phrases, rare codes, legal references, and footnotes from a query.
pub fn extract_query_exact_needles(query: &str) -> Vec<String> {
    let q_norm = normalize_search_text(query);
    let query = q_norm.as_str();
    let mut needles = Vec::new();
    let mut seen = HashSet::new();

    // Quoted phrases `"..."` or `'...'`
    for quote_ch in ['"', '\''] {
        let mut rest = query;
        while let Some(s) = rest.find(quote_ch) {
            let after = &rest[s + 1..];
            if let Some(e) = after.find(quote_ch) {
                let inner = after[..e].trim();
                if inner.len() >= 2 && inner.len() <= 80 && seen.insert(inner.to_ascii_lowercase())
                {
                    needles.push(inner.to_string());
                }
                rest = &after[e + 1..];
            } else {
                break;
            }
        }
    }

    let lines = [query];
    for ident in extract_identifiers_from_lines(&lines, 1) {
        if ident.kind != "period" && seen.insert(ident.raw.to_ascii_lowercase()) {
            needles.push(ident.raw);
        }
    }
    needles
}

fn extract_crossref_targets(text: &str) -> Vec<String> {
    let low = text.to_ascii_lowercase();
    let mut out = Vec::new();
    for &prefix in CROSSREF_PREFIXES {
        let mut from = 0usize;
        while let Some(rel) = low[from..].find(prefix) {
            let start = from + rel + prefix.len();
            if start < text.len() {
                let tail = &text[start..];
                let end = tail
                    .find(['\n', '.', ',', ';', ':', ')', ']'])
                    .unwrap_or(tail.len())
                    .min(48);
                let cand = tail[..end].trim();
                if cand.len() >= 3 && cand.bytes().next().is_some_and(|b| b.is_ascii_uppercase()) {
                    out.push(cand.to_string());
                }
            }
            from = start;
        }
    }
    out
}

fn extract_verbatim_snippet(
    chunk: &DocumentChunk,
    query_terms: &[String],
    exact_needles: &[String],
    max_chars: usize,
) -> String {
    let lines: Vec<&str> = chunk.text.split('\n').collect();
    if chunk.text.len() <= max_chars || lines.len() <= 4 {
        return chunk.text.trim().to_string();
    }
    let needles_low: Vec<String> = exact_needles
        .iter()
        .map(|s| normalize_search_text(s).to_ascii_lowercase())
        .collect();
    let norm_lines: Vec<&str> = chunk.text_search_low.split('\n').collect();
    let mut best_i = 0usize;
    let mut best_score = -1.0f64;
    for (i, &ln) in lines.iter().enumerate() {
        let low_owned;
        let low: &str = match norm_lines.get(i) {
            Some(&nl) => nl,
            None => {
                low_owned = normalize_search_text(ln).to_ascii_lowercase();
                &low_owned
            }
        };
        let mut sc = 0.0f64;
        for nd in &needles_low {
            if low.contains(nd.as_str()) {
                sc += 4.0;
            }
        }
        for t in query_terms {
            if low.contains(t.as_str()) {
                sc += 1.0;
            }
        }
        if sc > best_score {
            best_score = sc;
            best_i = i;
        }
    }
    let lo = best_i.saturating_sub(2);
    let hi = (best_i + 4).min(lines.len());
    let snip = lines[lo..hi].join("\n");
    let trimmed = snip.trim();
    if trimmed.chars().count() > max_chars {
        format!("{}...", truncate_str(trimmed, max_chars))
    } else {
        trimmed.to_string()
    }
}

pub struct HybridRetriever<'a> {
    pub index: &'a DocumentIndex,
    pub k1: f64,
    pub b: f64,
}

impl<'a> HybridRetriever<'a> {
    pub fn new(index: &'a DocumentIndex) -> Self {
        Self {
            index,
            k1: 1.5,
            b: 0.75,
        }
    }

    fn bm25_scores(&self, query_tokens: &[String]) -> HashMap<usize, f64> {
        let n_docs = self.index.chunks.len();
        if n_docs == 0 || query_tokens.is_empty() {
            return HashMap::new();
        }
        let avgdl = self.index.avg_chunk_len().max(1.0);
        let mut scores: HashMap<usize, f64> = HashMap::new();
        for tok in query_tokens {
            let Some(postings) = self.index.postings.get(tok) else {
                continue;
            };
            let df = postings.len() as f64;
            let idf = (1.0 + (n_docs as f64 - df + 0.5) / (df + 0.5)).ln();
            for &(c_idx, tf_u) in postings {
                let tf = tf_u as f64;
                let dl = self.index.chunk_lengths[c_idx] as f64;
                let denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl));
                *scores.entry(c_idx).or_insert(0.0) += idf * ((tf * (self.k1 + 1.0)) / denom);
            }
        }
        scores
    }

    fn exact_needle_scores(
        &self,
        query: &str,
        needles: &[String],
    ) -> (HashMap<usize, f64>, HashMap<usize, Vec<String>>) {
        let mut scores: HashMap<usize, f64> = HashMap::new();
        let mut reasons: HashMap<usize, Vec<String>> = HashMap::new();

        for nd in needles {
            let nd_low = normalize_search_text(nd).to_ascii_lowercase();
            let mut matched_for_nd: HashSet<usize> = HashSet::new();
            if let Some(hits) = self.index.id_to_chunks.get(&nd_low) {
                for &c_idx in hits {
                    if matched_for_nd.insert(c_idx) {
                        *scores.entry(c_idx).or_insert(0.0) += 12.0;
                        reasons
                            .entry(c_idx)
                            .or_default()
                            .push(format!("exact_id:{nd}"));
                    }
                }
            }
            // Always also scan normalized substring occurrences so prefixed/suffixed forms like `s133BXF`,
            // smart quotes (`stockholders’ equity`), or bold wrappers (`**Net income**`) never miss!
            for (c_idx, ch) in self.index.chunks.iter().enumerate() {
                if !matched_for_nd.contains(&c_idx) && ch.text_search_low.contains(&nd_low) {
                    matched_for_nd.insert(c_idx);
                    *scores.entry(c_idx).or_insert(0.0) += 10.0;
                    reasons
                        .entry(c_idx)
                        .or_default()
                        .push(format!("exact_phrase:{nd}"));
                }
            }
        }

        let q_entities = extract_entities(query);
        let n_chunks = self.index.chunks.len() as f64;
        for ent in q_entities {
            let ent_low = ent.to_ascii_lowercase();
            if let Some(hits) = self.index.entity_to_chunks.get(&ent_low) {
                let idf_w = (1.0 + n_chunks / (hits.len() as f64 + 1.0)).ln().max(1.0);
                for &c_idx in hits {
                    *scores.entry(c_idx).or_insert(0.0) += 2.5 * idf_w;
                    reasons
                        .entry(c_idx)
                        .or_default()
                        .push(format!("entity:{ent}"));
                }
            }
        }
        (scores, reasons)
    }

    pub fn search_tables(&self, query: &str, top_k: usize) -> Vec<TableLookupHit> {
        let q_toks: HashSet<String> = tokenize_keywords_unique(query).into_iter().collect();
        if q_toks.is_empty() || self.index.tables.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let q_low = normalize_search_text(query).to_ascii_lowercase();
        let mut scored: Vec<(f64, TableLookupHit)> = Vec::new();

        for tb in &self.index.tables {
            let cap_toks: HashSet<String> = tokenize_keywords_unique(&format!(
                "{} {} {}",
                tb.caption, tb.section, tb.source_name
            ))
            .into_iter()
            .collect();
            let cap_overlap = q_toks.intersection(&cap_toks).count() as f64;

            for (ci, hdr) in tb.headers.iter().enumerate() {
                let hdr_toks: HashSet<String> = tokenize_keywords_unique(hdr).into_iter().collect();
                let hdr_low = normalize_search_text(hdr.trim()).to_ascii_lowercase();
                let col_overlap = q_toks.intersection(&hdr_toks).count() as f64
                    + if !hdr_low.is_empty() && q_low.contains(&hdr_low) {
                        2.0
                    } else {
                        0.0
                    };
                for (ri, row) in tb.rows.iter().enumerate() {
                    if ci >= row.len() {
                        continue;
                    }
                    let row_label = row.first().map(|s| s.trim()).unwrap_or("");
                    let row_toks: HashSet<String> =
                        tokenize_keywords_unique(row_label).into_iter().collect();
                    let row_low = normalize_search_text(row_label).to_ascii_lowercase();
                    let row_overlap = q_toks.intersection(&row_toks).count() as f64
                        + if !row_low.is_empty() && q_low.contains(&row_low) {
                            2.0
                        } else {
                            0.0
                        };
                    if row_overlap == 0.0 && col_overlap == 0.0 {
                        continue;
                    }
                    let dv = tb
                        .numeric_rows
                        .get(ri)
                        .and_then(|r| r.get(ci))
                        .copied()
                        .flatten();
                    let sv = tb
                        .scaled_rows
                        .get(ri)
                        .and_then(|r| r.get(ci))
                        .copied()
                        .flatten();
                    if dv.is_none() && ci > 0 {
                        continue;
                    }
                    let mut score = row_overlap * 3.5
                        + col_overlap * 2.5
                        + cap_overlap * 1.2
                        + if dv.is_some() { 1.0 } else { 0.0 };
                    if row_overlap > 0.0 && col_overlap > 0.0 {
                        score += 4.0;
                    }
                    scored.push((
                        score,
                        TableLookupHit {
                            table_id: tb.table_id.clone(),
                            doc_id: tb.doc_id.clone(),
                            source_name: tb.source_name.clone(),
                            page: tb.page,
                            section: if tb.section.is_empty() {
                                tb.caption.clone()
                            } else {
                                tb.section.clone()
                            },
                            row_index: ri,
                            col_index: ci,
                            row_label: row_label.to_string(),
                            col_header: hdr.trim().to_string(),
                            raw_value: row[ci].trim().to_string(),
                            exact_unscaled: dv.map(|v| v.to_decimal_string(6)),
                            exact_scaled: sv.map(|v| v.to_decimal_string(6)),
                            unit_scale: tb.unit_scale.to_decimal_string(6),
                            unit_label: tb.unit_label.clone(),
                            citation: tb.row_citation(ri),
                        },
                    ));
                }
            }
        }

        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut deduped: Vec<TableLookupHit> = Vec::new();
        let mut seen = HashSet::new();
        for (_, hit) in scored {
            let key = (hit.table_id.clone(), hit.row_index, hit.col_index);
            if seen.insert(key) {
                deduped.push(hit);
            }
        }

        // Apply proportional per-document diversity floor across all documents with matching tables
        // so a single verbose filing never starves other filings' top matching financial tables.
        let mut doc_order: Vec<String> = Vec::new();
        let mut per_doc: HashMap<String, Vec<usize>> = HashMap::new();
        for (idx, hit) in deduped.iter().enumerate() {
            let entry = per_doc.entry(hit.doc_id.clone()).or_insert_with(|| {
                doc_order.push(hit.doc_id.clone());
                Vec::new()
            });
            entry.push(idx);
        }

        if doc_order.len() <= 1 {
            deduped.truncate(top_k);
            return deduped;
        }

        let n_hit_docs = doc_order.len();
        let table_min_per_doc = (top_k / n_hit_docs.max(1)).clamp(1, 6);
        let mut picked_indices: Vec<usize> = Vec::with_capacity(top_k.min(deduped.len()));
        let mut picked_set: HashSet<usize> = HashSet::new();

        // Phase 1: Round-robin top `table_min_per_doc` table hits per matching document
        for round in 0..table_min_per_doc {
            for did in &doc_order {
                if let Some(&idx) = per_doc.get(did).and_then(|v| v.get(round)) {
                    if picked_set.insert(idx) {
                        picked_indices.push(idx);
                        if picked_indices.len() >= top_k {
                            break;
                        }
                    }
                }
            }
            if picked_indices.len() >= top_k {
                break;
            }
        }

        // Phase 2: Fill remaining slots up to `top_k` by global score order
        if picked_indices.len() < top_k {
            for idx in 0..deduped.len() {
                if picked_set.insert(idx) {
                    picked_indices.push(idx);
                    if picked_indices.len() >= top_k {
                        break;
                    }
                }
            }
        }

        let mut slots: Vec<Option<TableLookupHit>> = deduped.into_iter().map(Some).collect();
        picked_indices
            .into_iter()
            .filter_map(|idx| slots[idx].take())
            .collect()
    }

    /// Dedicated legal/policy carveout & exception scan (e.g. surfacing EU AI Act Article 2(4)
    /// alongside Article 2(1)).
    pub fn retrieve_carveouts(
        &self,
        query: &str,
        seed_spans: &[RetrievedSpan],
        top_k: usize,
    ) -> Vec<RetrievedSpan> {
        let mut topic_toks: HashSet<String> = tokenize_keywords_unique(query).into_iter().collect();
        let mut seed_legal_roots: HashSet<String> = HashSet::new();

        for ident in extract_identifiers_from_lines(&[query], 1) {
            if ident.kind == "legal_ref" {
                let low = ident.raw.to_ascii_lowercase();
                let root = low.split('(').next().unwrap_or(&low).trim().to_string();
                seed_legal_roots.insert(root);
            }
        }
        for sp in seed_spans.iter().take(4) {
            let ch = &self.index.chunks[sp.chunk_idx];
            for ent in ch.extracted_entities.iter().take(6) {
                topic_toks.extend(tokenize_keywords_unique(ent));
            }
            for ident in &ch.extracted_identifiers {
                if ident.kind == "legal_ref" {
                    let low = ident.raw.to_ascii_lowercase();
                    let root = low.split('(').next().unwrap_or(&low).trim().to_string();
                    seed_legal_roots.insert(root);
                }
            }
        }
        if topic_toks.is_empty() {
            return Vec::new();
        }

        let mut scored: Vec<(f64, usize, Vec<String>)> = Vec::new();
        for (c_idx, ch) in self.index.chunks.iter().enumerate() {
            let low = ch.text_search_low.as_str();
            let cue_hits = CARVEOUT_CUES.iter().filter(|&&c| low.contains(c)).count();
            if cue_hits == 0 {
                continue;
            }
            let tf_map = &self.index.chunk_term_counts[c_idx];
            let matched: Vec<String> = topic_toks
                .iter()
                .filter(|t| tf_map.get(*t).copied().unwrap_or(0) > 0)
                .cloned()
                .collect();
            if matched.is_empty() {
                continue;
            }
            let mut score = matched.len() as f64 * 2.0 + (cue_hits.min(5) as f64) * 1.5;
            // Strong boost if this carveout shares a legal article/section root (e.g. `article 2` -> `Article 2(4)`)
            if seed_legal_roots
                .iter()
                .any(|root| !root.is_empty() && low.contains(root.as_str()))
            {
                score += 6.0;
            }
            scored.push((score, c_idx, matched));
        }

        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut out = Vec::new();
        for (sc, c_idx, mut matched) in scored.into_iter().take(top_k) {
            matched.sort();
            matched.truncate(12);
            let ch = &self.index.chunks[c_idx];
            let mut snip_terms = matched.clone();
            snip_terms.extend(
                [
                    "not apply",
                    "exempt",
                    "except",
                    "derogation",
                    "public authorities",
                ]
                .iter()
                .map(|s| s.to_string()),
            );
            let quote = extract_verbatim_snippet(ch, &snip_terms, &[], 420);
            let cit = Citation {
                doc_id: ch.doc_id.clone(),
                source_name: ch.source_name.clone(),
                page: ch.page,
                section: ch.section.clone(),
                line_start: ch.line_start,
                line_end: ch.line_end,
                byte_start: ch.byte_start,
                byte_end: ch.byte_end,
                verbatim_quote: quote.clone(),
            };
            out.push(RetrievedSpan {
                chunk_id: ch.chunk_id.clone(),
                doc_id: ch.doc_id.clone(),
                page: ch.page,
                section: ch.section.clone(),
                line_start: ch.line_start,
                line_end: ch.line_end,
                score: (sc * 10000.0).round() / 10000.0,
                bm25_score: 0.0,
                exact_score: (sc * 10000.0).round() / 10000.0,
                numeric_score: 0.0,
                hop: 2,
                match_reasons: vec!["legal_carveout_check".to_string()],
                matched_terms: matched,
                verbatim_quote: quote,
                citation: cit,
                chunk_idx: c_idx,
            });
        }
        out
    }

    pub fn retrieve(
        &self,
        query: &str,
        top_k: usize,
        multihop: bool,
        check_carveouts: bool,
    ) -> RetrievalResult {
        let t0 = Instant::now();
        let q_tokens = tokenize_keywords_unique(query);
        let needles = extract_query_exact_needles(query);
        let q_low = query.to_ascii_lowercase();
        let is_quant = QUANT_CUES.iter().any(|c| q_low.contains(c));

        let bm25_map = self.bm25_scores(&q_tokens);
        let (exact_map, exact_reasons) = self.exact_needle_scores(query, &needles);
        let table_hits = self.search_tables(query, top_k.max(6));

        let mut table_id_boost: HashMap<&str, f64> = HashMap::new();
        for (rank, th) in table_hits.iter().enumerate() {
            let b = 6.0 / (1.0 + 0.35 * rank as f64);
            let entry = table_id_boost.entry(th.table_id.as_str()).or_insert(0.0);
            if b > *entry {
                *entry = b;
            }
        }

        let mut candidate_ids: HashSet<usize> = HashSet::new();
        candidate_ids.extend(bm25_map.keys().copied());
        candidate_ids.extend(exact_map.keys().copied());

        let mut numeric_map: HashMap<usize, f64> = HashMap::new();
        for (c_idx, ch) in self.index.chunks.iter().enumerate() {
            let mut boost = 0.0;
            for tid in &ch.table_ids {
                boost += table_id_boost.get(tid.as_str()).copied().unwrap_or(0.0);
            }
            if is_quant && !ch.extracted_numbers.is_empty() && candidate_ids.contains(&c_idx) {
                boost += (ch.extracted_numbers.len().min(8) as f64) * 0.25;
            }
            if boost > 0.0 {
                numeric_map.insert(c_idx, boost);
                candidate_ids.insert(c_idx);
            }
        }

        // RRF fusion (k = 40.0)
        let mut bm25_ranked: Vec<(usize, f64)> = bm25_map.iter().map(|(&k, &v)| (k, v)).collect();
        bm25_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut exact_ranked: Vec<(usize, f64)> = exact_map.iter().map(|(&k, &v)| (k, v)).collect();
        exact_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut num_ranked: Vec<(usize, f64)> = numeric_map.iter().map(|(&k, &v)| (k, v)).collect();
        num_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut rrf: HashMap<usize, f64> = HashMap::new();
        let k_rrf = 40.0;
        for (rank, (c_idx, _)) in bm25_ranked.iter().enumerate() {
            *rrf.entry(*c_idx).or_insert(0.0) += 1.0 / (k_rrf + (rank + 1) as f64);
        }
        for (rank, (c_idx, sc)) in exact_ranked.iter().enumerate() {
            let w = if *sc >= 10.0 { 1.6 } else { 1.1 };
            *rrf.entry(*c_idx).or_insert(0.0) += w / (k_rrf + (rank + 1) as f64);
        }
        for (rank, (c_idx, _)) in num_ranked.iter().enumerate() {
            *rrf.entry(*c_idx).or_insert(0.0) += 0.9 / (k_rrf + (rank + 1) as f64);
        }

        let mut combined: Vec<(f64, usize)> = candidate_ids
            .into_iter()
            .map(|c_idx| {
                let bm = bm25_map.get(&c_idx).copied().unwrap_or(0.0);
                let ex = exact_map.get(&c_idx).copied().unwrap_or(0.0);
                let nm = numeric_map.get(&c_idx).copied().unwrap_or(0.0);
                let score = rrf.get(&c_idx).copied().unwrap_or(0.0) * 100.0
                    + bm * 0.6
                    + ex * 1.4
                    + nm * 0.8;
                (score, c_idx)
            })
            .collect();
        combined.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let hop1_limit = if !multihop || self.index.documents.len() <= 1 {
            top_k
        } else {
            ((top_k * 2) / 3).max(4).min(top_k)
        };

        let mut selected: Vec<(usize, f64, u8, Vec<String>)> = Vec::new();
        let mut seen_cidx: HashSet<usize> = HashSet::new();
        for &(sc, c_idx) in combined.iter().take(hop1_limit) {
            seen_cidx.insert(c_idx);
            let mut reasons = exact_reasons.get(&c_idx).cloned().unwrap_or_default();
            if bm25_map.get(&c_idx).copied().unwrap_or(0.0) > 0.0 {
                reasons.push("bm25".to_string());
            }
            if numeric_map.get(&c_idx).copied().unwrap_or(0.0) > 0.0 {
                reasons.push("numeric_table".to_string());
            }
            selected.push((c_idx, sc, 1, reasons));
        }

        // Exact-needle per-document diversity guarantee: if a rare exact code/legal-ref/quoted-phrase
        // appears in multiple documents (e.g. a statutory section mentioned across 10 submissions),
        // guarantee at least 1 matching chunk from every matching document (up to 32 docs) so dense
        // hits in 2-3 documents never crowd out other documents containing the exact needle.
        if !needles.is_empty() && self.index.documents.len() > 1 {
            let mut exact_docs_already_covered: HashSet<&str> = HashSet::new();
            for &(ci, _, _, ref rs) in &selected {
                if rs
                    .iter()
                    .any(|r| r.starts_with("exact_id:") || r.starts_with("exact_phrase:"))
                {
                    exact_docs_already_covered.insert(self.index.chunks[ci].doc_id.as_str());
                }
            }
            let mut added_exact_docs = 0usize;
            for &(sc, c_idx) in &combined {
                if seen_cidx.contains(&c_idx) {
                    continue;
                }
                let Some(rs) = exact_reasons.get(&c_idx) else {
                    continue;
                };
                if !rs
                    .iter()
                    .any(|r| r.starts_with("exact_id:") || r.starts_with("exact_phrase:"))
                {
                    continue;
                }
                let did = self.index.chunks[c_idx].doc_id.as_str();
                if exact_docs_already_covered.insert(did) {
                    seen_cidx.insert(c_idx);
                    let mut reasons = rs.clone();
                    reasons.push("exact_doc_diversity".to_string());
                    selected.push((c_idx, sc, 1, reasons));
                    added_exact_docs += 1;
                    if added_exact_docs >= 32 {
                        break;
                    }
                }
            }
        }

        // Multi-document Hop-1 seed diversity: if a bundle has multiple documents and some
        // documents had genuine Hop-1 query hits (`sc > 0`) that were crowded out by a larger
        // document's chunks in `combined.take(hop1_limit)`, include the top matching chunk of
        // each positively-matching document (up to 8 docs) BEFORE Hop-2 so every relevant
        // document can seed cross-document entity bridges (while leaving zero-match docs for Hop-2).
        if multihop && self.index.documents.len() > 1 {
            let mut covered_hop1_docs: HashSet<&str> = selected
                .iter()
                .map(|(ci, _, _, _)| self.index.chunks[*ci].doc_id.as_str())
                .collect();
            let mut added_seed_docs = 0usize;
            for &(sc, c_idx) in &combined {
                if sc <= 0.0 || seen_cidx.contains(&c_idx) {
                    continue;
                }
                let has_query_match = bm25_map.get(&c_idx).copied().unwrap_or(0.0) > 0.0
                    || exact_map.get(&c_idx).copied().unwrap_or(0.0) > 0.0;
                if !has_query_match {
                    continue;
                }
                let did = self.index.chunks[c_idx].doc_id.as_str();
                if covered_hop1_docs.insert(did) {
                    seen_cidx.insert(c_idx);
                    let mut reasons = exact_reasons.get(&c_idx).cloned().unwrap_or_default();
                    if bm25_map.get(&c_idx).copied().unwrap_or(0.0) > 0.0 {
                        reasons.push("bm25".to_string());
                    }
                    reasons.push("hop1_doc_seed".to_string());
                    selected.push((c_idx, sc, 1, reasons));
                    added_seed_docs += 1;
                    if added_seed_docs >= 8 {
                        break;
                    }
                }
            }
        }

        // Hop 2: Cross-document multi-hop entity & rare-code bridging
        let mut hop2_terms: Vec<String> = Vec::new();
        if multihop && !selected.is_empty() && self.index.documents.len() > 1 {
            let q_tok_set: HashSet<&str> = q_tokens.iter().map(String::as_str).collect();
            let hop1_docs: HashSet<&str> = selected
                .iter()
                .map(|(ci, _, _, _)| self.index.chunks[*ci].doc_id.as_str())
                .collect();
            let mut bridge_candidates: Vec<String> = Vec::new();
            let mut seed_doc_for_term: HashMap<String, String> = HashMap::new();

            // Scan top Hop-1 chunks AND any per-doc seed chunks so smaller docs in a bundle
            // always get to bridge their entities across to larger docs.
            for (c_idx, _, _, _rs) in selected
                .iter()
                .enumerate()
                .filter(|(i, (_, _, _, rs))| *i < 6 || rs.iter().any(|r| r == "hop1_doc_seed"))
                .map(|(_, item)| item)
            {
                let ch = &self.index.chunks[*c_idx];
                // 1. Rare codes / legal refs inside top Hop-1 chunks
                for ident in &ch.extracted_identifiers {
                    if (ident.kind == "code" || ident.kind == "legal_ref")
                        && !q_low.contains(&ident.raw.to_ascii_lowercase())
                    {
                        seed_doc_for_term
                            .entry(ident.raw.to_ascii_lowercase())
                            .or_insert_with(|| ch.doc_id.clone());
                        bridge_candidates.push(ident.raw.clone());
                    }
                }
                // 2. Explicit cross-doc references (`see Exhibit B`, `refer to ...`)
                for cref in extract_crossref_targets(&ch.text) {
                    if !q_low.contains(&cref.to_ascii_lowercase()) {
                        seed_doc_for_term
                            .entry(cref.to_ascii_lowercase())
                            .or_insert_with(|| ch.doc_id.clone());
                        bridge_candidates.push(cref);
                    }
                }
                // 3. Entities present in Hop-1 that also appear in unseen chunks of OTHER documents
                //    (compare against `ch.doc_id`, NOT `hop1_docs`, so 2-8 doc bundles where Hop-1
                //    already touched every doc still bridge cross-document entities like cities/codes!)
                let max_df = (self.index.chunks.len() / 4).max(8);
                for ent in &ch.extracted_entities {
                    let el = ent.to_ascii_lowercase();
                    if q_low.contains(&el) || q_tok_set.contains(el.as_str()) {
                        continue;
                    }
                    if let Some(ent_chunks) = self.index.entity_to_chunks.get(&el) {
                        let has_other_doc = ent_chunks.iter().any(|&ci| {
                            self.index.chunks[ci].doc_id != ch.doc_id && !seen_cidx.contains(&ci)
                        });
                        if has_other_doc && ent_chunks.len() <= max_df {
                            seed_doc_for_term
                                .entry(el)
                                .or_insert_with(|| ch.doc_id.clone());
                            bridge_candidates.push(ent.clone());
                        }
                    }
                }
            }

            let mut seen_b = HashSet::new();
            for bc in bridge_candidates {
                if seen_b.insert(bc.to_ascii_lowercase()) {
                    hop2_terms.push(bc);
                    if hop2_terms.len() >= 12 {
                        break;
                    }
                }
            }

            if !hop2_terms.is_empty() {
                let hop2_query = format!("{} {query}", hop2_terms.join(" "));
                let h2_tokens = tokenize_keywords_unique(&hop2_query);
                let h2_bm25 = self.bm25_scores(&h2_tokens);
                let (h2_exact, h2_reasons) = self.exact_needle_scores(&hop2_query, &hop2_terms);

                let mut h2_cand: HashSet<usize> = HashSet::new();
                h2_cand.extend(h2_bm25.keys().copied());
                h2_cand.extend(h2_exact.keys().copied());

                let mut h2_scored: Vec<(f64, usize)> = h2_cand
                    .into_iter()
                    .filter(|ci| !seen_cidx.contains(ci))
                    .filter_map(|ci| {
                        let ch = &self.index.chunks[ci];
                        let cross_doc_from_seed = h2_reasons.get(&ci).is_some_and(|rs| {
                            rs.iter().any(|r| {
                                let term = r
                                    .split_once(':')
                                    .map(|(_, t)| t.to_ascii_lowercase())
                                    .unwrap_or_default();
                                seed_doc_for_term
                                    .get(&term)
                                    .is_some_and(|sdoc| sdoc != &ch.doc_id)
                            })
                        });
                        let cross_bonus = if !hop1_docs.contains(ch.doc_id.as_str()) {
                            8.0
                        } else if cross_doc_from_seed {
                            5.0
                        } else {
                            0.0
                        };
                        let quant_bonus = if is_quant
                            && (!ch.table_ids.is_empty() || !ch.extracted_numbers.is_empty())
                        {
                            2.5
                        } else {
                            0.0
                        };
                        let sc = h2_bm25.get(&ci).copied().unwrap_or(0.0) * 0.7
                            + h2_exact.get(&ci).copied().unwrap_or(0.0) * 1.5
                            + cross_bonus
                            + quant_bonus;
                        (sc > 0.0).then_some((sc, ci))
                    })
                    .collect();
                h2_scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

                let rem = top_k.saturating_sub(selected.len()).max(4);
                for &(sc, ci) in h2_scored.iter().take(rem) {
                    seen_cidx.insert(ci);
                    let mut reasons = vec!["multihop_bridge".to_string()];
                    if let Some(rs) = h2_reasons.get(&ci) {
                        reasons.extend(rs.iter().cloned());
                    }
                    selected.push((ci, sc, 2, reasons));
                }
            }
        }

        // Guaranteed proportional per-document coverage floor so NO document in a multi-doc bundle
        // (up to 32 docs) is starved by a larger/more verbose document.
        let n_docs = self.index.doc_chunk_indices.len();
        let min_per_doc = if n_docs > 1 && n_docs <= 32 {
            (top_k / n_docs.max(1))
                .clamp(1, 8)
                .max(if top_k >= n_docs * 3 { 2 } else { 1 })
        } else {
            0
        };
        if min_per_doc > 0 {
            let mut per_doc_counts: HashMap<&str, usize> = HashMap::new();
            for &(ci, _, _, _) in &selected {
                *per_doc_counts
                    .entry(self.index.chunks[ci].doc_id.as_str())
                    .or_insert(0) += 1;
            }
            let mut doc_ids: Vec<&String> = self.index.doc_chunk_indices.keys().collect();
            doc_ids.sort();
            for did in doc_ids {
                let have = per_doc_counts.get(did.as_str()).copied().unwrap_or(0);
                if have >= min_per_doc {
                    continue;
                }
                let need = min_per_doc - have;
                if let Some(cidxs) = self.index.doc_chunk_indices.get(did) {
                    let num_w = if is_quant { 1.0 } else { 0.5 };
                    let mut doc_scored: Vec<(f64, usize)> = cidxs
                        .iter()
                        .copied()
                        .filter(|ci| !seen_cidx.contains(ci))
                        .map(|ci| {
                            let sc = bm25_map.get(&ci).copied().unwrap_or(0.0)
                                + exact_map.get(&ci).copied().unwrap_or(0.0) * 1.5
                                + numeric_map.get(&ci).copied().unwrap_or(0.0) * num_w;
                            (sc, ci)
                        })
                        .collect();
                    doc_scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    for &(sc, ci) in doc_scored.iter().take(need) {
                        seen_cidx.insert(ci);
                        selected.push((
                            ci,
                            sc.max(0.01),
                            1,
                            vec!["doc_coverage_floor".to_string()],
                        ));
                    }
                }
            }

            // Promote up to `min_per_doc` spans per document ahead of overflow spans from already-saturated
            // documents so neither the span cap nor a tight `context_chars` budget truncates smaller docs.
            let mut core_counts: HashMap<&str, usize> = HashMap::new();
            let mut core_spans: Vec<(usize, f64, u8, Vec<String>)> = Vec::new();
            let mut overflow_spans: Vec<(usize, f64, u8, Vec<String>)> = Vec::new();
            for item in selected {
                let did = self.index.chunks[item.0].doc_id.as_str();
                let cnt = core_counts.entry(did).or_insert(0);
                if *cnt < min_per_doc {
                    *cnt += 1;
                    core_spans.push(item);
                } else {
                    overflow_spans.push(item);
                }
            }
            core_spans.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            core_spans.extend(overflow_spans);
            selected = core_spans;
        }

        // Assemble final spans
        let mut all_q_toks = q_tokens.clone();
        for t in tokenize_keywords_unique(&hop2_terms.join(" ")) {
            if !all_q_toks.contains(&t) {
                all_q_toks.push(t);
            }
        }
        let mut all_needles = needles.clone();
        all_needles.extend(hop2_terms.iter().cloned());

        let final_cap = top_k.max(selected.len().min(top_k + n_docs * 6));
        let mut spans = Vec::new();
        for (c_idx, sc, hop, reasons) in selected.into_iter().take(final_cap) {
            let ch = &self.index.chunks[c_idx];
            let tf_map = &self.index.chunk_term_counts[c_idx];
            let matched_terms: Vec<String> = all_q_toks
                .iter()
                .filter(|t| tf_map.get(*t).copied().unwrap_or(0) > 0)
                .take(16)
                .cloned()
                .collect();
            let snip_terms = if matched_terms.is_empty() {
                &q_tokens
            } else {
                &matched_terms
            };
            let quote = extract_verbatim_snippet(ch, snip_terms, &all_needles, 420);
            let cit = Citation {
                doc_id: ch.doc_id.clone(),
                source_name: ch.source_name.clone(),
                page: ch.page,
                section: ch.section.clone(),
                line_start: ch.line_start,
                line_end: ch.line_end,
                byte_start: ch.byte_start,
                byte_end: ch.byte_end,
                verbatim_quote: quote.clone(),
            };
            let mut dedup_reasons = Vec::new();
            for r in reasons {
                if !dedup_reasons.contains(&r) {
                    dedup_reasons.push(r);
                }
            }
            spans.push(RetrievedSpan {
                chunk_id: ch.chunk_id.clone(),
                doc_id: ch.doc_id.clone(),
                page: ch.page,
                section: ch.section.clone(),
                line_start: ch.line_start,
                line_end: ch.line_end,
                score: (sc * 10000.0).round() / 10000.0,
                bm25_score: (bm25_map.get(&c_idx).copied().unwrap_or(0.0) * 10000.0).round()
                    / 10000.0,
                exact_score: (exact_map.get(&c_idx).copied().unwrap_or(0.0) * 10000.0).round()
                    / 10000.0,
                numeric_score: (numeric_map.get(&c_idx).copied().unwrap_or(0.0) * 10000.0).round()
                    / 10000.0,
                hop,
                match_reasons: dedup_reasons,
                matched_terms,
                verbatim_quote: quote,
                citation: cit,
                chunk_idx: c_idx,
            });
        }

        let carveout_spans = if check_carveouts {
            self.retrieve_carveouts(query, &spans, 3)
        } else {
            Vec::new()
        };

        let anchor_scan = corpus_anchor_scan(self.index, query);

        let mut docs_cov: BTreeSet<String> = BTreeSet::new();
        for sp in &spans {
            docs_cov.insert(sp.doc_id.clone());
        }
        for sp in &carveout_spans {
            docs_cov.insert(sp.doc_id.clone());
        }
        for entry in &anchor_scan.entries {
            for dm in &entry.matched_docs {
                docs_cov.insert(dm.doc_id.clone());
            }
        }

        RetrievalResult {
            query: query.to_string(),
            spans,
            table_hits,
            carveout_spans,
            anchor_scan,
            hop2_terms,
            docs_covered: docs_cov.into_iter().collect(),
            total_docs_indexed: self.index.documents.len(),
            total_chunks_searched: self.index.chunks.len(),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }
}

// ---------------------------------------------------------------------------
// Component 4: Kai Epistemic Abstention Gate (Anti-Hallucination)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpistemicDecision {
    pub verdict: String, // "ANSWERABLE" | "NOT_ATTEMPTED"
    pub should_abstain: bool,
    pub confidence: f64,
    pub grounded_terms: Vec<String>,
    pub missing_requirements: Vec<String>,
    pub carveout_warnings: Vec<String>,
    pub abstention_message: String,
}

pub struct KaiAbstentionGate {
    pub min_top_score: f64,
    pub min_term_coverage: f64,
}

impl Default for KaiAbstentionGate {
    fn default() -> Self {
        Self {
            min_top_score: 3.0,
            min_term_coverage: 0.35,
        }
    }
}

impl KaiAbstentionGate {
    pub fn evaluate(
        &self,
        query: &str,
        retrieval: &RetrievalResult,
        index: &DocumentIndex,
    ) -> EpistemicDecision {
        let mut missing = Vec::new();
        let mut grounded = Vec::new();
        let mut carveout_warnings = Vec::new();

        if retrieval.spans.is_empty() && retrieval.table_hits.is_empty() {
            missing.push("no_matching_spans_in_index".to_string());
        }

        let mut corpus_retrieved_low = String::new();
        for sp in &retrieval.spans {
            let ch = &index.chunks[sp.chunk_idx];
            corpus_retrieved_low.push_str(
                &ch.source_name
                    .replace(['_', '-', '.'], " ")
                    .to_ascii_lowercase(),
            );
            corpus_retrieved_low.push(' ');
            corpus_retrieved_low
                .push_str(&ch.doc_id.replace(['_', '-', '.'], " ").to_ascii_lowercase());
            corpus_retrieved_low.push(' ');
            corpus_retrieved_low.push_str(&normalize_search_text(&ch.section).to_ascii_lowercase());
            corpus_retrieved_low.push('\n');
            corpus_retrieved_low.push_str(&ch.text_search_low);
            corpus_retrieved_low.push('\n');
        }
        for sp in &retrieval.carveout_spans {
            let ch = &index.chunks[sp.chunk_idx];
            corpus_retrieved_low.push_str(
                &ch.source_name
                    .replace(['_', '-', '.'], " ")
                    .to_ascii_lowercase(),
            );
            corpus_retrieved_low.push('\n');
            corpus_retrieved_low.push_str(&ch.text_search_low);
            corpus_retrieved_low.push('\n');
        }
        for th in &retrieval.table_hits {
            corpus_retrieved_low
                .push_str(&normalize_search_text(&th.row_label).to_ascii_lowercase());
            corpus_retrieved_low.push(' ');
            corpus_retrieved_low
                .push_str(&normalize_search_text(&th.col_header).to_ascii_lowercase());
            corpus_retrieved_low.push(' ');
            corpus_retrieved_low
                .push_str(&normalize_search_text(&th.raw_value).to_ascii_lowercase());
            corpus_retrieved_low.push('\n');
        }

        // 1. Required rare codes / legal refs / quoted phrases
        for nd in extract_query_exact_needles(query) {
            let nd_low = normalize_search_text(&nd).to_ascii_lowercase();
            if corpus_retrieved_low.contains(&nd_low) || index.id_to_chunks.contains_key(&nd_low) {
                grounded.push(nd);
            } else {
                missing.push(format!("missing_identifier:{nd}"));
            }
        }

        // 2. Explicit fiscal/calendar periods (years / quarters)
        let mut seen_per = HashSet::new();
        for ident in extract_identifiers_from_lines(&[query], 1) {
            if ident.kind == "period" && seen_per.insert(ident.raw.to_ascii_lowercase()) {
                let per_low = ident.raw.to_ascii_lowercase();
                let mut matched = corpus_retrieved_low.contains(&per_low)
                    || index.id_to_chunks.contains_key(&per_low)
                    || index.postings.contains_key(&per_low);
                if !matched {
                    // Normalize fiscal/calendar variants (e.g. `Q2 2024` <-> `2Q24`/`Q2 FY 2024`,
                    // `FY2023`/`FY23` <-> `2023`): require the resolved 4-digit year to exist in the corpus.
                    let digits: String = per_low.chars().filter(|c| c.is_ascii_digit()).collect();
                    let year_opt = if digits.len() >= 4 {
                        let tail4 = &digits[digits.len() - 4..];
                        if tail4.starts_with("19") || tail4.starts_with("20") {
                            Some(tail4.to_string())
                        } else {
                            None
                        }
                    } else if per_low.starts_with("fy") && digits.len() == 2 {
                        Some(format!("20{digits}"))
                    } else if (per_low.starts_with('q') || per_low.ends_with('q'))
                        && digits.len() == 3
                    {
                        Some(format!("20{}", &digits[1..]))
                    } else {
                        None
                    };
                    if let Some(ref yr) = year_opt {
                        if corpus_retrieved_low.contains(yr.as_str())
                            || index.id_to_chunks.contains_key(yr.as_str())
                            || index.postings.contains_key(yr.as_str())
                        {
                            matched = true;
                        }
                    }
                }
                if matched {
                    grounded.push(ident.raw);
                } else {
                    missing.push(format!("missing_period:{}", ident.raw));
                }
            }
        }

        // 3. Proper-noun named anchors from the question (skip sentence-initial single words
        //    and format-example placeholders like `AnalystX`; check full index term_df too).
        let sentence_starts: HashSet<String> = query
            .split(['\n', '.', '?', '!', ';', ':'])
            .filter_map(|seg| seg.split_whitespace().next())
            .map(|w| clean_edge_punct(w).to_ascii_lowercase())
            .filter(|w| !w.is_empty())
            .collect();
        for ent in extract_entities(query) {
            if ent.len() < 3 {
                continue;
            }
            let ent_low = ent.to_ascii_lowercase();
            let is_single_word = !ent.contains(' ');
            // Skip single capitalized sentence-start words (`Focus`, `Consider`, `Rank`, `Otherwise`, `Now`)
            if is_single_word && sentence_starts.contains(&ent_low) {
                continue;
            }
            // Skip format-example placeholders (`AnalystX`, `CompanyA`, `EntityB`)
            if is_single_word
                && ent.len() >= 5
                && ent.ends_with(['X', 'Y', 'Z', 'A', 'B'])
                && ent.as_bytes()[ent.len() - 2].is_ascii_lowercase()
            {
                continue;
            }
            let ent_toks = tokenize_keywords_unique(&ent_low);
            let matched = corpus_retrieved_low.contains(&ent_low)
                || index.entity_to_chunks.contains_key(&ent_low)
                || (!ent_toks.is_empty()
                    && ent_toks.iter().all(|t| {
                        corpus_retrieved_low.contains(t.as_str())
                            || index.postings.contains_key(t.as_str())
                    }));
            if matched {
                grounded.push(ent);
            } else {
                missing.push(format!("missing_entity:{ent}"));
            }
        }

        // 4. Keyword coverage & minimum evidence score
        let q_toks = tokenize_keywords_unique(query);
        let matched_q_toks: Vec<String> = q_toks
            .iter()
            .filter(|t| corpus_retrieved_low.contains(t.as_str()))
            .cloned()
            .collect();
        let coverage = if q_toks.is_empty() {
            0.0
        } else {
            matched_q_toks.len() as f64 / q_toks.len() as f64
        };
        let top_score = retrieval.spans.first().map(|s| s.score).unwrap_or(0.0);

        if top_score < self.min_top_score && retrieval.table_hits.is_empty() {
            missing.push(format!(
                "low_evidence_score:{top_score:.2}<{:.2}",
                self.min_top_score
            ));
        }
        if !q_toks.is_empty() && coverage < self.min_term_coverage {
            missing.push(format!(
                "low_keyword_coverage:{coverage:.2}<{:.2}",
                self.min_term_coverage
            ));
        }

        // 5. Carveout warnings (surface to solver without forcing abstention)
        for csp in &retrieval.carveout_spans {
            carveout_warnings.push(format!(
                "{} {}",
                csp.citation.format_tag(),
                truncate_str(&csp.verbatim_quote, 160)
            ));
        }

        let mut grounded_unique = Vec::new();
        for g in grounded.into_iter().chain(matched_q_toks) {
            if !grounded_unique.contains(&g) {
                grounded_unique.push(g);
                if grounded_unique.len() >= 20 {
                    break;
                }
            }
        }

        if !missing.is_empty() {
            let msg = format!(
                "I cannot reliably determine the answer from the provided documents (NOT_ATTEMPTED). Explicit citation gaps: {}.",
                missing.join("; ")
            );
            return EpistemicDecision {
                verdict: "NOT_ATTEMPTED".to_string(),
                should_abstain: true,
                confidence: 0.0,
                grounded_terms: grounded_unique,
                missing_requirements: missing,
                carveout_warnings,
                abstention_message: msg,
            };
        }

        let conf = (0.45 + 0.35 * coverage + 0.15 * (top_score / 20.0).min(1.0)).min(0.99);
        EpistemicDecision {
            verdict: "ANSWERABLE".to_string(),
            should_abstain: false,
            confidence: (conf * 10000.0).round() / 10000.0,
            grounded_terms: grounded_unique,
            missing_requirements: Vec::new(),
            carveout_warnings,
            abstention_message: String::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Component 5: Evidence Packet, OpenAI Streaming Client & `<calc>` Loop
// ---------------------------------------------------------------------------

pub fn build_evidence_context(
    index: &DocumentIndex,
    retrieval: &RetrievalResult,
    calc_results: &[CalcResult],
    max_chars: usize,
) -> String {
    let mut parts = Vec::new();
    parts.push(format!(
        "EVIDENCE PACKET (native_rust_doc_solve=true | docs_covered={}/{} | chunks_searched={})",
        retrieval.docs_covered.len(),
        retrieval.total_docs_indexed,
        retrieval.total_chunks_searched
    ));

    if !calc_results.is_empty() {
        parts.push("\n=== EXACT RATIONAL SANDBOX RESULTS (ZERO FLOAT DRIFT) ===".to_string());
        for cr in calc_results {
            if cr.ok {
                parts.push(format!(
                    "- expr: {}\n  exact_decimal: {} | exact_fraction: {}",
                    cr.expression,
                    cr.decimal_value.as_deref().unwrap_or(""),
                    cr.exact_fraction.as_deref().unwrap_or("")
                ));
            } else {
                parts.push(format!(
                    "- expr: {}\n  error: {}",
                    cr.expression,
                    cr.error.as_deref().unwrap_or("invalid")
                ));
            }
        }
    }

    if !retrieval.anchor_scan.entries.is_empty() {
        let anchor_budget = (max_chars / 4).clamp(1_200, 22_000).min(max_chars / 2);
        let scan_table = format_corpus_anchor_scan_table(&retrieval.anchor_scan, anchor_budget);
        if !scan_table.is_empty() {
            parts.push(format!("\n{scan_table}"));
        }
    }

    if !retrieval.table_hits.is_empty() {
        parts.push("\n=== STRUCTURED TABLE CELLS (EXACT RATIONAL) ===".to_string());
        for th in retrieval.table_hits.iter().take(18) {
            parts.push(format!(
                "- {} row={:?} | col={:?} | raw={:?} | scaled={} (scale={})",
                th.citation.format_tag(),
                th.row_label,
                th.col_header,
                th.raw_value,
                th.exact_scaled.as_deref().unwrap_or("n/a"),
                th.unit_label
            ));
        }
    }

    if !retrieval.carveout_spans.is_empty() {
        parts.push(
            "\n=== LEGAL / POLICY CARVEOUT & EXCEPTION CLAUSES (VERIFY BEFORE ANSWERING!) ==="
                .to_string(),
        );
        for csp in &retrieval.carveout_spans {
            parts.push(format!(
                "- {}\n  {}",
                csp.citation.format_tag(),
                csp.verbatim_quote
            ));
        }
    }

    parts.push("\n=== VERBATIM RETRIEVED SPANS ===".to_string());
    let mut used: usize = parts.iter().map(String::len).sum();
    for (rank, sp) in retrieval.spans.iter().enumerate() {
        let full_chunk = &index.chunks[sp.chunk_idx].text;
        let block = format!(
            "\n--- Span #{} (hop={}, score={:.2}, reasons={}) {} ---\n{}",
            rank + 1,
            sp.hop,
            sp.score,
            sp.match_reasons.join(","),
            sp.citation.format_tag(),
            full_chunk
        );
        if used + block.len() > max_chars {
            let remaining = max_chars.saturating_sub(used + 60);
            if remaining > 200 {
                parts.push(format!(
                    "{}\n...[context budget reached]",
                    truncate_str(&block, remaining)
                ));
            }
            break;
        }
        used += block.len();
        parts.push(block);
    }

    parts.join("\n")
}

fn resolve_chat_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/v1/chat/completions") {
        trimmed.to_string()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/v1/chat/completions")
    }
}

pub const CLEAN_SYNTHESIS_MAX_CHARS: usize = 88_000;
pub const CLEAN_SYNTHESIS_COMPACT_MAX_CHARS: usize = 48_000;
pub const DISALLOW_TOOL_TAG_STOPS: &[&str] = &["<search>", "<tool_call>", "<function=", "<calc>"];

#[derive(Debug, Clone, Default)]
struct LlmCallOutcome {
    content: String,
    prompt_tokens: u64,
    completion_tokens: u64,
    reasoning_tokens: u64,
    wall_ms: u64,
    hit_tool_tag_stop: bool,
    error: Option<String>,
}

fn is_tool_tag_stop_reason(stop_reason: Option<&str>) -> bool {
    let Some(sr) = stop_reason else {
        return false;
    };
    let low = sr.to_ascii_lowercase();
    DISALLOW_TOOL_TAG_STOPS.iter().any(|&tag| {
        low.contains(tag)
            || low.contains("<search")
            || low.contains("<tool_call")
            || low.contains("<function=")
            || low.contains("<calc")
    })
}

/// Build the OpenAI-compatible `/v1/chat/completions` JSON request body for `doc-solve`.
/// When `disallow_tool_tags == true` (used on the clean final synthesis pass), attaches
/// explicit `"stop"` sequences so the server terminates generation before any tool tag can emit.
pub fn build_chat_request_body(
    model: &str,
    messages: Vec<Value>,
    effort: DocSolveEffort,
    max_tokens: u32,
    disallow_tool_tags: bool,
) -> Value {
    let mut body = json!({
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": effort.as_str(),
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    if disallow_tool_tags {
        body["stop"] = json!(DISALLOW_TOOL_TAG_STOPS);
    }
    body
}

#[allow(clippy::too_many_arguments)]
async fn call_chat_streaming(
    client: &reqwest::Client,
    url: &str,
    api_key: &str,
    model: &str,
    effort: DocSolveEffort,
    max_tokens: u32,
    timeout: Duration,
    messages: Vec<Value>,
    disallow_tool_tags: bool,
) -> LlmCallOutcome {
    let prompt_chars: usize = messages
        .iter()
        .filter_map(|m| m.get("content").and_then(Value::as_str))
        .map(str::len)
        .sum();
    let est_pt = ((prompt_chars / 4) as u64 + 24).max(1);

    let body = build_chat_request_body(model, messages, effort, max_tokens, disallow_tool_tags);

    let mut req = client
        .post(url)
        .header("Accept", "text/event-stream")
        .header("Content-Type", "application/json")
        .json(&body);
    if !api_key.trim().is_empty() {
        req = req.bearer_auth(api_key.trim());
    }

    let t0 = Instant::now();
    let deadline = tokio::time::Instant::now() + timeout;

    let mut resp = match tokio::time::timeout_at(deadline, req.send()).await {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => {
            return LlmCallOutcome {
                prompt_tokens: est_pt,
                wall_ms: t0.elapsed().as_millis() as u64,
                error: Some(truncate_str(&e.to_string(), 240)),
                ..Default::default()
            };
        }
        Err(_) => {
            return LlmCallOutcome {
                prompt_tokens: est_pt,
                wall_ms: t0.elapsed().as_millis() as u64,
                error: Some(format!("request_timeout({}s)", timeout.as_secs())),
                ..Default::default()
            };
        }
    };

    if !resp.status().is_success() {
        let code = resp.status().as_u16();
        let err_body = resp.text().await.unwrap_or_default();
        return LlmCallOutcome {
            prompt_tokens: est_pt,
            wall_ms: t0.elapsed().as_millis() as u64,
            error: Some(format!("HTTP {code}: {}", truncate_str(&err_body, 220))),
            ..Default::default()
        };
    }

    let is_json = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().contains("application/json"));

    if is_json {
        let raw = resp.text().await.unwrap_or_default();
        return parse_non_streaming_json(&raw, est_pt, t0.elapsed());
    }

    let mut content = String::new();
    let mut pt = 0u64;
    let mut ct = 0u64;
    let mut rt = 0u64;
    let mut content_chunks = 0u64;
    let mut reasoning_chunks = 0u64;
    let mut stop_reason: Option<String> = None;
    let mut buf = String::new();
    let mut saw_done = false;
    let mut err_msg = None;

    loop {
        let chunk = match tokio::time::timeout_at(deadline, resp.chunk()).await {
            Ok(Ok(Some(b))) => b,
            Ok(Ok(None)) => break,
            Ok(Err(e)) => {
                err_msg = Some(truncate_str(&e.to_string(), 240));
                break;
            }
            Err(_) => {
                err_msg = Some(format!("stream_timeout({}s)", timeout.as_secs()));
                break;
            }
        };
        buf.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(nl) = buf.find('\n') {
            let line = buf[..nl].trim_end_matches('\r').trim().to_string();
            buf.drain(..=nl);
            if process_sse_line(
                &line,
                &mut content,
                &mut pt,
                &mut ct,
                &mut rt,
                &mut content_chunks,
                &mut reasoning_chunks,
                &mut stop_reason,
            ) {
                saw_done = true;
                break;
            }
        }
        if saw_done {
            break;
        }
    }
    if !buf.trim().is_empty() && !saw_done {
        let _ = process_sse_line(
            buf.trim(),
            &mut content,
            &mut pt,
            &mut ct,
            &mut rt,
            &mut content_chunks,
            &mut reasoning_chunks,
            &mut stop_reason,
        );
    }

    if pt == 0 {
        pt = est_pt;
    }
    if ct == 0 && (content_chunks > 0 || reasoning_chunks > 0) {
        ct = content_chunks + reasoning_chunks;
    }
    if rt == 0 && reasoning_chunks > 0 {
        rt = reasoning_chunks;
    }
    let hit_tool_tag_stop = is_tool_tag_stop_reason(stop_reason.as_deref());

    LlmCallOutcome {
        content,
        prompt_tokens: pt,
        completion_tokens: ct,
        reasoning_tokens: rt,
        wall_ms: t0.elapsed().as_millis() as u64,
        hit_tool_tag_stop,
        error: err_msg,
    }
}

#[allow(clippy::too_many_arguments)]
fn process_sse_line(
    line: &str,
    content: &mut String,
    pt: &mut u64,
    ct: &mut u64,
    rt: &mut u64,
    content_chunks: &mut u64,
    reasoning_chunks: &mut u64,
    stop_reason: &mut Option<String>,
) -> bool {
    let Some(payload) = line.strip_prefix("data:") else {
        return false;
    };
    let data = payload.trim();
    if data.is_empty() {
        return false;
    }
    if data == "[DONE]" {
        return true;
    }
    let Ok(ev) = serde_json::from_str::<Value>(data) else {
        return false;
    };
    if let Some(u) = ev.get("usage").and_then(Value::as_object) {
        if let Some(v) = u.get("prompt_tokens").and_then(Value::as_u64) {
            if v > 0 {
                *pt = v;
            }
        }
        if let Some(v) = u.get("completion_tokens").and_then(Value::as_u64) {
            if v > 0 {
                *ct = v;
            }
        }
        let r_tok = u
            .get("completion_tokens_details")
            .and_then(|d| d.get("reasoning_tokens"))
            .and_then(Value::as_u64)
            .or_else(|| u.get("reasoning_tokens").and_then(Value::as_u64))
            .unwrap_or(0);
        if r_tok > 0 {
            *rt = r_tok;
        }
    }
    if let Some(choice) = ev
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
    {
        if let Some(sr) = choice
            .get("stop_reason")
            .or_else(|| choice.get("matched_stop"))
            .and_then(Value::as_str)
        {
            if !sr.is_empty() {
                *stop_reason = Some(sr.to_string());
            }
        }
        if let Some(delta) = choice.get("delta").and_then(Value::as_object) {
            if let Some(c) = delta.get("content").and_then(Value::as_str) {
                if !c.is_empty() {
                    content.push_str(c);
                    *content_chunks += 1;
                }
            }
            if let Some(rc) = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(Value::as_str)
            {
                if !rc.is_empty() {
                    *reasoning_chunks += 1;
                }
            }
        }
    }
    false
}

fn parse_non_streaming_json(raw: &str, est_pt: u64, elapsed: Duration) -> LlmCallOutcome {
    let Ok(v) = serde_json::from_str::<Value>(raw) else {
        return LlmCallOutcome {
            prompt_tokens: est_pt,
            wall_ms: elapsed.as_millis() as u64,
            error: Some(format!("invalid JSON response: {}", truncate_str(raw, 180))),
            ..Default::default()
        };
    };
    let first_choice = v
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first());
    let content = first_choice
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let stop_reason = first_choice
        .and_then(|c| c.get("stop_reason").or_else(|| c.get("matched_stop")))
        .and_then(Value::as_str);
    let hit_tool_tag_stop = is_tool_tag_stop_reason(stop_reason);
    let pt = v
        .get("usage")
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(Value::as_u64)
        .filter(|&x| x > 0)
        .unwrap_or(est_pt);
    let ct = v
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let rt = v
        .get("usage")
        .and_then(|u| {
            u.get("completion_tokens_details")
                .and_then(|d| d.get("reasoning_tokens"))
                .or_else(|| u.get("reasoning_tokens"))
        })
        .and_then(Value::as_u64)
        .unwrap_or(0);
    LlmCallOutcome {
        content,
        prompt_tokens: pt,
        completion_tokens: ct,
        reasoning_tokens: rt,
        wall_ms: elapsed.as_millis() as u64,
        hit_tool_tag_stop,
        error: None,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocSolveReport {
    pub schema: String,
    pub harness_assisted: bool,
    pub model: String,
    pub base_url: String,
    pub offline_retrieve_only: bool,
    pub question: String,
    pub verdict: String, // "ANSWERED" | "NOT_ATTEMPTED" | "RETRIEVED_OFFLINE"
    pub abstained: bool,
    pub answer: String,
    pub wall_ms: u64,
    pub index_ms: f64,
    pub retrieve_ms: f64,
    pub llm_ms: u64,
    pub docs_indexed: usize,
    pub docs_dropped: usize,
    pub total_chars: usize,
    pub total_chunks: usize,
    pub total_tables: usize,
    pub docs_covered: Vec<String>,
    pub hop2_terms: Vec<String>,
    pub api_calls: usize,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub epistemic_decision: EpistemicDecision,
    pub calc_results: Vec<CalcResult>,
    pub citations: Vec<Citation>,
    pub table_hits: Vec<TableLookupHit>,
    pub carveout_citations: Vec<Citation>,
    pub error: Option<String>,
}

const DOC_SOLVE_SYSTEM_PROMPT: &str = "\
You are a precision document analyst paired with a pure-Rust zero-truncation document index, a 100%-recall whole-corpus document scanner, and an exact rational arithmetic sandbox.\n\
Rules:\n\
1. Answer ONLY from the verbatim spans, exhaustive whole-corpus anchor scan table, structured table cells, legal carveout clauses, document headers, and exact sandbox results provided.\n\
2. Entity, Period & Speaker Attribution Check: Before answering, explicitly verify (a) the exact target entity/company/customer/organization (never confuse a reporting company with a mentioned customer, peer, or subsidiary), (b) exact exchange/ticker, (c) exact date, fiscal/calendar quarter, or hearing/version date (check document headers; if a full-year total and three quarters are disclosed, derive the fourth quarter via subtraction rather than assuming it is undisclosed), and (d) exact speaker/author attribution and whether a referenced rule is currently enacted law versus a proposed review or draft.\n\
3. Check ALL legal/policy carveout and exception clauses before stating whether a rule applies.\n\
4. Retrieval & 100%-Recall Corpus Scan Tools:\n\
   - If any required table, financial statement, city/regional breakdown, company, quarter, attendee/speaker list, or passage is NOT yet shown in the initial packet, emit one or more `<search>exact keywords or table/company/quarter name</search>` tags — our pure-Rust index searches 100% of ALL documents in <2ms and returns the missing verbatim spans and table rows.\n\
   - For exhaustive cross-document queries ('which submissions/documents/organizations mention X') or exact literal/code/figure checks (e.g. a section code, dollar figure, percentage, or quoted phrase), inspect the Exhaustive Whole-Corpus Anchor Scan Table AND emit `SCAN_DOCS(\"exact_term\")` (or `<scan_docs>exact_term</scan_docs>`) to scan 100% of every document filename in the corpus with zero dropped documents.\n\
   - NEVER reply `NOT_ATTEMPTED` without searching or scanning first!\n\
5. Mandatory Exact Arithmetic (`<calc>` / `CALC(...)`) & Table Unit Alignment: NEVER perform mental arithmetic for ANY comparison, difference, ratio, percentage change, YoY/QoQ growth, trailing-12-month (TTM) sum, margin, spread, estimate, per-unit/per-employee division, ranking, or rounding! ALWAYS extract exact unit scales directly from table headers (`$ in thousands` vs `$ in millions` vs `$ in billions` vs `%`) and emit `<calc>expression</calc>` or `CALC(expression)` for EVERY arithmetic step (supported functions: `sum`, `mean`, `min`, `max`, `abs`, `yoy(new, old)`, `ratio(n, d)`, `ratio_diff(n1, d1, n2, d2)`, `pct_share(part, whole)`, `round_nearest(val, unit)`, `round(val, decimals)`, `weighted_avg`, `bps`). Follow every intermediate or final rounding instruction stated in the question; when computing a difference of ratios without explicit intermediate rounding, compute `ratio_diff` exactly first and round at the end.\n\
6. Concise Upfront Answer, Full-Name & Precision Format Rule: Lead immediately with the exact, concise final answer upfront (including BOTH raw table unit and scaled unit when relevant, e.g. `$91,366 thousand ($91.37 million)`, exact fiscal/calendar period like `Q3 2023`/`H1 2024`, and the exact rounded figure to the requested decimal places), followed by brief cited verification. Always write the full official organization, agency, court, or legal-case name alongside any acronym when both appear in the documents (e.g., `Full Official Name (ACRONYM)`). Follow the question's exact requested output format (numbered list `1. ...` for rankings, comma-separated names when requested), and state direction explicitly (`increased by` / `decreased by`) with standard ASCII `-` signs. NEVER include raw tool syntax in your final answer.\n\
7. Cite exact document/page/line tags from the evidence. Only reply `NOT_ATTEMPTED` if the required facts are genuinely absent even after searching the full document set.";

const DOC_SOLVE_CLEAN_FINAL_SYSTEM_PROMPT: &str = "\
You are a precise financial, legal, and scientific document analyst. Answer the question concisely and directly using ONLY the provided evidence and verified calculations. Output plain text/markdown only. Never emit any tool calls, XML tags, or search/scan/calc commands.\n\
Before writing your final answer:\n\
- Lead immediately with the exact, concise final answer upfront, followed by brief cited verification.\n\
- When reporting table-derived financial or scaled figures, include BOTH the raw table unit and the scaled unit when relevant (e.g. `$91,366 thousand ($91.37 million)`), state exact fiscal/calendar periods unambiguously (e.g. `Q3 2023`, `H1 2024`, `FY2024`), and round to the exact decimal places requested in the question.\n\
- Explicitly verify the exact target entity (distinguishing primary reporting entity vs. mentioned customer/peer), exchange/ticker, date/quarter/hearing date, and speaker/author attribution.\n\
- Always write the full official organization, regulatory body, court, or legal-case name alongside any acronym when both appear in the documents.\n\
- Follow the question's exact requested output format (numbered list `1. ...` for rankings, comma-separated full names when requested, explicit `increased by`/`decreased by` phrasing with ASCII `-`).\n\
- Use the verified exact rational calculation results above whenever provided, respecting all rounding instructions in the question.";

/// Detect short stub outputs where the model started expressing a search/lookup intent
/// (e.g. `"I need ..."`, `"I still need ..."`, `"Let me search ..."`) right before hitting
/// a tool-tag stop sequence or after stray `<search>` blocks were stripped.
pub fn is_incomplete_tool_preamble(text: &str) -> bool {
    let t = text.trim();
    if t.is_empty() {
        return true;
    }
    if t.chars().count() > 320 {
        return false;
    }
    let low = t.to_ascii_lowercase();
    let starts_like_intent = [
        "i need ",
        "i still need ",
        "let me search",
        "let me look ",
        "let me check ",
        "let me find ",
        "let me verify ",
        "let me retrieve ",
        "i will search",
        "i'll search",
        "first, i need",
        "next, i need",
        "to answer this, i need",
        "we need to check",
        "we need to find",
        "we need to verify",
    ]
    .iter()
    .any(|p| low.starts_with(p));
    let has_answer_marker =
        low.contains("final answer") || low.contains("answer:") || low.contains("not_attempted");
    starts_like_intent && !has_answer_marker
}

/// Deduplicate repeated verbatim span blocks across multi-round evidence logs while
/// preserving structured tables, carveouts, and exact rational results.
fn compact_dedup_evidence_blocks(blocks: &[String], budget_chars: usize) -> String {
    if budget_chars == 0 || blocks.is_empty() {
        return String::new();
    }
    let mut seen_span_headers: HashSet<String> = HashSet::new();
    let mut out = String::new();
    let mut used = 0usize;

    // Prioritize most recent search rounds first, then earlier rounds, while emitting in clean order
    let mut selected_parts: Vec<String> = Vec::new();
    for blk in blocks.iter().rev() {
        let sanitized = strip_stray_tool_blocks(blk);
        let mut kept_lines: Vec<&str> = Vec::new();
        let mut skipping_dup_span = false;
        for line in sanitized.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("--- Span #") {
                // Extract the citation tag `[doc_id | p.N | Lstart-Lend]` as the dedup key
                let key = if let Some(lb) = trimmed.find('[') {
                    trimmed[lb..].trim_end_matches(" ---").to_string()
                } else {
                    trimmed.to_string()
                };
                if seen_span_headers.insert(key) {
                    skipping_dup_span = false;
                    kept_lines.push(line);
                } else {
                    skipping_dup_span = true;
                }
            } else if trimmed.starts_with("===") || trimmed.starts_with("-- Retrieved Excerpts") {
                skipping_dup_span = false;
                kept_lines.push(line);
            } else if !skipping_dup_span {
                kept_lines.push(line);
            }
        }
        let cleaned = kept_lines.join("\n").trim().to_string();
        if cleaned.is_empty() {
            continue;
        }
        let c_len = cleaned.chars().count();
        if used + c_len + 2 <= budget_chars {
            used += c_len + 2;
            selected_parts.push(cleaned);
        } else {
            let rem = budget_chars.saturating_sub(used + 32);
            if rem >= 200 {
                selected_parts.push(format!(
                    "{}\n...[evidence capped]",
                    truncate_str(&cleaned, rem)
                ));
            }
            break;
        }
    }
    selected_parts.reverse();
    for (i, p) in selected_parts.into_iter().enumerate() {
        if i > 0 {
            out.push_str("\n\n");
        }
        out.push_str(&p);
    }
    out
}

/// Build a clean no-tools final synthesis message list with ZERO tool-tag instructions,
/// ZERO prior assistant tool-call turns, and a strict character cap (`max_chars`) so
/// multi-round search logs NEVER overflow context windows or trigger degenerate `<search>` loops.
#[allow(clippy::too_many_arguments)]
pub fn build_clean_final_synthesis_messages_with_budget(
    doc_catalog: &str,
    doc_count: usize,
    initial_evidence: &str,
    search_feedback_history: &[String],
    calc_feedback_history: &[String],
    question: &str,
    max_chars: usize,
    compact_mode: bool,
) -> Vec<Value> {
    let budget = max_chars.max(2_000);
    let clean_catalog_raw = strip_stray_tool_blocks(doc_catalog);
    let catalog_cap = (budget / 6).max(1_000);
    let clean_catalog = if clean_catalog_raw.chars().count() > catalog_cap {
        format!(
            "{}...",
            truncate_str(&clean_catalog_raw, catalog_cap.saturating_sub(3))
        )
    } else {
        clean_catalog_raw
    };
    let header_block =
        format!("ALL INDEXED DOCUMENTS ({doc_count} total, 0 dropped):\n{clean_catalog}\n\n");

    let mut calc_block = String::new();
    if !calc_feedback_history.is_empty() {
        calc_block.push_str("\n\n=== VERIFIED EXACT RATIONAL CALCULATIONS ===\n");
        for entry in calc_feedback_history {
            let clean_e = strip_stray_tool_blocks(entry);
            if !clean_e.is_empty() {
                calc_block.push_str(&clean_e);
                calc_block.push('\n');
            }
        }
    }

    let closing_instruction = if compact_mode {
        format!(
            "\n\nQUESTION:\n{question}\n\nIMPORTANT: Begin your reply immediately with 'Final Answer:' in plain prose or markdown, stating the exact concise answer upfront (including both raw table unit and scaled unit when relevant, exact fiscal period, and rounded figure to the requested decimal places), followed by brief cited verification. Do NOT output any XML tags, search queries, or tool blocks. Use ONLY the evidence and verified calculations above."
        )
    } else {
        format!(
            "\n\nQUESTION:\n{question}\n\nState the exact, concise final answer upfront (including both raw table unit and scaled unit when relevant, exact fiscal period, and rounded figure to the requested decimal places), followed by brief cited verification using ONLY the evidence and verified calculations above. Do NOT output any tool commands or XML tags."
        )
    };

    let fixed_chars = header_block.chars().count()
        + calc_block.chars().count()
        + closing_instruction.chars().count()
        + 64;
    let ev_budget = budget.saturating_sub(fixed_chars);

    let clean_initial = strip_stray_tool_blocks(initial_evidence);
    let mut middle = String::new();
    if search_feedback_history.is_empty() {
        let init_len = clean_initial.chars().count();
        if init_len <= ev_budget {
            middle.push_str(&clean_initial);
        } else if ev_budget > 64 {
            middle.push_str(&truncate_str(&clean_initial, ev_budget - 32));
            middle.push_str("\n...[evidence capped]");
        }
    } else {
        // Reserve up to 55% of evidence budget for targeted search results (deduplicated!),
        // giving any unused search budget back to the initial evidence packet.
        let search_cap = (ev_budget * 55) / 100;
        let search_body = compact_dedup_evidence_blocks(search_feedback_history, search_cap);
        let search_used = search_body.chars().count();
        let init_cap = ev_budget.saturating_sub(search_used + 48);

        let init_part = if compact_mode {
            compact_dedup_evidence_blocks(&[clean_initial], init_cap)
        } else if clean_initial.chars().count() <= init_cap {
            clean_initial
        } else if init_cap > 64 {
            format!(
                "{}\n...[evidence capped]",
                truncate_str(&clean_initial, init_cap - 32)
            )
        } else {
            String::new()
        };

        middle.push_str(&init_part);
        if !search_body.is_empty() {
            middle.push_str("\n\n=== ADDITIONAL RETRIEVED EVIDENCE ===\n");
            middle.push_str(&search_body);
        }
    }

    let mut user_body = format!("{header_block}{middle}{calc_block}{closing_instruction}");
    if user_body.chars().count() > budget {
        // Hard safety cap: keep closing question/instruction intact at the tail
        let tail_len = closing_instruction.chars().count();
        let head_cap = budget.saturating_sub(tail_len + 32);
        let prefix = format!("{header_block}{middle}{calc_block}");
        user_body = format!(
            "{}\n...[capped]{closing_instruction}",
            truncate_str(&prefix, head_cap)
        );
    }

    vec![
        json!({"role": "system", "content": DOC_SOLVE_CLEAN_FINAL_SYSTEM_PROMPT}),
        json!({"role": "user", "content": user_body}),
    ]
}

/// Build a clean no-tools final synthesis message list with ZERO tool-tag instructions
/// and ZERO prior assistant tool-call turns, capped cleanly at `CLEAN_SYNTHESIS_MAX_CHARS` (88,000).
pub fn build_clean_final_synthesis_messages(
    doc_catalog: &str,
    doc_count: usize,
    initial_evidence: &str,
    search_feedback_history: &[String],
    calc_feedback_history: &[String],
    question: &str,
) -> Vec<Value> {
    build_clean_final_synthesis_messages_with_budget(
        doc_catalog,
        doc_count,
        initial_evidence,
        search_feedback_history,
        calc_feedback_history,
        question,
        CLEAN_SYNTHESIS_MAX_CHARS,
        false,
    )
}

/// Compute the effective completion token budget for a `doc-solve` LLM pass.
/// Honors `cli_max_tokens` on both follow-up and mandatory final synthesis passes
/// without clamping to 1536 (preserving full reasoning + multi-row financial/legal tables
/// when `--max-tokens 2048` or `4096` is configured).
pub fn effective_doc_solve_max_tokens(cli_max_tokens: u32, _is_final_pass: bool) -> u32 {
    if cli_max_tokens == 0 {
        2048
    } else {
        cli_max_tokens
    }
}

pub async fn execute_doc_solve(cli: &DocSolveCli) -> Result<DocSolveReport> {
    let t_wall = Instant::now();

    let question = match (&cli.question, &cli.question_file) {
        (Some(q), _) if !q.trim().is_empty() => q.trim().to_string(),
        (_, Some(qf)) => std::fs::read_to_string(qf)
            .with_context(|| format!("reading question file {}", qf.display()))?
            .trim()
            .to_string(),
        _ => bail!("provide either --question <TEXT> or --question-file <PATH>"),
    };
    if question.is_empty() {
        bail!("question cannot be empty");
    }

    // 1. Index all documents with zero truncation
    let t_idx = Instant::now();
    let mut index = DocumentIndex::default();
    for p in &cli.docs {
        index.add_path(p)?;
    }
    let zt = index.verify_zero_truncation()?;
    let index_ms = t_idx.elapsed().as_secs_f64() * 1000.0;

    // 2. Hybrid BM25 + Exact-ID + Multi-Hop + Legal-Carveout Retrieval
    let retriever = HybridRetriever::new(&index);
    let retrieval = retriever.retrieve(&question, cli.top_k.max(1), true, true);
    let retrieve_ms = retrieval.elapsed_ms;

    // 3. Pre-evaluate any CLI `--calc` expressions in pure-Rust exact arithmetic
    let mut calc_results: Vec<CalcResult> = cli
        .calc
        .iter()
        .map(|expr| evaluate_calc_expression(expr))
        .collect();

    // 4. Kai Epistemic Abstention Gate (short-circuits BEFORE any LLM call!)
    let gate = KaiAbstentionGate::default();
    let epistemic = gate.evaluate(&question, &retrieval, &index);

    let citations: Vec<Citation> = retrieval.spans.iter().map(|s| s.citation.clone()).collect();
    let carveout_citations: Vec<Citation> = retrieval
        .carveout_spans
        .iter()
        .map(|s| s.citation.clone())
        .collect();

    let mut api_calls = 0usize;
    let mut prompt_tokens = 0u64;
    let mut completion_tokens = 0u64;
    let mut reasoning_tokens = 0u64;
    let mut llm_ms = 0u64;
    let mut err_out: Option<String> = None;

    let hard_abstain = epistemic.should_abstain
        && (cli.strict_abstain
            || epistemic.missing_requirements.iter().any(|m| {
                m == "no_matching_spans_in_index" || m.starts_with("missing_identifier:")
            }));

    let ctx_budget = cli.context_chars.max(16_000);
    let (verdict, abstained, answer) = if hard_abstain {
        (
            "NOT_ATTEMPTED".to_string(),
            true,
            epistemic.abstention_message.clone(),
        )
    } else if cli.offline_retrieve_only {
        let evidence = build_evidence_context(&index, &retrieval, &calc_results, ctx_budget);
        let offline_ans = if let Some(last_ok) = calc_results.iter().rev().find(|c| c.ok) {
            format!(
                "{} (exact={})",
                last_ok.decimal_value.as_deref().unwrap_or(""),
                last_ok.exact_fraction.as_deref().unwrap_or("")
            )
        } else {
            evidence
        };
        ("RETRIEVED_OFFLINE".to_string(), false, offline_ans)
    } else {
        let evidence = build_evidence_context(&index, &retrieval, &calc_results, ctx_budget);
        let timeout = Duration::from_secs(cli.timeout_secs.max(5));
        let client = build_http_client(false, timeout)?;
        let url = resolve_chat_url(&cli.base_url);

        let doc_catalog: String = index
            .documents
            .values()
            .map(|d| {
                if d.header_preview.is_empty() {
                    format!(
                        "- {} ({} pages, {} tables, {} chars)",
                        d.source_name, d.page_count, d.table_count, d.char_count
                    )
                } else {
                    format!(
                        "- {} ({} pages, {} tables, {} chars) | Header: \"{}\"",
                        d.source_name, d.page_count, d.table_count, d.char_count, d.header_preview
                    )
                }
            })
            .collect::<Vec<_>>()
            .join("\n");

        let is_quant_query = is_quantitative_query(&question);
        let quant_notice = if is_quant_query {
            "\n\nQUANTITATIVE ARITHMETIC CHECK: This question involves numeric comparison, aggregation, percentage/ratio calculation, or ranking. Extract exact units directly from table headers (`$ in thousands` vs `$ in millions` vs `$ in billions` vs `%`) and exact fiscal periods, and emit `<calc>...</calc>` or `CALC(...)` for EVERY arithmetic step before finalizing."
        } else {
            ""
        };
        let gap_notice = if epistemic.should_abstain && !epistemic.missing_requirements.is_empty() {
            format!(
                "\n\nEPISTEMIC GROUNDING NOTICE (verify carefully; if hypothetical scenario apply document rules; if a table or figure is missing from this excerpt, emit `<search>...</search>` or `SCAN_DOCS(\"...\")` first): {}",
                epistemic.missing_requirements.join("; ")
            )
        } else {
            String::new()
        };
        let user_msg = format!(
            "ALL INDEXED DOCUMENTS ({} total, 0 dropped — searchable via `<search>keywords</search>` or 100%-recall `SCAN_DOCS(\"exact_term\")`):\n{doc_catalog}\n\n{evidence}{quant_notice}{gap_notice}\n\nQUESTION:\n{question}\n\nIf any needed table, company, quarter, or clause is missing above, emit `<search>keywords</search>` or `SCAN_DOCS(\"exact_term\")` to inspect the full corpus. Emit `<calc>...</calc>` or `CALC(...)` for every arithmetic step. Otherwise state the exact concise final answer upfront (with raw & scaled table units and exact fiscal period where relevant), followed by brief citations.",
            index.documents.len()
        );
        let mut messages = vec![
            json!({"role": "system", "content": DOC_SOLVE_SYSTEM_PROMPT}),
            json!({"role": "user", "content": user_msg}),
        ];

        let mut final_text = String::new();
        let mut search_rounds_used = 0usize;
        let mut quant_audit_done = false;
        let max_total_rounds = cli.max_search_rounds.min(3) + 2;
        let mut needs_final_pass = false;
        let mut search_feedback_history: Vec<String> = Vec::new();
        let mut calc_feedback_history: Vec<String> = Vec::new();

        for round_idx in 0..max_total_rounds {
            let max_tok_this =
                effective_doc_solve_max_tokens(cli.max_tokens, round_idx == max_total_rounds - 1);
            let pass = call_chat_streaming(
                &client,
                &url,
                &cli.api_key,
                &cli.model,
                cli.effort,
                max_tok_this,
                timeout,
                messages.clone(),
                false,
            )
            .await;
            api_calls += 1;
            prompt_tokens += pass.prompt_tokens;
            completion_tokens += pass.completion_tokens;
            reasoning_tokens += pass.reasoning_tokens;
            llm_ms += pass.wall_ms;
            if pass.error.is_some() {
                err_out = pass.error.clone();
                break;
            }
            let txt = pass.content.trim().to_string();
            if !txt.is_empty() {
                final_text = txt.clone();
            }

            let mut search_queries = extract_search_blocks(&txt);
            let scan_docs_queries = extract_scan_docs_blocks(&txt);
            let calc_exprs = extract_calc_blocks(&txt);
            let raw_has_tags = has_tool_tags(&txt);
            let preamble_stub = !raw_has_tags
                && search_queries.is_empty()
                && scan_docs_queries.is_empty()
                && calc_exprs.is_empty()
                && is_incomplete_tool_preamble(&txt);

            // Auto-rescue: if the model replied NOT_ATTEMPTED or emitted an incomplete search-intent
            // stub ("I still need ...") without emitting `<search>`/`SCAN_DOCS`, automatically query
            // the full zero-truncation Rust index using its own missing-evidence terms!
            if search_queries.is_empty()
                && scan_docs_queries.is_empty()
                && calc_exprs.is_empty()
                && (txt.contains("NOT_ATTEMPTED") || preamble_stub)
                && search_rounds_used < cli.max_search_rounds
            {
                let cleaned: String = txt
                    .replace("NOT_ATTEMPTED", " ")
                    .replace("Missing evidence:", " ")
                    .chars()
                    .take(400)
                    .collect();
                let rescue_q = format!("{question} {cleaned}");
                search_queries.push(rescue_q);
            } else if preamble_stub {
                needs_final_pass = true;
                break;
            }

            // Lightweight pure-Rust Self-Check / Arithmetic Audit Round:
            // When `is_quantitative_query(question)` is true and the model answered in its head
            // with `calc_count == 0` (and `max_search_rounds` allows 1 more round), send ONE
            // concise blind verification prompt to verify table units, fiscal periods, and math via `CALC(...)`.
            if search_queries.is_empty()
                && scan_docs_queries.is_empty()
                && calc_exprs.is_empty()
                && !raw_has_tags
            {
                if is_quant_query
                    && calc_results.is_empty()
                    && !quant_audit_done
                    && !txt.contains("NOT_ATTEMPTED")
                    && search_rounds_used < cli.max_search_rounds
                    && round_idx + 1 < max_total_rounds
                {
                    quant_audit_done = true;
                    search_rounds_used += 1;
                    messages.push(json!({"role": "assistant", "content": txt}));
                    messages.push(json!({
                        "role": "user",
                        "content": format!(
                            "ARITHMETIC & TABLE-UNIT SELF-CHECK (BLIND AUDIT):\n\
You answered a quantitative question without running any verified exact-math calculation (`<calc>...</calc>` or `CALC(...)`).\n\
Before finalizing your answer to:\n{question}\n\
1. Re-verify EVERY extracted figure against the verbatim table headers and rows above, explicitly checking unit scale (`$ in thousands` vs `$ in millions` vs `$ in billions` vs `%`) and exact fiscal/calendar quarter or period alignment.\n\
2. Emit `<calc>...</calc>` or `CALC(...)` for EVERY arithmetic step (differences, sums, trailing-12-month totals, YoY/QoQ % growth, ratios, margins, spreads, rankings) so the Rust rational sandbox verifies exact precision.\n\
3. If any required table, quarter, or document is missing, emit `<search>...</search>` or `SCAN_DOCS(\"exact_term\")` now. Otherwise emit your verified `CALC(...)` calls (or confirm the directly reported single table figure with exact units and citation)."
                        )
                    }));
                    continue;
                }
                break;
            }

            let mut calc_feedback = String::new();
            if !calc_exprs.is_empty() {
                calc_feedback.push_str("\n=== EXACT RUST RATIONAL VERIFICATION RESULTS ===\n");
                for expr in &calc_exprs {
                    let cr = evaluate_calc_expression(expr);
                    if cr.ok {
                        let dec = cr.decimal_value.as_deref().unwrap_or("");
                        let frac = cr.exact_fraction.as_deref().unwrap_or("");
                        calc_feedback.push_str(&format!(
                            "- `<calc>{}</calc>` => exact decimal: `{dec}`, exact fraction: `{frac}`\n",
                            cr.expression,
                        ));
                        calc_feedback_history.push(format!(
                            "- `{}` => exact decimal: `{dec}`, exact fraction: `{frac}`",
                            cr.expression,
                        ));
                    } else {
                        let cerr = cr.error.as_deref().unwrap_or("invalid");
                        calc_feedback.push_str(&format!(
                            "- `<calc>{}</calc>` => ERROR: {cerr}\n",
                            cr.expression,
                        ));
                        calc_feedback_history
                            .push(format!("- `{}` => ERROR: {cerr}", cr.expression));
                    }
                    calc_results.push(cr);
                }
            }

            let has_retrieval_calls = !search_queries.is_empty() || !scan_docs_queries.is_empty();
            // If we hit the final round OR search budget is exhausted with no remaining calc-only
            // round, NEVER return raw `<search>`, `SCAN_DOCS`, or `<calc>` syntax as the final answer!
            let search_exhausted =
                has_retrieval_calls && search_rounds_used >= cli.max_search_rounds;
            let on_last_round = round_idx + 1 >= max_total_rounds;
            if on_last_round || (search_exhausted && calc_exprs.is_empty()) {
                // Zero-LLM-cost pure-Rust retrieval & 100%-recall corpus scan (<2ms) so even
                // final-round search/scan terms enrich the clean no-tools synthesis prompt!
                if !scan_docs_queries.is_empty() {
                    let mut scan_block = format!(
                        "=== PURE-RUST SCAN_DOCS EXHAUSTIVE RESULTS ({}/{} docs scanned, 0 dropped) ===",
                        index.documents.len(),
                        index.documents.len()
                    );
                    for term in scan_docs_queries.iter().take(6) {
                        let clean_t = strip_stray_tool_blocks(term);
                        let entry = scan_corpus_for_term(&index, &clean_t, "tool_scan", 2);
                        scan_block.push('\n');
                        scan_block.push_str(&format_anchor_scan_entry(&entry, 8_000));
                    }
                    search_feedback_history.push(scan_block);
                }
                if !search_queries.is_empty() {
                    for sq in search_queries.iter().take(2) {
                        let clean_sq = strip_stray_tool_blocks(sq);
                        let sub_ret = retriever.retrieve(&clean_sq, 10, true, true);
                        let sub_ctx = build_evidence_context(&index, &sub_ret, &[], 20_000);
                        search_feedback_history.push(format!(
                            "-- Retrieved Excerpts (query: `{clean_sq}`) --\n{sub_ctx}"
                        ));
                    }
                }
                needs_final_pass = true;
                break;
            }

            let mut feedback = String::new();
            if has_retrieval_calls && search_rounds_used < cli.max_search_rounds {
                search_rounds_used += 1;
                if !scan_docs_queries.is_empty() {
                    let mut scan_block = format!(
                        "=== PURE-RUST SCAN_DOCS EXHAUSTIVE RESULTS ({}/{} docs scanned, 0 dropped) ===\n",
                        index.documents.len(),
                        index.documents.len()
                    );
                    for term in scan_docs_queries.iter().take(6) {
                        let clean_t = strip_stray_tool_blocks(term);
                        let entry = scan_corpus_for_term(&index, &clean_t, "tool_scan", 2);
                        scan_block.push_str(&format_anchor_scan_entry(&entry, 10_000));
                        scan_block.push('\n');
                    }
                    feedback.push_str(&scan_block);
                    search_feedback_history.push(scan_block);
                }
                if !search_queries.is_empty() {
                    feedback.push_str(
                        "=== PURE-RUST FULL-CORPUS SEARCH RESULTS (0 DOCS DROPPED) ===\n",
                    );
                    for sq in search_queries.iter().take(4) {
                        let clean_sq = strip_stray_tool_blocks(sq);
                        let sub_ret = retriever.retrieve(&clean_sq, 12, true, true);
                        let sub_ctx = build_evidence_context(&index, &sub_ret, &[], 28_000);
                        feedback.push_str(&format!("\n-- Query: `{clean_sq}` --\n{sub_ctx}\n"));
                        search_feedback_history.push(format!(
                            "-- Retrieved Excerpts (query: `{clean_sq}`) --\n{sub_ctx}"
                        ));
                    }
                }
            }
            feedback.push_str(&calc_feedback);

            if feedback.is_empty() {
                if raw_has_tags {
                    needs_final_pass = true;
                }
                break;
            }

            messages.push(json!({"role": "assistant", "content": txt}));
            let follow_up = if !calc_exprs.is_empty() && !has_retrieval_calls {
                format!(
                    "{feedback}\nUsing these exact Rust-verified arithmetic results (zero rounding error) and the verbatim citations above, state the exact concise final answer upfront (including both raw table unit and scaled unit when relevant, exact fiscal period, and rounded figure to the requested decimal places), followed by brief cited verification for:\n{question}\nDo not emit any further tool commands or XML tags."
                )
            } else if is_quant_query && calc_results.is_empty() {
                format!(
                    "{feedback}\nUsing ALL newly retrieved spans, exhaustive scan results, and tables above (plus earlier evidence), answer:\n{question}\nVerify exact table header units (`$ in thousands` vs `$ in millions` vs `%`) and emit `<calc>...</calc>` or `CALC(...)` for EVERY arithmetic step before stating the final answer."
                )
            } else {
                format!(
                    "{feedback}\nUsing ALL newly retrieved spans, exhaustive scan results, and tables above (plus earlier evidence), answer:\n{question}\nEmit `<calc>...</calc>` or `CALC(...)` for any arithmetic, or state the exact concise final answer upfront now without raw tool syntax."
                )
            };
            messages.push(json!({"role": "user", "content": follow_up}));
        }

        // Mandatory CLEAN NO-TOOLS final synthesis pass whenever search budget was exhausted,
        // the final round emitted tool tags, OR the current `final_text` would become empty or
        // an incomplete search-intent preamble after stripping raw tool tags.
        // Uses a strictly capped prompt (<= 88K chars) + server-side `"stop"` sequences on tool tags;
        // if attempt 0 hits a tool-tag stop at char 0 (empty) or emits an incomplete stub, retries
        // once with a stripped compact evidence summary (<= 48K chars) + `effort = None` + `temp = 0.0`.
        let stripped_current = strip_stray_tool_blocks(&final_text);
        let needs_clean_recovery = needs_final_pass
            || (has_tool_tags(&final_text)
                && (stripped_current.trim().is_empty()
                    || is_incomplete_tool_preamble(&stripped_current)))
            || is_incomplete_tool_preamble(&final_text);
        if needs_clean_recovery && err_out.is_none() {
            let final_max_tokens = effective_doc_solve_max_tokens(cli.max_tokens, true);
            for clean_attempt in 0..2 {
                let compact_mode = clean_attempt == 1;
                let char_cap = if compact_mode {
                    CLEAN_SYNTHESIS_COMPACT_MAX_CHARS
                } else {
                    CLEAN_SYNTHESIS_MAX_CHARS
                };
                let clean_messages = build_clean_final_synthesis_messages_with_budget(
                    &doc_catalog,
                    index.documents.len(),
                    &evidence,
                    &search_feedback_history,
                    &calc_feedback_history,
                    &question,
                    char_cap,
                    compact_mode,
                );
                let attempt_effort = if compact_mode {
                    DocSolveEffort::None
                } else {
                    cli.effort
                };
                let pass = call_chat_streaming(
                    &client,
                    &url,
                    &cli.api_key,
                    &cli.model,
                    attempt_effort,
                    final_max_tokens,
                    timeout,
                    clean_messages,
                    true,
                )
                .await;
                api_calls += 1;
                prompt_tokens += pass.prompt_tokens;
                completion_tokens += pass.completion_tokens;
                reasoning_tokens += pass.reasoning_tokens;
                llm_ms += pass.wall_ms;
                if pass.error.is_some() {
                    err_out = pass.error.clone();
                    break;
                }
                let txt = pass.content.trim().to_string();
                let stripped = if has_tool_tags(&txt) {
                    strip_stray_tool_blocks(&txt)
                } else {
                    txt.clone()
                };
                let hit_empty_or_stub = stripped.trim().is_empty()
                    || is_incomplete_tool_preamble(&stripped)
                    || (pass.hit_tool_tag_stop && stripped.chars().count() < 120);
                if !hit_empty_or_stub {
                    final_text = stripped;
                    break;
                }
                // On attempt 1 (final compact fallback), accept any non-empty non-tag prose if present;
                // never overwrite with raw tool tags.
                if compact_mode && !stripped.trim().is_empty() {
                    final_text = stripped;
                    break;
                }
            }
        }

        // Mathematically zero tool-tag leak guarantee: NEVER emit raw `<search>`, `<tool_call>`,
        // `<function=`, or `<calc>` tags in `final_text`.
        if has_tool_tags(&final_text) {
            let stripped = strip_stray_tool_blocks(&final_text);
            if !stripped.trim().is_empty() {
                final_text = stripped;
            } else if let Some(last_ok) = calc_results.iter().rev().find(|c| c.ok) {
                final_text = format!(
                    "Final Answer: {} (exact rational: {}).",
                    last_ok.decimal_value.as_deref().unwrap_or(""),
                    last_ok.exact_fraction.as_deref().unwrap_or("")
                );
            } else {
                final_text = "NOT_ATTEMPTED: Unable to synthesize a grounded answer from the retrieved evidence.".to_string();
            }
        }

        let is_model_abstain = final_text.contains("NOT_ATTEMPTED");
        (
            if is_model_abstain {
                "NOT_ATTEMPTED".to_string()
            } else {
                "ANSWERED".to_string()
            },
            is_model_abstain,
            final_text,
        )
    };

    let report = DocSolveReport {
        schema: "hanzo_gen_doc_solve_report/v1".to_string(),
        harness_assisted: true,
        model: cli.model.clone(),
        base_url: cli.base_url.clone(),
        offline_retrieve_only: cli.offline_retrieve_only,
        question,
        verdict,
        abstained,
        answer: answer.clone(),
        wall_ms: t_wall.elapsed().as_millis() as u64,
        index_ms: (index_ms * 1000.0).round() / 1000.0,
        retrieve_ms: (retrieve_ms * 1000.0).round() / 1000.0,
        llm_ms,
        docs_indexed: zt.docs_indexed,
        docs_dropped: zt.docs_dropped,
        total_chars: zt.total_chars,
        total_chunks: zt.total_chunks,
        total_tables: zt.total_tables,
        docs_covered: retrieval.docs_covered,
        hop2_terms: retrieval.hop2_terms,
        api_calls,
        prompt_tokens,
        completion_tokens,
        reasoning_tokens,
        epistemic_decision: epistemic,
        calc_results,
        citations,
        table_hits: retrieval.table_hits,
        carveout_citations,
        error: err_out,
    };

    if let Some(ref out_path) = cli.output {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(out_path, format!("{answer}\n"))
            .with_context(|| format!("writing answer to {}", out_path.display()))?;
    }

    if let Some(ref rpath) = cli.report_json {
        if let Some(parent) = rpath.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(
            rpath,
            format!("{}\n", serde_json::to_string_pretty(&report)?),
        )
        .with_context(|| format!("writing report JSON to {}", rpath.display()))?;
    }

    Ok(report)
}

/// Public in-process entrypoint alias for [`execute_doc_solve`].
pub async fn run_doc_solve(cli: &DocSolveCli) -> Result<DocSolveReport> {
    execute_doc_solve(cli).await
}

/// CLI entrypoint dispatched from `main.rs` for `gen doc-solve ...`.
pub async fn run_argv(argv: &[String]) -> Result<()> {
    let mut full = Vec::with_capacity(argv.len() + 1);
    full.push("gen doc-solve".to_string());
    full.extend_from_slice(argv);
    let cli = match DocSolveCli::try_parse_from(full) {
        Ok(cli) => cli,
        Err(err)
            if matches!(
                err.kind(),
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
            ) =>
        {
            print!("{err}");
            return Ok(());
        }
        Err(err) => return Err(err.into()),
    };

    let report = execute_doc_solve(&cli).await?;
    if cli.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        eprintln!(
            "[hanzo-gen doc-solve] verdict={} abstained={} docs={}/{} chunks={} tables={} calls={} tok={}/{} (rtok={}) idx={:.2}ms ret={:.2}ms wall={}ms",
            report.verdict,
            report.abstained,
            report.docs_covered.len(),
            report.docs_indexed,
            report.total_chunks,
            report.total_tables,
            report.api_calls,
            report.prompt_tokens,
            report.completion_tokens,
            report.reasoning_tokens,
            report.index_ms,
            report.retrieve_ms,
            report.wall_ms,
        );
        println!("{}", report.answer);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Pure-Rust Unit Tests & Speed Benchmarks
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Build a minimal valid uncompressed ZIP archive in memory for pure-Rust ZIP tests.
    fn make_test_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for &(name, data) in files {
            let local_off = out.len() as u32;
            let name_b = name.as_bytes();
            let sz = data.len() as u32;
            // Local file header (method 0 = stored)
            out.extend_from_slice(b"PK\x03\x04");
            out.extend_from_slice(&20u16.to_le_bytes()); // version
            out.extend_from_slice(&0u16.to_le_bytes()); // flags
            out.extend_from_slice(&0u16.to_le_bytes()); // method=0
            out.extend_from_slice(&0u16.to_le_bytes()); // time
            out.extend_from_slice(&0u16.to_le_bytes()); // date
            out.extend_from_slice(&0u32.to_le_bytes()); // crc32 (unused by reader)
            out.extend_from_slice(&sz.to_le_bytes());
            out.extend_from_slice(&sz.to_le_bytes());
            out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name_b);
            out.extend_from_slice(data);

            // Central directory header
            cd.extend_from_slice(b"PK\x01\x02");
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&sz.to_le_bytes());
            cd.extend_from_slice(&sz.to_le_bytes());
            cd.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&local_off.to_le_bytes());
            cd.extend_from_slice(name_b);
        }
        let cd_off = out.len() as u32;
        let cd_sz = cd.len() as u32;
        out.extend_from_slice(&cd);
        // EOCD
        out.extend_from_slice(b"PK\x05\x06");
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(files.len() as u16).to_le_bytes());
        out.extend_from_slice(&(files.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_sz.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn test_zero_truncation_and_250kb_speed_benchmark() {
        // Build a 10-document ~260KB multi-page corpus with a rare needle near the very end
        let mut docs = Vec::new();
        let filler_line = "Consolidated operational telemetry summary across regional colocation facilities and interconnection fabric nodes.\n";
        for d in 1..=10 {
            let mut body = String::with_capacity(27_000);
            body.push_str(&format!("# Document {d:02} Quarterly Report\n\n"));
            for page in 1..=5 {
                if page > 1 {
                    body.push('\x0c');
                }
                body.push_str(&format!("Section {d}.{page} Regional Metrics\n"));
                for _ in 0..48 {
                    body.push_str(filler_line);
                }
            }
            if d == 10 {
                body.push_str("\nFinal Audit Addendum: Clearance token ZRX-7741 authorizes capital tranche $42.5M.\n");
            }
            docs.push((format!("doc_{d:02}"), body));
        }

        let t0 = Instant::now();
        let mut index = DocumentIndex::default();
        for (id, body) in &docs {
            index.add_text_document(id, &format!("{id}.txt"), Some("text"), body, None);
        }
        let zt = index
            .verify_zero_truncation()
            .expect("zero truncation must hold");
        let idx_ms = t0.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(zt.docs_indexed, 10);
        assert_eq!(zt.docs_dropped, 0);
        assert!(
            zt.total_bytes >= 250_000,
            "corpus should be >=250KB, got {}",
            zt.total_bytes
        );
        assert!(zt.all_docs_100pct_covered);

        let retriever = HybridRetriever::new(&index);
        let ret = retriever.retrieve(
            "What capital tranche does ZRX-7741 authorize?",
            8,
            true,
            true,
        );
        assert!(
            ret.spans
                .iter()
                .any(|s| s.doc_id == "doc_10" && s.verbatim_quote.contains("ZRX-7741")),
            "exact needle ZRX-7741 at byte 250K+ must be retrieved"
        );
        eprintln!(
            "[bench 250KB] bytes={} chunks={} index_ms={:.2}ms retrieve_ms={:.2}ms",
            zt.total_bytes, zt.total_chunks, idx_ms, ret.elapsed_ms
        );
        // Release mode runs in <5ms; allow generous margin in unoptimized debug builds while asserting fast execution.
        #[cfg(not(debug_assertions))]
        assert!(
            idx_ms < 25.0,
            "250KB release indexing took {idx_ms:.2}ms (expected <25ms)"
        );
        #[cfg(debug_assertions)]
        assert!(
            idx_ms < 500.0,
            "250KB debug indexing unexpectedly slow: {idx_ms:.2}ms"
        );
    }

    #[test]
    fn test_equinix_qid22_exact_rational_and_table_scale() {
        // Exact rational arithmetic: ZERO float drift!
        let vars = HashMap::new();
        let diff = eval_exact_expr("ratio_diff(944_000_000, 12348, 936_000_000, 13046)", &vars)
            .expect("ratio_diff must evaluate");
        assert_eq!(diff.num, 94_712_000_000);
        assert_eq!(diff.den, 20_136_501);
        assert_eq!(diff.to_decimal_string(6), "4703.498388");

        let rounded = eval_exact_expr(
            "round_nearest(ratio_diff(944_000_000, 12348, 936_000_000, 13046), 1000)",
            &vars,
        )
        .expect("round_nearest must evaluate");
        assert_eq!(rounded, ExactRat::from_i128(5000));
        assert_eq!(rounded.to_decimal_string(2), "5000");

        // Also test <calc> tag extraction & pure-Rust verification
        let llm_draft = "Compute per-employee diff: <calc>round_nearest(ratio_diff(944_000_000, 12348, 936_000_000, 13046), 1000)</calc> USD.";
        let blocks = extract_calc_blocks(llm_draft);
        assert_eq!(blocks.len(), 1);
        let cr = evaluate_calc_expression(&blocks[0]);
        assert!(cr.ok);
        assert_eq!(cr.integer_value, Some(5000));
        assert_eq!(cr.decimal_value.as_deref(), Some("5000"));

        // Verify table parsing with unit-scale `($ in millions)` and accounting negative `($18.50)`
        let md_doc = "\
# Equinix Financial Summary ($ in millions)

| Metric | Q1 2023 | Q3 2023 |
| --- | --- | --- |
| Americas Revenue | $944 | $936 |
| Restructuring Charge | ($18.50) | ($12.25) |
| Operating Margin | 19.4% | 20.1% |
";
        let mut idx = DocumentIndex::default();
        idx.add_text_document(
            "equinix_q3",
            "equinix_q3.md",
            Some("markdown"),
            md_doc,
            None,
        );
        assert_eq!(idx.tables.len(), 1);
        let tb = &idx.tables[0];
        assert_eq!(tb.unit_label, "millions");
        assert_eq!(tb.unit_scale, ExactRat::from_i128(1_000_000));
        // Americas Revenue Q1 2023 = $944M -> scaled 944_000_000
        assert_eq!(tb.scaled_rows[0][1], Some(ExactRat::from_i128(944_000_000)));
        assert_eq!(tb.scaled_rows[0][2], Some(ExactRat::from_i128(936_000_000)));
        // Accounting negative `($18.50)` -> unscaled -18.5, scaled -18_500_000
        assert_eq!(tb.numeric_rows[1][1], Some(ExactRat::new(-37, 2).unwrap()));
        assert_eq!(tb.scaled_rows[1][1], Some(ExactRat::from_i128(-18_500_000)));
        // Percentage `19.4%` must NOT be multiplied by `millions`!
        assert_eq!(tb.scaled_rows[2][1], Some(ExactRat::new(97, 5).unwrap()));
    }

    #[test]
    fn test_eu_ai_act_qid80_legal_carveout_retrieval() {
        let eu_ai_act = "\
[Page 1]
CHAPTER I — GENERAL PROVISIONS
Article 2
Scope

Article 2(1) This Regulation applies to providers placing on the market or putting into service AI systems in the Union, irrespective of whether those providers are established within the Union or in a third country, and to deployers of AI systems located in the Union.

Article 2(2) For AI systems classified as high-risk in accordance with Article 6, specific obligations under Chapter III apply.

[Page 2]
Article 2(3) This Regulation does not apply to areas outside the scope of Union law, and shall not affect the competences of the Member States concerning national security.

Article 2(4) This Regulation shall not apply to public authorities in a third country nor to international organisations falling within the scope of this Regulation pursuant to paragraph 1, where those authorities or organisations use AI systems in the framework of international cooperation or agreements for law enforcement and judicial cooperation with the Union or with one or more Member States.
";
        let mut idx = DocumentIndex::new(420, 60);
        idx.add_text_document("eu_ai_act", "eu_ai_act.txt", Some("text"), eu_ai_act, None);
        idx.verify_zero_truncation().unwrap();

        let retriever = HybridRetriever::new(&idx);
        let q =
            "Does the EU AI Act apply to public authorities in a third country under Article 2?";
        let res = retriever.retrieve(q, 6, true, true);

        assert!(
            res.spans
                .iter()
                .any(|s| idx.chunks[s.chunk_idx].text.contains("Article 2(1)")),
            "Article 2(1) scope clause should be retrieved"
        );
        assert!(
            res.carveout_spans
                .iter()
                .any(|s| idx.chunks[s.chunk_idx].text.contains("Article 2(4)")),
            "dedicated carveout scan MUST surface Article 2(4) alongside Article 2(1)"
        );

        let gate = KaiAbstentionGate::default();
        let dec = gate.evaluate(q, &res, &idx);
        assert!(
            !dec.should_abstain,
            "EU AI Act query should be ANSWERABLE: {:?}",
            dec.missing_requirements
        );
        assert!(!dec.carveout_warnings.is_empty());
    }

    #[test]
    fn test_multihop_cross_document_entity_bridging() {
        let mut idx = DocumentIndex::default();
        idx.add_text_document(
            "doc_01",
            "doc_01_overview.txt",
            Some("text"),
            "Executive Program Registry:\nProject Kestrel is tracked internally under engineering code KST-904 for all FY2025 capital allocations.\n",
            None,
        );
        for d in 2..=8 {
            idx.add_text_document(
                &format!("doc_{d:02}"),
                &format!("doc_{d:02}_filler.txt"),
                Some("text"),
                &format!("Routine facilities inspection log #{d}. HVAC maintenance completed with zero downtime.\n"),
                None,
            );
        }
        idx.add_text_document(
            "doc_09",
            "doc_09_ledger.txt",
            Some("text"),
            "Capital Ledger Appendix:\nEngineering code KST-904 financial cap is $14,750,000 across three milestones.\n",
            None,
        );
        idx.add_text_document(
            "doc_10",
            "doc_10_notes.txt",
            Some("text"),
            "General office policy updates for regional campuses.\n",
            None,
        );
        idx.verify_zero_truncation().unwrap();

        let retriever = HybridRetriever::new(&idx);
        let q = "What is the approved budget for Project Kestrel?";
        let res = retriever.retrieve(q, 8, true, true);

        assert!(
            res.hop2_terms.iter().any(|t| t == "KST-904"),
            "Hop-2 bridge terms must extract KST-904, got {:?}",
            res.hop2_terms
        );
        assert!(
            res.spans.iter().any(|s| s.doc_id == "doc_01" && s.hop == 1),
            "Hop-1 must retrieve doc_01"
        );
        assert!(
            res.spans.iter().any(|s| s.doc_id == "doc_09"
                && s.hop == 2
                && s.verbatim_quote.contains("$14,750,000")),
            "Hop-2 must bridge KST-904 to doc_09 with budget $14,750,000; spans={:?}",
            res.spans
                .iter()
                .map(|s| (&s.doc_id, s.hop))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_kai_epistemic_abstention_absent_entity() {
        let mut idx = DocumentIndex::default();
        idx.add_text_document(
            "annual_2023",
            "annual_2023.txt",
            Some("text"),
            "Equinix reported 2023 consolidated revenue of $8,188 million across Americas, EMEA, and Asia-Pacific.\n",
            None,
        );
        idx.verify_zero_truncation().unwrap();

        let retriever = HybridRetriever::new(&idx);
        let gate = KaiAbstentionGate::default();

        // Absent entity, absent code, absent year -> MUST abstain with NOT_ATTEMPTED
        let absent_q =
            "What was the Q4 2029 revenue of Hyperion Orbital Dynamics under contract HYPR-999?";
        let ret = retriever.retrieve(absent_q, 6, true, true);
        let dec = gate.evaluate(absent_q, &ret, &idx);
        assert!(dec.should_abstain);
        assert_eq!(dec.verdict, "NOT_ATTEMPTED");
        assert!(dec.abstention_message.contains("NOT_ATTEMPTED"));
        assert!(
            dec.missing_requirements
                .iter()
                .any(|m| m.contains("HYPR-999")),
            "must report missing identifier HYPR-999: {:?}",
            dec.missing_requirements
        );
        assert!(
            dec.missing_requirements
                .iter()
                .any(|m| m.contains("Q4 2029") || m.contains("2029")),
            "must report missing period 2029: {:?}",
            dec.missing_requirements
        );
    }

    #[tokio::test]
    async fn test_offline_cli_zip_ingestion_and_abstention_zero_llm_calls() {
        let tmp = tempfile::tempdir().unwrap();
        let zip_path = tmp.path().join("bundle.zip");
        let zip_bytes = make_test_zip(&[
            (
                "doc_01.txt",
                b"Project Kestrel maps to engineering code KST-904.\n",
            ),
            ("doc_09.csv", b"Code,Approved Budget\nKST-904,$14750000\n"),
        ]);
        let mut f = std::fs::File::create(&zip_path).unwrap();
        f.write_all(&zip_bytes).unwrap();

        // 1. Offline retrieve + calc on grounded question (0 LLM calls)
        let cli_ok = DocSolveCli {
            docs: vec![zip_path.clone()],
            question: Some("What is the approved budget for Project Kestrel?".to_string()),
            question_file: None,
            base_url: "http://127.0.0.1:1".to_string(), // must never be contacted
            model: "offline".to_string(),
            api_key: String::new(),
            effort: DocSolveEffort::Medium,
            max_tokens: 512,
            timeout_secs: 10,
            top_k: 8,
            context_chars: 120_000,
            max_search_rounds: 2,
            offline_retrieve_only: true,
            strict_abstain: false,
            calc: vec![
                "yoy(120, 100)".to_string(),
                "pct_share(25, 200)".to_string(),
            ],
            output: None,
            report_json: None,
            json: true,
        };
        let rep_ok = execute_doc_solve(&cli_ok).await.unwrap();
        assert_eq!(rep_ok.api_calls, 0);
        assert_eq!(rep_ok.docs_indexed, 2);
        assert_eq!(rep_ok.docs_dropped, 0);
        assert!(!rep_ok.abstained);
        assert_eq!(rep_ok.verdict, "RETRIEVED_OFFLINE");
        assert_eq!(rep_ok.calc_results[0].decimal_value.as_deref(), Some("20"));
        assert_eq!(
            rep_ok.calc_results[1].decimal_value.as_deref(),
            Some("12.5")
        );

        // 2. Absent entity with offline_retrieve_only=false STILL makes 0 LLM calls!
        let cli_abstain = DocSolveCli {
            offline_retrieve_only: false,
            question: Some(
                "What is the revenue of Nonexistent Corp under ZZ-9999 in 2031?".to_string(),
            ),
            calc: Vec::new(),
            ..cli_ok
        };
        let rep_abs = execute_doc_solve(&cli_abstain).await.unwrap();
        assert_eq!(
            rep_abs.api_calls, 0,
            "Kai gate must short-circuit with 0 LLM calls"
        );
        assert!(rep_abs.abstained);
        assert_eq!(rep_abs.verdict, "NOT_ATTEMPTED");
    }

    #[test]
    fn test_exact_math_edge_cases_and_safety() {
        let vars = HashMap::new();
        assert_eq!(
            eval_exact_expr("sum(1.1, 2.2, 3.3)", &vars)
                .unwrap()
                .to_decimal_string(10),
            "6.6"
        );
        assert_eq!(
            eval_exact_expr("mean([10, 20, 30, 40])", &vars)
                .unwrap()
                .to_decimal_string(4),
            "25"
        );
        assert_eq!(
            eval_exact_expr("yoy(115, 100)", &vars)
                .unwrap()
                .to_decimal_string(4),
            "15"
        );
        assert_eq!(
            eval_exact_expr("pct_share(1, 3)", &vars)
                .unwrap()
                .to_decimal_string(4),
            "33.3333"
        );
        assert!(eval_exact_expr("1 / 0", &vars).is_err());
        assert!(eval_exact_expr("exec('bad')", &vars).is_err());
    }

    #[test]
    fn test_strip_xml_tag_blocks_and_has_tool_tags() {
        assert!(has_tool_tags("<search>revenue 2025</search>"));
        assert!(has_tool_tags("Result: <CALC>1 + 2</CALC>"));
        assert!(has_tool_tags(
            "<tool_call><function=search>Baum</search></tool_call>"
        ));
        assert!(!has_tool_tags("Revenue was $14.75 million."));
        assert_eq!(
            extract_search_blocks("<tool_call><function=search>Baum</search></tool_call>"),
            vec!["Baum".to_string()]
        );
        assert_eq!(
            extract_search_blocks("<tool_call><function=search><parameter=query>KST-904 budget</parameter></function></tool_call>"),
            vec!["KST-904 budget".to_string()]
        );
        assert_eq!(
            extract_search_blocks(
                r#"<tool_call>{"name":"search","arguments":{"query":"Baum Q4"}}</tool_call>"#
            ),
            vec!["Baum Q4".to_string()]
        );
        assert_eq!(
            extract_calc_blocks("<tool_call><function=calc>120 - 100</function></tool_call>"),
            vec!["120 - 100".to_string()]
        );
        assert_eq!(
            strip_stray_tool_blocks(
                "Final answer: $14.75 million. <tool_call><function=search>Baum</search></tool_call>"
            ),
            "Final answer: $14.75 million."
        );
        assert_eq!(
            strip_xml_tag_blocks("<SEARCH>q1</SEARCH> Answer: 42 <search>unclosed", "search"),
            "Answer: 42"
        );
    }

    #[tokio::test]
    async fn test_search_budget_exhausted_triggers_mandatory_final_answer_pass() {
        use std::sync::{
            atomic::{AtomicBool, AtomicUsize, Ordering},
            Arc,
        };
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let call_num = Arc::new(AtomicUsize::new(0));
        let saw_exhausted_prompt = Arc::new(AtomicBool::new(false));
        let call_num_srv = Arc::clone(&call_num);
        let saw_srv = Arc::clone(&saw_exhausted_prompt);

        let server = tokio::spawn(async move {
            for _ in 0..8 {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let cnum = Arc::clone(&call_num_srv);
                let sflag = Arc::clone(&saw_srv);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 65536];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]).to_string();
                    let idx = cnum.fetch_add(1, Ordering::SeqCst);

                    let content = if req.contains("Output plain text/markdown only.") {
                        let body_json: serde_json::Value = req
                            .find("\r\n\r\n")
                            .and_then(|p| serde_json::from_str(&req[p + 4..]).ok())
                            .unwrap_or(json!({}));
                        let msgs_ser = serde_json::to_string(&body_json["messages"]).unwrap();
                        assert!(
                            !msgs_ser.contains("<search>")
                                && !msgs_ser.contains("<tool_call>")
                                && !msgs_ser.contains("<calc>"),
                            "clean final synthesis messages must contain ZERO tool tags: {msgs_ser}"
                        );
                        let stops = body_json["stop"].as_array().expect(
                            "clean final synthesis request must include tool-tag stop sequences",
                        );
                        assert!(stops.iter().any(|v| v == "<search>"));
                        assert!(stops.iter().any(|v| v == "<tool_call>"));
                        assert!(stops.iter().any(|v| v == "<function="));
                        sflag.store(true, Ordering::SeqCst);
                        // Also include a stray `<tool_call>` in the reply to verify defensive stripping!
                        "The approved budget for Project Kestrel is $14,750,000. <tool_call><function=search>stray</search></tool_call>"
                    } else if idx == 0 {
                        // Native tool_call XML variant on round 0 (uses budget 1/1)
                        "<tool_call><function=search>KST-904 approved budget</search></tool_call>"
                    } else if idx == 1 {
                        // Plain search tag on round 1 (budget exhausted!)
                        "<search>KST-904 second query</search>"
                    } else {
                        "fallback"
                    };

                    let body = serde_json::json!({
                        "choices": [{
                            "message": {"content": content},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 20}
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                });
            }
        });

        let tmp = tempfile::tempdir().unwrap();
        let doc_path = tmp.path().join("doc.txt");
        std::fs::write(
            &doc_path,
            "Project Kestrel (code KST-904) has an approved budget of $14,750,000.\n",
        )
        .unwrap();

        let cli = DocSolveCli {
            docs: vec![doc_path],
            question: Some("What is the approved budget for Project Kestrel?".to_string()),
            question_file: None,
            base_url: format!("http://{addr}"),
            model: "mock-model".to_string(),
            api_key: String::new(),
            effort: DocSolveEffort::Low,
            max_tokens: 256,
            timeout_secs: 15,
            top_k: 4,
            context_chars: 20_000,
            max_search_rounds: 1,
            offline_retrieve_only: false,
            strict_abstain: false,
            calc: Vec::new(),
            output: None,
            report_json: None,
            json: true,
        };

        let rep = execute_doc_solve(&cli).await.unwrap();
        server.abort();

        assert!(
            saw_exhausted_prompt.load(Ordering::SeqCst),
            "must trigger mandatory final synthesis pass when search budget is exhausted"
        );
        assert_eq!(rep.api_calls, 3);
        assert!(!rep.abstained);
        assert_eq!(rep.verdict, "ANSWERED");
        assert!(
            rep.answer.contains("$14,750,000"),
            "expected final answer, got: {:?}",
            rep.answer
        );
        assert!(
            !rep.answer.to_ascii_lowercase().contains("<search>"),
            "final answer must never contain raw <search> tags: {:?}",
            rep.answer
        );
    }

    #[test]
    fn test_effective_doc_solve_max_tokens_does_not_clamp_to_1536() {
        assert_eq!(effective_doc_solve_max_tokens(2048, false), 2048);
        assert_eq!(effective_doc_solve_max_tokens(2048, true), 2048);
        assert_eq!(effective_doc_solve_max_tokens(4096, false), 4096);
        assert_eq!(effective_doc_solve_max_tokens(4096, true), 4096);
        assert_eq!(effective_doc_solve_max_tokens(8192, true), 8192);
        assert_eq!(effective_doc_solve_max_tokens(256, true), 256);
        assert_eq!(effective_doc_solve_max_tokens(0, true), 2048);
    }

    #[tokio::test]
    async fn test_doc_solve_final_synthesis_honors_4096_max_tokens_without_1536_clamp() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc, Mutex,
        };
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let call_num = Arc::new(AtomicUsize::new(0));
        let seen_max_tokens = Arc::new(Mutex::new(Vec::<u64>::new()));
        let call_num_srv = Arc::clone(&call_num);
        let seen_srv = Arc::clone(&seen_max_tokens);

        let server = tokio::spawn(async move {
            for _ in 0..8 {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let cnum = Arc::clone(&call_num_srv);
                let seen = Arc::clone(&seen_srv);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 65536];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]).to_string();
                    if let Some(body_start) = req.find("\r\n\r\n") {
                        if let Ok(v) =
                            serde_json::from_str::<serde_json::Value>(&req[body_start + 4..])
                        {
                            if let Some(mt) = v.get("max_tokens").and_then(|x| x.as_u64()) {
                                seen.lock().unwrap().push(mt);
                            }
                        }
                    }
                    let idx = cnum.fetch_add(1, Ordering::SeqCst);
                    let content = if req.contains("Output plain text/markdown only.") {
                        "Final multi-row synthesis: FY2025 budget is $14,750,000."
                    } else if idx == 0 {
                        "<search>KST-904 budget</search>"
                    } else {
                        "<search>KST-904 milestones</search>"
                    };
                    let body = serde_json::json!({
                        "choices": [{
                            "message": {"content": content},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 40, "completion_tokens": 15}
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                });
            }
        });

        let tmp = tempfile::tempdir().unwrap();
        let doc_path = tmp.path().join("doc.txt");
        std::fs::write(
            &doc_path,
            "Project Kestrel (code KST-904) has an approved FY2025 budget of $14,750,000.\n",
        )
        .unwrap();

        let cli = DocSolveCli {
            docs: vec![doc_path],
            question: Some("What is the approved FY2025 budget for Project Kestrel?".to_string()),
            question_file: None,
            base_url: format!("http://{addr}"),
            model: "mock-model".to_string(),
            api_key: String::new(),
            effort: DocSolveEffort::Low,
            max_tokens: 4096,
            timeout_secs: 15,
            top_k: 4,
            context_chars: 20_000,
            max_search_rounds: 1,
            offline_retrieve_only: false,
            strict_abstain: false,
            calc: Vec::new(),
            output: None,
            report_json: None,
            json: true,
        };

        let rep = execute_doc_solve(&cli).await.unwrap();
        server.abort();

        let observed = seen_max_tokens.lock().unwrap().clone();
        assert_eq!(rep.api_calls, 3);
        assert_eq!(observed.len(), 3);
        assert!(
            observed.iter().all(|&mt| mt == 4096),
            "all passes (including final synthesis) must honor max_tokens=4096 without 1536 clamp: {observed:?}"
        );
    }

    #[test]
    fn test_clean_final_synthesis_messages_have_zero_tool_tags_and_include_history() {
        let msgs = build_clean_final_synthesis_messages(
            "- crocs_euipo.pdf (12 pages, 1 tables, 18000 chars)",
            1,
            "[Initial Evidence] Crocs Inc v EUIPO ruling summary.",
            &[
                "-- Retrieved Excerpts (query: `Crocs Inc v EUIPO design invalidity`) --\nGeneral Court Case T-651/16 upheld invalidity due to prior disclosure.".to_string(),
                "-- Retrieved Excerpts (query: `Article 7 CDR prior disclosure`) --\nArticle 7(1) CDR applies where disclosure could reasonably become known in the EU.".to_string(),
            ],
            &[
                "- `120 - 100` => exact decimal: `20`, exact fraction: `20`".to_string(),
            ],
            "What did the General Court hold in Crocs Inc v EUIPO?",
        );

        assert_eq!(
            msgs.len(),
            2,
            "clean final synthesis must have ONLY system + user (zero assistant tool history)"
        );
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["role"], "user");

        let serialized = serde_json::to_string(&msgs).unwrap();
        let lower = serialized.to_ascii_lowercase();
        assert!(
            !lower.contains("<search"),
            "clean final prompt must contain ZERO <search> instructions/history: {serialized}"
        );
        assert!(
            !lower.contains("<tool_call"),
            "clean final prompt must contain ZERO <tool_call> instructions/history: {serialized}"
        );
        assert!(
            !lower.contains("<calc"),
            "clean final prompt must contain ZERO <calc> instructions/history: {serialized}"
        );

        // Must include initial evidence + ALL accumulated search snippets + ALL verified calcs + question
        assert!(serialized.contains("crocs_euipo.pdf"));
        assert!(serialized.contains("General Court Case T-651/16"));
        assert!(serialized.contains("Article 7(1) CDR"));
        assert!(serialized.contains("120 - 100"));
        assert!(serialized.contains("exact decimal: `20`"));
        assert!(serialized.contains("What did the General Court hold in Crocs Inc v EUIPO?"));
    }

    #[test]
    fn test_disallow_tool_tags_sends_stop_sequences_and_caps_clean_synthesis_prompt() {
        let dummy_msgs = vec![
            json!({"role": "system", "content": DOC_SOLVE_CLEAN_FINAL_SYSTEM_PROMPT}),
            json!({"role": "user", "content": "Question?"}),
        ];

        // 1. disallow_tool_tags = true -> includes exact stop sequences + temperature 0.0
        let body_disallowed = build_chat_request_body(
            "test-model",
            dummy_msgs.clone(),
            DocSolveEffort::Medium,
            2048,
            true,
        );
        let stops: Vec<&str> = body_disallowed["stop"]
            .as_array()
            .expect("stop array must be present when disallow_tool_tags=true")
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert!(
            stops.contains(&"<search>"),
            "missing <search> stop: {stops:?}"
        );
        assert!(
            stops.contains(&"<tool_call>"),
            "missing <tool_call> stop: {stops:?}"
        );
        assert!(
            stops.contains(&"<function="),
            "missing <function= stop: {stops:?}"
        );
        assert!(stops.contains(&"<calc>"), "missing <calc> stop: {stops:?}");
        assert_eq!(body_disallowed["temperature"], json!(0.0));

        // 2. disallow_tool_tags = false -> omits stop
        let body_allowed = build_chat_request_body(
            "test-model",
            dummy_msgs,
            DocSolveEffort::Medium,
            2048,
            false,
        );
        assert!(
            body_allowed.get("stop").is_none(),
            "normal tool-enabled rounds must not attach tool-tag stop sequences"
        );

        // 3. Oversized multi-round evidence (>250K chars with duplicates) is cleanly capped <= 88_000
        let big_initial = format!(
            "=== VERBATIM RETRIEVED SPANS ===\n--- Span #1 [doc_a | p.1 | L1-50] ---\n{}\n",
            "Alpha financial record line with exact figures.\n".repeat(2500)
        );
        let dup_span = format!(
            "-- Retrieved Excerpts (query: `revenue`) --\n--- Span #1 [doc_b | p.1 | L1-40] ---\n{}\n",
            "Beta earnings line item detail.\n".repeat(1200)
        );
        let search_history = vec![
            dup_span.clone(),
            dup_span.clone(),
            format!(
                "-- Retrieved Excerpts (query: `latest`) --\n--- Span #2 [doc_c | p.2 | L10-40] ---\n{}\n",
                "Gamma latest searched evidence line.\n".repeat(1200)
            ),
        ];
        let calcs = vec!["- `944 - 936` => exact decimal: `8`, exact fraction: `8`".to_string()];
        let q = "What is the exact verified difference between Alpha and Gamma?";

        let msgs_std = build_clean_final_synthesis_messages(
            "- doc_a.txt (10 pages, 2 tables, 90000 chars)",
            3,
            &big_initial,
            &search_history,
            &calcs,
            q,
        );
        let user_std = msgs_std[1]["content"].as_str().unwrap();
        assert!(
            user_std.chars().count() <= CLEAN_SYNTHESIS_MAX_CHARS,
            "clean synthesis prompt exceeded 88K cap: {} chars",
            user_std.chars().count()
        );
        assert!(user_std.contains(q), "question must always be preserved");
        assert!(
            user_std.contains("exact decimal: `8`"),
            "verified calc must always be preserved"
        );
        assert!(
            !has_tool_tags(user_std),
            "clean synthesis prompt must contain zero tool tags"
        );

        // 4. Compact fallback mode caps cleanly <= 48_000 chars with 'Final Answer:' instruction
        let msgs_compact = build_clean_final_synthesis_messages_with_budget(
            "- doc_a.txt (10 pages, 2 tables, 90000 chars)",
            3,
            &big_initial,
            &search_history,
            &calcs,
            q,
            CLEAN_SYNTHESIS_COMPACT_MAX_CHARS,
            true,
        );
        let user_compact = msgs_compact[1]["content"].as_str().unwrap();
        assert!(
            user_compact.chars().count() <= CLEAN_SYNTHESIS_COMPACT_MAX_CHARS,
            "compact fallback prompt exceeded 48K cap: {} chars",
            user_compact.chars().count()
        );
        assert!(user_compact.contains("Begin your reply immediately with 'Final Answer:'"));
        assert!(user_compact.contains(q));
        assert!(user_compact.contains("exact decimal: `8`"));
        assert!(!has_tool_tags(user_compact));
    }

    #[tokio::test]
    async fn test_clean_pass_stop_at_char0_triggers_compact_fallback_with_effort_none() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc, Mutex,
        };
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let call_num = Arc::new(AtomicUsize::new(0));
        let clean_reqs = Arc::new(Mutex::new(Vec::<serde_json::Value>::new()));
        let call_num_srv = Arc::clone(&call_num);
        let clean_reqs_srv = Arc::clone(&clean_reqs);

        let server = tokio::spawn(async move {
            for _ in 0..8 {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let cnum = Arc::clone(&call_num_srv);
                let creqs = Arc::clone(&clean_reqs_srv);
                tokio::spawn(async move {
                    let mut raw = Vec::new();
                    let mut tmp = [0u8; 8192];
                    let mut expected_total: Option<usize> = None;
                    loop {
                        let n = socket.read(&mut tmp).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        raw.extend_from_slice(&tmp[..n]);
                        if expected_total.is_none() {
                            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                                let hdr = String::from_utf8_lossy(&raw[..pos]);
                                let cl = hdr
                                    .lines()
                                    .find_map(|l| {
                                        let (k, v) = l.split_once(':')?;
                                        k.eq_ignore_ascii_case("content-length")
                                            .then(|| v.trim().parse::<usize>().ok())
                                            .flatten()
                                    })
                                    .unwrap_or(0);
                                expected_total = Some(pos + 4 + cl);
                            }
                        }
                        if let Some(tot) = expected_total {
                            if raw.len() >= tot {
                                break;
                            }
                        }
                    }
                    let req = String::from_utf8_lossy(&raw).to_string();
                    let body_json: serde_json::Value = req
                        .find("\r\n\r\n")
                        .and_then(|p| serde_json::from_str(&req[p + 4..]).ok())
                        .unwrap_or(json!({}));
                    let idx = cnum.fetch_add(1, Ordering::SeqCst);

                    let is_clean = body_json["messages"][0]["content"]
                        .as_str()
                        .is_some_and(|s| s.contains("Output plain text/markdown only."));

                    let resp_body = if !is_clean {
                        let content = if idx == 0 {
                            "<search>KST-904 budget</search>"
                        } else {
                            "<search>KST-904 second query</search>"
                        };
                        json!({
                            "choices": [{
                                "message": {"content": content},
                                "finish_reason": "stop"
                            }],
                            "usage": {"prompt_tokens": 50, "completion_tokens": 12}
                        })
                    } else {
                        let mut guard = creqs.lock().unwrap();
                        let clean_idx = guard.len();
                        guard.push(body_json);
                        drop(guard);

                        if clean_idx == 0 {
                            // Simulate server hitting `"stop": ["<search>", ...]` immediately at char 0!
                            json!({
                                "choices": [{
                                    "message": {"content": ""},
                                    "finish_reason": "stop",
                                    "stop_reason": "<search>"
                                }],
                                "usage": {"prompt_tokens": 60, "completion_tokens": 1}
                            })
                        } else {
                            // Compact fallback succeeds cleanly with grounded answer
                            json!({
                                "choices": [{
                                    "message": {"content": "Final Answer: Project Kestrel (KST-904) approved budget is $14,750,000."},
                                    "finish_reason": "stop"
                                }],
                                "usage": {"prompt_tokens": 45, "completion_tokens": 18}
                            })
                        }
                    }
                    .to_string();

                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                        resp_body.len()
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                });
            }
        });

        let tmp = tempfile::tempdir().unwrap();
        let doc_path = tmp.path().join("doc.txt");
        let mut big_doc =
            String::from("Project Kestrel (code KST-904) has an approved budget of $14,750,000.\n");
        for i in 0..1400 {
            big_doc.push_str(&format!(
                "Supplemental operational schedule row #{i:04}: regional infrastructure baseline details.\n"
            ));
        }
        std::fs::write(&doc_path, &big_doc).unwrap();

        let cli = DocSolveCli {
            docs: vec![doc_path],
            question: Some("What is the approved budget for Project Kestrel?".to_string()),
            question_file: None,
            base_url: format!("http://{addr}"),
            model: "mock-model".to_string(),
            api_key: String::new(),
            effort: DocSolveEffort::Medium,
            max_tokens: 1024,
            timeout_secs: 15,
            top_k: 32,
            context_chars: 120_000,
            max_search_rounds: 1,
            offline_retrieve_only: false,
            strict_abstain: false,
            calc: Vec::new(),
            output: None,
            report_json: None,
            json: true,
        };

        let rep = execute_doc_solve(&cli).await.unwrap();
        server.abort();

        let observed_clean = clean_reqs.lock().unwrap().clone();
        assert_eq!(
            observed_clean.len(),
            2,
            "expected 2 clean synthesis calls (initial + compact fallback after char-0 stop)"
        );
        assert_eq!(rep.api_calls, 4);
        assert!(!rep.abstained);
        assert_eq!(rep.verdict, "ANSWERED");
        assert!(rep.answer.contains("$14,750,000"));
        assert!(!has_tool_tags(&rep.answer));

        // Verify attempt 0 sent stop sequences and capped prompt <= 88K
        let stops0 = observed_clean[0]["stop"]
            .as_array()
            .expect("attempt 0 must include stop");
        assert!(stops0.iter().any(|v| v == "<search>"));
        assert!(stops0.iter().any(|v| v == "<tool_call>"));
        assert!(stops0.iter().any(|v| v == "<function="));
        assert_eq!(observed_clean[0]["reasoning_effort"], json!("medium"));
        let u0 = observed_clean[0]["messages"][1]["content"]
            .as_str()
            .unwrap();
        assert!(u0.chars().count() <= CLEAN_SYNTHESIS_MAX_CHARS);

        // Verify attempt 1 used compact <= 48K prompt + effort=none + temperature=0.0 + stop
        let stops1 = observed_clean[1]["stop"]
            .as_array()
            .expect("attempt 1 must include stop");
        assert!(stops1.iter().any(|v| v == "<search>"));
        assert_eq!(observed_clean[1]["reasoning_effort"], json!("none"));
        assert_eq!(observed_clean[1]["temperature"], json!(0.0));
        let u1 = observed_clean[1]["messages"][1]["content"]
            .as_str()
            .unwrap();
        assert!(
            u1.chars().count() <= CLEAN_SYNTHESIS_COMPACT_MAX_CHARS,
            "compact fallback prompt exceeded 48K chars: {}",
            u1.chars().count()
        );
        assert!(u1.contains("Begin your reply immediately with 'Final Answer:'"));
    }

    #[test]
    fn test_incomplete_search_preamble_detection_and_stray_calc_strip() {
        assert!(is_incomplete_tool_preamble(""));
        assert!(is_incomplete_tool_preamble(
            "I still need the verbatim Atlassian Cloud revenue growth figures for each quarter."
        ));
        assert!(is_incomplete_tool_preamble(
            "I need DLR's 2Q23 Adjusted EBITDA and Equinix's exact reconciliation figure."
        ));
        assert!(is_incomplete_tool_preamble(
            "Let me search for the balance sheet."
        ));
        assert!(!is_incomplete_tool_preamble(
            "Final Answer: Equinix earned $91,366 thousand more than Digital Realty."
        ));
        assert!(!is_incomplete_tool_preamble(
            "NOT_ATTEMPTED: Missing required period."
        ));
        assert_eq!(
            strip_stray_tool_blocks("Result is 60.8 acres. <calc>2.7 + 27 + 19</calc>"),
            "Result is 60.8 acres."
        );
        assert_eq!(strip_stray_tool_blocks("<calc>2.7 + 27</calc>"), "");
    }

    #[test]
    fn test_multidoc_statutory_code_diversity_header_preview_and_hop2_same_bundle() {
        // 1. Multi-doc statutory code variants (`section 133BXF`, `s133BXF`, `subsection 133BXF(4)`)
        //    across 16 documents with top_k=6 must surface ALL 6 matching documents AND cover all 16 docs!
        let mut idx = DocumentIndex::default();
        let variants = [
            ("sub_afca", "Australian Financial Complaints Authority (AFCA)\nWe note subsection 133BXF(4) extends the period to 2 years.\n"),
            ("sub_asic", "Australian Securities and Investments Commission (ASIC)\nUnder proposed s133BXF, contracts under $2,000 are presumed suitable.\n"),
            ("sub_earg", "Economic Abuse Reference Group\nRemove the rebuttable presumption under s133BXF of the Bill. Also s133BXF creates risk. Further s133BXF harms victims.\n"),
            ("sub_fbaa", "Finance Brokers Association of Australia Limited\nWe support the presumption in s133BXF for low cost credit.\n"),
            ("sub_hl", "Hamilton Locke\nFootnote 7: s 133BXF Treasury Laws Amendment Bill 2024.\n"),
            ("sub_zip", "Zip Co.\nIn relation to sections 133BXF and 133BXG, amend the threshold.\n"),
        ];
        for (did, body) in &variants {
            idx.add_text_document(did, &format!("{did}.txt"), Some("text"), body, None);
        }
        for i in 1..=10 {
            idx.add_text_document(
                &format!("other_{i:02}"),
                &format!("other_{i:02}.txt"),
                Some("text"),
                &format!("General Submission #{i:02}\nHearing Date: April 2, 2024\nNo mention of that clause.\n"),
                None,
            );
        }
        idx.verify_zero_truncation().unwrap();

        // Header preview must capture opening title/date metadata
        assert!(
            idx.documents["other_01"]
                .header_preview
                .contains("Hearing Date: April 2, 2024"),
            "header_preview should capture document opening metadata: {:?}",
            idx.documents["other_01"].header_preview
        );

        let retriever = HybridRetriever::new(&idx);
        let res = retriever.retrieve(
            "Which submissions explicitly mention section 133BXF by name?",
            6,
            true,
            false,
        );
        let covered: HashSet<&str> = res.spans.iter().map(|s| s.doc_id.as_str()).collect();
        for (did, _) in &variants {
            assert!(
                res.spans
                    .iter()
                    .any(|s| s.doc_id == *did && idx.chunks[s.chunk_idx].text.contains("133BXF")),
                "multi-doc exact statutory code diversity must surface {did}; covered={covered:?}"
            );
        }
        assert_eq!(
            covered.len(),
            16,
            "per-doc coverage floor must cover all 16 docs even when top_k=6 < n_docs=16"
        );

        // 2. Same-bundle Hop-2 bridging: even when Hop-1 already touches BOTH docs in a 2-doc bundle,
        //    an entity discovered in Doc A's Hop-1 chunk (e.g. `Melbourne`) must still bridge to an
        //    unseen table chunk in Doc B!
        let mut idx2 = DocumentIndex::new(500, 60);
        idx2.add_text_document(
            "doc_alpha",
            "alpha_report.txt",
            Some("text"),
            "Development Update 2023:\nNew built capacity added at M2 Melbourne (3MW) and S3 Sydney (4MW) during 2023.\n",
            None,
        );
        let mut doc_beta = String::from(
            "Beta Corp Overview:\nBeta Corp operates 310 global data centers across North America, EMEA, and Asia Pacific.\n",
        );
        for i in 0..25 {
            doc_beta.push_str(&format!(
                "Beta Corp data centers operational paragraph #{i:02} describing power efficiency and network peering metrics.\n"
            ));
        }
        for i in 0..15 {
            doc_beta.push_str(&format!(
                "Appendix footnote #{i:02}: regional currency translation and lease accounting boilerplate text.\n"
            ));
        }
        doc_beta.push_str(
            "\nAsia Pacific Regional Portfolio\n| Market | Sites |\n| --- | --- |\n| Sydney | 4 |\n| Melbourne | 2 |\n",
        );
        idx2.add_text_document(
            "doc_beta",
            "beta_supp.md",
            Some("markdown"),
            &doc_beta,
            None,
        );
        idx2.verify_zero_truncation().unwrap();

        let r2 = HybridRetriever::new(&idx2);
        let res2 = r2.retrieve(
            "For the cities where built capacity was added in 2023, how many data centers does Beta Corp operate?",
            6,
            true,
            false,
        );
        assert!(
            res2.hop2_terms
                .iter()
                .any(|t| t.eq_ignore_ascii_case("Melbourne") || t.eq_ignore_ascii_case("Sydney")),
            "Hop-2 must extract cross-doc city bridges even when Hop-1 touches all docs: {:?}",
            res2.hop2_terms
        );
        assert!(
            res2.spans.iter().any(|s| s.doc_id == "doc_beta"
                && idx2.chunks[s.chunk_idx].text.contains("Melbourne | 2")),
            "Hop-2 must bridge Melbourne/Sydney to Beta Corp's unseen city table chunk!"
        );
    }

    #[test]
    fn test_corpus_anchor_scan_100pct_recall_across_24_docs() {
        // Build 24 synthetic documents where specific anchors appear ONLY ONCE in scattered docs
        // (far beyond typical BM25 top-K=6) — verify 100% recall with ZERO dropped docs!
        let mut idx = DocumentIndex::default();
        let target_code_docs = [1usize, 4, 7, 11, 15, 19, 22, 24];
        for i in 1..=24 {
            let mut body = format!(
                "Consultation Submission #{i:02}\nOrganization: Entity_{i:02}\nGeneral policy commentary on consumer credit regulation.\n"
            );
            if target_code_docs.contains(&i) {
                if i % 2 == 0 {
                    body.push_str(&format!(
                        "Footnote: Refer to proposed s133BXF(4) regarding small credit threshold ($2,000) in doc {i:02}.\n"
                    ));
                } else {
                    body.push_str(&format!(
                        "Section 133BXF requires clear statutory guardrails for submission {i:02}.\n"
                    ));
                }
            }
            if i == 13 {
                body.push_str(
                    "Audit reconciliation: Exact settlement amount was $886.96 per account.\n",
                );
            }
            if i == 18 {
                body.push_str("Quarterly Margin Table:\n| Metric | Value |\n| --- | --- |\n| Operating Margin Shift | 13.5% |\n| Spread | 1.2% |\n");
            }
            if i == 21 {
                body.push_str("Footnote B: Margin expanded by 13.5 percent while fee spread narrowed by 1.2 percent.\n");
            }
            idx.add_text_document(
                &format!("sub_{i:02}"),
                &format!("submission_{i:02}.txt"),
                Some("text"),
                &body,
                None,
            );
        }
        idx.verify_zero_truncation().unwrap();

        // 1. Exhaustive statutory code scan across all 24 docs (100% recall of all 8 matching docs!)
        let q_code = "Which submissions explicitly mention section 133BXF by name?";
        let scan_code = corpus_anchor_scan(&idx, q_code);
        assert_eq!(scan_code.total_docs_scanned, 24);
        assert!(scan_code.is_exhaustive_query);
        let code_entry = scan_code
            .entries
            .iter()
            .find(|e| e.anchor.eq_ignore_ascii_case("133BXF"))
            .expect("must extract 133BXF anchor");
        assert_eq!(code_entry.matched_docs.len(), target_code_docs.len());
        let matched_ids: HashSet<String> = code_entry
            .matched_docs
            .iter()
            .map(|m| m.doc_id.clone())
            .collect();
        for &d in &target_code_docs {
            assert!(
                matched_ids.contains(&format!("sub_{d:02}")),
                "missing sub_{d:02} in exhaustive scan: {matched_ids:?}"
            );
        }

        // Verify evidence context injects bounded Exhaustive Anchor Scan table with all 8 filenames
        let retriever = HybridRetriever::new(&idx);
        let ret = retriever.retrieve(q_code, 6, true, false);
        let ctx = build_evidence_context(&idx, &ret, &[], 20_000);
        assert!(ctx.contains("EXHAUSTIVE WHOLE-CORPUS ANCHOR SCAN (24/24 docs scanned, 0 dropped)"));
        for &d in &target_code_docs {
            assert!(
                ctx.contains(&format!("submission_{d:02}.txt")),
                "evidence context must include submission_{d:02}.txt from exhaustive anchor table"
            );
        }

        // 2. Exact currency/decimal anchor (`$886.96`) found in doc 13 across 24 docs
        let scan_dollar =
            corpus_anchor_scan(&idx, "Which document reports the exact figure $886.96?");
        let dollar_entry = scan_dollar
            .entries
            .iter()
            .find(|e| e.anchor == "886.96")
            .expect("must extract 886.96 anchor from $886.96");
        assert_eq!(dollar_entry.matched_docs.len(), 1);
        assert_eq!(dollar_entry.matched_docs[0].doc_id, "sub_13");

        // 3. Exact percentage anchors (`13.5%` and `1.2%`) match both `%` and `percent` forms
        let scan_pct = corpus_anchor_scan(
            &idx,
            "Which documents cite a 13.5% shift and a 1.2% spread?",
        );
        let pct1 = scan_pct
            .entries
            .iter()
            .find(|e| e.anchor == "13.5%")
            .expect("must extract 13.5% anchor");
        let pct2 = scan_pct
            .entries
            .iter()
            .find(|e| e.anchor == "1.2%")
            .expect("must extract 1.2% anchor");
        assert_eq!(pct1.matched_docs.len(), 2);
        assert_eq!(pct2.matched_docs.len(), 2);
        assert!(pct1.matched_docs.iter().any(|m| m.doc_id == "sub_18"));
        assert!(pct1.matched_docs.iter().any(|m| m.doc_id == "sub_21"));
    }

    #[test]
    fn test_scan_docs_tool_parsing_execution_and_zero_leak_sanitization() {
        // 1. Parse SCAN_DOCS(...) in double quotes, single quotes, XML tag, and tool_call JSON/XML
        let sample = concat!(
            "Let me scan: SCAN_DOCS(\"133BXF\") and scan_docs('886.96') ",
            "and <scan_docs>rebuttable presumption</scan_docs> ",
            "and <tool_call><function=scan_docs>KST-904</function></tool_call>."
        );
        let parsed = extract_scan_docs_blocks(sample);
        assert_eq!(
            parsed,
            vec![
                "rebuttable presumption".to_string(),
                "KST-904".to_string(),
                "133BXF".to_string(),
                "886.96".to_string(),
            ]
        );

        // 2. Parse CALC(...) nested expressions and SEARCH("...")
        assert_eq!(
            extract_calc_blocks(
                "Step 1: CALC(round_nearest(ratio_diff(944, 12348, 936, 13046), 1000))"
            ),
            vec!["round_nearest(ratio_diff(944, 12348, 936, 13046), 1000)".to_string()]
        );
        assert_eq!(
            extract_search_blocks("Lookup: SEARCH(\"Q3 2023 Adjusted EBITDA\")"),
            vec!["Q3 2023 Adjusted EBITDA".to_string()]
        );

        // 3. Zero tool-leak detection & stripping for SCAN_DOCS, CALC, SEARCH — ZERO false positives on prose!
        assert!(has_tool_tags("Final Answer: 6 docs. SCAN_DOCS(\"133BXF\")"));
        assert!(has_tool_tags("<scan_docs>133BXF</scan_docs>"));
        assert!(has_tool_tags("Verified via CALC(944 - 936)"));
        assert!(has_tool_tags("SEARCH(\"revenue\")"));
        assert!(!has_tool_tags(
            "Final Answer: $91,366 thousand ($91.37 million) in Q3 2023."
        ));
        assert!(!has_tool_tags(
            "The search (conducted in Q2) confirmed calc(100%) was CSS."
        ));

        assert_eq!(
            strip_stray_tool_blocks("Final Answer: 6 submissions. SCAN_DOCS(\"133BXF\") <scan_docs>foo</scan_docs> CALC(1 + 2)"),
            "Final Answer: 6 submissions."
        );

        // 4. Direct execution of scan_corpus_for_term over 20 docs
        let mut idx = DocumentIndex::default();
        for i in 1..=20 {
            let text = if i == 3 || i == 17 {
                format!("Doc {i:02}: Exact clause alpha-omega-99 applies.\n")
            } else {
                format!("Doc {i:02}: Routine operational summary.\n")
            };
            idx.add_text_document(
                &format!("d{i:02}"),
                &format!("d{i:02}.txt"),
                Some("text"),
                &text,
                None,
            );
        }
        let res = scan_corpus_for_term(&idx, "alpha-omega-99", "tool_scan", 2);
        assert_eq!(res.total_docs_scanned, 20);
        assert_eq!(res.matched_docs.len(), 2);
        assert_eq!(res.matched_docs[0].doc_id, "d03");
        assert_eq!(res.matched_docs[1].doc_id, "d17");
    }

    #[tokio::test]
    async fn test_quantitative_query_detection_and_calc_zero_self_check_audit_round() {
        use std::sync::{
            atomic::{AtomicBool, AtomicUsize, Ordering},
            Arc,
        };
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        // 1. Unit assertions for `is_quantitative_query`
        assert!(is_quantitative_query(
            "What is the difference in Q3 2023 EBITDA between Company A and Company B?"
        ));
        assert!(is_quantitative_query(
            "Calculate the YoY percentage growth in revenue from FY2022 to FY2023."
        ));
        assert!(is_quantitative_query(
            "What was the trailing 12-month sum of operating income?"
        ));
        assert!(is_quantitative_query(
            "Rank the business segments by gross margin spread."
        ));
        assert!(is_quantitative_query(
            "How much more did Alpha earn than Beta?"
        ));
        assert!(!is_quantitative_query(
            "What is the approved budget for Project Kestrel?"
        ));
        assert!(!is_quantitative_query(
            "Does the EU AI Act apply to public authorities in a third country?"
        ));
        assert!(!is_quantitative_query(
            "Provide a summary of the board governance policy."
        )); // "summary" must NOT match "sum"!

        // 2. End-to-end mock server verifying:
        //    Round 0: model tries mental math with calc=0 ("$90,000 thousand")
        //    Round 1: Rust detects is_quantitative_query && calc_count == 0 -> sends blind ARITHMETIC & TABLE-UNIT SELF-CHECK
        //             model responds with `CALC(391366 - 300000)` and `SCAN_DOCS("Adjusted EBITDA")`
        //    Round 2: Rust evaluates exact rational math (`91366`) & exhaustive scan -> model emits clean verified final answer!
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let call_num = Arc::new(AtomicUsize::new(0));
        let saw_audit_prompt = Arc::new(AtomicBool::new(false));
        let saw_verified_calc_and_scan = Arc::new(AtomicBool::new(false));
        let call_num_srv = Arc::clone(&call_num);
        let saw_audit_srv = Arc::clone(&saw_audit_prompt);
        let saw_verified_srv = Arc::clone(&saw_verified_calc_and_scan);

        let server = tokio::spawn(async move {
            for _ in 0..8 {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let cnum = Arc::clone(&call_num_srv);
                let saudit = Arc::clone(&saw_audit_srv);
                let sver = Arc::clone(&saw_verified_srv);
                tokio::spawn(async move {
                    let mut raw = Vec::new();
                    let mut tmp = [0u8; 8192];
                    let mut expected_total: Option<usize> = None;
                    loop {
                        let n = socket.read(&mut tmp).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        raw.extend_from_slice(&tmp[..n]);
                        if expected_total.is_none() {
                            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                                let hdr = String::from_utf8_lossy(&raw[..pos]);
                                let cl = hdr
                                    .lines()
                                    .find_map(|l| {
                                        let (k, v) = l.split_once(':')?;
                                        k.eq_ignore_ascii_case("content-length")
                                            .then(|| v.trim().parse::<usize>().ok())
                                            .flatten()
                                    })
                                    .unwrap_or(0);
                                expected_total = Some(pos + 4 + cl);
                            }
                        }
                        if let Some(tot) = expected_total {
                            if raw.len() >= tot {
                                break;
                            }
                        }
                    }
                    let req = String::from_utf8_lossy(&raw).to_string();
                    let idx = cnum.fetch_add(1, Ordering::SeqCst);

                    let content = if idx == 0 {
                        // Round 0: Mental math mistake with zero CALC calls!
                        "Alpha earned roughly $90,000 thousand more than Beta in Q3 2023."
                    } else if idx == 1 {
                        if req.contains("ARITHMETIC & TABLE-UNIT SELF-CHECK") {
                            saudit.store(true, Ordering::SeqCst);
                        }
                        // Round 1: Model runs SCAN_DOCS and exact CALC(...)
                        "SCAN_DOCS(\"Adjusted EBITDA\")\nCALC(391366 - 300000)\nCALC(round(91366 / 1000, 2))"
                    } else {
                        if req.contains("exact decimal: `91366`")
                            && req.contains("PURE-RUST SCAN_DOCS EXHAUSTIVE RESULTS")
                        {
                            sver.store(true, Ordering::SeqCst);
                        }
                        "Final Answer: Alpha earned $91,366 thousand ($91.37 million) more in Q3 2023 Adjusted EBITDA than Beta [alpha_q3 | p.1 | L3]."
                    };

                    let body = json!({
                        "choices": [{
                            "message": {"content": content},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 55, "completion_tokens": 22}
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                });
            }
        });

        let tmp = tempfile::tempdir().unwrap();
        let doc_a = tmp.path().join("alpha_q3.md");
        let doc_b = tmp.path().join("beta_q3.md");
        std::fs::write(
            &doc_a,
            "# Alpha Corp Q3 2023 ($ in thousands)\n| Metric | Q3 2023 |\n| --- | --- |\n| Adjusted EBITDA | $391,366 |\n",
        )
        .unwrap();
        std::fs::write(
            &doc_b,
            "# Beta Corp Q3 2023 ($ in thousands)\n| Metric | Q3 2023 |\n| --- | --- |\n| Adjusted EBITDA | $300,000 |\n",
        )
        .unwrap();

        let cli = DocSolveCli {
            docs: vec![doc_a, doc_b],
            question: Some(
                "How much more Q3 2023 Adjusted EBITDA did Alpha earn than Beta? State the difference."
                    .to_string(),
            ),
            question_file: None,
            base_url: format!("http://{addr}"),
            model: "mock-model".to_string(),
            api_key: String::new(),
            effort: DocSolveEffort::Low,
            max_tokens: 512,
            timeout_secs: 15,
            top_k: 8,
            context_chars: 24_000,
            max_search_rounds: 2,
            offline_retrieve_only: false,
            strict_abstain: false,
            calc: Vec::new(),
            output: None,
            report_json: None,
            json: true,
        };

        let rep = execute_doc_solve(&cli).await.unwrap();
        server.abort();

        assert!(
            saw_audit_prompt.load(Ordering::SeqCst),
            "must trigger blind ARITHMETIC & TABLE-UNIT SELF-CHECK when is_quantitative_query && calc == 0"
        );
        assert!(
            saw_verified_calc_and_scan.load(Ordering::SeqCst),
            "must feed Rust-verified CALC and SCAN_DOCS results into follow-up round"
        );
        assert_eq!(rep.api_calls, 3);
        assert_eq!(rep.calc_results.len(), 2);
        assert_eq!(rep.calc_results[0].decimal_value.as_deref(), Some("91366"));
        assert_eq!(rep.calc_results[1].decimal_value.as_deref(), Some("91.37"));
        assert!(rep.answer.contains("$91,366 thousand ($91.37 million)"));
        assert!(!has_tool_tags(&rep.answer));
    }

    #[test]
    fn test_v7_normalize_search_text_smart_quotes_dashes_and_bold_matching() {
        let raw = "**Total stockholders’ equity** **12,024,000** **11,505,832**\n\
                   “Non–GAAP” — margin\u{00A0}45% and __Adjusted EBITDA__ minus −109";
        let norm = normalize_search_text(raw);
        assert!(norm.contains("Total stockholders' equity 12,024,000 11,505,832"));
        assert!(norm.contains("\"Non-GAAP\" - margin 45% and Adjusted EBITDA minus -109"));
        assert_eq!(
            raw.matches('\n').count(),
            norm.matches('\n').count(),
            "normalize_search_text must preserve newlines 1-to-1"
        );
        // Single underscore identifiers must remain intact
        assert_eq!(
            normalize_search_text("aa_lcr_6 and __bold__"),
            "aa_lcr_6 and bold"
        );

        let mut idx = DocumentIndex::default();
        idx.add_text_document(
            "eqix_q2",
            "Equinix Q2 2023.txt",
            Some("txt"),
            "**EQUINIX, INC.**\n\n\
             **Condensed Consolidated Balance Sheets**\n\n\
             **(in thousands)**\n\n\
             **June 30, 2023** **December 31, 2022**\n\n\
             Common stock 94 93\n\n\
             Retained earnings 3,430,654 2,964,838\n\n\
             Non-controlling interests (109) (134)\n\n\
             **Total stockholders’ equity** **12,024,000** **11,505,832**\n",
            None,
        );

        let ret = HybridRetriever::new(&idx);
        let q = "What was \"stockholders' equity\" at June 30, 2023?";
        let res = ret.retrieve(q, 8, true, false);
        assert!(
            res.spans.iter().any(|sp| sp.match_reasons.iter().any(|r| r.starts_with("exact_phrase:"))),
            "ASCII quoted phrase \"stockholders' equity\" must exact-match smart-apostrophe bold line: {:?}",
            res.spans
        );
        assert!(
            res.table_hits
                .iter()
                .any(|h| h.raw_value == "12,024,000" && h.unit_label == "thousands"),
            "search_tables must match smart-quote bold row label with exact value 12,024,000: {:?}",
            res.table_hits
        );

        let scan = scan_corpus_for_term(&idx, "stockholders' equity", "tool_scan", 2);
        assert_eq!(
            scan.matched_docs.len(),
            1,
            "SCAN_DOCS must match smart-apostrophe bold text"
        );
        assert!(
            scan.matched_docs[0].snippets[0].contains("**Total stockholders’ equity**"),
            "verbatim citation snippet must preserve raw source text: {:?}",
            scan.matched_docs[0].snippets
        );
    }

    #[test]
    fn test_v7_pdf_blank_line_financial_table_extraction_and_false_positive_guard() {
        let doc = "\
**EQUINIX, INC.**\n\n\
- Quarterly revenues increased 11% over the same quarter last year, to $2.0 billion, or 14% on a normalized basis.\n\n\
This is a long narrative prose paragraph exceeding two hundred and twenty characters that talks about historical revenues from 2022 and 2023 as well as capital expenditures of $1,338,724 and operating margins of 45% and diluted EPS of 0.19 across multiple regions without being a table at all.\n\n\
-----\n\n\
**EQUINIX, INC.**\n\n\
**Condensed Consolidated Balance Sheets**\n\n\
**(in thousands)**\n\n\
**(unaudited)**\n\n\
**June 30, 2023** **December 31, 2022**\n\n\
**Assets**\n\n\
Cash and cash equivalents $ 2,342,177 $ 1,906,421\n\n\
Assets held for sale — 84,316\n\n\
**Total assets** **$** **31,566,945** **$** **30,310,742**\n\n\
**Equinix stockholders’ equity:**\n\
Common stock 94 93\n\n\
Non-controlling interests (109) (134)\n\n\
**Total stockholders’ equity** **12,024,000** **11,505,832**\n\n\
-----\n\n\
**EQUINIX, INC.**\n\n\
**Condensed Consolidated Statements of Operations**\n\n\
**(in thousands, except per share data)**\n\n\
**Three Months Ended** **Six Months Ended**\n\n\
**June 30,**\n\n\
**2023**\n\n\
**March 31,**\n\n\
**2023**\n\n\
**Revenues** **2,018,408** **1,998,209**\n\n\
**Income from operations** **332,386** **384,121**\n\n\
**Net income** **207,013** **258,730**\n\n\
Diluted net income per share $ 2.21 $ 2.77\n\n\
Adjusted EBITDA margin 45% 44%\n";

        let mut idx = DocumentIndex::default();
        idx.add_text_document("eqix_test", "Equinix_Q2_2023.txt", Some("txt"), doc, None);
        assert_eq!(
            idx.tables.len(),
            2,
            "should extract exactly 2 PDF financial tables and 0 prose false positives; got {:?}",
            idx.tables
                .iter()
                .map(|t| (&t.table_id, &t.caption, t.rows.len()))
                .collect::<Vec<_>>()
        );

        let bs = &idx.tables[0];
        assert_eq!(bs.table_format, "pdf_numeric");
        assert_eq!(bs.unit_label, "thousands");
        assert_eq!(
            bs.headers,
            vec!["Metric", "June 30, 2023", "December 31, 2022"]
        );
        let eq_row_idx = bs
            .rows
            .iter()
            .position(|r| r[0] == "Total stockholders' equity")
            .expect("balance sheet must contain Total stockholders' equity row");
        assert_eq!(bs.rows[eq_row_idx][1], "12,024,000");
        assert_eq!(
            bs.numeric_rows[eq_row_idx][1].unwrap().to_decimal_string(2),
            "12024000"
        );
        assert_eq!(
            bs.scaled_rows[eq_row_idx][1].unwrap().to_decimal_string(2),
            "12024000000"
        );
        assert!(
            bs.raw_lines[eq_row_idx].contains("**Total stockholders’ equity**"),
            "raw_lines must preserve verbatim source line"
        );
        // Verify exact 1-based line number matches raw line in source document
        let cit = bs.row_citation(eq_row_idx);
        let src_line = doc.split('\n').nth(cit.line_start - 1).unwrap();
        assert_eq!(src_line, bs.raw_lines[eq_row_idx]);

        let ops = &idx.tables[1];
        assert_eq!(ops.unit_label, "thousands");
        assert_eq!(
            ops.headers,
            vec!["Metric", "June 30, 2023", "March 31, 2023"]
        );
        assert!(ops
            .rows
            .iter()
            .any(|r| r[0] == "Net income" && r[1] == "207,013"));
    }

    #[test]
    fn test_v7_asymmetric_multidoc_bundle_proportional_chunk_and_table_floor() {
        let mut idx = DocumentIndex::new(500, 80);

        // Two verbose documents with many matching chunks & tables
        for (doc_id, company) in [
            ("dlr_press", "Digital Realty Press"),
            ("dlr_supp", "Digital Realty Supp"),
        ] {
            let mut body = String::new();
            for sec in 1..=12 {
                body.push_str(&format!(
                    "# {company} Section {sec} (in thousands)\n\
                     Total stockholders' equity at June 30, 2023 for {company} section {sec} was reported cleanly.\n\
                     | Metric | June 30, 2023 | Dec 31, 2022 |\n\
                     | --- | --- | --- |\n\
                     | Total stockholders' equity | 17,621,{sec:03} | 16,500,{sec:03} |\n\
                     | Net income | 115,{sec:03} | 63,{sec:03} |\n\n"
                ));
            }
            idx.add_text_document(doc_id, &format!("{doc_id}.txt"), Some("txt"), &body, None);
        }

        // One smaller 3rd document with PDF-style blank-line tables & smart apostrophes
        let mut small_doc = String::new();
        for p in 1..=8 {
            small_doc.push_str(&format!(
                "**Equinix Q2 2023 Highlights Part {p}**\n\n\
                 Equinix (Nasdaq: EQIX) reported strong second quarter 2023 growth and $207 million net income in part {p} with consistent data center expansion across Americas, EMEA, and Asia-Pacific regions.\n\n"
            ));
        }
        small_doc.push_str(
            "**EQUINIX, INC.**\n\n\
             **Condensed Consolidated Balance Sheets**\n\n\
             **(in thousands)**\n\n\
             **June 30, 2023** **December 31, 2022**\n\n\
             Cash and cash equivalents $ 2,342,177 $ 1,906,421\n\n\
             **Total assets** **$** **31,566,945** **$** **30,310,742**\n\n\
             Non-controlling interests (109) (134)\n\n\
             **Total stockholders’ equity** **12,024,000** **11,505,832**\n",
        );
        idx.add_text_document(
            "eqix_small",
            "Equinix_Q2_2023.txt",
            Some("txt"),
            &small_doc,
            None,
        );

        let ret = HybridRetriever::new(&idx);
        let q =
            "What is the difference in total stockholders' equity at June 30, 2023 in thousands?";
        let res = ret.retrieve(q, 30, true, false);

        let eqix_chunks = res
            .spans
            .iter()
            .filter(|s| s.doc_id == "eqix_small")
            .count();
        assert!(
            eqix_chunks >= 6,
            "smaller 3rd doc must receive proportional floor chunks (not starved to 2); got {eqix_chunks}"
        );
        let eqix_table_hits = res
            .table_hits
            .iter()
            .filter(|h| h.doc_id == "eqix_small")
            .count();
        assert!(
            eqix_table_hits >= 1,
            "search_tables must include balanced table hits from smaller 3rd doc; got 0"
        );
        assert!(
            res.table_hits
                .iter()
                .take(12)
                .any(|h| h.doc_id == "eqix_small" && h.raw_value == "12,024,000"),
            "smaller 3rd doc's matching table row must appear near top of table_hits: {:?}",
            res.table_hits
                .iter()
                .take(12)
                .map(|h| (&h.doc_id, &h.row_label, &h.raw_value))
                .collect::<Vec<_>>()
        );

        // Even under a tight context budget, core-span promotion keeps smaller doc's evidence present
        let ctx = build_evidence_context(&idx, &res, &[], 12_000);
        assert!(
            ctx.contains("12,024,000"),
            "round-0 evidence packet must surface Equinix's 12,024,000 even under tight budget"
        );
    }

    #[test]
    fn test_v7_real_aa_lcr_equinix_offline_retrieval_if_present() {
        let dir =
            Path::new("/tmp/aa_lcr_extracted_data/extracted/lcr/Company_Documents/co_dc_2Q23");
        if !dir.exists() {
            return;
        }
        let mut idx = DocumentIndex::default();
        idx.add_path(dir).expect("index co_dc_2Q23");

        let eqix_doc = idx
            .documents
            .values()
            .find(|d| d.source_name.contains("Equinix"))
            .expect("Equinix doc must be indexed");
        assert!(
            eqix_doc.table_count >= 3,
            "Equinix Q2 2023 filing must parse >= 3 tables (was 0); got {}",
            eqix_doc.table_count
        );

        let ret = HybridRetriever::new(&idx);

        // aa_lcr_6: total stockholders' equity difference at June 30, 2023
        let q6 = "What is the difference in total stockholders' equity for the Nasdaq and NYSE listed company that are the primary focus of the documents, at June 30, 2023? Report your answer in thousands of dollars";
        let r6 = ret.retrieve(q6, 36, true, true);
        let ctx6 = build_evidence_context(&idx, &r6, &[], 120_000);
        assert!(
            r6.table_hits
                .iter()
                .any(|h| h.source_name.contains("Equinix") && h.raw_value == "12,024,000"),
            "aa_lcr_6 table_hits must contain Equinix 12,024,000"
        );
        assert!(
            ctx6.contains("12,024,000"),
            "aa_lcr_6 round-0 evidence packet must contain Equinix 12,024,000"
        );

        // aa_lcr_9: Q2 2023 profit difference
        let q9 = "How much more profit did the more profitable company make in the second quarter of 2023? Report your answer in thousands of dollars";
        let r9 = ret.retrieve(q9, 36, true, true);
        let ctx9 = build_evidence_context(&idx, &r9, &[], 120_000);
        assert!(
            ctx9.contains("207,013") || ctx9.contains("$207 million"),
            "aa_lcr_9 round-0 evidence packet must contain Equinix 207,013 or $207 million"
        );
        assert!(
            ctx9.contains("207,013") && ctx9.contains("$207 million"),
            "aa_lcr_9 round-0 evidence packet should surface BOTH Equinix 207,013 and $207 million"
        );
    }

    #[test]
    fn test_enterprise_xlsx_shared_strings_inline_styles_and_multi_sheet_tables() {
        let workbook_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
          xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="Revenue_Model" sheetId="1" r:id="rId1"/>
    <sheet name="Capex_Schedule" sheetId="2" r:id="rId2"/>
  </sheets>
</workbook>"#;

        let rels_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Target="/xl/worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Target="worksheets/sheet2.xml"/>
</Relationships>"#;

        let shared_strings_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="7" uniqueCount="7">
  <si><t>Aurora Eggs Financial Summary ($ in millions)</t></si>
  <si><t>Segment</t></si>
  <si><t>FY26 Revenue</t></si>
  <si><t>EBITDA Margin</t></si>
  <si><r><t>Foodstuffs </t></r><r><t>Retail</t></r></si>
  <si><t>Woolworths NZ</t></si>
  <si><t>Total Revenue</t></si>
</sst>"#;

        let styles_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <numFmts count="2">
    <numFmt numFmtId="164" formatCode="0.0%"/>
    <numFmt numFmtId="165" formatCode="yyyy-mm-dd"/>
  </numFmts>
  <cellXfs count="3">
    <xf numFmtId="0"/>
    <xf numFmtId="164"/>
    <xf numFmtId="165"/>
  </cellXfs>
</styleSheet>"#;

        let sheet1_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1"><c r="A1" t="s"><v>0</v></c></row>
    <row r="2"></row>
    <row r="3">
      <c r="A3" t="s"><v>1</v></c>
      <c r="B3" t="s"><v>2</v></c>
      <c r="C3" t="s"><v>3</v></c>
    </row>
    <row r="4">
      <c r="A4" t="s"><v>4</v></c>
      <c r="B4" t="n"><v>42.5</v></c>
      <c r="C4" s="1" t="n"><v>0.185</v></c>
    </row>
    <row r="5">
      <c r="A5" t="s"><v>5</v></c>
      <c r="B5" t="n"><v>31.25</v></c>
      <c r="C5" s="1" t="n"><v>0.162</v></c>
    </row>
    <row r="6">
      <c r="A6" t="s"><v>6</v></c>
      <c r="B6"><f>SUM(B4:B5)</f><v>73.75</v></c>
      <c r="C6" s="1"><v>0.175</v></c>
    </row>
  </sheetData>
</worksheet>"#;

        // Excel serial 46146 = 2026-05-04
        let sheet2_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1"><c r="A1" t="inlineStr"><is><t>Barn Conversion Capex Schedule (&#177;2% tolerance)</t></is></c></row>
    <row r="3">
      <c r="A3" t="inlineStr"><is><t>Project</t></is></c>
      <c r="B3" t="inlineStr"><is><t>Target Date</t></is></c>
      <c r="C3" t="inlineStr"><is><t>FY26 Capex</t></is></c>
    </row>
    <row r="4">
      <c r="A4" t="inlineStr"><is><t>Waikato Shed 4</t></is></c>
      <c r="B4" s="2" t="n"><v>46146</v></c>
      <c r="C4" t="n"><v>8.4</v></c>
    </row>
    <row r="5">
      <c r="A5" t="inlineStr"><is><t>Canterbury Grading Line</t></is></c>
      <c r="B5" s="2" t="n"><v>46200</v></c>
      <c r="C5" t="n"><v>4.1</v></c>
    </row>
  </sheetData>
</worksheet>"#;

        let xlsx_bytes = make_test_zip(&[
            ("xl/workbook.xml", workbook_xml.as_bytes()),
            ("xl/_rels/workbook.xml.rels", rels_xml.as_bytes()),
            ("xl/sharedStrings.xml", shared_strings_xml.as_bytes()),
            ("xl/styles.xml", styles_xml.as_bytes()),
            ("xl/worksheets/sheet1.xml", sheet1_xml.as_bytes()),
            ("xl/worksheets/sheet2.xml", sheet2_xml.as_bytes()),
        ]);

        let tmp = tempfile::tempdir().unwrap();
        let xlsx_path = tmp.path().join("aurora_model.xlsx");
        std::fs::write(&xlsx_path, &xlsx_bytes).unwrap();

        let mut idx = DocumentIndex::default();
        let docs = idx.add_path(&xlsx_path).unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].doc_type, "xlsx");
        assert_eq!(docs[0].page_count, 2, "two worksheets must map to 2 pages");
        assert_eq!(
            docs[0].table_count, 2,
            "both sheets must be indexed as structured tables"
        );
        idx.verify_zero_truncation().unwrap();

        let t1 = &idx.tables[0];
        assert_eq!(t1.section, "Sheet: Revenue_Model");
        assert_eq!(t1.unit_label, "millions");
        assert_eq!(t1.headers, vec!["Segment", "FY26 Revenue", "EBITDA Margin"]);
        assert_eq!(t1.rows[0], vec!["Foodstuffs Retail", "42.5", "18.5%"]);
        assert_eq!(t1.rows[2], vec!["Total Revenue", "73.75", "17.5%"]);
        assert_eq!(
            t1.scaled_rows[2][1].unwrap().to_decimal_string(2),
            "73750000"
        );

        let t2 = &idx.tables[1];
        assert_eq!(t2.section, "Sheet: Capex_Schedule");
        assert!(t2.caption.contains("±2%"));
        assert_eq!(t2.rows[0], vec!["Waikato Shed 4", "2026-05-04", "8.4"]);

        let ret = HybridRetriever::new(&idx);
        let res = ret.retrieve(
            "Aurora Eggs Foodstuffs Retail FY26 Revenue Waikato capex",
            8,
            true,
            true,
        );
        assert!(res.table_hits.iter().any(|h| h.raw_value == "42.5"));
        assert!(res.table_hits.iter().any(|h| h.raw_value == "8.4"));
    }

    #[test]
    fn test_enterprise_docx_paragraphs_headings_tables_and_footnotes() {
        let document_xml = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p>
      <w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
      <w:r><w:t>Project Albatross IC Memo</w:t></w:r>
    </w:p>
    <w:p>
      <w:r><w:t>Aurora Eggs supplies Foodstuffs &amp; Woolworths NZ across Waikato and Canterbury.</w:t></w:r>
    </w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Retailer</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Volume Share</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>FY26 Revenue (NZ$M)</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Foodstuffs</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>54.0%</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>38.6</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Woolworths NZ</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>36.5%</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>26.1</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
    <w:p>
      <w:r><w:t>Board review scheduled for May 2026.</w:t></w:r>
    </w:p>
  </w:body>
</w:document>"#;

        let footnotes_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:footnote w:type="separator" w:id="-1"><w:p><w:r><w:t>---</w:t></w:r></w:p></w:footnote>
  <w:footnote w:id="1"><w:p><w:r><w:t>Excludes foodservice distributor Bidfood volumes.</w:t></w:r></w:p></w:footnote>
</w:footnotes>"#;

        let docx_bytes = make_test_zip(&[
            ("word/document.xml", document_xml.as_bytes()),
            ("word/footnotes.xml", footnotes_xml.as_bytes()),
        ]);

        let tmp = tempfile::tempdir().unwrap();
        let docx_path = tmp.path().join("ic_memo.docx");
        std::fs::write(&docx_path, &docx_bytes).unwrap();

        let mut idx = DocumentIndex::default();
        let docs = idx.add_path(&docx_path).unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].doc_type, "docx");
        assert_eq!(
            docs[0].table_count, 1,
            "Word <w:tbl> must be indexed into tables"
        );
        assert!(docs[0]
            .headings
            .iter()
            .any(|h| h == "Project Albatross IC Memo"));
        idx.verify_zero_truncation().unwrap();

        let joined: String = idx
            .chunks
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(joined.contains("Foodstuffs & Woolworths NZ"));
        assert!(joined.contains("Excludes foodservice distributor Bidfood volumes."));
        assert_eq!(
            idx.tables[0].headers,
            vec!["Retailer", "Volume Share", "FY26 Revenue (NZ$M)"]
        );
        assert_eq!(idx.tables[0].rows[0], vec!["Foodstuffs", "54.0%", "38.6"]);
    }

    #[test]
    fn test_enterprise_eml_base64_qp_and_multipart_with_binary_skip() {
        // 1. Base64 single-part EML with RFC 2047 subject
        let plain_body = "Weekly note: Aurora Eggs FY26 capex budget is NZ$12.5M.";
        let b64_body = base64::engine::general_purpose::STANDARD.encode(plain_body);
        let subj_b64 =
            base64::engine::general_purpose::STANDARD.encode("Project Albatross — Weekly Update");
        let eml_b64 = format!(
            "From: Hugh Pemberton <hugh@halberd.com>\r\n\
             To: Deal Team <albatross@halberd.com>\r\n\
             Date: Tue, 12 May 2026 06:30:00 -0400\r\n\
             Subject: =?utf-8?B?{subj_b64}?=\r\n\
             Content-Type: text/plain; charset=\"utf-8\"\r\n\
             Content-Transfer-Encoding: base64\r\n\r\n\
             {b64_body}\r\n"
        );
        let parsed_b64 = extract_eml_text(eml_b64.as_bytes()).unwrap();
        assert!(parsed_b64.contains("Subject: Project Albatross — Weekly Update"));
        assert!(parsed_b64.contains("From: Hugh Pemberton <hugh@halberd.com>"));
        assert!(parsed_b64.contains("Aurora Eggs FY26 capex budget is NZ$12.5M."));

        // 2. Quoted-printable EML
        let eml_qp = "From: Daniel Reyes <daniel@halberd.com>\r\n\
            To: Team <team@halberd.com>\r\n\
            Subject: Kickoff Allocation\r\n\
            Date: Mon, 04 May 2026 08:31:12 -0400\r\n\
            Content-Type: text/plain; charset=\"utf-8\"\r\n\
            Content-Transfer-Encoding: quoted-printable\r\n\r\n\
            Foodstuffs contract renewal is due Q3=\r\n 2026 at NZ$8.50=2Fdozen.\r\n";
        let parsed_qp = extract_eml_text(eml_qp.as_bytes()).unwrap();
        assert!(parsed_qp.contains("Foodstuffs contract renewal is due Q3 2026 at NZ$8.50/dozen."));

        // 3. Nested multipart/related + multipart/alternative + inline PNG (binary must be skipped!)
        let eml_multi = "From: Iris Beaumont <iris@halberd.com>\r\n\
            To: deal-team@halberd.com\r\n\
            Subject: Value Chain Annex\r\n\
            Date: Wed, 13 May 2026 18:42:48 -0400\r\n\
            Content-Type: multipart/related; boundary=\"REL_BND\"; type=\"multipart/alternative\"\r\n\r\n\
            --REL_BND\r\n\
            Content-Type: multipart/alternative; boundary=\"ALT_BND\"\r\n\r\n\
            --ALT_BND\r\n\
            Content-Type: text/plain; charset=\"utf-8\"\r\n\
            Content-Transfer-Encoding: 7bit\r\n\r\n\
            Retailer EBITDA per dozen runs ~2.5x producer EBITDA.\r\n\
            --ALT_BND\r\n\
            Content-Type: text/html; charset=\"utf-8\"\r\n\r\n\
            <html><body><p>HTML duplicate body</p></body></html>\r\n\
            --ALT_BND--\r\n\
            --REL_BND\r\n\
            Content-Type: image/png; name=\"chart.png\"\r\n\
            Content-Transfer-Encoding: base64\r\n\r\n\
            iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk\r\n\
            --REL_BND--\r\n";
        let parsed_multi = extract_eml_text(eml_multi.as_bytes()).unwrap();
        assert!(parsed_multi.contains("Subject: Value Chain Annex"));
        assert!(parsed_multi.contains("Retailer EBITDA per dozen runs ~2.5x producer EBITDA."));
        assert!(
            !parsed_multi.contains("iVBORw0KGgo"),
            "binary PNG base64 must be excluded"
        );
    }

    #[test]
    fn test_enterprise_json_slack_export_and_structured_records() {
        let tmp = tempfile::tempdir().unwrap();
        let slack_root = tmp.path().join("slack_export");
        let ch_dir = slack_root.join("albatross-deal");
        std::fs::create_dir_all(&ch_dir).unwrap();

        let users_json = r#"[
          {"id": "U001", "real_name": "Hugh Pemberton", "tz": "America/New_York", "profile": {"title": "Managing Partner", "email": "hugh@halberd.com"}},
          {"id": "U002", "real_name": "Vivian Holst", "tz": "Pacific/Auckland", "profile": {"title": "Sector Partner", "email": "vivian@halberd.com"}}
        ]"#;
        let channels_json = r#"[
          {"id": "C0ALB001", "name": "albatross-deal", "purpose": {"value": "Aurora Eggs deal execution"}, "topic": {"value": "IC memo due Friday"}, "members": ["U001", "U002"]}
        ]"#;
        let messages_json = r#"[
          {"type": "message", "user": "U001", "text": "<@U002> confirm Aurora Eggs FY26 revenue &amp; capex in <#C0ALB001|albatross-deal>.", "ts": "1777898520.868599"},
          {"type": "message", "user": "U002", "text": "Confirmed: NZ$73.75M revenue and NZ$12.5M capex.", "ts": "1777898610.525219", "thread_ts": "1777898520.868599"}
        ]"#;
        let records_json = r#"[
          {"sku": "Free-Range 12pk", "retailer": "Foodstuffs", "price_nzd": 8.50},
          {"sku": "Barn 12pk", "retailer": "Woolworths NZ", "price_nzd": 7.00}
        ]"#;

        std::fs::write(slack_root.join("users.json"), users_json).unwrap();
        std::fs::write(slack_root.join("channels.json"), channels_json).unwrap();
        std::fs::write(ch_dir.join("2026-05-04.json"), messages_json).unwrap();
        std::fs::write(tmp.path().join("retail_prices.json"), records_json).unwrap();

        let mut idx = DocumentIndex::default();
        let docs = idx.add_path(tmp.path()).unwrap();
        assert_eq!(docs.len(), 4);
        idx.verify_zero_truncation().unwrap();

        let msg_doc = idx
            .documents
            .get("albatross-deal_2026-05-04")
            .expect("Slack daily log must include channel prefix in doc_id");
        assert_eq!(msg_doc.doc_type, "json");
        let msg_text: String = idx.doc_chunk_indices["albatross-deal_2026-05-04"]
            .iter()
            .map(|&ci| idx.chunks[ci].text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(msg_text.contains("# Slack Channel: #albatross-deal (2026-05-04)"));
        assert!(msg_text.contains("Hugh Pemberton (U001)"));
        assert!(msg_text.contains("@Vivian Holst"));
        assert!(msg_text.contains("#albatross-deal"));
        assert!(msg_text.contains("[thread reply]"));
        assert!(msg_text.contains("2026-05-04"));
        assert!(msg_text.contains("revenue & capex"));

        // users.json, channels.json, and flat retail_prices.json should all register structured tables!
        assert!(idx.documents["users"].table_count >= 1);
        assert!(idx.documents["channels"].table_count >= 1);
        assert!(idx.documents["retail_prices"].table_count >= 1);
    }

    #[test]
    fn test_enterprise_html_ics_and_nested_zip_ingestion() {
        let html = r#"<!DOCTYPE html>
<html lang="en">
<head>
  <title>Aurora Eggs &mdash; NZ Producer</title>
  <meta name="description" content="Family-owned NZ egg producer since 1954.">
  <style>body { color: #333; }</style>
  <script>window.__secret_noise = "DO_NOT_INDEX_SCRIPT";</script>
</head>
<body>
  <!-- HTML comment noise -->
  <h1>Farm Overview</h1>
  <p>Supplying Foodstuffs &amp; Woolworths NZ with &#177;2% variance.</p>
  <table class="facts">
    <tr><th>Region</th><th>Birds (000s)</th></tr>
    <tr><td>Waikato</td><td>420</td></tr>
    <tr><td>Canterbury</td><td>285</td></tr>
  </table>
</body>
</html>"#;

        let ics = "BEGIN:VCALENDAR\r\n\
VERSION:2.0\r\n\
X-WR-CALNAME:Project Albatross Kickoff Week\r\n\
X-WR-TIMEZONE:America/New_York\r\n\
BEGIN:VEVENT\r\n\
DTSTART;TZID=America/New_York:20260508T130000\r\n\
DTEND;TZID=America/New_York:20260508T150000\r\n\
summary:Project Albatross - Kickoff\r\n\
LOCATION:Boardroom 2 / Zoom\r\n\
description:Project kickoff. Hugh in person\\, Vivian dialling\r\n  from Auckland.\r\n\
ORGANIZER;CN=Daniel Reyes:mailto:daniel.reyes@halberd.com\r\n\
ATTENDEE;CN=Vivian Holst;ROLE=REQ-PARTICIPANT:mailto:vivian.holst@halberd.com\r\n\
END:VEVENT\r\n\
END:VCALENDAR\r\n";

        let tmp = tempfile::tempdir().unwrap();
        let html_path = tmp.path().join("snapshot.html");
        let ics_path = tmp.path().join("kickoff.ics");
        std::fs::write(&html_path, html).unwrap();
        std::fs::write(&ics_path, ics).unwrap();

        let mut idx = DocumentIndex::default();
        idx.add_path(&html_path).unwrap();
        idx.add_path(&ics_path).unwrap();
        idx.verify_zero_truncation().unwrap();

        let html_text: String = idx.doc_chunk_indices["snapshot"]
            .iter()
            .map(|&ci| idx.chunks[ci].text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(html_text.contains("# Aurora Eggs — NZ Producer"));
        assert!(html_text.contains("Family-owned NZ egg producer since 1954."));
        assert!(html_text.contains("Foodstuffs & Woolworths NZ with ±2% variance."));
        assert!(!html_text.contains("DO_NOT_INDEX_SCRIPT"));
        assert!(!html_text.contains("color: #333"));
        assert!(!html_text.contains("HTML comment noise"));
        assert_eq!(idx.documents["snapshot"].table_count, 1);
        assert_eq!(idx.tables[0].rows[0], vec!["Waikato", "420"]);
        assert_eq!(
            idx.tables[0].scaled_rows[0][1]
                .unwrap()
                .to_decimal_string(0),
            "420000"
        );

        let ics_text: String = idx.doc_chunk_indices["kickoff"]
            .iter()
            .map(|&ci| idx.chunks[ci].text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(ics_text.contains("# Calendar: Project Albatross Kickoff Week"));
        assert!(ics_text.contains("## Event: Project Albatross - Kickoff"));
        assert!(ics_text.contains("Start: 2026-05-08 13:00 (America/New_York)"));
        assert!(ics_text.contains("Organizer: Daniel Reyes <daniel.reyes@halberd.com>"));
        assert!(ics_text.contains("Vivian dialling from Auckland."));

        // Also verify nested ZIP archive containing HTML + ICS + EML indexes all entries cleanly
        let zip_bytes = make_test_zip(&[
            ("site.html", html.as_bytes()),
            ("cal.ics", ics.as_bytes()),
            (
                "note.eml",
                b"Subject: Quick Note\r\nFrom: a@b.com\r\n\r\nHello Aurora.",
            ),
        ]);
        let zip_path = tmp.path().join("dataroom.zip");
        std::fs::write(&zip_path, &zip_bytes).unwrap();
        let mut zidx = DocumentIndex::default();
        let zdocs = zidx.add_path(&zip_path).unwrap();
        assert_eq!(zdocs.len(), 3);
        zidx.verify_zero_truncation().unwrap();
    }
}
