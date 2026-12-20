//! `hanzo eval verify`: the twelve ordered checks of a run receipt.
//!
//! Each check is a pure function of the receipt and, where it needs one, a snapshot of the ledger,
//! and answers pass, fail, unknown or skip. Unknown never passes. The verifier never reads
//! `receipt.stats`, except to compare it with what it recomputes.

use std::collections::BTreeMap;

use serde_json::{json, Map, Value};

use super::chain::Chain;
use super::ledger::Ledger;
use super::regrade::Regrader;

mod fold;
mod identity;
mod level;
mod regrade;
mod rsi;
mod stats;

pub use fold::Verdict;
pub use stats::sign_test_ppm;

use super::hash::sha256;

/// What `verify` is given besides the receipt. An absent ledger reads `unknown` where it is needed;
/// an absent chain or regrader leaves the run unattested. A reader that is not from the network does the same.
pub struct Inputs<'a> {
    pub ledger: Option<&'a dyn Ledger>,
    pub chain: Option<&'a dyn Chain>,
    pub regrade: Option<&'a dyn Regrader>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Pass,
    Fail,
    Unknown,
    Skip,
}

impl State {
    pub fn as_str(self) -> &'static str {
        match self {
            State::Pass => "pass",
            State::Fail => "fail",
            State::Unknown => "unknown",
            State::Skip => "skip",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Check {
    pub id: u8,
    pub name: &'static str,
    pub rule: &'static str,
    pub state: State,
    pub evidence: Value,
    pub reasons: Vec<String>,
}

impl Check {
    pub fn to_json(&self) -> Value {
        json!({"id": self.id, "name": self.name, "state": self.state.as_str(), "rule": self.rule, "evidence": self.evidence, "reasons": self.reasons})
    }
}

/// A check being built: reasons it failed, reasons it could not be decided, and its evidence.
pub(crate) struct Out {
    id: u8,
    name: &'static str,
    rule: &'static str,
    fails: Vec<String>,
    unknowns: Vec<String>,
    evidence: Map<String, Value>,
}

impl Out {
    pub fn new(id: u8, name: &'static str, rule: &'static str) -> Self {
        Self { id, name, rule, fails: Vec::new(), unknowns: Vec::new(), evidence: Map::new() }
    }
    pub fn fail(&mut self, why: impl Into<String>) {
        self.fails.push(why.into());
    }
    pub fn unknown(&mut self, why: impl Into<String>) {
        self.unknowns.push(why.into());
    }
    pub fn ev(&mut self, key: &str, value: Value) {
        self.evidence.insert(key.to_string(), value);
    }
    pub fn skip(self, why: &str) -> Check {
        Check { id: self.id, name: self.name, rule: self.rule, state: State::Skip, evidence: Value::Object(self.evidence), reasons: vec![why.to_string()] }
    }
    /// The check that decides a level: a violation fails, a fact not shown only keeps the level down.
    pub fn done_level(self) -> Check {
        let state = if !self.fails.is_empty() {
            State::Fail
        } else if !self.unknowns.is_empty() {
            State::Skip
        } else {
            State::Pass
        };
        let reasons = capped(self.fails).into_iter().chain(capped(self.unknowns)).collect();
        Check { id: self.id, name: self.name, rule: self.rule, state, evidence: Value::Object(self.evidence), reasons }
    }
    pub fn done(self) -> Check {
        let state = if !self.fails.is_empty() {
            State::Fail
        } else if !self.unknowns.is_empty() {
            State::Unknown
        } else {
            State::Pass
        };
        let reasons = capped(self.fails).into_iter().chain(capped(self.unknowns)).collect();
        Check { id: self.id, name: self.name, rule: self.rule, state, evidence: Value::Object(self.evidence), reasons }
    }
}

/// Offending items can be many: the first twenty are enough to act on, and the rest are counted.
fn capped(mut why: Vec<String>) -> Vec<String> {
    let more = why.len().saturating_sub(20);
    why.truncate(20);
    if more > 0 {
        why.push(format!("and {more} more"));
    }
    why
}

pub(crate) fn st(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}

pub(crate) fn num(v: &Value) -> u64 {
    v.as_u64().unwrap_or(0)
}

pub(crate) fn list(v: &Value) -> &[Value] {
    v.as_array().map(Vec::as_slice).unwrap_or(&[])
}

/// Days from 1970-01-01 to a proleptic Gregorian date (Hinnant's `days_from_civil`).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

/// Epoch nanoseconds of a time written `YYYY-MM-DDTHH:MM:SS[.f]` with one to nine fraction digits and
/// `Z` or `+HH:MM`/`-HH:MM`: capital `T` and `Z`, years 0001 to 9999, a real calendar date, seconds
/// 00 to 59 (no leap second), an offset under 24 hours. Anything else is no time, in the Python mirror too.
pub(crate) fn epoch_ns(s: &str) -> Option<i128> {
    let b = s.as_bytes();
    if b.len() < 20 || [(4, b'-'), (7, b'-'), (10, b'T'), (13, b':'), (16, b':')].iter().any(|(i, c)| b[*i] != *c) {
        return None;
    }
    let digits = |from: usize, n: usize| -> Option<i64> {
        let t = s.get(from..from + n)?;
        t.bytes().all(|c| c.is_ascii_digit()).then(|| t.parse().ok()).flatten()
    };
    let (y, mo, d, h, mi, se) = (digits(0, 4)?, digits(5, 2)?, digits(8, 2)?, digits(11, 2)?, digits(14, 2)?, digits(17, 2)?);
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let month_days = [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    if y < 1 || !(1..=12).contains(&mo) || d < 1 || d > month_days[(mo - 1) as usize] || h > 23 || mi > 59 || se > 59 {
        return None;
    }
    let mut i = 19;
    let mut frac: i128 = 0;
    if b[i] == b'.' {
        let n = b[i + 1..].iter().take_while(|c| c.is_ascii_digit()).count();
        if n == 0 || n > 9 {
            return None;
        }
        frac = s.get(i + 1..i + 1 + n)?.parse::<i128>().ok()? * 10i128.pow(9 - n as u32);
        i += 1 + n;
    }
    let offset = match s.get(i..)? {
        "Z" => 0,
        t if t.len() == 6 && matches!(b[i], b'+' | b'-') && b[i + 3] == b':' => {
            let (oh, om) = (digits(i + 1, 2)?, digits(i + 4, 2)?);
            if oh > 23 || om > 59 {
                return None;
            }
            (oh * 3600 + om * 60) * if b[i] == b'-' { -1 } else { 1 }
        }
        _ => return None,
    };
    let secs = days_from_civil(y, mo, d) * 86_400 + h * 3600 + mi * 60 + se - offset;
    Some(i128::from(secs) * 1_000_000_000 + frac)
}

/// Whether the RFC 6901 pointer `ptr` is `path` or lies under it.
pub(crate) fn under(path: &str, ptr: &str) -> bool {
    ptr == path || ptr.strip_prefix(path).is_some_and(|rest| rest.starts_with('/'))
}

/// The pointers (RFC 6901) of the leaves where `a` and `b` differ; arrays are compared whole.
pub(crate) fn leaf_diffs(a: &Value, b: &Value, at: &str, out: &mut Vec<String>) {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            let keys: std::collections::BTreeSet<&String> = x.keys().chain(y.keys()).collect();
            for k in keys {
                let here = format!("{at}/{}", k.replace('~', "~0").replace('/', "~1"));
                leaf_diffs(x.get(k).unwrap_or(&Value::Null), y.get(k).unwrap_or(&Value::Null), &here, out);
            }
        }
        _ if a != b => out.push(at.to_string()),
        _ => {}
    }
}

/// How one item came out for one arm, over its repeats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Item {
    Pass,
    Fail,
    /// Any repeat was an infra error the harness can show: the item was not measured.
    Infra,
}

/// A sample the harness calls an infra error and can show: it made no call, or it kept the error text
/// whose digest it names. An infra error with neither is an outcome, counted as the fail it is.
pub(crate) fn infra_shown(s: &Value) -> bool {
    let i = &s["infra"];
    st(&s["outcome"]) == "infra_error" && (num(&s["calls"]["n"]) == 0 || i["detail"].as_str().is_some_and(|d| !d.is_empty() && sha256(d.as_bytes()) == st(&i["detail_sha256"])))
}

/// Whether the host was busy while the sample ran.
pub(crate) fn busy(s: &Value) -> bool {
    s["host_contention"]["invalidated"].as_bool() == Some(true)
}

/// The shared reading of a receipt every check works from.
pub(crate) struct Ctx<'a> {
    pub r: &'a Value,
    pub inp: &'a Inputs<'a>,
    pub design: &'a Value,
    pub role: &'a str,
    pub samples: &'a [Value],
}

impl<'a> Ctx<'a> {
    fn new(r: &'a Value, inp: &'a Inputs<'a>) -> Self {
        Self { r, inp, design: &r["claim"]["design"], role: st(&r["claim"]["role"]), samples: list(&r["samples"]) }
    }

    pub fn arms(&self) -> &'a [Value] {
        list(&self.r["arms"])
    }

    /// The split the claim reads; a smoke run reads every sample.
    pub fn side(&self) -> Option<&'a str> {
        match self.role {
            "report" => Some("report"),
            "select" => Some("select"),
            _ => None,
        }
    }

    pub fn arm_samples(&self, arm: &str) -> Vec<&'a Value> {
        self.samples.iter().filter(|s| st(&s["arm"]) == arm && self.side().is_none_or(|side| st(&s["split"]) == side)).collect()
    }

    /// Per item of an arm: pass, fail (majority; a tie fails) or not measured, and whether the host was busy.
    pub fn items(&self, arm: &str) -> BTreeMap<String, (Item, bool)> {
        let mut by: BTreeMap<String, Vec<&Value>> = BTreeMap::new();
        for s in self.arm_samples(arm) {
            by.entry(st(&s["item_id"]).to_string()).or_default().push(s);
        }
        by.into_iter()
            .map(|(id, rows)| {
                let infra = rows.iter().any(|s| infra_shown(s));
                let passes = rows.iter().filter(|s| st(&s["outcome"]) == "pass").count();
                let contended = rows.iter().any(|s| busy(s));
                let item = if infra {
                    Item::Infra
                } else if passes * 2 > rows.len() {
                    Item::Pass
                } else {
                    Item::Fail
                };
                (id, (item, contended))
            })
            .collect()
    }

    pub fn contrasts(&self) -> &'a [Value] {
        list(&self.design["contrasts"])
    }

    pub fn arm(&self, id: &str) -> Option<&'a Value> {
        self.arms().iter().find(|a| st(&a["id"]) == id)
    }

    /// The list hash and count of the items an arm was run on: from its own sample rows.
    pub fn arm_list(&self, arm: &str) -> (String, usize) {
        let mut seen: BTreeMap<String, String> = BTreeMap::new();
        for s in self.arm_samples(arm) {
            seen.entry(st(&s["item_id"]).to_string()).or_insert_with(|| st(&s["item_input_sha256"]).to_string());
        }
        let rows: Vec<(String, String)> = seen.into_iter().collect();
        (super::hash::list_sha256(&rows), rows.len())
    }

    /// The registered list of the claim's role: the design's, else the benchmark's own.
    pub fn registered_list(&self) -> (String, u64) {
        let side = self.side().unwrap_or("report");
        let from_design = &self.design["items"][side];
        if from_design["list_sha256"].is_string() {
            return (st(&from_design["list_sha256"]).to_string(), num(&from_design["n"]));
        }
        let items = &self.r["benchmark"]["items"];
        (st(&items["list_sha256"]).to_string(), num(&items["n"]))
    }
}

/// Run the twelve checks, in order, and fold them into a verdict. A receipt that does not have the
/// form of a run receipt is read by no check but the first.
pub fn verify(receipt: &Value, inputs: &Inputs<'_>) -> (Vec<Check>, Verdict) {
    let ctx = Ctx::new(receipt, inputs);
    let form = identity::form(&ctx);
    if !form.is_empty() {
        let checks = vec![identity::malformed(form)];
        let v = fold::verdict(&checks, inputs);
        return (checks, v);
    }
    let checks = vec![
        identity::receipt(&ctx),
        identity::engine(&ctx),
        identity::registration(&ctx),
        identity::completeness(&ctx),
        identity::parity(&ctx),
        identity::infra(&ctx),
        rsi::split(&ctx),
        rsi::selection(&ctx),
        rsi::touches(&ctx),
        stats::statistics(&ctx),
        level::chain(&ctx),
        regrade::check(&ctx),
    ];
    let v = fold::verdict(&checks, inputs);
    (checks, v)
}

/// The JSON `hanzo eval verify --json` prints.
pub fn report(checks: &[Check], v: &Verdict) -> Value {
    json!({
        "verdict": v.verdict,
        "codes": v.codes,
        "reasons": v.reasons,
        "checks": checks.iter().map(Check::to_json).collect::<Vec<_>>(),
        "stats": v.stats,
        "scope": v.scope,
        "unattested": v.unattested,
        "sources": v.sources,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rows of the red team's differential: both readers answer them the same way (`test_a_time_is_written_one_way`).
    #[test]
    fn a_time_is_written_one_way() {
        assert_eq!(epoch_ns("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(epoch_ns("2026-12-01T12:05:30.123456789+02:00"), epoch_ns("2026-12-01T10:05:30.123456789Z"));
        assert_eq!(epoch_ns("2026-12-01T10:05:30-00:00"), epoch_ns("2026-12-01T10:05:30Z"));
        for bad in [
            "2026-12-01 10:05:30Z", "2026-12-01T10:05:60Z", "0000-01-01T00:00:00Z", "2026-12-01T10:05:30.1234567891Z", "2026-12-01T10:05:30+99:59", "2026-12-01t10:05:30Z",
            "2026-12-01T10:05:30z", "2026-02-29T10:05:30Z", "2026-12-01T24:00:00Z", "2026-12-01T10:05:30", "2026-12-01T10:05:30.Z", "2026-12-01T10:05:30+23:60", "\u{662}026-12-01T10:05:30Z",
            "2026-12-01T10:05:30Z\n", "",
        ] {
            assert_eq!(epoch_ns(bad), None, "{bad:?}");
        }
        assert!(epoch_ns("2024-02-29T10:05:30Z").is_some() && epoch_ns("2100-02-29T10:05:30Z").is_none());
    }

    /// What the Rust reader does with the rows `hanzo_gen.verify.loads` mirrors.
    #[test]
    fn json_is_read_as_the_python_reader_reads_it() {
        let v: Value = serde_json::from_str(r#"{"a": -0, "b": 18446744073709551616, "c": 18446744073709551615, "d": -9223372036854775808, "e": -9223372036854775809, "f": 0}"#).unwrap();
        assert_eq!(["a", "b", "c", "d", "e", "f"].map(|k| v[k].is_f64()), [true, true, false, false, true, false]);
        for bad in [r#"{"a": NaN}"#, r#"{"a": Infinity}"#, r#"{"a": 1e999}"#, r#"{"a": "\ud800"}"#, r#"{"\udfff": 1}"#, "\u{feff}{\"a\": 1}"] {
            assert!(serde_json::from_str::<Value>(bad).is_err(), "{bad}");
        }
        let nested = |n: usize| format!("{}{}", "[".repeat(n), "]".repeat(n));
        assert!(serde_json::from_str::<Value>(&nested(127)).is_ok());
        assert!(serde_json::from_str::<Value>(&nested(128)).is_err());
        assert!(serde_json::from_slice::<Value>(b"{\"a\": \"\xff\"}").is_err());
    }
}
