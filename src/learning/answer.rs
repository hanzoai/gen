//! Case-insensitive checks of a model answer against the probe's expected and forbidden strings.

pub(super) fn answer_matches_expected(answer: &str, expected: &[String]) -> bool {
    if expected.is_empty() {
        return false;
    }
    let lower = answer.to_ascii_lowercase();
    expected
        .iter()
        .all(|needle| lower.contains(&needle.to_ascii_lowercase()))
}

pub(super) fn answer_contains_any(answer: &str, needles: &[String]) -> bool {
    let lower = answer.to_ascii_lowercase();
    needles
        .iter()
        .any(|needle| !needle.is_empty() && lower.contains(&needle.to_ascii_lowercase()))
}
