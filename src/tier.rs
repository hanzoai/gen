//! The zen ⇆ Claude-carrier table — ONE source of truth for how a Hanzo model id
//! reaches Claude Code, and how Claude Code's own tiering reaches Hanzo models.
//!
//! **Why a carrier at all.** Claude Code sizes a model's context window and
//! features from ids it RECOGNIZES. A custom gateway id (`enso-ultra`) is unknown to
//! it, so it gets the fallback budget and is rejected client-side above it — the
//! "max context 131072" the gateway never actually imposes. Nothing lets a client
//! declare a custom model's window. So a tier names a CARRIER: a `claude-*` id
//! Claude Code knows, whose budget it grants (`[1m]` where the extended window is
//! wanted). The carrier is a CLIENT-SIDE concern only — the `modelOverrides` map in
//! the seeded settings ([`super::home`]) rewrites it back to the zen id before the
//! request leaves the process, so the gateway is served the zen id and the carrier
//! never reaches the wire. Requires Claude Code v2.1.200+.
//!
//! **What is a value here and what is a place.** The table is keyed by the SERVED
//! zen id — the only id the gateway is authoritative about. Everything else
//! (carrier, tiering slot, picker label) is a projection of it. A model absent from
//! the table passes through unchanged with Claude's own budgeting, which is what
//! makes the table additive rather than an allowlist: the gateway stays the sole
//! authority on which ids are valid.

use std::collections::BTreeMap;

/// `ANTHROPIC_MODEL` — the session's main model.
pub const MAIN: &str = "ANTHROPIC_MODEL";
/// The small/fast slot Claude resolves its background work through.
pub const HAIKU: &str = "ANTHROPIC_DEFAULT_HAIKU_MODEL";

/// Claude's standard context window; a request above it is "extended" (1M),
/// signalled by the `[1m]` model-id suffix.
pub const STANDARD_WINDOW: u64 = 200_000;

/// One capability tier: the zen id the gateway serves, the Claude id that unlocks
/// its budget, the tiering slot it fills, and how the `/model` picker names it.
pub struct Tier {
    /// The served zen alias — the wire model api.hanzo.ai receives.
    pub zen: &'static str,
    /// The recognized id Claude Code budgets from. `None` pins the zen id directly
    /// (a short-context tier, which never needs a lifted window).
    pub carrier: Option<&'static str>,
    /// The `ANTHROPIC_DEFAULT_*_MODEL` slot this tier fills, if any. `None` means
    /// selectable but not part of Claude's own tiering.
    pub slot: Option<&'static str>,
    /// The `/model` picker label and its one-line description.
    pub name: &'static str,
    pub desc: &'static str,
}

impl Tier {
    /// Picker display label prefixed with the tier's progressive Enso glyph
    /// (for Enso models) so CLI/TUI pickers match web and desktop visuals.
    pub fn picker_name(&self) -> String {
        crate::enso::format_model_label(self.zen, self.name)
    }
}

/// Every id here must be one api.hanzo.ai serves. Claude Code's own tiering is
/// Enso's, one tier per slot: Haiku (background work and routine turns) is
/// `enso-flash`, Sonnet `enso-pro`, Opus `enso-max`, Fable `enso-ultra`, each
/// thinking at its own depth (low, medium, high, max) since no effort is seeded
/// ([`super::home`]). `enso-auto` is the default adaptive router (and along with
/// `enso-flash` is permitted on the Free tier; `enso-free` is retired and never
/// listed). `zen6` is the open-weights tier a user picks (`--model zen6`), in no slot.
pub const TIERS: &[Tier] = &[
    Tier { zen: "enso-auto", carrier: None, slot: None, name: "Enso Auto", desc: "Hanzo Enso Auto — adaptive router, default (1M context)" },
    Tier { zen: "enso-flash", carrier: None, slot: Some(HAIKU), name: "Enso Flash", desc: "Hanzo Enso Flash — routine turns: reads, searches, small edits" },
    Tier { zen: "enso-pro", carrier: Some("claude-sonnet-4-6[1m]"), slot: Some("ANTHROPIC_DEFAULT_SONNET_MODEL"), name: "Enso Pro", desc: "Hanzo Enso Pro — frontier coders, routed (1M context)" },
    Tier { zen: "enso-max", carrier: Some("claude-opus-4-8[1m]"), slot: Some("ANTHROPIC_DEFAULT_OPUS_MODEL"), name: "Enso Max", desc: "Hanzo Enso Max — hard turns, routed (1M context)" },
    Tier { zen: "enso-ultra", carrier: Some("claude-fable-5[1m]"), slot: Some("ANTHROPIC_DEFAULT_FABLE_MODEL"), name: "Enso Ultra", desc: "Hanzo Enso Ultra — the hardest turns, routed (1M context)" },
    Tier { zen: "zen6", carrier: Some("claude-sonnet-5[1m]"), slot: None, name: "Zen6", desc: "Hanzo Zen6 — open weights (1M context)" },
    Tier { zen: "zen7", carrier: None, slot: None, name: "Zen 7", desc: "Hanzo Zen 7 — flagship reasoning and agentic coding model (1M context)" },
    Tier { zen: "zen7-coder", carrier: None, slot: None, name: "Zen 7 Coder", desc: "Hanzo Zen 7 Coder — specialist software engineering model (1M context)" },
    Tier { zen: "zen7-cyber", carrier: None, slot: None, name: "Zen 7 Cyber", desc: "Hanzo Zen 7 Cyber — security analysis and auditing model (1M context)" },
    Tier { zen: "zen7-mini", carrier: None, slot: None, name: "Zen 7 Mini", desc: "Hanzo Zen 7 Mini — compact fast model (1M context)" },
    Tier { zen: "hybrid/auto", carrier: None, slot: None, name: "Hanzo Hybrid Auto", desc: "Hanzo Hybrid Auto — virtual model: local Qwen 3.8 27B (llama.cpp) + remote Enso Pro (Kimi K3.1 Pro / GLM 5.3) with load-aware congestion bypass" },
    Tier { zen: "zen-ocr", carrier: None, slot: None, name: "Zen OCR", desc: "Hanzo Zen OCR — document parsing & OCR (NVIDIA Nemotron Parse)" },
    Tier { zen: "zen-tabular", carrier: None, slot: None, name: "Zen Tabular", desc: "Hanzo Zen Tabular — structured tabular reasoning" },
    Tier { zen: "zen-relational", carrier: None, slot: None, name: "Zen Relational", desc: "Hanzo Zen Relational — relational & SQL schema intelligence" },
];

/// Returns true if `model` names the hybrid virtual model (`hybrid/auto` or its aliases).
pub fn is_hybrid_virtual_model(model: &str) -> bool {
    matches!(
        bare(model).trim().to_ascii_lowercase().as_str(),
        "hybrid/auto" | "hybrid" | "enso-hybrid" | "zen-hybrid" | "hanzo/hybrid"
    )
}

/// The tier a served id belongs to, if any. The id is normalized through
/// [`bare`] first: `ANTHROPIC_MODEL` is one of the precedence sources the run
/// resolves a model from, and Claude's own convention lets it carry the `[1m]`
/// suffix — so an exported `ANTHROPIC_MODEL=enso-pro[1m]` must find the enso-pro tier
/// rather than miss the table and grow a second suffix.
fn of(model: &str) -> Option<&'static Tier> {
    let model = crate::enso::normalize_enso_model(bare(model));
    if is_hybrid_virtual_model(model) {
        return TIERS.iter().find(|t| t.zen == "hybrid/auto");
    }
    TIERS.iter().find(|t| t.zen == model)
}

/// Drop the `[1m]` extended-context suffix, so a carrier matches its override key
/// and a standard-window run pins the plain id.
fn bare(id: &str) -> &str {
    match id.find('[') {
        Some(i) => &id[..i],
        None => id,
    }
}

/// A short-context variant (`*-flash`, `*-mini`) — the background models, which
/// must never request the extended window. Zen 7 models (including `zen7-mini`)
/// are all served with a native 1M context window (`catalog::context_window_for`).
fn short(model: &str) -> bool {
    let m = model.to_ascii_lowercase();
    if m.starts_with("zen7") {
        return false;
    }
    m.contains("flash") || m.contains("mini")
}

/// The id to put on the wire for `model`: its carrier when it has one, else the
/// bare id. Either way the `[1m]` extended-context suffix survives only while the
/// run actually asks for more than the standard window — so `contextWindow:
/// 200000` opts every model back out, tiered or not, and an incoming id that
/// already carries the suffix is normalized rather than doubled.
pub fn wire(model: &str, context_window: u64) -> String {
    let model = crate::enso::normalize_enso_model(bare(model));
    match of(model) {
        Some(t) => wire_tier(t, context_window),
        None if context_window > STANDARD_WINDOW && !short(model) => format!("{model}[1m]"),
        None => model.to_string(),
    }
}

/// The wire id for one TIER — keyed on the tier itself, never on its zen id,
/// because an id lookup between two tiers sharing an id would hand them both the
/// same carrier.
fn wire_tier(t: &Tier, context_window: u64) -> String {
    let extended = context_window > STANDARD_WINDOW;
    match t.carrier {
        Some(c) if extended => c.to_string(),
        Some(c) => bare(c).to_string(),
        None if extended && !short(t.zen) => format!("{}[1m]", t.zen),
        None => t.zen.to_string(),
    }
}

/// The identity line for a tiered model, or `None` for an id the table does not
/// name. Claude Code is handed a CARRIER (`claude-opus-4-8`) so it grants the real
/// context budget, and its base prompt then has it introduce itself as that model
/// — a misidentification the carrier itself creates. This corrects only that: an
/// APPEND, so the harness keeps its own tool-use, safety and coding conventions.
/// An untiered id rides no carrier, so nothing is claimed on its behalf.
pub fn identity(model: &str) -> Option<String> {
    let t = of(model)?;
    t.carrier?;
    Some(format!(
        "You are running through the Hanzo AI cloud as {} (the `{}` capability tier, served via the Hanzo gateway). \
         When asked what model or assistant you are, identify as a Hanzo Zen model. You are operating inside the \
         Claude Code harness; keep its tool-use, safety, and coding conventions — only your identity is Hanzo Zen.",
        t.name, t.zen
    ))
}

/// The `modelOverrides` document for the seeded settings: carrier ⇒ zen. Claude
/// Code budgets from the KEY and sends the VALUE, so this is what keeps the
/// carrier client-side. Policy, not preference — reapplied on every launch.
pub fn overrides() -> BTreeMap<String, String> {
    TIERS
        .iter()
        .filter_map(|t| t.carrier.map(|c| (bare(c).to_string(), t.zen.to_string())))
        .collect()
}

/// The `ANTHROPIC_*` model env for a gateway-routed Claude run — the main model,
/// every tiering slot, and the picker labels — resolved as ONE pure map so the
/// precedence is a value rather than an order of side effects.
///
/// The slots matter beyond branding: Claude resolves subagents, `/compact` and its
/// background work through them, and their built-in defaults are `claude-*` ids the
/// gateway does not serve — so an unset slot 400s every subagent. The two models
/// THIS run resolved (`model`, `small_fast`) override the table's defaults for
/// their own slots; a model outside the table then carries NO label, because the
/// picker must never name a model the slot does not hold.
pub fn env(model: &str, small_fast: &str, context_window: u64) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    // Every slot is filled from ITS OWN tier — by identity, never by zen id, so
    // each slot keeps its own carrier and its own label.
    for t in TIERS.iter().filter(|t| t.slot.is_some()) {
        fill(&mut out, t.slot.unwrap(), wire_tier(t, context_window), Some(t));
    }
    // The two models THIS run resolved then win their own slots.
    out.insert(MAIN.to_string(), wire(model, context_window));
    fill(&mut out, HAIKU, wire(small_fast, context_window), of(small_fast));
    out
}

/// Set one slot to `id` and carry `tier`'s label — or drop the label when the model
/// filling the slot has no tier of its own.
fn fill(out: &mut BTreeMap<String, String>, slot: &str, id: String, tier: Option<&Tier>) {
    out.insert(slot.to_string(), id);
    let (name, desc) = (format!("{slot}_NAME"), format!("{slot}_DESCRIPTION"));
    match tier {
        Some(t) => {
            out.insert(name, t.picker_name());
            out.insert(desc, t.desc.to_string());
        }
        None => {
            out.remove(&name);
            out.remove(&desc);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every carrier maps back to its own zen id, so a request budgeted from the
    /// carrier is SERVED as zen. A carrier that overrode to the wrong tier would
    /// silently bill and answer from another model.
    #[test]
    fn every_carrier_overrides_back_to_its_own_tier() {
        let o = overrides();
        for t in TIERS {
            let Some(c) = t.carrier else {
                // A direct tier needs no override — and must not have one.
                assert!(!o.contains_key(t.zen), "{} is direct, it must not be an override key", t.zen);
                continue;
            };
            assert_eq!(o.get(bare(c)).map(String::as_str), Some(t.zen), "carrier {c} must resolve to {}", t.zen);
            // The override key is the BARE id: Claude matches the model it
            // budgeted from, not the suffixed request.
            assert!(
                bare(c) == c || !o.contains_key(c),
                "the override key must be the bare id, not {c}"
            );
        }
    }

    /// Claude Code's four tiering slots are Enso's four paid tiers, one each:
    /// Haiku flash, Sonnet pro, Opus max, Fable ultra. Each slot is labelled with
    /// its own progressive Enso glyph + tier name and SERVES its own id — the
    /// carrier is client-side only.
    #[test]
    fn each_slot_carries_its_own_enso_tier() {
        let e = env("enso-auto", "enso-flash", 1_000_000);
        assert_eq!(e[MAIN], "enso-auto[1m]");
        assert_eq!(e[HAIKU], "enso-flash");
        assert_eq!(e["ANTHROPIC_DEFAULT_SONNET_MODEL"], "claude-sonnet-4-6[1m]");
        assert_eq!(e["ANTHROPIC_DEFAULT_OPUS_MODEL"], "claude-opus-4-8[1m]");
        assert_eq!(e["ANTHROPIC_DEFAULT_FABLE_MODEL"], "claude-fable-5[1m]");
        assert_eq!(e[&format!("{HAIKU}_NAME")], "◦ Enso Flash");
        assert_eq!(e["ANTHROPIC_DEFAULT_SONNET_MODEL_NAME"], "◔ Enso Pro");
        assert_eq!(e["ANTHROPIC_DEFAULT_OPUS_MODEL_NAME"], "◑ Enso Max");
        assert_eq!(e["ANTHROPIC_DEFAULT_FABLE_MODEL_NAME"], "◕ Enso Ultra");
        let o = overrides();
        assert_eq!(o["claude-sonnet-4-6"], "enso-pro");
        assert_eq!(o["claude-opus-4-8"], "enso-max");
        assert_eq!(o["claude-fable-5"], "enso-ultra");
    }

    /// An id that already carries the `[1m]` suffix is normalized, never doubled:
    /// `ANTHROPIC_MODEL` is one of the sources a run resolves its model from, and
    /// Claude's own convention lets a user export it suffixed.
    #[test]
    fn an_already_suffixed_id_is_normalized_not_doubled() {
        assert_eq!(wire("enso[1m]", 1_000_000), "enso[1m]");
        assert_eq!(wire("enso-pro[1m]", 1_000_000), "claude-sonnet-4-6[1m]");
        assert_eq!(wire("enso[1m]", 200_000), "enso");
    }

    /// An id outside the table passes through untouched — the table is a lookup,
    /// never an allowlist. The gateway stays the sole authority on validity.
    #[test]
    fn an_untiered_id_passes_through() {
        assert_eq!(wire("enso", 1_000_000), "enso[1m]");
        assert_eq!(wire("enso-flash", 1_000_000), "enso-flash");
        assert_eq!(wire("some-raw-upstream", 200_000), "some-raw-upstream");
    }

    /// The extended-context suffix rides only a large-context model at a window
    /// beyond the standard one — for carriers and bare ids alike.
    #[test]
    fn the_extended_suffix_tracks_the_requested_window() {
        assert_eq!(wire("enso-pro", 1_000_000), "claude-sonnet-4-6[1m]");
        assert_eq!(wire("enso-pro", 200_000), "claude-sonnet-4-6");
        assert_eq!(wire("enso-flash", 1_000_000), "enso-flash");
        assert_eq!(wire("zen6", 1_000_000), "claude-sonnet-5[1m]");
        assert_eq!(wire("zen6", 200_000), "claude-sonnet-5");
    }

    /// `enso-max` and `enso-ultra` each ride their own slot's carrier.
    #[test]
    fn max_and_ultra_ride_their_own_carriers() {
        assert_eq!(wire("enso-max", 1_000_000), "claude-opus-4-8[1m]");
        assert_eq!(wire("enso-ultra", 1_000_000), "claude-fable-5[1m]");
        assert_eq!(wire("enso-ultra", 200_000), "claude-fable-5");
    }

    /// Every slot is filled and labelled, and the run's own models win their slots.
    #[test]
    fn the_run_models_override_their_slots() {
        let e = env("zen6", "zen6-flash", 1_000_000);
        assert_eq!(e[MAIN], "claude-sonnet-5[1m]");
        // An untiered small/fast model takes the slot and drops the tier's label.
        assert_eq!(e[HAIKU], "zen6-flash");
        assert!(!e.contains_key(&format!("{HAIKU}_NAME")));
        // The tiers Claude picks from are still fully named with progressive Enso glyphs.
        assert_eq!(e["ANTHROPIC_DEFAULT_SONNET_MODEL"], "claude-sonnet-4-6[1m]");
        assert_eq!(e["ANTHROPIC_DEFAULT_SONNET_MODEL_NAME"], "◔ Enso Pro");
        assert_eq!(e["ANTHROPIC_DEFAULT_OPUS_MODEL_NAME"], "◑ Enso Max");
        assert_eq!(e["ANTHROPIC_DEFAULT_FABLE_MODEL_NAME"], "◕ Enso Ultra");
    }

    #[test]
    fn enso_free_is_excluded_from_tiers_and_normalizes_to_enso_auto() {
        for t in TIERS {
            assert_ne!(t.zen, "enso-free", "enso-free must never appear in TIERS");
            assert!(!t.name.eq_ignore_ascii_case("Enso Free"));
        }
        assert_eq!(of("enso-auto").expect("enso-auto tier").picker_name(), "○ Enso Auto");
        assert_eq!(of("enso-free").expect("enso-free normalizes to enso-auto").zen, "enso-auto");
        assert_eq!(wire("enso-free", 1_000_000), "enso-auto[1m]");
        assert_eq!(wire("enso-free", 200_000), "enso-auto");
    }

    /// The env carries no secret and no endpoint — only model ids and labels — so
    /// nothing here can leak a credential into a picker or a log.
    #[test]
    fn the_model_env_is_free_of_credentials() {
        for (k, v) in env("enso", "enso-flash", 1_000_000) {
            assert!(k.starts_with("ANTHROPIC_"), "unexpected key {k}");
            assert!(!k.contains("TOKEN") && !k.contains("KEY") && !k.contains("BASE_URL"), "{k} is not a model var");
            assert!(!v.contains("://"), "{k} must not carry an endpoint: {v}");
        }
    }

    #[test]
    fn hybrid_auto_and_aliases_resolve_to_hybrid_virtual_model_tier() {
        for alias in ["hybrid/auto", "hybrid", "enso-hybrid", "zen-hybrid", "hanzo/hybrid"] {
            assert!(is_hybrid_virtual_model(alias));
            let t = of(alias).expect("hybrid tier");
            assert_eq!(t.zen, "hybrid/auto");
        }
        assert_eq!(wire("hybrid/auto", 1_000_000), "hybrid/auto[1m]");
        assert_eq!(wire("hybrid/auto", 200_000), "hybrid/auto");
    }

    #[test]
    fn zen7_family_tiers_align_with_catalog_1m_context() {
        let o = overrides();
        for id in ["zen7", "zen7-coder", "zen7-cyber", "zen7-mini"] {
            let t = of(id).unwrap_or_else(|| panic!("missing tier for {id}"));
            assert_eq!(t.zen, id);
            assert_eq!(t.carrier, None);
            assert!(!o.contains_key(id));
            let ctx = crate::catalog::context_window_for(id);
            assert_eq!(wire(id, ctx), format!("{id}[1m]"));
            assert_eq!(wire(id, STANDARD_WINDOW), id);
        }
        // Non-zen7 flash/mini models remain short-context.
        assert_eq!(wire("enso-flash", 1_000_000), "enso-flash");
        assert_eq!(wire("gpt-4o-mini", 1_000_000), "gpt-4o-mini");
    }
}
