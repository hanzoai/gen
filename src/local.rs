//! The label a locally computed score carries.
//!
//! A score made on this machine is not a result: the cloud makes results (`POST /v1/eval/runs`,
//! `hanzo eval run`). Everything here that scores locally prints [`UNVERIFIED`] beside the number
//! and files nothing.

pub const UNVERIFIED: &str = "local, unverified";

#[cfg(test)]
mod tests {
    use super::UNVERIFIED;

    /// The local scorers hold no cloud client: no http crate and no research, science, benchmark or
    /// workflow path (the schema may *name* `POST /v1/eval/runs` as where a result comes from).
    /// `learning/eval*.rs` reach the local engine through `EngineMemoryClient` alone, which
    /// `compiler.rs` owns.
    #[test]
    fn local_scorers_file_nothing() {
        let scorers = [
            ("autopilot/cache.rs", include_str!("autopilot/cache.rs")),
            ("autopilot/cli.rs", include_str!("autopilot/cli.rs")),
            ("autopilot/decontam.rs", include_str!("autopilot/decontam.rs")),
            ("autopilot/engine.rs", include_str!("autopilot/engine.rs")),
            ("autopilot/split.rs", include_str!("autopilot/split.rs")),
            ("learning/eval.rs", include_str!("learning/eval.rs")),
            ("learning/eval_receipt_v2.rs", include_str!("learning/eval_receipt_v2.rs")),
        ];
        let doors = [
            "reqwest", "hyper::", "TcpStream", "/v1/research", "/v1/science", "/v1/benchmark",
            "/v1/workflow", "expected-runs",
        ];
        for (name, src) in scorers {
            let code: String = src
                .lines()
                .take_while(|l| !l.trim_start().starts_with("#[cfg(test)]"))
                .filter(|l| !l.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n");
            for door in doors {
                assert!(!code.contains(door), "{name} reaches `{door}`; a local score files nothing");
            }
        }
    }

    #[test]
    fn the_label_is_one_spelling() {
        assert_eq!(UNVERIFIED, "local, unverified");
    }
}
