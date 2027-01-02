//! Native sign-in for the four coding agents a person already uses.
//!
//! Each one has its own browser login. We do not reimplement that OAuth, and we
//! do not ask for an API key in its place: the official CLI opens the browser,
//! stores the session in its own credential store, and a later `hanzo` session
//! launches THAT agent so it finds the login itself.
//!
//! Antigravity is the one exception in shape. Current `agy` builds advertise a
//! top-level `login` subcommand (`agy login`, or `agy login --no-browser` over
//! SSH); older builds advertise `agy auth login`; intermediate builds have
//! neither and sign in on the CLI's own first screen (Google OAuth).
//! [`agy_login_args`] picks from the help text so all three work.

/// One coding agent that can be signed in to from `hanzo auth login`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeAgent {
    /// Canonical backend name (`BackendKind::as_str`).
    pub backend: &'static str,
    /// Extra spellings accepted by `--provider` and the backend resolver.
    pub aliases: &'static [&'static str],
    /// Menu title.
    pub title: &'static str,
    /// The line after the title in the picker.
    pub detail: &'static str,
    /// Binaries to try, in order. The first one on `PATH` is used.
    pub programs: &'static [&'static str],
    /// How that binary signs a person in.
    pub login: Login,
}

/// How to invoke the official sign-in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Login {
    /// Fixed argv, as in `claude auth login` or `codex login`.
    Args(&'static [&'static str]),
    /// `agy`: `login` (with `--no-browser` over SSH) when advertised, else
    /// `auth login` when advertised, otherwise launch `agy` itself — its first
    /// screen is the Google sign-in.
    Antigravity,
}

/// Claude, ChatGPT (Codex), Antigravity (`agy`), Cursor (`cursor-agent`).
pub const AGENTS: &[NativeAgent] = &[
    NativeAgent {
        backend: "claude",
        aliases: &["claude-code", "cc"],
        title: "Claude",
        detail: "Login with Claude",
        programs: &["claude"],
        login: Login::Args(&["auth", "login"]),
    },
    NativeAgent {
        backend: "codex",
        aliases: &["chatgpt", "openai-login"],
        title: "ChatGPT",
        detail: "Login with ChatGPT",
        programs: &["codex"],
        login: Login::Args(&["login"]),
    },
    NativeAgent {
        backend: "agy",
        aliases: &["antigravity"],
        title: "Antigravity",
        detail: "Login with Google",
        programs: &["agy"],
        login: Login::Antigravity,
    },
    NativeAgent {
        backend: "cursor",
        aliases: &["agent", "cursor-agent"],
        title: "Cursor",
        detail: "Login with Cursor",
        // Never a bare `agent`: xAI's installer links one to Grok.
        programs: &["cursor-agent"],
        login: Login::Args(&["login"]),
    },
];

/// The picker, Hanzo first and the paste-a-key escape at the end.
pub fn menu_lines() -> Vec<String> {
    let mut lines = vec![
        "Hanzo         unified billing, every model through the gateway  (recommended)".to_string(),
    ];
    for agent in AGENTS {
        lines.push(format!("{:<13} {}", agent.title, agent.detail));
    }
    lines.push("Paste key     paste an API key (hk- / sk-ant- / sk-)".to_string());
    lines
}

/// Resolve a `--provider` spelling to a native agent. `anthropic` and `openai`
/// stay API-key providers and are NOT here — a person who wants the browser
/// says `claude` or `chatgpt`.
pub fn find(name: &str) -> Option<&'static NativeAgent> {
    let name = name.trim().to_ascii_lowercase();
    AGENTS
        .iter()
        .find(|agent| agent.backend == name || agent.aliases.contains(&name.as_str()))
}

fn is_subcommands_header(line: &str) -> bool {
    matches!(
        line.trim().to_ascii_lowercase().as_str(),
        "available subcommands:" | "subcommands:" | "commands:"
    )
}

fn advertises_subcommand(help: &str, name: &str) -> bool {
    let mut in_section = false;
    for line in help.lines() {
        if !in_section {
            if is_subcommands_header(line) {
                in_section = true;
            }
            continue;
        }
        if line.trim().is_empty() || !line.starts_with(char::is_whitespace) {
            in_section = is_subcommands_header(line);
            continue;
        }
        if line.split_whitespace().next() == Some(name) {
            return true;
        }
    }
    false
}

fn is_remote_ssh_from<F>(get: F) -> bool
where
    F: Fn(&str) -> Option<std::ffi::OsString>,
{
    ["SSH_CONNECTION", "SSH_TTY", "SSH_CLIENT"]
        .iter()
        .any(|k| get(k).is_some_and(|v| !v.is_empty()))
}

fn is_remote_ssh() -> bool {
    is_remote_ssh_from(|k| std::env::var_os(k))
}

/// Pure selector for Antigravity sign-in argv given the text of `agy help` and
/// whether the session is remote/headless (e.g. over SSH, where a local browser
/// redirect cannot open).
///
/// - Top-level `login` advertised (`agy` >= 1.6.7): `&["login", "--no-browser"]`
///   when `ssh_or_headless`, else `&["login"]`.
/// - Legacy `auth` advertised: `&["auth", "login"]`.
/// - Neither advertised: `&[]` (launch `agy` directly for first-screen OAuth).
pub fn agy_login_args_for(help: &str, ssh_or_headless: bool) -> &'static [&'static str] {
    if advertises_subcommand(help, "login") {
        if ssh_or_headless {
            &["login", "--no-browser"]
        } else {
            &["login"]
        }
    } else if advertises_subcommand(help, "auth") {
        &["auth", "login"]
    } else {
        &[]
    }
}

/// Argv for Antigravity given the text of `agy help`, automatically adding
/// `--no-browser` when running inside an SSH session (`SSH_CONNECTION`,
/// `SSH_TTY`, or `SSH_CLIENT` set and non-empty).
pub fn agy_login_args(help: &str) -> &'static [&'static str] {
    agy_login_args_for(help, is_remote_ssh())
}

/// The sentence printed before Antigravity is launched with no login subcommand,
/// because that launch IS the sign-in screen.
pub const AGY_LAUNCH_NOTE: &str =
    "Antigravity signs you in on its first screen (Google OAuth). Finish that, then quit agy — hanzo will use it from here.";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_menu_offers_hanzo_then_the_four_agents_then_a_key() {
        let lines = menu_lines();
        assert_eq!(lines.len(), 6);
        assert!(lines[0].starts_with("Hanzo"));
        assert!(lines[1].contains("Login with Claude"));
        assert!(lines[2].contains("Login with ChatGPT"));
        assert!(lines[3].contains("Login with Google"));
        assert!(lines[4].contains("Login with Cursor"));
        assert!(lines[5].starts_with("Paste key"));
    }

    #[test]
    fn names_resolve_to_the_agent_and_api_key_providers_do_not() {
        assert_eq!(find("claude").unwrap().backend, "claude");
        assert_eq!(find("ChatGPT").unwrap().backend, "codex");
        assert_eq!(find("antigravity").unwrap().backend, "agy");
        assert_eq!(find("agent").unwrap().backend, "cursor");
        assert_eq!(find("cursor-agent").unwrap().backend, "cursor");
        assert!(find("openai").is_none());
        assert!(find("anthropic").is_none());
        assert!(find("hanzo").is_none());
    }

    /// Signing in runs the same binary a session does. A login table that ran
    /// `agent` first sent a Cursor sign-in to Grok wherever xAI's installer had
    /// put its `agent` ahead on PATH.
    #[test]
    fn each_login_runs_the_binary_its_sessions_run() {
        for agent in AGENTS {
            // Claude and Codex have session drivers of their own, outside the table.
            if let Some(coding) = crate::agents::find(agent.backend) {
                assert_eq!(agent.programs, coding.programs, "{}", agent.backend);
            }
            assert!(!agent.programs.contains(&"agent"), "{} runs a bare `agent`", agent.backend);
        }
        assert_eq!(find("cursor").unwrap().programs, ["cursor-agent"]);
    }

    #[test]
    fn agy_uses_auth_login_only_when_the_binary_advertises_it() {
        let old = "Available subcommands:\n  auth           Sign in\n  help           Show help\n";
        assert_eq!(agy_login_args(old), &["auth", "login"]);
        let bare = "Available subcommands:\n  help            Show help for subcommands\n  models          List available models\n";
        assert!(agy_login_args(bare).is_empty());
    }

    #[test]
    fn agy_login_args_for_handles_login_local_ssh_auth_and_bare_tui() {
        let current = concat!(
            "Usage of agy:\n",
            "  --model  Model for the current CLI session\n\n",
            "Available subcommands:\n",
            "  help            Show help for subcommands\n",
            "  login           Sign in to your account\n",
            "  logout          Sign out and clear saved credentials\n",
        );
        assert_eq!(agy_login_args_for(current, false), &["login"]);
        assert_eq!(agy_login_args_for(current, true), &["login", "--no-browser"]);

        let legacy = "Available subcommands:\n  auth           Sign in\n  help           Show help\n";
        assert_eq!(agy_login_args_for(legacy, false), &["auth", "login"]);
        assert_eq!(agy_login_args_for(legacy, true), &["auth", "login"]);

        let bare = "Available subcommands:\n  help            Show help for subcommands\n  models          List available models\n";
        assert!(agy_login_args_for(bare, false).is_empty());
        assert!(agy_login_args_for(bare, true).is_empty());

        let expected = if is_remote_ssh() {
            &["login", "--no-browser"][..]
        } else {
            &["login"][..]
        };
        assert_eq!(agy_login_args(current), expected);
    }

    #[test]
    fn agy_login_args_ignores_prose_and_wrapped_flags_outside_subcommands() {
        let wrapped_and_prose = concat!(
            "Usage of agy:\n",
            "  --browser  Open a browser to\n",
            "             login to your account automatically\n",
            "  --oauth    Note that\n",
            "             auth is handled on first launch\n\n",
            "Available subcommands:\n",
            "  help            Show help for subcommands\n",
            "  models          List available models\n\n",
            "Notes:\n",
            "  login to your account inside the TUI.\n",
            "  auth is remembered across sessions.\n",
        );
        assert!(agy_login_args_for(wrapped_and_prose, false).is_empty());
        assert!(agy_login_args_for(wrapped_and_prose, true).is_empty());

        let header_stopped = concat!(
            "Subcommands:\n",
            "  models          List available models\n",
            "Examples:\n",
            "  login           not a subcommand\n",
            "  auth            not a subcommand\n",
        );
        assert!(agy_login_args_for(header_stopped, false).is_empty());
        assert!(agy_login_args_for(header_stopped, true).is_empty());

        let commands_header = "Commands:\n  login  Sign in\n";
        assert_eq!(agy_login_args_for(commands_header, false), &["login"]);
        assert_eq!(agy_login_args_for(commands_header, true), &["login", "--no-browser"]);
    }

    #[test]
    fn remote_ssh_detection_checks_standard_ssh_env_vars() {
        use std::ffi::OsString;
        assert!(!is_remote_ssh_from(|_| None));
        assert!(!is_remote_ssh_from(|_| Some(OsString::new())));
        for var in ["SSH_CONNECTION", "SSH_TTY", "SSH_CLIENT"] {
            assert!(
                is_remote_ssh_from(|k| (k == var).then(|| OsString::from("1"))),
                "{var} should be detected as SSH"
            );
        }
    }
}
