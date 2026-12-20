# Hanzo Gen

[![Open in Hanzo](https://hanzo.app/badges/open-in-hanzo.svg)](https://hanzo.app/dev/open?repo=github.com/hanzoai/gen&ref=main&action=open) [![Edit with Hanzo](https://hanzo.app/badges/edit-with-hanzo.svg)](https://hanzo.app/dev/open?repo=github.com/hanzoai/gen&ref=main&action=edit) [![Deploy with Hanzo](https://hanzo.app/badges/deploy-with-hanzo.svg)](https://hanzo.app/dev/open?repo=github.com/hanzoai/gen&ref=main&action=deploy)

The agentic harness. `gen` launches a coding agent in your terminal with the
Hanzo MCP toolset attached, routes its model calls through api.hanzo.ai, and
streams the session live to mission control. Hanzo's own agent is the default;
Claude Code, Codex, Cursor, Antigravity, Gemini, Qwen, OpenCode and the rest are
one flag away.

`hanzo dev` is Gen too: the Hanzo CLI links this crate, so `gen` and `hanzo dev`
take the same flags and run the same session.

## Install

```sh
curl -fsSL hanzo.sh | sh
```

Gen signs in with your Hanzo account, the same one the Hanzo CLI
uses. Sign in once:

```sh
hanzo auth login
```

## Use

```sh
gen                          # an interactive Hanzo session
gen "fix the failing test"   # a task, run headless
gen --claude                 # Claude Code
gen --codex "add a test"     # Codex, headless
gen --cursor                 # Cursor's agent
gen --gemini                 # any agent is a flag
gen --claude -- -c           # args after -- go to the agent
gen --resume <id>            # pick a linked session back up
gen --help                   # every flag
```

## Routing

Every agent's model calls go to api.hanzo.ai, which serves Enso, Zen and Kai,
so one account and one bill cover every agent. Hanzo's own agent routes there whenever
you are signed in. A third-party agent keeps its own login unless you pass
`--cloud`; with it, its calls route through api.hanzo.ai like Dev's. A few agents
have no way to name another endpoint (Cursor, Antigravity, Gemini, Copilot, Amp
and a handful more) and always use their own account. `--model enso-ultra` picks
the model on the Hanzo route.

When you are signed in, a session is registered with Hanzo cloud and its events
stream to mission control; `--no-link` keeps it local. Gen reads what the Hanzo
CLI has on file (`hanzo config profile`): `hanzo config set code.link false` keeps
every session local, and `hanzo network use local` points Gen at your own cloud. A
CLI too old to say keeps the session local on api.hanzo.ai until `hanzo upgrade`.

## Measure human corrections locally

Set the following in `.hanzo/project.toml` to evaluate feedback before training.

```toml
[learning]
shadow_eval = true
```

Opt in to each observed session with `gen --learn` or `hanzo dev --learn`.
Shadow mode skips learning memory injection, experience capture, automatic weight
restore, compilation and promotion. It leaves previously deployed weights in place.
A project setting alone cannot opt you in. Omit `--learn` to stop collection.
Normal model routing and session linking still apply. Use `--no-link` to disable
mission control streaming.

Run `gen weights corrections --shadow` or `hanzo weights corrections --shadow`
to read local totals. The owner-only metrics file `.hanzo/memory/shadow_eval.json`
contains four integer counts. Remove it between sessions to reset them.

- `sessions_started` counts opted-in sessions. `workflows` counts those with an
  observed assistant response or tool call. Backends without observable turns
  contribute only to starts.
- `corrections_per_100_workflows` counts factual and procedural corrections
  following an observed decision, scaled to 100 workflows. Preferences, temporary
  requests and messages flagged as containing secrets are excluded.
- `repeat_error_rate` is the fraction of these corrections that repeat a normalized
  instruction after another decision in the same workflow. This is a proxy for
  repeat errors. Compare similar interactive sessions on backends that emit user
  follow-ups. Single-prompt runs cannot measure repeated feedback.

Undefined rates appear as `null`. Matching uses only a session-local set of
digests. The evaluator saves no text, identities or digests.

## Examples & Integration

Runnable multi-turn assistant and tool-dispatch examples in [`examples/`](examples/):

- **Python**: [`examples/python/assistant.py`](examples/python/assistant.py) (Two-turn tool calling loop)
- **TypeScript**: [`examples/typescript/assistant.ts`](examples/typescript/assistant.ts) (Native fetch assistant)
- **Go**: [`examples/go/main.go`](examples/go/main.go) (Standard `net/http` conversational round)
- **Rust**: [`examples/rust/`](examples/rust/) (Type-safe tool calling client with `reqwest`)
- **cURL**: [`examples/curl/assistant.sh`](examples/curl/assistant.sh) (One-liner CLI query)

## Headless Single-Prompt & Troubleshooting

Run any harness in headless single-prompt mode:

```sh
hanzo "summarize this repository"
hanzo --claude "summarize this repository"
hanzo --codex "summarize this repository"
hanzo --gemini "summarize this repository"
```

### Verified flags & runtime notes

- **Hanzo MCP attachment (`hanzo __mcp`)**: attached automatically for `dev`, `claude`, and `codex` (and opt-out via `--no-mcp`). Repo-local `.mcp.json` / project settings remain isolated unless `--project-mcp` (`--trust-project`) is passed.
- **Gemini headless runs**: `--gemini` does not attach a per-run MCP flag on the CLI; register Hanzo MCP once in user scope via `gemini mcp add -s user hanzo hanzo-mcp` if desired.
- **Local / offline runs**: pass `--no-link` to skip cloud session streaming while preserving local execution and `hanzo dev · session summary` formatting.
- **Running the test suite (`Linux` / `WSL2`)**: the CI suite tests UNIX signal and `HOME` isolation invariants (`hanzo.yml`). On Windows hosts, run the Linux test matrix inside WSL2 (`cargo test --locked`) in addition to native Windows checks (`cargo test --locked --test multi_agent_harness_matrix --test filesize`).

## Compare checkpoints

Run `gen rsi orchestrate --plan plan.json --out archive.json --radar scores.svg` inside a managed
experiment. Each engine must serve its own pinned checkpoint on a direct engine
URL. The command uses the same native harness, sandbox and per-checkpoint limits
for every engine. It runs the existing frozen arm on each checkpoint, including
previously edited or trained weights. It does not modify weights.
The optional SVG plots paired held-out percentages in groups of up to eight
axes. The table identifies each axis and its sample count. Small panels use bars.

The JSON plan contains a `run_id`, a `baseline`, a nonempty `candidates` array,
and positive integer `max_steps`, `max_tokens` and `max_wall_secs` limits.
Each engine needs a unique `name`, `engine_url` and `checkpoint_sha256`.
Supply any engine credential through `HANZO_ENGINE_TOKEN` only.

Add a `dimensions` array. Each entry has a lowercase dotted `name` such as
`science.physics`, a `target_pct` from 0 to 100, an optional `protected` flag,
and a `tasks` array in the same format as `gen rsi run --tasks`. Use distinct
item IDs across the plan and separate families and prompts for the `select`
and `report` splits. Each dimension needs both splits. Tracks describe the
execution task. Dimensions describe what the task measures.

The private archive contains the per-engine reports, paired rates, Wilson
intervals, McNemar comparisons and gaps to each target. The exploratory
Pareto frontier uses complete selection pairs only, excludes protected
regressions and requires improvement on at least one axis. Held-out outcomes
never rank candidates. The local archive cannot authorize promotion or publication.

## Build

```sh
cargo build --release
cargo test
```

## License

MIT
