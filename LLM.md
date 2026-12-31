# Hanzo Gen

The agentic harness: `gen` launches a coding agent, attaches the Hanzo MCP
toolset, routes the agent's model calls through api.hanzo.ai, and streams the
session to mission control. Hanzo's own agent (`dev`, hanzoai/dev) is the default; Gen
is what launches and routes it and every other one. Crate `hanzo-gen` (lib
`hanzo_gen`, binary `gen`), MIT, public.

`hanzo dev` is this crate. hanzoai/cli depends on `hanzo-gen` by pinned git rev
and flattens [`Args`] onto `hanzo`, `hanzo dev`, `hanzo desktop` and `hanzo
sandbox run`, so every launcher takes the same flags and runs `hanzo_gen::run`.

## Shape

| file | what |
|---|---|
| `src/lib.rs`, `lifecycle.rs`, `routing.rs`, `stream.rs`, `render.rs`, `supervise/` | `run(host, opts)`: resolve route, link the cloud session, equip MCP + kit, launch, stream, supervise, finalize, print the summary. `Options`, `warn`. |
| `src/native_repl.rs`, `src/app_server/` | the native engine's two ways in: headless, and interactive, which serves the app-server protocol (`run_io`, the same dispatch `gen app-server` answers on stdio) on a private socket (`socket`: Unix 0600 in a 0700 directory; loopback WebSocket with a bearer on Windows) and runs `dev --remote` on the terminal. `items` turns engine events into protocol items; `thread` keeps each thread as `thread.json` beside its engine session. A plan turn and a review are read-only turns; a plan's `<proposed_plan>` becomes an item of its own. A thread the interface opens for a title or a recap (`features.shell_tool` off) has no tools. |
| `src/a2ui/` | Native Google A2UI 1.0 protocol types (`createSurface`, `updateComponents`, `updateDataModel`, `deleteSurface`), Hanzo catalog (`https://hanzo.ai/a2ui/catalog/v1`), zero-trust validator, `render_ui` agent tool + `gen __a2ui` stdio MCP server, fenced ```` ```a2ui ```` extraction, and incoming `a2ui.action` user actions. |
| `src/embedded/` | `run_embedded_turn(host, req)`, `StaticHost`, `EmbeddedTurnRequest`, `EmbeddedTurnResult`, `EmbeddedAction`: canonical in-process driver for `hanzod`, Hanzo Desktop, Mobile, and `hanzo eval` (`minimal/` single-tool `shell` loop: SSE streaming with `read_timeout(180s)`/`timeout(720s)` + truncated-stream retry, no default step limit (an opt-in `--max-steps` bounds a turn), a repeated-failure note to the model, per-task & once-per-step mid-task HTTP `401` IAM token refresh, and `hanzo-gen-results` eval dataset collector). |
| `src/wsp/`, `src/autopilot/`, `src/rsi/` | Native Rust weight-space projection primitives (`wsp`), surgical autopilot + decontam (`autopilot`), and `RecursiveSI v1` runner (`rsi`). |
| `src/args.rs` | `Args` (the clap flags), `Args::dev(command)` (tool is a flag), `Args::into_options`, `expand` (`--<agent>` → `--backend <agent>`). |
| `src/host.rs` | `Host` trait, `Account`, `Profile`, `Provider`, `BRAND`, `token(brand)`, `claim` (THE owner/name validator, the CLI's too), and `host::Command` (the standalone host). |
| `src/root.rs` | `Root`: every path Gen writes under a home, from one value the launcher picks (`Root::user()` / `Root::need()` in a `main`, `Root::at(dir)` in tests). Reads `$HOME` itself: an unset, empty or relative home is no home. |
| `src/exe.rs` | THE program resolver: `find` (full path, absolute PATH entries only), `command` / `bare` (THE way to make a `Command`: the child gets only those entries, so a `#!/usr/bin/env node` finds no `./node`; on Windows `NoDefaultCurrentDirectoryInExePath=1`), `version` (in the program's own directory, first line only, with a time limit). `root_is_the_one_resolver` fails the build on a `Command::new` anywhere else; `stream.rs`'s `spawn` refuses a program not named by full path. |
| `src/cli.rs` | Gen's command line, for `gen …` and `hanzo gen …` alike: one match from the first word to its module; anything else is a session (`expand`, parse, `dev("gen")`, `into_options`, `run`). |
| `src/main.rs` | the `gen` binary: `cli::run` with this user's `Root` and `host::Command::found()`. |
| `src/backend/` | `BackendKind`, `select` (THE one place a backend is resolved), `Spec`, `Route`/`Routing`, `resolve_or_install_mcp`. |
| `src/agents/` | one adapter per third-party agent + `wire.rs`; `testdata/*.jsonl` are real captured streams. |
| `src/claude/`, `src/dev/` | Claude Code; `dev`/codex/interpreter (the codex grammar). |
| `src/mcp.rs` | the lazy MCP proxy (`<exe> __mcp -- hanzo-mcp …`). Both `gen` and `hanzo` route `__mcp` here before parsing. |
| `src/kit/` | the org's kit + `hanzoskills.com` auto-detection: skills written where the backend reads them, cloud tools as one MCP server. |
| `src/session.rs`, `event.rs`, `control.rs` | `/v1/agents/sessions` client, event vocabulary, remote steer/stop. |
| `src/target.rs`, `context/`, `sample.rs` | run-target registry + heartbeat (`beat`, `present`), machine snapshot + system probes, live metrics. `hanzo up` and `hanzo link` use them too. |
| `src/runner/` | routed runs: claim, run, git workspace/deploy-key isolation, report (`serve`, `beat_and_serve`). A run in its own checkout, or in place in a granted folder (below). |
| `src/contract/` | wire-stable `AgentRun`, `HarnessLock`, and `EvidenceRecord` conformance contract + canonical SHA-256 verification. |
| `src/harness.rs`, `settings.rs`, `native.rs` | connected accounts + usage line, `~/.hanzo/settings.json`, native agent sign-in table (`hanzo auth login` reads it). |
| `src/summary.rs`, `savings.rs`, `ledger.rs` | end-of-session block; prices/tallies/meter rows/number formatting (the console uses them too); MCP tool-call ledger. |
| `src/private.rs` | THE owner-only atomic file write (`write`, `create`). The CLI writes its credential store and config through it. |
| `src/theme.rs`, `home.rs`, `tier.rs` | Claude theme + config home per route; model tiers. |
| `src/embedded/minimal/` | the native minimal turn loop (`mod.rs`, `request.rs`) and its limits: `budget.rs` (opt-in step, cost, token, wall and run limits, `Limits` flags, repeat-failure note), `shell.rs` (the one tool, `strip_secrets`), `confined.rs` (`Sandbox`, `run_confined`: a setup or grader command under bwrap or sandbox-exec with a cleared environment), `reap.rs` (what a model command left running: found by an environment tag or its directory, stopped), `events.rs` (profile events), `protocol.rs` (SSE reassembly, `request_id`), `store.rs` (retry judge), `eval/` (suites, grading, receipts: `workspace.rs` (pristine grader copy, the grading marker), `graders/` (the built-in graders, Python), `provenance.rs`, `sealed.rs`, `suites.rs`, `exec.rs` (the one loop over tasks), `profile.rs`, `structured.rs`, `agent.rs` + `relay.rs` (`--profile codex`: an outside agent on the same tasks, endpoint and grader; the relay holds the credential and keeps each call's id and model), `mock.rs`). |
| `src/rsi/` | RecursiveSI: `spec.rs` (tracks, arms, outcomes, seal), `split.rs` (select/report split), `stats.rs` (Wilson, exact McNemar, refusals), `runner.rs` (analysis), `engine.rs` (the live executor), `cli.rs` (`hanzo rsi`; the `gen` binary is the same code). `src/autopilot/`, `src/wsp/`: surgical autopilot and the WSP primitives. |
| `src/learning/engine_identity.rs` | THE checkpoint gate: `verify` asks the engine `/v1/learning/identity`, `pin` refuses any digest that is not the expected one. |
| `spec/`, `src/spec_tests/` | the language-neutral harness contract and the Rust tests that hold it (below). |
| `src/testmock.rs`, `tests/filesize.rs`, `tests/signals.rs` | `#[cfg(test)]` hand-rolled cloud over TCP; `<= 1,000`-line file size gate; signal relay integration suite. |

## The Host

Gen signs nobody in and stores no credential. Everything account-shaped comes
from the program it runs in:

```rust
pub trait Host: Send + Sync {
    fn profile(&self) -> Pending<'_, Profile>;                      // api, local, org, provider, identities, link, theme
    fn account<'a>(&'a self, brand: &'a str) -> Pending<'a, Result<Option<Account>>>;  // fresh token
    fn refresh(&self, brand: &str) -> Vec<String>;                  // `<cli> auth token --brand B`
    fn key(&self, provider: Provider) -> Result<Option<String>>;    // stored provider key, read lazily
    fn meter<'a>(&'a self, brand: &'a str, query: &'a [String]) -> Pending<'a, Result<Value, String>>; // GET /v1/usage/summary data, as brand
}
```

- **hanzo-cli** (`commands::dev::Store`): its IAM store (`store::active_token`,
  refreshing, on ONE config behind one lock held for the whole ask, so an IAM
  identity move made by one ask is never overwritten by another),
  its vault (`provider::key`), its network/org/`code.*` config, its
  authenticated seam for the meter. `refresh` is `current_exe auth token --brand B`.
  `hanzo config profile` (hidden) prints `Store::profile()` as JSON.
- **gen** (`host::Command`): the `hanzo` command on PATH, found by full path in
  absolute PATH entries only, asked with a 20 s limit. `found()` reads
  `hanzo config profile` once (the CLI is the ONE reader of its config); a CLI
  that cannot say leaves `Profile::unread()`: api.hanzo.ai and NOT linked.
  `account` = `hanzo auth token --brand B`, owner/name read off the token and held
  to `claim` (a label, never a decision). "not signed in" is `None`; any other
  refusal is the CLI's own words and stops the session, as `hanzo dev` does.
  `key(Hanzo)` = `HANZO_API_KEY`. `meter` = `hanzo usage summary --range … --start … --end …`
  for the default brand; another brand's meter is refused rather than read wrong
  (the CLI's generated commands take no brand).

A refused credential is said once, `host::SIGNED_OUT` (`signed out — sign in`): a 401 from
the cloud (`session::said`), a kit refused with 401, and no credential at all. Gen never
shows the status or the gateway's body for it, and the CLI re-exports the sentence.
Identities in `Profile` are the ones the CLI holds live (`hanzo auth list -o json` `live`).

The brand rides everything a token is asked for: the session's account, the
refresh command codex-grammar agents re-run (`auth.command`/`auth.args`), and the
run-target beat. It must name the token's owner (the CLI), never `gen` itself.

## Runs in a granted folder (hanzo-inc/app#310)

A claimed run with `dir` works IN PLACE in that folder: no clone, no `git init`, no
commit or push, nothing removed after; the agent's cwd (codex's workspace-write
root) is the folder. Every target answer (register, heartbeat) carries `folders`,
the owner's active grants; `beat_and_serve` shares them with the runner as
`target::Grants`, kept from the last answer. Before anything runs, `runner::inside`
real-paths `dir` and each grant (`canonicalize`: symlinks, `..`, `/proc` links) and
requires the dir to be a directory equal to or under a grant that exists on disk;
otherwise the run reports `ok:false`, `error: "folder_not_granted: …"` and nothing
executes. A beat whose answer no longer covers a running run's folder stops it: the
run's future is dropped, and `run_turn`'s `kill_on_drop` kills the agent (SIGKILL,
the same end a time limit gives), reported `folder_not_granted: … was revoked`. A
bind mount under a grant is inside it, as the path says. A run without `dir` is
unchanged.

## Where state lives

After a tool exchange, the native loop compacts working history when the
latest response accounts for at least 90% of the gateway model's context
window. The optional byte budget still defaults to zero. On overflow,
retry only if compaction shortens the serialized history. Keep system
and developer messages, the current request and the last tool call with
all its results. Excerpts stay in the assistant role. The audit transcript
is separate.

One `Root` per session, in `Options.root`, chosen by the launcher (`gen`'s main,
the CLI's `commands::dev::session`, the `__mcp` proxy's own entry). Everything
under it: `~/.hanzo/settings.json`, `~/.hanzo/sessions/*.jsonl` (ledgers),
`~/.hanzo/kit.json`, `~/.hanzo/claude` (a routed Claude's home),
`~/.hanzo/<agent>/run-*` (below), `~/.agents/skills`, `~/.claude`, and under the
data dir `code/sessions`, `code/targets`, `machine-id`. `root_is_the_one_resolver`
fails the build if anything else resolves `$HOME`; tests use `root::scratch()`, a
temp dir per test process.

**Each Hanzo-routed launch of an agent that reads a home (grok, cline, hermes,
omp, pi, crush) gets its own**, `~/.hanzo/<agent>/run-XXXX`, mode 0700, held in
`Launch.cleanup` (`Scratch { files, locks, dirs }`) and removed when the session
ends. Its config names that session's `--project-dir` and `--ledger`; a shared home
let one session's tools act on another's repository. On its own account an agent
gets no home of ours (crush keeps its own data directory and history).

A home's `gen.lock` is locked (`File::try_lock`) for the session's life, by Gen and
by the agent, which inherits the descriptor; the next run of that agent sweeps only
homes whose lock it can take. So a session on another host, in another pid
namespace, or whose agent outlived Gen keeps its home, and a SIGKILLed one's home
goes. A home with no lock file yet is being made and is left.

`control::relay()` is made before the child starts and named with `Relay::to(pid)`:
while the child runs, SIGTERM and SIGHUP go to it, and SIGINT too unless Gen is in
its terminal's foreground group (the child heard that Ctrl-C already). A signal Gen
was started ignoring (`nohup`) stays ignored. Dropping the relay once the child is
reaped puts each signal back as Gen started with it, so one that comes while the
session closes out ends Gen at once. `tests/signals.rs` holds all of it against the
built binary. On Windows only Ctrl-C is held.

## The harness contract

`spec/` is the one description of the harness that Rust and Python share: `schema/*.json`
(eval task, eval receipt, RSI outcome, RSI seal) and `fixtures/*.json` (golden vectors for
stats, step and run caps, retry and SSE, manifests and grading, sealed receipts and sample
provenance, the select/report split, RSI seals and analysis, the autopilot cache key and
decontamination, the checkpoint pin). `src/spec_tests/` runs every fixture through the Rust
code (in-crate, because it reaches crate-private items). hanzoai/python-sdk `pkg/hanzo-gen`
vendors a copy under `hanzo_gen/spec/` and passes the same fixtures; the `hanzo` CLI is the
only user surface, Python is a sketch.

`spec/DIGEST` is SHA-256 over `"<sha256>  <path>\n"` for every file under `spec/` but
`DIGEST`, sorted by path. Changing a fixture or schema: change the Rust, change the
fixture, write the new digest, copy `spec/` to python-sdk `pkg/hanzo-gen/hanzo_gen/spec/`
(`spec/ORIGIN` there names this commit and is outside the digest), set `PINNED_DIGEST` in
`hanzo_gen/spec.py` (`spec.digest(Path("spec"))` prints it), and make both suites pass.

What the contract fixes, and the code enforces:

- **Limits: none unless a caller sets one.** A turn, an eval task and an RSI task have no step
  limit, no wall clock, no spend cap and no token cap by default, and nothing bounds any of
  them from above; a long-horizon run may take a million steps. `--max-steps`,
  `--max-wall-secs`, `--max-cost-usd`, `--max-tokens` or `-c max_steps=...` on `gen exec`, the
  terminal interface and the app-server (`budget::Limits`), `maxSteps` in a manifest task, `--max-steps` on
  `eval run` and `rsi run`, and `--run-max-cost-usd`, `--run-max-tokens`, `--run-max-wall-secs`
  for a whole run (`RunCaps`) are opt-in: unset is unlimited, and one that is set is held only
  to be at least 1 (a positive, finite number of dollars). An account's spend is bounded by the
  platform's spend cap at the billing layer, not by the harness. The cost cap trips only when
  the route reports a cost; an unknown cost is `None`, never zero. A run that stops on a limit
  says which one. A command that keeps failing never ends a run: after the same command (as
  `normalise_command` spells it: whitespace and trailing separators dropped) fails 5 times in
  a row, and at every multiple of 5, the tool result carries a `note` to the model, and the
  turn goes on. Receipts state the limits in force: an eval receipt has `limits` (`maxSteps`,
  `runMaxCostUsd`, `runMaxTokens`, `runMaxWallSecs`) and a `maxSteps` on every task row, an
  RSI report has `limits`; `null` is no limit. One command's own timeout is not a run limit
  and stays (`HARD_MAX_COMMAND_TIMEOUT_SECS`).
- **The grader is not the model's.** A manifest task may name `verifierFiles` (setup files
  put back from `setupFiles` before grading; one with no setup text is refused) and
  `graderFiles` (path to text, written only into the grading copy, never the model's
  workspace). The grader (`eval/workspace.rs`) copies the workspace to a fresh directory,
  restores and writes those files, and runs the check through `confined::run_confined`
  with a random marker on stdin (`{marker}` in `expectedStdout` is that marker; stdout
  must contain it). The built-in Python graders (`eval/graders/`: `common.py` plus one per
  task) run as `python3 -I .grade/grade.py`: the file unlinks itself, turns off
  `PR_SET_DUMPABLE` (Linux; `PT_DENY_ATTACH` on macOS) and refuses to grade, exit 75, when
  that fails (`common.py`), runs the model's module only in a child (`python3 -I -c`, stdin and
  stdout on `/dev/null`, a clean environment, the result over a private pipe, never the
  marker), compares values against a reference with per-run random inputs, and the parent
  alone prints `<TOKEN> <marker>`. A module that prints a success line and `os._exit(0)`s
  at import, or shadows a stdlib module, passes nothing. RSI task checkers run the same way.
  A grader that cannot run is not the model's failure: a first word of `verify_command` the
  sandbox does not find (`command -v`), or exit 75 from a task with `graderFiles`, is
  `NotMeasured`; the sample is an `infra_error` (`Verdict.not_measured`, the cause in
  `error`), never a Fail. Exit 127 or 75 from a model's own command stays a plain fail.
- **Nothing the model started outlives its turn.** The model shell runs in its own process
  group, and under bwrap in a new pid namespace (`--unshare-pid`); after every command in a
  confined mode the group is killed and `reap::sweep` stops anything else carrying the
  command's tag, a `GEN_COMMAND_OF=<workspace>` variable in its environment (Linux:
  `/proc/*/environ`; macOS: `KERN_PROCARGS2`, which the kernel hides for Apple's own
  binaries) or, on macOS, a working directory inside the workspace (`proc_pidinfo`). A
  process left that cannot be stopped fails the command. Grading sweeps again first
  (`verdict`), and a process left there is `NotMeasured`. `danger-full-access` is the
  policy's own choice: the command may leave things running and is swept afterwards. On
  macOS there are no pid namespaces; a process that clears its environment and leaves the
  workspace escapes the sweep, and the grader's `PT_DENY_ATTACH` is what remains.
- **Confinement.** `Sandbox::detect()` is `Kernel` where a trial run works (bwrap with
  unprivileged user namespaces on Linux: `--unshare-all`, read-only `/usr` and the few
  files the loader needs, a private `/tmp`, the workspace the one writable bind, no network;
  `sandbox-exec` on macOS: no network, writes only in the workspace, no reading of data
  under `/Users`, root's home, `$HOME` and the temp dir except the workspace), else
  `Absent`. The environment of every setup and grader command is cleared to `PATH`,
  `HOME` (the workspace) and `LANG` (`exe::confined`); on Linux the directories of the
  host's own `PATH` (a NixOS store path, `/run/current-system/sw/bin`) are bound read-only
  and put after `/usr/local/bin:/usr/bin:/bin` (`host_tool_dirs`), so `python3` is found
  where the host keeps it; the model's shell strips every
  credential name instead (`shell::STRIPPED_SHELL_ENV`, including `HANZO_ENGINE_TOKEN`,
  `HANZO_LOCAL_ENGINE_TOKEN`, `ENGINE_GATEWAY_SHARED_SECRET`,
  `HANZO_GATEWAY_SHARED_SECRET`, one list). The receipt carries `confined`; a run against an
  engine (`run_eval`, `EngineExecutor::connect`) is refused on a host with no kernel
  sandbox before the engine is asked, and `trainable` and `engine.verified` need
  `confined`. A mock run on such a host still runs, `confined: false`. The Linux recipe has
  not run on any host without production load (nor `--unshare-pid`, the PATH binds or
  `prctl`); the macOS profile has.
- **Sealed and trainable.** A task is sealed unless it says `"sealed": false`; a suite
  read from a file is sealed and runs only against a verified engine (`--engine-url`), and
  a plaintext `--share` of a sealed suite is refused. A sealed task's receipt row says
  `sealed` for the title, `exit=<code>` for the summary and `sealed` for the error.
  `trainable` is true only when the run was live, the engine was verified, the suite is
  built in (`core`, `quick`), every task is not sealed, and every sample is scored and
  uncontended. Receipt `hanzo-gen-eval/v2` carries `engine {verified, checkpointSha256,
  engineBuild}` (the digest is 64 hex, never all zero); every sample carries `outcome`
  (`pass`, `fail`, `infra_error`), `requestIds`, `checkpointSha256`, `engineBuild`,
  `hostContention` and `trainable`; a verified receipt carries the digest on every task; a
  scored sample has at least one request id. A 404, a timeout or a refusal on any call of
  a task, not only the first, is an `infra_error`, never a failed item; a run with more than
  5% of them is refused. A sample taken while the host was contended is `invalidated`: it
  is out of `passRate` and the Wilson interval, counted in `contended`, and a run with more
  than 5% of them is refused. A receipt through the gateway alias or the mock is allowed
  and is not trainable.
- **Engine identity.** `--engine-url` plus `--checkpoint-sha256` make a run verify the
  engine (`learning::engine_identity`): the real digests must match, the model must be
  loaded, and an alias is never substituted; `--model` other than the engine's own model
  is an error. The probe never follows a redirect. `VerifiedEngine::recheck` probes again
  after every task and at the end; any difference is `Drift` and the run stops, and a
  response whose `model` differs from the pinned one is refused
  (`ensure_response_model`).
- **RSI runs are live.** `hanzo rsi run` requires `--engine-url`, `--checkpoint-sha256` and
  `--tasks`; each outcome comes from the turn loop on the verified engine and is graded
  by the task's own checker. There is no dry, smoke or mock mode. Only `frozen_baseline`
  has a live executor; the other five arms are refused before any call. A scored outcome
  with no model call (`check_evidence`) is refused, and a test fails if one is produced.
  An outcome carries `tokens`, `engine_build`, `host_contention` and `trainable` (never
  true for an infra error or an invalidated sample) and no digest of the grader's output;
  the seal needs a real 64-hex checkpoint and harness hash (the harness is the SHA-256 of
  the running binary). A task id seen twice is refused. Infra errors and contended samples
  are counted apart, and more than 5% of either refuses the report.
- **Comparisons.** `stats::compare` refuses a self-paired run (the two arms share a run
  id or a request id), fewer than 20 paired items and a baseline that passes nothing; those
  arms are unlabelled and out of attribution. Fewer than `MIN_DISCORDANT_PAIRS` (6)
  discordant pairs is `inconclusive`, not a refusal: the McNemar counts, the exact p and a
  Newcombe (method 10, corrected phi: `B = ad - bc`, `B - n/2` above `n/2`, 0 within `[0, n/2]`; all
  products in f64, so 12/0/0/12 is about +-7.58 pp and 130k+ pairs do not overflow) 95% interval on the paired difference (`delta_pp_lower`,
  `delta_pp_upper`) are reported, the arm is unlabelled and out of attribution, and its
  efficiency has no `delta_pp_vs_baseline` (an `Option`, `None` when there is no decided
  comparison, never 0.0). A sealed task's `error` in an RSI outcome is concealed as in the
  eval receipt (`sealed::conceal`).
- **The split.** Select and report share no id, no family, no prompt digest and no near
  duplicate. A prompt is `normalise`d (case folded, whitespace collapsed, digits masked)
  before it is hashed, and two prompts whose word trigrams overlap at 0.8 or more
  (Jaccard) are one prompt. A task names its `family`; a report item in a family with a
  select item is a numeric twin and the split is refused (`assign` buckets a family, not an
  item). The autopilot recomputes every prompt digest, takes held-out items and refuses an
  overlap before it runs.
- **Spec validator.** The mini JSON-Schema validator in both languages knows `type`,
  `const`, `enum`, `required`, `properties`, `additionalProperties: false`, `items`,
  `minimum`, `minLength`, `maxLength`, `minItems`, `not`, `allOf`, `if/then/else` and
  `pattern` of the form `^[class]{n}$` only; any other pattern panics the Rust validator,
  so a schema cannot ask for a check nothing makes.

## Rules

- Gen depends on nothing in hanzo-cli. `hanzo-client` (the platform client) is
  a separate crate in hanzoai/cli's tree, consumed by pinned rev as it intends;
  hanzo-cli `[patch]`es that git source to its own path so one copy links.
- One way each: `warn`, `private`, `savings` formatting, `native` live here and
  the CLI uses them. The CLI keeps only its seam-bound `savings::summary`.
- Strings say `hanzo dev` / `hanzo --resume`: they are the CLI's surface and the
  CLI resumes a `gen` session from the same `~/.hanzo` store.
- Tests never touch a home: `testmock` for the cloud, a stand-in `hanzo` script
  for `host::Command`, `root::scratch()` for every path. hanzo.yml runs the suite
  with HOME an empty read-only dir, then an empty writable one that must still be
  empty after; locally, the suite also passes with the real HOME bind-mounted
  read-only (bwrap, TMPDIR outside it).
- Every `.rs` source and test file under `src/` and `tests/` MUST stay `<= 1,000`
  lines (`tests/filesize.rs` `source_files_under_1000_lines` enforces this at test
  time). Split growing modules into focused submodules (`<mod>/mod.rs`, helpers,
  `tests.rs`) well before reaching the ceiling (target `< 850` lines).
- Shape multi-step changes into small, atomic `<type>(<scope>): <summary>` commits
  rather than monolithic dumps, keeping every commit green under `cargo test` and
  `cargo clippy --all-targets -- -D warnings`.
- Never run 30-minute polling daemons or cron loops for agent coordination or evals:
  use SSE streaming (`stream: true` on `/v1/chat/completions`, `hanzo team events`,
  reactive completion) and coordinate across sibling agents via `hanzo team` channels
  and the private Science Ledger (`hanzo-research` / `hanzo science`).
- Always name eval outputs **Hanzo Gen results** (`hanzo-gen-results`, `hanzo eval run/results`) —
  never "freehand" or "harness". There is no default step limit anywhere. First-class Harbor adapter lives in `hanzoai/harbor` (`AgentName.HANZO = "hanzo"`).
- **Native Rust only for all benchmarks, RSI, and training runners:** never write ad-hoc Python
  benchmark or RSI wrapper scripts. All suites, ablation arms, verification loops, and sealed
  statistical reports live natively in Rust inside `hanzoai/gen` (`hanzo eval`, `hanzo rsi`,
  `hanzo wsp`, `hanzo autopilot`).
- **`gen bench code` rows must be re-gradable:** every private test is graded (a row graded on
  fewer is `partial`, never a pass); each row keeps the candidate hash (source in
  `<out>.candidates/<sha256>.py`), per-test verdicts, tool commit, executable SHA-256, endpoint-reported
  model, and separate generation/grading limits and times. Problem choice is the full set or a seeded
  platform x difficulty sample recorded in the summary. One extraction routine
  (`solve::extract_code_block`) serves every arm; module prelude goes after the docstring and
  `__future__` imports (`solve::with_python_preamble`). Functional (`class Solution`) problems are
  graded with the public LiveCodeBench `grade_call_based` rules: one `json.loads` argument per input
  line, a top-level tuple result becomes a list, then Python `==` against the decoded expected value
  (no float tolerance); one subprocess per test. A functional problem with no `func_name` is recorded
  as `ungradable_functional`.
- `gen bench code --dataset` reads official LiveCodeBench rows directly (`bench_suite/official.rs`):
  `public_test_cases`/`metadata` JSON strings, `private_test_cases` plain JSON or base64 -> zlib ->
  pickled str, read by a decoder that accepts only a pickled string. No conversion step. Rows and the
  summary carry private tests loaded vs graded.

## Work

    cargo build            # target/debug/gen
    cargo test
    cargo clippy --all-targets -- -D warnings

## Release

The version is set by hand in Cargo.toml and the tag `vX.Y.Z` names it;
`.github/workflows/release.yml` refuses a mismatch and mints nothing. It builds
five targets from one amd64 runner (musl + darwin via cargo-zigbuild, msvc via
cargo-xwin), smokes the linux binary in a job that holds nothing, verifies all ten
files, attests the five archives and publishes. hanzo.sh installs `gen` once a
release carries this machine's archive.

Permissions are per job: nothing by default; `version` and `build` read only,
hold no secret and restore no cache (builds run cold: a build compiles
third-party build scripts, and a cache it trusted would be code anyone who can
write the store could plant). Each build hands on its archive as an artifact
named for its target and the archive's sha256 as a job output. `smoke`
(`permissions: {}`) runs the linux binary; `publish` needs it, runs nothing it was
handed, downloads each artifact by exact name into `dist/<target>/` (which must
hold exactly that target's two files), refuses an archive whose digest is not its
build's, attests the five archives (`actions/attest-build-provenance`), and only
then opens, fills and publishes the release; the write token is in that one step's
environment. Actions, and hanzoai/ci in `cicd.yml`, are pinned by commit; hanzoai/ci
at that commit still names `actions/checkout@v4` and `dtolnay/rust-toolchain@stable`
by tag, which is hanzoai/ci's to pin.

hanzoai/cli's install.sh verifies a gen download's attestation against
`.github/workflows/release.yml` at its tag with a signed-in `gh` that has
`attestation verify --source-ref` (hanzo.sh names the signer in gen's row); with
none, or an older gh (Ubuntu's 2.45.0), the install says "provenance not checked"
and why. A tool with a signer installs from `vX.Y.Z` tags only. hanzo.sh passes
the signer only once that install.sh is on hanzoai/cli main.

Repository, as set: immutable releases on, so a published release's assets and
tag stay as published. Ruleset "main" keeps `main` from force-push and deletion,
no bypass. "main through a pull request" requires a pull request with 0 approvals;
the admin role bypasses it. "release tags" blocks creating, updating, deleting and
force-pushing `refs/tags/v*`; the admin role bypasses all four, always. Every
hanzoai member is an org admin (11 of 11), so in practice any member can push a
`v*` tag and cut a release. The default workflow token is read-only and Actions
are off until the owner turns them on.

**The org build cache is code a build trusts, and more can write it than any one
repository (which is why this release does not use it).** hanzoai/ci `bin/cache`
keeps sccache objects in the org's bucket under `<GITHUB_REPOSITORY>/<name>/<key>`
and `…/latest`, and it decides "trusted ref" from the job's own environment: any
tag, or the default branch. The prefix is the caller's to declare and the IAM
identity is the org's, so any workflow in the org holding the KMS pair can write
another repository's prefix, and a later build restores `latest` and links what
it finds. The fix belongs in hanzoai/ci and the store (server-side per-repo
scoping).

After a release: bump hanzoai/cli's `hanzo-gen` rev to the tag's commit.

## Eval receipts

`feat/run-receipt` is superseded by `POST /v1/eval/runs` (the cloud picks the items, grades, and files the run) and must not merge. Clients here read the run; they never post a score.
