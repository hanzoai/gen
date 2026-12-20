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
| `src/a2ui/` | Native Google A2UI 1.0 protocol types (`createSurface`, `updateComponents`, `updateDataModel`, `deleteSurface`), Hanzo catalog (`https://hanzo.ai/a2ui/catalog/v1`), zero-trust validator, `render_ui` agent tool + `gen __a2ui` stdio MCP server, fenced ```` ```a2ui ```` extraction, and incoming `a2ui.action` user actions. |
| `src/embedded/` | `run_embedded_turn(host, req)`, `StaticHost`, `EmbeddedTurnRequest`, `EmbeddedTurnResult`, `EmbeddedAction`: canonical in-process driver for `hanzod`, Hanzo Desktop, Mobile, and `hanzo eval` (`minimal/` single-tool `shell` loop: SSE streaming with `read_timeout(180s)`/`timeout(720s)` + truncated-stream retry, no default step limit (an opt-in `--max-steps` bounds a turn), a repeated-failure note to the model, per-task & once-per-step mid-task HTTP `401` IAM token refresh, and `hanzo-gen-results` eval dataset collector). |
| `src/wsp/`, `src/autopilot/`, `src/rsi/` | Native Rust weight-space projection primitives (`wsp`), surgical autopilot + decontam (`autopilot`), and `RecursiveSI v1` runner (`rsi`). |
| `src/args.rs` | `Args` (the clap flags), `Args::dev(command)` (tool is a flag), `Args::into_options`, `expand` (`--<agent>` → `--backend <agent>`). |
| `src/host.rs` | `Host` trait, `Account`, `Profile`, `Provider`, `BRAND`, `token(brand)`, `claim` (THE owner/name validator, the CLI's too), and `host::Command` (the standalone host). |
| `src/root.rs` | `Root`: every path Gen writes under a home, from one value the launcher picks (`Root::user()` / `Root::need()` in a `main`, `Root::at(dir)` in tests). Reads `$HOME` itself: an unset, empty or relative home is no home. |
| `src/exe.rs` | THE program resolver: `find` (full path, absolute PATH entries only), `command` / `bare` (THE way to make a `Command`: the child gets only those entries, so a `#!/usr/bin/env node` finds no `./node`; on Windows `NoDefaultCurrentDirectoryInExePath=1`), `version` (in the program's own directory, first line only, with a time limit). `root_is_the_one_resolver` fails the build on a `Command::new` anywhere else; `stream.rs`'s `spawn` refuses a program not named by full path. |
| `src/main.rs` | the `gen` binary: `__mcp` proxy, `expand`, parse, `dev("gen")`, `into_options(Root::need()?)`, `run(host::Command::found())`. |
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
| `src/embedded/minimal/` | the native minimal turn loop (`mod.rs`, `request.rs`) and its limits: `budget.rs` (opt-in step, cost, token, wall and run limits, `Limits` flags, repeat-failure note), `shell.rs` (the one tool, `strip_secrets`), `confined.rs` (`Sandbox`, `run_confined`: a setup or grader command under bwrap or sandbox-exec with a cleared environment), `reap.rs` (what a model command left running: found by an environment tag or its directory, stopped), `events.rs` (profile events), `protocol.rs` (SSE reassembly, `request_id`), `store.rs` (retry judge), `eval/` (suites, grading, receipts: `workspace.rs` (pristine grader copy, the grading marker), `graders/` (the built-in graders, Python), `provenance.rs`, `sealed.rs`, `suites.rs`, `structured.rs`, `mock.rs`). |
| `src/rsi/` | RecursiveSI: `spec.rs` (tracks, arms, outcomes, seal), `split.rs` (select/report split), `stats.rs` (Wilson, exact McNemar, refusals), `runner.rs` (analysis), `engine.rs` (the live executor), `cli.rs` (`hanzo rsi`; the `gen` binary is the same code). `src/autopilot/`, `src/wsp/`: surgical autopilot and the WSP primitives. |
| `src/learning/engine_identity.rs` | THE checkpoint gate: `verify` asks the engine `/v1/learning/identity`, `pin` refuses any digest that is not the expected one. |
| `src/receipt/`, `src/audit/` | the run receipt and `hanzo eval verify|register`: `build.rs` (derives every hash), `hash.rs`, `schema.rs`, `emit/` (`eval` and `rsi` write the record), `verify/` (the twelve checks), `chain.rs` (the A-Chain receipt reader), `regrade.rs` (the grader's rerun), `ledger.rs`, `power.rs`; `audit/` is the CLI side (`verify`, `register`, the ledger routes). |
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
(eval task, `hanzo-run-receipt/v1`), `fixtures/*.json` (golden vectors for stats and power, the sign test over lineages,
step and run caps, retry and SSE, manifests and grading, sealed receipts and sample
provenance, the select/report split, RSI analysis, the autopilot cache key and
decontamination, the checkpoint pin, and `verify.json`: golden runs and one mutation per
audit failure). `src/spec_tests/` runs every fixture through the Rust
code (in-crate, because it reaches crate-private items). hanzoai/python-sdk `pkg/hanzo-gen`
vendors a copy under `hanzo_gen/spec/` and passes the same fixtures; the `hanzo` CLI is the
only user surface, Python is a sketch.

`spec/DIGEST` is SHA-256 over `"<sha256>  <path>\n"` for every file under `spec/` but
`DIGEST`, sorted by path. Changing a fixture or schema: change the Rust, change the
fixture, write the new digest, copy `spec/` to python-sdk `pkg/hanzo-gen/hanzo_gen/spec/`
(`spec/ORIGIN` there names this commit and is outside the digest), set `PINNED_DIGEST` in
`hanzo_gen/spec.py` (`spec.digest(Path("spec"))` prints it), and make both suites pass.
`spec/fixtures/verify.json` is written by `cargo test --lib write_the_verify_fixture --
--ignored` from `src/spec_tests/verify_{world,cases}.rs`; a test fails when it is stale.

What the contract fixes, and the code enforces:

- **Limits: none unless a caller sets one.** A turn, an eval task and an RSI task have no step
  limit, no wall clock, no spend cap and no token cap by default, and nothing bounds any of
  them from above; a long-horizon run may take a million steps. `--max-steps`,
  `--max-wall-secs`, `--max-cost-usd`, `--max-tokens` or `-c max_steps=...` on `gen exec`, the
  REPL and the app-server (`budget::Limits`), `maxSteps` in a manifest task, `--max-steps` on
  `eval run` and `rsi run`, and `--run-max-cost-usd`, `--run-max-tokens`, `--run-max-wall-secs`
  for a whole run (`RunCaps`) are opt-in: unset is unlimited, and one that is set is held only
  to be at least 1 (a positive, finite number of dollars). An account's spend is bounded by the
  platform's spend cap at the billing layer, not by the harness. The cost cap trips only when
  the route reports a cost; an unknown cost is `None`, never zero. A run that stops on a limit
  says which one. A command that keeps failing never ends a run: after the same command (as
  `normalise_command` spells it: whitespace and trailing separators dropped) fails 5 times in
  a row, and at every multiple of 5, the tool result carries a `note` to the model, and the
  turn goes on. Receipts state the limits in force: a run receipt has `limits` (`max_steps`,
  `run_max_cost_usd_micros`, `run_max_tokens`, `run_max_wall_secs`, ...); `null` is no limit and a
  limit is recorded, never enforced by the verifier. One command's own timeout is not a run limit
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
  binaries) or, on macOS, a working directory inside the workspace (`proc_pidinfo`). In a
  pid namespace the group kill is the whole sweep and no process table is read (a run may take
  a million steps); elsewhere only processes younger than the command are looked at. A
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
  `confined`. In a run receipt a sample's `confined` is `true`, `false` (check 8 fails) or
  `null` (check 8 is unknown). A mock run on such a host still runs, `confined: false`. The Linux recipe has
  not run on any host without production load (nor `--unshare-pid`, the PATH binds or
  `prctl`); the macOS profile has.
- **Sealed and trainable.** A task is sealed unless it says `"sealed": false`; a suite
  read from a file is sealed and runs only against a verified engine (`--engine-url`), and
  a plaintext `--share` of a sealed suite is refused. A sealed task's receipt row says
  `sealed` for the title, `exit=<code>` for the summary and `sealed` for the error.
  `trainable` is true only when the run was live, the engine was verified, the suite is
  built in (`core`, `quick`), every task is not sealed, and every sample is scored and
  uncontended. `EvalReceipt` (`hanzo-gen-eval/v2`, internal: the cloud share and the FHE share
  read it; `hanzo eval run --out|--json` write the run receipt instead) carries `engine
  {verified, checkpointSha256, engineBuild}` (the digest is 64 hex, never all zero); every sample carries `outcome`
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
  a run needs a real 64-hex checkpoint and harness hash (the harness is the SHA-256 of
  the running binary). The run is one `hanzo-run-receipt/v1` of kind `rsi` (`receipt/emit/rsi.rs`:
  arms are the ablation arms, an item is `<track>/<id>`, every outcome a sample with its split;
  `--out` writes it, `--json` prints the report with it inside); the seal and `verify-seal` are
  gone, `hanzo eval verify <file>` replaces them. A task id seen twice is refused. Infra errors and contended samples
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
  `minimum`, `maximum`, `exclusiveMinimum`, `minLength`, `maxLength`, `minItems`, `not`, `allOf`,
  `if/then/else`, `$ref` to `#/$defs/<name>` and `pattern` of the form `^[class]{n}$` only; any
  other pattern, type or `$ref` is reported as a violation (never a pass), so a schema cannot
  ask for a check nothing makes. `receipt::schema` is the one implementation.

## The run receipt and `hanzo eval verify`

One record for any run: `hanzo-run-receipt/v1` (`spec/schema/run-receipt.json`, `src/receipt/`).
`hanzo eval run --out|--json` writes it (`receipt/emit/eval.rs`: role `smoke`, arms are the
profiles) and `hanzo rsi run --out` writes it (kind `rsi`, arms are the ablation arms);
`hanzo eval verify <receipt|run id|sha256:..>` recomputes everything from it. The noun for a
run is `eval`; a benchmark is the item set an eval runs over, with no command of its own.
`EvalReceipt` (`hanzo-gen-eval/v2`) stays as the internal row the cloud share and the FHE share
read; the seal and `verify-seal` are gone. Receipts, schema and hashes: snake_case, no floats (rates
are ppm/ppt/micros integers, decimal sampling parameters are strings) except the request an arm
sends, `config.request` (below), every digest 64 lowercase hex with no prefix and never all zero. Limits (`limits`) are recorded and never enforced by the verifier.

- **Hashes** (`receipt/hash.rs`, mirrored by `hanzo_gen/run_receipt.py`): canonical JSON is sorted
  keys, no spaces, UTF-8, numbers as RFC 8785 writes them (an integer in [-2^63, 2^64) in full, any
  other number as ECMAScript does: the shortest digits that read back to the same double, `-0` as
  `0`; `spec/fixtures/preimage.json` `canon` holds the rows, cross-checked against a JavaScript
  number writer; `serde_json` reads with `float_roundtrip`, so both readers hold the same double); a tag is followed by a NUL byte and a 64-hex digest enters as its 32 bytes.
  `genesis = H("hanzo-sample-genesis-v1" || design_hash || base_model_sha256 || harness binary)`
  (a run that measured no checkpoint enters 32 zero bytes); `sample_sha256 = H("hanzo-sample-v1" ||
  prev || canon(sample without prev_sha256, sample_sha256))`; `receipt_sha256 =
  H("hanzo-receipt-v1" || canon(receipt without chain.receipt_sha256))`; item lists hash as
  `H(canon([{id, input_sha256}] sorted by id))`; `design_hash = H(canon(claim.design))` and is what
  a hypothesis is registered under. The harness fills facts; `receipt::build::finish` derives every
  hash, the verifier recomputes the same ones. A sample carries `calls {n, request_ids[]}` (every
  engine request id of its calls). `started_at` is the harness's own clock when the run began; the
  registration check compares the ledger's `registered_at` with it, so only the chain's clock vouches for it.
  `created_at` is the harness's too, and check 1 holds it to be no earlier than `started_at` plus the
  longest sample's `duration_ms`: the window in which looks are counted ends no earlier than the run
  does. On the chain path the block times pin it (check 11 needs every settlement at or before it).
- **Verdict.** Twelve ordered checks, each `pass`, `fail`, `unknown` or `skip`; unknown never
  passes. `INVALID` (any fail, exit 12) > `INCONCLUSIVE` (any unknown, or an insignificant
  contrast; exit 11) > `SMOKE-ONLY` (underpowered, a smoke role, or a method claim with fewer than
  six lineages; exit 10) > `CONSISTENT` (exit 9: every hash recomputes and the statistics follow
  from the samples the harness recorded; nothing outside the harness vouches for them) >
  `VERIFIED` (exit 0). Only an outside source reaches `VERIFIED`: check 11 passes against an
  A-Chain read over the network, check 12 passes against the pinned grader run again over the
  network, and the cloud's record of the registration was read over the network (`Origin::Network`,
  https). A file (`--ledger`, `--chain`, `--regrade`) or an unsecured address is
  `Origin::Local` and caps the run at `CONSISTENT`. 2 is usage. `--json` prints `verdict`, failing
  `codes`, `reasons`, recomputed `stats`, every check, the `scope` of a consistent or verified run,
  `unattested` (why a consistent run is not verified) and `sources` (`{ledger, chain, regrade}`, each
  `{kind: network|local|none, at}`). More than twenty reasons in one check end in "and N more".
  A receipt that does not have the form of a run receipt (schema, 64-hex digests, no float) is read
  by no check but the first: the report holds check 1 failing, nothing else.
- **The checks.** 1 receipt (schema, every hash and the sample chain recomputed; each sample's
  `calls.n` equals its request ids and no request id belongs to two samples; a sealed dataset has no
  trainable sample; `created_at` is not before `started_at` plus the longest sample; a report names
  its grader id and digest and a benchmark commit);
  2 engine identity (`verified`, `url_class` loopback or lan, never the gateway alias or the mock;
  at least two probes that agree; each sample carries the pinned build and `served_identity`, the
  hash of what the server reported for that request: for our engine its checkpoint sha256, base and
  adapters, for a provider the provider, `model`, `system_fingerprint` and request id. Every sample
  of every arm, the control's too, is served the checkpoint the arm registered (its own
  `config.weights.checkpoint_sha256`, else the design's engine base, else the receipt's) or the run
  fails; the counts by identity are in the check's `served_identity` evidence;
  the design's engine pin); 3 pre-registration (report role only: the hypothesis is named, its arms,
  configs, report list, benchmark id, grader digest and kind, and benchmark repo and commit are the design's,
  the ledger's hypothesis `dataset_refs` hold `sha256:<design_hash>` and the report list's digest,
  and it was registered before `started_at`; no ledger is unknown);
  4 completeness (every registered item and repeat, nothing dropped, the list hashes); 5 arm parity
  (configs differ only on the declared treatment paths; a different `config.passes` without
  `compute_matched` is "no equal-compute control"; limit-hit rates within 5 points; with
  `compute_matched`, tokens and call counts within [0.8, 1.25]); 6 infra errors (an infra error
  needs evidence: no call, or the error text whose sha256 the sample names; one without is an
  outcome and counts as the fail it is; the shown infra errors, the arm's `infra_reported` and the
  busy-host samples are one cap, 5% per arm and per contrast pair; a fail with no call or an empty
  answer is infra counted as a fail, a pass whose one model call answered nothing is a forgery; a
  program grader's pass or fail names a recorded, non-empty completion, whatever the number of
  calls; the native score equals the recorded one); 7 select/report
  split (no shared id, family or normalised prompt digest); 8 selection (a lineage lists every
  generation it tried; its rule is `last_generation` or `best_select_score`; laws are not drawn
  from report families; ledger select receipts are role `select`, did not read report items and
  carry the stated scores; an arm that trains, `config.modifies_weights` true or a `config.weights`
  object, records the digest of the weights it trained, and the design cites the decontamination
  gate, `decontam {gate_receipt_sha256, manifest: "gpqa-exclusion-manifest-v1", methods: [13gram,
  embedding]}`, else unknown); 9 touches (a look is a hypothesis the cloud registered, by the cloud's own clock and the
  principal it stamped: `m = 1 + #{other hypotheses registered no later than the receipt that the
  registrant's principal registered, or whose `dataset_refs` hold `sha256:<report list_sha256>`}`,
  this design registered again included; no label the registrant chose (the lists a sibling names, a
  benchmark name, a run id) can cancel or hide one; an account that registers many unrelated
  hypotheses declares them all or registers each study under its own principal; a second principal
  for the same items is not seen; `declared_m < m` fails); 10 statistics (Wilson per arm,
  exact McNemar and Newcombe per contrast, Bonferroni, power; integers within 1 of the claim; a
  contrast whose `min_effect_ppt` is under the design's power `delta_ppt` fails; a `claim_class:
  "method"` needs six independent lineages (own lineage id and config, own control with its own
  config) and is judged by the exact two-sided sign test over lineage deltas); 11 chain receipts
  and 12 regrade (the top level, below).
- **The design is a schema** (`$defs.design` of the receipt schema): `repeats` an integer 1..99,
  `contrasts[] {treatment, control, alpha_ppm 1..50000, direction greater|two_sided,
  min_effect_ppt 0..100}`, `power {delta_ppt 1..50, discordance_ppm, target_ppm 500000..999999}`
  (a report has one), `multiplicity.declared_m 1..1000`, `requests`, `chain`, `decontam`. A design
  of the wrong type or range is no design: check 1 fails and no other check reads it.
- **Top level, from the A-Chain** (`receipt/chain.rs`, `verify/level.rs`; nothing here signs or
  logs). Every request of the pre-registered plan (`design.requests`, one `{arm, item, repeat,
  nonce}` each, the nonce derived from the design (below); `design.chain {model_spec_hash,
  weight_hash, requester, registrant}`)
  has exactly one `AInferenceReceipt` (`lux/chains/aivm/receipts.go`), bound to it: the plan is the
  samples that ran, one to one, each sample one model call with the engine's run record
  (`sample.run {input_ids_sha256, output_ids_sha256}`, the engine's `usage.run`); the prompt hash is
  derived (below) from the request's registered nonce, `run.input_ids_sha256`, the registered item's
  input (`item_input_sha256`) and the request the registered arm sends (`hash::request_digest` of its
  `config.request`, the chat body without its item: model, system prompt, tools and every parameter,
  held in the design as a value so the arm parity check compares it leaf by leaf and a parameter
  outside the declared treatment paths fails; a bare digest of a request registers nothing), the output hash from
  the sample's `completion_sha256` and `run.output_ids_sha256`, and no two requests share a prompt hash
  (a sample with no run record, or the record of another request, has no receipt: the first fails,
  the second leaves the run unattested; a request that carried an answer-leaking prompt or another
  system prompt or sampling hashes to a receipt nobody planned); the receipt's `modelSpecHash` is the pinned model and its registry
  `WeightHash` the pinned one; its `requester` is the pinned account and the design's `registrant`
  is the `proposer` the cloud stamped on the hypothesis; a `COMPLETED` (2) receipt's
  `canonicalOutputHash` is the derived output hash, a `FAILED` (3) receipt contradicts a
  sample that passed; the Merkle proof (`export.go`, `quorum_merkle.go`) verifies against a committed
  `receipt_root`; the hardware attestation is valid at `settledAtHeight`; and the block at that
  height is later than the hypothesis's `registered_at` (the chain's clock against the cloud's, not
  the harness's `started_at`). An extra receipt for a planned prompt is an attempt and fails, and so is any
  receipt for the registered model that the requester's account settled after the registration and
  by the time the receipt was made without being one of the plan's (`Chain::by_requester`; a retry
  under a perturbed prompt has no plan entry): a completed chain receipt for a sample the harness
  calls an infra error fails too, and a plan's receipt that settled before the registration or after
  `created_at` fails. An account that cannot be listed leaves the run unattested; an attempt settled
  after `created_at` is outside the window. No plan, no reader, a receipt the chain lacks or a fact the chain does not show skip the check: the
  run is `CONSISTENT` and `unattested` says what is missing. The reader is the `Chain` trait
  (`receipts`, `weight_hash`, `root_committed`, `attested_at`, `block_time`, `origin`, each found,
  missing or unreachable); `ChainSnapshot` reads a file (`--chain <file>`, always `Origin::Local`:
  `receipts` by prompt hash with `proof {index, siblings}` and `root`, `requesters` by account (the
  same rows), `weights` (an entry of null is unreachable), `roots`, `attested` and `times` by
  height; an absent section is unreachable). Numbers are read as the chain writes
  them: a `uint256` is decimal digits or `0x` and hex digits, nothing else. The encoding is the one
  pinned in receipts.go (355 bytes); receipt hash `keccak256("lux/aivmbridge/receipt/v1" ||
  encoding)`; leaf `keccak256(receipt hash)`, nodes `keccak256(left || right)`, an odd tail
  duplicated. Fixtures come from that documented encoding and were not run against Go output.
  **What remains for `VERIFIED` from the CLI**: aivm serves no route that exports a receipt, a
  root or a block time (`ExportReceipt` has no caller outside its package) and none that lists a
  requester's receipts (the peer branch `aivm-receipt-read` serves `/v1/chain/a/receipts?prompt_hash=`,
  `/receipts/0x<intent>`, `/blocks/<h>/time` and `/poai/getModel`, not a requester index), so there is no network
  `Chain` reader and `VERIFIED` is reachable only through a reader of the chain's own, a test
  double that claims `Origin::Network`. The engine to hanzod to A-Chain wiring has to place the
  request's prompt hash (below) in the chain's `PromptHash` and its output hash in
  `CanonicalOutputHash`; the harness records `usage.run` per call, from the pinned engine only, and
  the sample's `run` only when exactly one call made it, so an agent turn of several calls cannot be
  bound to one request. The harness does not yet send the request nonce (`X-Hanzo-Request-Nonce`),
  register the request on each arm or set `item_input_sha256` to the digest of the user message (hanzod does not yet place `item_sha256` and `request_sha256` in the `PromptHash`,
  and its numbers must be written as the canon above writes them);
  the RSI emitter records no run record. The requester's account holds no receipt for the model
  but the plan's: one settled after the registration is an attempt (INVALID), one settled before it
  is a peek the chain does not tie to other items (unattested), so a run is `VERIFIED` only from an
  account dedicated to its design; hanzod must spend a nonce once, or a receipt for a nonce the plan
  did not use is invisible here.
- **Regrade** (check 12; `receipt/regrade.rs`, `verify/regrade.rs`). First the benchmark: the
  `Regrader` holds the benchmark at `benchmark.source {repo, commit}` as its registry has it (`benchmark(repo,
  commit)`: every item `(id, input_sha256)`, the grader's digest and kind). The run's `benchmark.items`
  list is the hash of those items, every sample's item and input is one of them, and the grader the design
  registered has that digest and kind; any difference fails, so a harness cannot register items with
  their answers in them or a grader that returns 1.0 under another benchmark's name. A registry or a
  commit the regrader does not hold leaves the run unattested. Grader kinds: `program` is a pure function
  of the item input and the completion, `workspace` a function of the final workspace (the harness's own
  tasks: `eval` and `rsi` write it), `llm_judge`, `rubric`. A deterministic grader
  (`program`) is run again by the `Regrader` on every sample's item input
  and recorded completion (`grade(grader digest, item_input_sha256, completion_sha256)` gives
  `score_micros` and `out_sha256`); a score or grader output other than the sample's, or an outcome
  that is not "score is 1000000", fails. No signed grader receipts. A judge or a rubric
  (`workspace`, `llm_judge`, `rubric`) cannot be run again and caps the run below `VERIFIED`; so does
  no regrader, or a regrader that holds no run for the sample (a program sample with no recorded
  completion already failed check 6).
  `RegradeSnapshot` reads a file (`--regrade <file>`, always `Origin::Local`: `{graders: {<grader
  digest>: {<item input sha256>: {<completion sha256>: {score_micros, out_sha256}}}}, benchmarks:
  [{repo, commit, items: [{id, input_sha256}], grader: {digest, kind}}]}`). No network regrader
  or benchmark registry exists: the registry is the benchmark's owner's, never one its registrant
  can write (the cloud's `ResearchBenchmark` holds no item list or grader digest yet); the grader
  would run in `run_confined` on items fetched by digest from `/v1/research/artifacts/<sha256>`, and
  sealed items cannot be uploaded, so `VERIFIED` is out of reach of the CLI today.
- **The preimages** live in `spec/fixtures/preimage.json`, once, in three layers. The engine layer is
  the engine's (`hanzo-engine/src/run_record.rs`): `usage.run.{input_ids,output_ids}_sha256` is
  `SHA-256(tag || n x u32le token id || u64le(n))` (the count last, so a stream is hashed as its ids
  arrive) with tag `hanzo/run/input-ids/v1` (ids prefilled) or `hanzo/run/output-ids/v1` (ids committed),
  several choices or rounds folded as `SHA-256("hanzo/run/fold/v1" || u64le(n) || n x 32 bytes)` (one
  part stands for itself). The request layer is hanzod's, from the body it received and forwarded, and
  the verifier's, from the request an arm registered in `config.request`: `item_sha256` is the sha256 of
  the last message's content (a benchmark row's `input_sha256` is this digest of its user message),
  `request_sha256 = SHA-256("hanzo/attest/request/v1" || 0x00 || canon(body without its last message,
  stream, stream_options and user))`, which is the system prompt, every earlier message, the model,
  tools and sampling (`receipt::hash::{item_sha256, request_sha256, request_digest}`). The chain layer is hanzod's, for the
  A-Chain receipt, and the verifier's, to derive it: `PromptHash = SHA-256("hanzo/attest/prompt/v1" ||
  0x00 || nonce || input_ids_sha256 || item_sha256 || request_sha256)` and `CanonicalOutputHash =
  SHA-256("hanzo/attest/output/v1" || 0x00 || completion_sha256 || output_ids_sha256)`, each digest as
  its 32 bytes (`receipt::hash::{prompt_hash, output_hash}`, `hanzo_gen.run_receipt`). The nonce is the
  plan's, `SHA-256("hanzo/attest/nonce/v1" || 0x00 || design_core_sha256 || canon([arm, item, repeat]))`
  with `design_core_sha256` the hash of the canonical design without its `requests`, so no two designs
  share one (`hash::nonce_of`); it is sent on the request as `X-Hanzo-Request-Nonce`;
  `completion_sha256` is the sha256 of the response's `choices[0].message.content` as received. Engine,
  hanzod, harness and verifier derive them from there and nowhere else. The verifier does not recompute
  `input_ids_sha256` from the item, the arm and the pinned tokenizer: that needs the item text (a sealed
  set is never uploaded), the chat template and the exact tokenizer, and a tokenizer drift would turn an
  honest run into a false INVALID. It binds the item and the arm by text instead, from the request
  hanzod received, and keeps the engine's measurement of what it read in the hash. What stays trusted
  is that the engine prefilled the text it was sent: the pinned build. Numbers in a request body are
  written by the canon above, the same in both readers.
  hanzod's `config_hash` (sampler digest and the four roots) is its own ledger field: the roots are the
  preimage of the chain's `ModelSpecHash`, which check 11 already pins, and the sampler is in
  `request_sha256`.
- **Registration** (`hanzo eval register <design.json> [--out <lock>] [--api <url>]`,
  `audit/register.rs`). `design.json` is the `claim.design` object plus `role`, `statement`,
  `null_hypothesis`, `gate_ref`. It validates the design against the schema, refuses a role other
  than report or select, even or zero repeats, a report with no contrasts or no power, and a report
  list smaller than `n_required` for that power. It POSTs `/v1/research/hypotheses` (`HypothesisRecord`:
  the statement and `dataset_refs` of the report list's digest and `sha256:<design_hash>`), reads
  `hypothesis_id`, `registered_at` and `proposer` the server stamped, and writes `design.lock.json`.
  `hanzo eval run --design <lock>` runs that design: the lock's `design_hash` must be its design's,
  role report, repeats 1; the receipt is the design's report under the lock's hypothesis, the
  harness records the engine probes at the start and the end, and `--mock` is refused. The harness
  names no commit it was built from (`harness.source_commit` and `source_dirty` are null): a build
  script that asks `git` on the PATH, which `GIT_DIR` redirects, proves nothing, so there is none;
  provenance of the binary is a CI attestation of the release archive, and no verifier reads one yet.
  The benchmark's repo and commit are the design's (`benchmark {id, grader {digest, kind}, source
  {repo, commit}}`): check 3 fails a run that names another, and check 12 holds the items and the
  grader to the registry's record of that commit and reruns the registered grader, not the receipt's. Each model call's `usage.run` and the digest of its response text
  are recorded (`event::RunDigest`); the sample's `run` and `completion_sha256` come from them.
- **RSI rules** (`verify/rsi.rs`): a lineage lists every generation it tried and the one it selected
  by a stated rule that reads select scores only; a law is not drawn from a report family; every look
  at the report items is counted in the multiplicity; an arm that spends more than the control needs
  an equal-compute control; a method claim needs six independent lineages; a sample's
  `served_identity` is a hash of what the server reported for that request, never copied from the
  config.
- **Where the ledger is read** (`audit/ledger.rs`): only `https://api.hanzo.ai`, exactly (scheme,
  host, no user, port, path or query), with no redirect followed and the caller's IAM token sent to
  no other host; any other `--api` is refused. The documented routes of `/v1/research`: `GET
  /v1/research/hypotheses` (every hypothesis of the org: `registered_at`, `proposer`, `dataset_refs`;
  the receipt's own and every other one, each counted a look by the principal who registered it or the
  list it names), and `GET
  /v1/research/artifacts/<sha256>` (a stored select receipt, its digest checked); no hypotheses
  read is no snapshot and no network source, an unreadable select receipt only a note; an absent
  section is unreachable (check unknown), an absent key is missing. The output records where each
  outside fact came from. `--ledger <file>` supplies a snapshot (`Origin::Local`), `--offline`
  supplies none. `--regrade <file>` supplies the grader's reruns (`Origin::Local`). The cloud's own science gates (server-stamped registration, server-counted looks)
  are the source this reads; field names beyond `HypothesisRecord` are not assumed.
- **The audit's own run** (`spec/fixtures/acceptance.json`): 100 IFBench items on two arms through
  the gateway alias `zen7/api.hanzo.ai`, no checkpoint identity, no request ids, prompts or outputs,
  11 and 10 infra errors counted and not shown, no registered design. The fixture holds hashes,
  pass flags and counts, rebuilt from the two files the audit left (their sha256 are in it; item ids
  are hashes of the files' keys); no prompts, instruction ids or outputs, because the benchmark's redistribution licence was not
  checked. The verifier answers `INVALID` on checks 2 and 6.
- **Python mirror** (`hanzo_gen/{run_receipt,ledger,chain,verify,power}.py`): runs the same
  `verify.json` and `acceptance.json` (patch interpreter and `reseal` in `tests/test_verify.py`) and
  the stats, sign-test, preimage (engine and chain layers) and Keccak vectors. `hanzo_gen/chain.py` carries a pure-Python
  Keccak-f[1600]. `hanzo_gen.verify.loads` reads JSON as serde_json does (integers outside
  [-2^63, 2^64) and `-0` are floats, NaN, Infinity and 1e999 are refused, UTF-8 is strict, nesting
  deeper than 127 is refused) and `_ns` is the one RFC 3339 reader both languages share (capital `T`
  and `Z`, real calendar dates, 1-9 fraction digits); a row of `verify.json` is one verdict in both.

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
