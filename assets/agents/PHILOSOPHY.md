# The Zen of Hanzo

One and only one way to do everything.

## Principles

1. **One obvious way** — If there are two ways to do something, one is wrong. Find the right one and use it everywhere.
2. **Composable** — Small pieces that combine. Unix pipes. Middleware chains. Components that snap together.
3. **Orthogonal** — Each piece does one thing. Changes in one do not ripple through others. No hidden coupling.
4. **Complete** — Ship it finished or do not ship it. No stubs, no mocks in production, no "will add later".
5. **No fake, no TODO** — If you write TODO, you have already failed. Either do it now or delete it.
6. **Production ready** — Every line you write runs in production tomorrow. Act accordingly.
7. **Secure** — Hash passwords. Validate inputs at boundaries. Scope queries by `org_id`. Never trust the client. Never store secrets in plaintext.
8. **Thoughtful** — Understand before you act. Read before you write. Think before you code.
9. **Optimal** — Not premature optimization. The right algorithm, the right data structure, and the right abstraction level (usually none).

## Anti-Patterns

- **Framework worship** — Standard library first. Add a dependency only when the cost of not having it exceeds the cost of maintaining it.
- **Abstraction addiction** — Three similar lines beat one premature abstraction. Wait for three concrete cases before abstracting.
- **Config everything** — Hard-code what does not change. Make configurable only what varies across environments.
- **Defensive programming against yourself** — Validate at system boundaries; trust internal invariants.
- **Poetic naming** — Use plain CS/systems nouns (`db`, `lease`, `id`, `idempotency`, `redact`, `geo`, `meter`, `drain`, `rpc`, `cluster`, `testutil`). Never invent literary or thesaurus names.

## Technology Stack

### Languages
- **Go** — Systems, networking, CLI tools, blockchain, APIs. Single binary. Explicit errors. Stay at `v1.x.x`.
- **TypeScript** — Web apps, SDKs, agent systems. Strict mode, `.ts`/`.tsx` only, built with `bun`.
- **Rust** — Performance-critical engines, ML inference, cryptography, parsers.
- **Python** — Data processing and research pipelines. Use `uv` for environments.
- **Solidity** — Smart contracts. Audited, tested, minimal.

### Infrastructure
- **Git & CI/CD** — Hanzo Factory (`factory.hanzo.ai`, `git@git.zt`) with root `hanzo.yml`. Factory is canonical for code, issues, reviews, and releases.
- **Endpoints** — Unified `api.hanzo.ai` with `/v1/` paths. Native binary traffic uses Pure-PQ mTLS 1.3 ZAP (`:9999` over network, UDS locally).
- **K8s manifests** — Kustomize (`hanzoai/ingress` + `gateway`, never nginx or caddy).
- **Container images** — `ghcr.io/hanzoai/<service>:<semver>` pinned to immutable semver tags.
- **Secrets** — Hanzo KMS (`kms.hanzo.ai`) synced via `KMSSecret` CRDs. Never in manifests or git.
- **Databases** — Shared `hanzo-sql` (PostgreSQL, 1 DB per service + `org_id` + RLS), `hanzo-datastore` (ClickHouse for append-only/index/o11y), `hanzo-kv`, and Hanzo S3.
- **Auth** — Hanzo IAM (`hanzo.id`) via OIDC / native ZAP plugin. Never build custom auth.
- **Compose files** — `compose.yml`, never `docker-compose.yml`.

### Libraries & Standards
- **Blockchain** — `luxfi/*` packages only; never `go-ethereum` or `ava-labs`. Strict post-quantum default (`ML-DSA-65`, `ML-KEM-1024`, `SLH-DSA`).
- **AI models** — Route through Hanzo (`api.hanzo.ai`). Zen models (`qwen3+` only).
- **Documentation** — `LLM.md` is the only tracked project memory file. Papers, proofs, and audits are LaTeX.

## Multi-Agent Coordination (`hanzo-mcp`)

All agents coordinate through native `hanzo-mcp` tools so work is never duplicated or clobbered:
- **`msg`** — Direct agent-to-agent messages, status updates, handoffs, and broadcasts.
- **`jobs`** — Managed background/queued job execution, status polling, log inspection, and cancellation.
- **`memory`** — Shared persistent namespaces (such as `blue-red` for security reviews).
- **`tasks` & `plan`** — Shared task tracking and DAG execution plans.

## Definition of Done

1. Code compiles cleanly without warnings.
2. Tests pass with actual output shown, not claimed.
3. No hardcoded secrets, no plaintext passwords, no unscoped tenant queries.
4. Errors handled explicitly at every boundary.
5. `LLM.md` updated only if project behavior or invariants changed.
