# CLAUDE.md — Study: Agent Harness

> **Study project.** This repo is an experiment to learn how an outer loop around the Claude Agent SDK could work. It is not production software and is not maintained as a product. Prefer small, readable changes over new features.

## What this project is

An outer-loop orchestrator around the Claude Agent SDK. It takes a ticket, runs autonomous coding attempts against a *target repo* (configured via TOML, never this repo), and climbs an escalation ladder of models until verification passes or limits are hit. Read `README.md` for the user-facing picture; this file is about how to work on the code.

## Commands

```bash
make setup                 # create .venv, install claude-agent-sdk + pytest
make test                  # run the pure-logic unit tests (test_harness.py)

# sanity-check after any edit
python -m py_compile harness.py
python -c "import tomllib; tomllib.loads(open('configs/example.toml').read())"

# run the harness against a real target repo (costs money — see Testing & verification)
python harness.py --config configs/your-repo.toml --ticket "PROJ-1234"   # or a browse URL, or free text

# watch a run
tail -f harness_events.jsonl | jq .
```

`test_harness.py` covers the pure logic (`parse_jira_ref`, `slugify`). Keep new pure logic covered there; never write tests that hit the real API.

## Architecture map (harness.py, single file by design)

| Section | Responsibility |
|---|---|
| `HarnessConfig`, `Rung`, `EscalationTrigger` | TOML-driven config. A `Rung` is (planner?, executor, efforts, limits); `model = ...` in TOML is shorthand for a single-session rung. All pluggability (ladder, MCPs, verification, subagents, worktree policy, provider `[env]`) lives here — never hardcode these in logic. |
| `_apply_env` | Applies the config `[env]` section to `os.environ` at startup (config wins over ambient), so every session's CLI subprocess inherits it. This is how the provider is chosen — e.g. Amazon Bedrock (`CLAUDE_CODE_USE_BEDROCK=1` + AWS creds, no API key). Provider-agnostic passthrough, not Bedrock-specific; relies on subprocess env inheritance, not the SDK's `env=` option. On Bedrock the ladder `model` IDs must be full Bedrock inference-profile IDs. Never log `[env]` values (invariant #10). |
| `_scrub_inherited_venv` | Companion to the above: since subprocesses inherit `os.environ`, the harness's *own* virtualenv markers (`VIRTUAL_ENV`, `POETRY_ACTIVE`) must be stripped at startup or they leak into the target build. Symptom when they leak: poetry in the worktree reuses the harness interpreter, so a project pinned to another Python version fails `poetry install` ("current Python ... not allowed") and *every* verification command is red before any code runs (and `poetry env use` can't recover until it's cleared). The target repo still pins its own version via a `poetry env use <py>` verification step. Called in `main` before `_apply_env` so config still wins. |
| `_effort_args` | Effort passthrough to the CLI via `extra_args`. Drift-prone seam — verify the flag name on SDK upgrades. |
| `EventLog` | JSONL event stream. This is the **contract for the future UI** — a FastAPI/websocket layer will tail it. |
| `_git`, `WorktreeManager` | One fresh worktree + branch per attempt (`harness/<slug>/<run-id>-<nn>-<rung-label>`; the per-run id is why re-runs of the same ticket don't collide). `__init__` runs `worktree prune` and fails fast if `base_ref` is missing locally. `finalize` is fully best-effort and step-guarded (snapshot, worktree-remove, branch-delete each caught independently) — a git failure there emits a `*_failed` event and never crashes the ladder (invariant #2). Snapshot = `git add -A` (respects the repo's `.gitignore`) then `git reset` on `_SNAPSHOT_EPHEMERA` to unstage build ephemera a repo doesn't ignore; a pinned `user.name/email` makes the commit work where git identity is unset. NB: ephemera are **never** passed to `git add` as `:!` exclude pathspecs — naming a gitignored path there makes `add` error and abort. `_git` runs with `GIT_TERMINAL_PROMPT=0` + a timeout so a credential prompt can't hang the run. |
| `VerificationResult` | Runs shell commands in the worktree. Exit 0 for all = success. **This is ground truth.** |
| `run_planning_pass` | Read-only session (Read/Glob/Grep) on the planner model, inside the attempt worktree, once per rung. Produces the implementation plan. Plan concreteness (exact files/functions/snippets/tests) decides whether split rungs work at all. Optional `prior_plan` seed (plan carry-forward) makes it refine instead of replanning cold. Bypassed entirely when a human plan is supplied — see `run_ticket` `plan_override`. |
| `run_attempt` | One executor SDK session = one attempt. Builds `ClaudeAgentOptions`, streams messages to the log, parses the `HARNESS_STATUS` self-report (`done` / `stuck` / `plan_mismatch`). |
| `build_prompt`, `status_protocol` | Ticket + optional plan + definition of done + status protocol + digest of prior failures (never full transcripts). |
| `parse_jira_ref`, `fetch_jira_ticket`, `resolve_ticket` | LOAD_TICKET. `parse_jira_ref` (pure, tested) detects a Jira key/URL vs free text. For a Jira ref, `fetch_jira_ticket` runs a read-only pre-flight session restricted to the Atlassian MCP read tools (no filesystem tools; `setting_sources=["user"]` surfaces the machine's connected MCP) and `resolve_ticket` fails fast before any attempt spends budget. Free text passes through unchanged. |
| `orchestrate` | Thin async wrapper: `resolve_ticket` → `run_ticket(..., initial_spent=fetch_cost)`. Keeps ticket resolution out of the state machine. |
| `run_ticket` | The state machine: rungs → attempts → verify → retry / escalate / abort, with two-axis escalation. All limit enforcement lives here. `plan_override` (from `--plan-file`) is used as the plan verbatim on every rung, skipping `run_planning_pass` (planner cost = 0, no paraphrase risk); it still reaches the executor via `build_prompt`'s elevated PLAN section. Emits `plan_supplied`. |

## Invariants — do not break these

1. **Verification outranks the model, in both directions.** Green verification wins even if the agent reported "stuck"; red verification means failure even if the agent claimed success. Never let a self-report override ground truth.
2. **Every worktree is finalized, even on crash.** The `try/except BaseException` around the attempt is load-bearing. Any new code path that creates a worktree must guarantee `finalize()`.
3. **The harness never pushes to any remote — and neither can the executor.** Branches are local; pushing/PR creation is the human's job (explicit and deterministic, never agent-initiated). The worktree shares `.git` with the user's main checkout, so the executor's Bash is fenced with `disallowed_tools` (`_EXECUTOR_DENY`: `git push`, `update-ref`, `remote`, `branch -f/--force`) — deny rules win over the blanket `Bash` allow. Never widen that fence without a strong reason; `allowed_tools` alone does NOT restrict (it only auto-approves).
4. **Escalation logic stays in Python, not in prompts.** The model never decides which model runs next. The state machine does.
5. **Limits are checked before spending, not after — and enforced per session too.** Budget and wall-clock guards run at the top of every attempt, but each session also gets `max_budget_usd = budget − spent` (hard $ cap, terminal `error_max_budget_usd`) and the shared `deadline` (hard wall-clock), so a single session can't overshoot either. The wall-clock `deadline` is computed once in `orchestrate` and covers the Jira pre-flight + the whole ladder (not a fresh clock per phase).
6. **Failure context is a digest, not a transcript.** Cap what gets carried into the next attempt (~2000 chars per failed command, last 3 entries). Fresh context + summary beats polluted context.
7. **The planner is read-only.** `run_planning_pass` gets Read/Glob/Grep only — it must never be able to edit files. Planning and writing stay in separate sessions with separate cost accounting.
8. **Two-axis escalation semantics.** Local failure (red verification, no structural signal) → retry same rung, same plan, plus failure digest. Structural failure (`plan_mismatch`) → escalate immediately; plans are per-rung, so the next rung replans. Executors must be prompted to report mismatch rather than improvise large deviations. The `escalate` event's `reason` must reflect the *deciding* branch (`_escalation_reason`), not merely the last attempt's state — under `verification_failed` a turn-limited final attempt escalates via rung exhaustion, so it reads `rung_exhausted`, never `stuck`. **Plan carry-forward (opt-in, `plan_carry_forward`):** on a *non-structural* escalation the next rung's planner is seeded with the prior plan to refine (cheaper than re-deriving; keeps analysis when only execution ran short); a `plan_mismatch` always discards the plan and replans cold. Only split rungs consume the seed; single-session rungs pass the last real plan through without wiping it.
9. **Event log entries are append-only JSONL** with `ts` and `kind` fields. Changing existing event shapes breaks the (future) UI; adding new kinds is fine.
10. **Never log or echo secrets** (`ANTHROPIC_API_KEY`, MCP tokens) into events, commits, or prompts.

## Conventions

- Python 3.11+, stdlib-first (`tomllib`, `dataclasses`, `asyncio`, `subprocess`). The only runtime dependency is `claude-agent-sdk`. Do not add dependencies without a strong reason.
- Single-file orchestrator until it genuinely hurts. If splitting becomes necessary, split by the section boundaries above.
- Config over code: new tunables go in the TOML with a sensible default in `HarnessConfig`, documented in `README.md`'s config reference. A feature isn't done until the README section is updated.
- Type hints everywhere; dataclasses over dicts for structured data.
- Branch namespace `harness/*` is reserved internal scaffolding.

## Testing & verification

- Quick sanity after any edit: see Commands above.
- For behavior changes, prefer extracting pure logic (escalation decision, prompt building, slugify, digest truncation) into testable functions and cover with `pytest`. Do not write tests that call the real API.
- Git-dependent code (`WorktreeManager`) can be tested against a throwaway repo created in `tmp_path` with `git init`.
- Never run the harness end-to-end against a real repo/API as part of a coding session unless the human explicitly asks; it costs money.

## SDK notes

- `query()` + `ClaudeAgentOptions` from `claude-agent-sdk`; the CLI is bundled with the pip package.
- `setting_sources=["project"]` makes the SDK load `.claude/` (CLAUDE.md, skills) from the **worktree**, which is a full checkout — that's how target-repo skills reach every attempt with no harness wiring.
- **`allowed_tools` is auto-approve, NOT availability.** It only decides which tools skip the permission prompt; it does not restrict what the model *can* call. To actually make a session read-only, set `tools=[...]` (the base available set) — `tools=[]` disables all built-ins, leaving only MCP tools. The planner uses `tools=["Read","Glob","Grep"]` and the Jira fetch uses `tools=[]` to enforce their read-only contracts (invariant #7); an allowlist alone previously left `Bash` reachable.
- **Every session is wall-clock bounded via `_consume_query`** (`asyncio.timeout` on the query iterator, deadline = `started + wall_clock_s`). The `run_ticket` top-of-loop guard only fires *between* attempts, so without this a single hung/flooding `query()` runs forever. A mid-session expiry raises `TimeoutError`, which `run_ticket` turns into `ABORT_TIME` after finalizing the worktree.
- **A hit turn limit makes `query()` raise, not return.** The CLI emits `ResultMessage(subtype="error_max_turns")` and then a trailing control-error that `receive_messages` turns into a bare `Exception`. Left uncaught it crashes the whole harness — even though a hit turn limit is an *expected* stop that must escalate (invariant #8). `_drive_session` swallows that raise **only** for a benign limit terminal (`_BENIGN_TERMINALS`: `error_max_turns` → escalate, `error_max_budget_usd` → clean `ABORT_BUDGET` via the spent check) and returns the subtype; any other raise still propagates. `num_turns` is NOT a reliable detector — it counts differently from the `max_turns` cap (a planner ran 36 `num_turns` under a 25 cap without erroring), so key off the ResultMessage subtype, never the count. Note `subprocess.TimeoutExpired` (verification) is NOT a `TimeoutError` — `VerificationResult.run` catches it as a red failure so a hung test doesn't crash the ticket.
- The message-attribute access in `run_attempt` / `run_planning_pass` (`total_cost_usd`, `num_turns`, `result`) is the most drift-prone seam. When touching it or upgrading the SDK, verify against the current Python SDK reference docs rather than assuming.
- Effort passthrough (`_effort_args` → `extra_args`) is the second drift-prone seam: the effort parameter (`low`/`medium`/`high`/`max`) is newer than the hardcoded option names — verify the exact CLI flag/setting name in current docs before relying on it.
- Model IDs in configs go stale; treat them as config data, never constants in code.

## Ideas not built

Notes from the experiment, not commitments.

1. Jira ticket fetch: `--ticket PROJ-1234` (or a browse URL) resolves title/description/acceptance criteria/comments/subtasks via a read-only pre-flight session. **Built:** uses the locally-connected Atlassian MCP — auth carries over from the machine's Claude login, no token to manage. **Not built:** for deployment (headless/CI, no interactive login), swap to a Jira API token via the `[jira]` config seam so it doesn't depend on an ambient MCP connection.
2. Conventions & PR: `[conventions]` TOML section (branch/PR-title/PR-body templates), success path renames the winning branch and runs `gh pr create` deterministically. Optional cheap Haiku call to summarize the final diff for the PR body.
3. `prune` subcommand: delete local `harness/*` branches older than N days (skip pushed ones); optionally auto-run at start.
4. FastAPI + websocket UI: relay `EventLog` stream; ticket input, model/skill selection, live progress, cost meter.
5. Epic mode: planning pass decomposes an epic into independent subtasks (structured JSON), then parallel `run_ticket` calls — decomposition by model, fan-out/merge coordination by deterministic code.
6. Ladder analytics: a small report over `harness_events.jsonl` (success rate, cost, and plan_mismatch rate per rung) so the ladder — including whether cheap rungs and split rungs pay for themselves — is tuned empirically, not by intuition.

If trying one of these, keep the state machine (`run_ticket`) as untouched as possible; extend around it.
