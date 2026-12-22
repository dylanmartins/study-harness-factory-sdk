# study-harness-factory-sdk

> **This is a study project.** I built it as a test, to learn how an "outer loop" around the [Claude Agent SDK](https://docs.claude.com/en/api/agent-sdk/overview) could work. It is not production software, it is not maintained as a product, and it comes with no support or guarantees. Read it for the ideas; if you run it, use a throwaway repo and a small budget.

## The question

Can a small script take a ticket, try it with a cheap model, check the result with real tests, and only move to a more expensive model when the cheap one fails?

The SDK does the coding. This script decides which model to use, when to stop, and whether the work is correct.

## Ideas I was testing

- **Escalation ladder:** models ordered from cheap to expensive. Each gets a few tries before the next takes over.
- **Tests decide, not the model:** an attempt succeeds only if every verification command exits 0, whatever the model says about its own work.
- **Planner/executor split:** a stronger model writes a plan in a read-only session, and a cheaper model writes the code from it.
- **Isolated attempts:** each try runs in its own git worktree and branch, so a failed attempt can't affect the next one.
- **Short failure summaries:** a retry starts with fresh context plus a digest of what failed, not the whole transcript.
- **Hard limits:** a run stops at a dollar budget or a time limit, whichever comes first.

## How a ticket flows

```
Start with the cheapest model
    │
    ▼
Try the ticket in a fresh git worktree
    │
    ▼
Run the verification commands
    │
    ├─ pass? ─► DONE (local branch ready to review)
    │
    └─ fail? ─► retry, or move up to a stronger model
                      │
                      ▼
          out of models, budget or time? ─► STOP
```

There is a more detailed diagram in [docs/architecture.md](docs/architecture.md).

## What's here

```
harness.py                    the whole experiment, in one file
test_harness.py               unit tests; no API calls
configs/example.toml          commented example config
configs/bedrock-example.toml  the same idea through Amazon Bedrock
docs/architecture.md          flow diagram
CLAUDE.md                     design notes and rules for coding agents
```

All ticket keys, URLs, paths and profile names in this repo are made-up placeholders.

## Trying it

You need Python 3.11+, `git`, and an Anthropic API key (or Bedrock access).

```bash
make setup                  # creates .venv, installs claude-agent-sdk and pytest
source .venv/bin/activate
make test                   # free: no API calls

cp .env.example .env        # then add your own key; .env is gitignored
cp configs/example.toml configs/my-test.toml
```

In `configs/my-test.toml`, set `[repo] cwd` to a throwaway git repo and `[verification] commands` to checks that already work there. Then:

```bash
python harness.py --config configs/my-test.toml \
  --ticket "Add retry with exponential backoff to the HTTP client. Cover it with unit tests."
```

**Before you run it:**

- **It costs money.** Each run makes real API calls, up to `budget_usd`.
- **The agent can run shell commands on your machine.** Worktrees isolate git state; they are not a security sandbox. Some git commands, such as `git push`, are denied, but don't treat that as a complete barrier. Use a container or VM for anything you don't trust.
- **Verification commands run as written,** with your user's permissions.

### Ticket input

`--ticket` accepts:

- **Free text**, as above.
- **A Jira key**, such as `PROJ-1234`.
- **A Jira URL**, such as `https://example.atlassian.net/browse/PROJ-1234`.

The Jira forms need an Atlassian MCP server that is already authenticated. A short session fetches the ticket first, and the run stops if that fails.

### Using your own plan

`--plan-file ./plan.md` uses that file as the plan on every rung and skips the planning pass.

### Using Amazon Bedrock

See `configs/bedrock-example.toml`. The `[env]` section selects the provider, and AWS credentials come from your normal AWS setup. Don't put credentials in the config. Bedrock needs full inference-profile IDs for the models, not short aliases.

## Config reference

| Section | Key | Meaning |
|---|---|---|
| `[repo]` | `cwd` | Repo the agent works on |
| `[env]` | any | Optional environment variables, such as provider selection. Never logged |
| `[worktree]` | `base_ref` | Branch or commit every clean attempt starts from. Must exist locally |
| | `dir` | Where worktrees go, relative to `cwd` |
| | `keep_failed_branches` | Keep failed attempts for inspection |
| | `carry_forward` | Start the next attempt on that rung from the failed branch instead of a clean base |
| `[[ladder]]` | `model` | One model plans and writes |
| | `planner_model`, `executor_model` | Split planning and writing instead |
| | `planner_effort`, `executor_effort` | Optional effort levels |
| | `max_attempts` | Tries before moving up |
| | `max_turns`, `planner_max_turns` | Turn caps per session |
| `[verification]` | `commands` | All must exit 0. Each has a 10-minute timeout |
| `[escalation]` | `trigger` | `verification_failed`, `model_stuck` or `either` |
| | `plan_carry_forward` | Pass the previous plan to the next planner, unless that plan was reported wrong |
| `[limits]` | `budget_usd`, `wall_clock_s` | Hard caps for the whole run |
| `[jira]` | `allowed_tool_prefix`, `fetch_model`, `fetch_max_turns` | Optional ticket fetch settings |
| `[mcp_servers.*]` | | Extra MCP servers passed to the SDK |
| `[subagents.*]` | | Optional subagents |

Model IDs go out of date, so check the current ones before running.

## Output

Progress goes to stdout and `harness_events.jsonl`. The log leaves out tool inputs, but it does include short previews of model text and can include error output, so check it before sharing it.

Attempts are saved as local branches named `harness/<ticket>/<run-id>-<nn>-<model>`. The harness itself never pushes. To list them, or delete them all:

```bash
git branch --list 'harness/*'
git branch --list 'harness/*' | xargs git branch -D
```

## Known limits

- A vague plan with a small executor can do worse than one mid-size model working alone.
- Results are only as good as the verification commands. Weak or flaky tests give misleading results.
- Reading cost, turn counts and effort settings depends on SDK details that can change between versions.
- It handles one ticket at a time.
- It doesn't open pull requests, clean up old branches or have a UI. [CLAUDE.md](CLAUDE.md) lists other ideas I didn't build.
