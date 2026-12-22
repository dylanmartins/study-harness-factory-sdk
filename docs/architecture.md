# Study Harness — Ticket Run Flow

> Part of a study project. This describes how the experiment works, not a recommended production design.

Outer-loop path: from a `--ticket` Jira reference, through the escalation ladder's model sessions and hard limits, to a verified local branch or a clean abort.

```mermaid
flowchart TD
    CLI["`**python harness.py**<br>--config · --ticket`"]
    REF{"`Jira key / URL?`"}
    FETCH["`**Jira pre-flight**<br>MCP tools only`"]
    ATL["`**Atlassian MCP**`"]

    LIMITS{"`budget + wall clock<br>still left?`"}
    ATTEMPT["`**Attempt**<br>fresh worktree · planner (split rungs)<br>→ executor writes code`"]
    PROVIDER[("`**Model provider**<br>Anthropic API or Bedrock<br><i>per session: max_turns · max_budget_usd</i>`")]
    GIT[("`**git — shared .git**<br>local branches only<br><i>push / update-ref denied</i>`")]

    VERIFY["`**Verify + snapshot**<br>pytest · mypy · lint<br>commit result to branch`"]
    RESULT{"`verification<br>passed?`"}

    OK["`**SUCCESS**<br>branch ready for PR`"]
    ABORT["`**ABORT**<br>budget · time · ladder exhausted`"]

    CLI --> REF
    REF -- "free text" --> LIMITS
    REF -- "key / URL" --> FETCH
    FETCH --- ATL
    FETCH -- "markdown ticket" --> LIMITS
    FETCH -- "fetch failed — stop early" --> ABORT
    LIMITS -- "limit hit" --> ABORT
    LIMITS -- "ok" --> ATTEMPT
    ATTEMPT -- "model calls" --> PROVIDER
    ATTEMPT -- "branch per attempt" --> GIT
    ATTEMPT -- "wall clock blown" --> ABORT
    ATTEMPT --> VERIFY
    VERIFY --> RESULT
    RESULT -- "yes" --> OK
    RESULT -- "no — retry same rung<br>with failure digest" --> LIMITS
    RESULT -- "no — escalate rung<br>(stuck / plan_mismatch / exhausted)" --> LIMITS
    RESULT -- "no rung left" --> ABORT

    FETCH:::svc
    ATTEMPT:::svc
    VERIFY:::svc
    PROVIDER:::provider
    GIT:::store
    CLI:::ext
    ATL:::ext
    OK:::ok
    ABORT:::halt
    classDef svc fill:#e1f5ff,stroke:#0288d1,stroke-width:3px,color:#000
    classDef provider fill:#fff4e1,stroke:#ff9800,color:#000
    classDef store fill:#f3e5f5,stroke:#8e24aa,color:#000
    classDef ext fill:#f5f5f5,stroke:#888,color:#000
    classDef ok fill:#e8f5e9,stroke:#2e7d32,stroke-width:3px,color:#000
    classDef halt fill:#ffebee,stroke:#c62828,color:#000
```

Reading notes: both "no" exits from the result check loop back through the hard-limit gate, so budget and wall clock are re-checked before every attempt. Whether a stuck signal retries or escalates depends on `[escalation].trigger`. Omitted for clarity: `carry_forward` (off by default), the JSONL event log every stage writes to, and the crash path for unexpected exceptions.