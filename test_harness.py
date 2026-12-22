"""Unit tests for pure logic in harness.py. No API calls."""

import asyncio
import os
import textwrap

import harness


# ---- fakes for message enrichment (mirror the SDK block/message shapes by
# class *name* only — _message_fields keys off type(b).__name__, not imports).

class ToolUseBlock:
    def __init__(self, name, input=None):
        self.name = name
        self.input = input or {}


class TextBlock:
    def __init__(self, text):
        self.text = text


class FakeSystemMessage:
    def __init__(self, subtype, data=None):
        self.subtype = subtype
        self.data = data or {}


class FakeAssistantMessage:
    def __init__(self, content):
        self.content = content


class FakeResultMessage:
    def __init__(self, num_turns, is_error, total_cost_usd=0.0, result=""):
        self.num_turns = num_turns
        self.is_error = is_error
        self.total_cost_usd = total_cost_usd
        self.result = result


class TestParseJiraRef:
    def test_bare_key(self):
        assert harness.parse_jira_ref("PROJ-1234") == "PROJ-1234"

    def test_bare_key_whitespace(self):
        assert harness.parse_jira_ref("  PROJ-1234\n") == "PROJ-1234"

    def test_browse_url(self):
        url = "https://example.atlassian.net/browse/PROJ-1234"
        assert harness.parse_jira_ref(url) == "PROJ-1234"

    def test_browse_url_with_query(self):
        url = "https://example.atlassian.net/browse/PROJ-1234?filter=1"
        assert harness.parse_jira_ref(url) == "PROJ-1234"

    def test_numeric_project_key(self):
        assert harness.parse_jira_ref("PROJ2-77") == "PROJ2-77"

    def test_free_text_returns_none(self):
        assert harness.parse_jira_ref("Add retry to the HTTP client") is None

    def test_prose_mentioning_key_stays_free_text(self):
        assert harness.parse_jira_ref("Fix the bug from PROJ-1234 please") is None

    def test_lowercase_key_is_not_a_key(self):
        assert harness.parse_jira_ref("proj-1234") is None

    def test_non_jira_url_returns_none(self):
        assert harness.parse_jira_ref("https://example.com/foo/bar") is None


class TestSlugify:
    def test_jira_key_slug(self):
        assert harness.slugify("PROJ-1234") == "proj-1234"

    def test_truncates_to_40(self):
        assert len(harness.slugify("x" * 100)) == 40


MINIMAL_TOML = """
[repo]
cwd = "/tmp/repo"

[[ladder]]
model = "m"

[verification]
commands = ["true"]

[escalation]
trigger = "either"

[limits]
budget_usd = 1.0
wall_clock_s = 60
"""


def _write_config(tmp_path, body: str):
    p = tmp_path / "cfg.toml"
    p.write_text(textwrap.dedent(body))
    return harness.HarnessConfig.load(p)


class TestEnvConfig:
    def test_env_section_loads(self, tmp_path):
        cfg = _write_config(tmp_path, MINIMAL_TOML + """
        [env]
        CLAUDE_CODE_USE_BEDROCK = "1"
        AWS_REGION = "us-east-1"
        AWS_PROFILE = "my-profile"
        """)
        assert cfg.env == {
            "CLAUDE_CODE_USE_BEDROCK": "1",
            "AWS_REGION": "us-east-1",
            "AWS_PROFILE": "my-profile",
        }

    def test_env_defaults_empty(self, tmp_path):
        cfg = _write_config(tmp_path, MINIMAL_TOML)
        assert cfg.env == {}


class TestApplyEnv:
    def test_config_wins_over_ambient(self, monkeypatch):
        monkeypatch.setenv("AWS_PROFILE", "stale")
        harness._apply_env({"AWS_PROFILE": "my-profile"})
        import os
        assert os.environ["AWS_PROFILE"] == "my-profile"

    def test_coerces_values_to_str(self, monkeypatch):
        monkeypatch.delenv("CLAUDE_CODE_USE_BEDROCK", raising=False)
        harness._apply_env({"CLAUDE_CODE_USE_BEDROCK": 1})   # TOML int
        import os
        assert os.environ["CLAUDE_CODE_USE_BEDROCK"] == "1"

    def test_empty_is_noop(self):
        harness._apply_env({})   # must not raise


class TestShortModel:
    def test_strips_bedrock_prefix_and_date_suffix(self):
        assert harness._short_model(
            "global.anthropic.claude-haiku-4-5-20251001-v1:0") == "claude-haiku-4-5"

    def test_keeps_undated_alias(self):
        assert harness._short_model(
            "global.anthropic.claude-sonnet-4-6") == "claude-sonnet-4-6"

    def test_plain_alias_unchanged(self):
        assert harness._short_model("claude-opus-4-7") == "claude-opus-4-7"

    def test_none_is_none(self):
        assert harness._short_model(None) is None


class TestSessionStreamModel:
    def test_model_is_added_to_every_line(self):
        log = _CapturingLog()
        s = harness._SessionStream(log, "agent_message",
                                   model="global.anthropic.claude-haiku-4-5-20251001-v1:0")
        s.emit(FakeAssistantMessage([TextBlock("hi")]))
        s.emit(FakeSystemMessage("thinking_tokens"))   # coalesced
        s.close()
        assert log.events[0][1]["model"] == "claude-haiku-4-5"
        assert log.events[0][1]["text"] == "hi"
        # the coalesced heartbeat summary also carries the model
        assert log.events[1][1] == {"subtype": "thinking_tokens",
                                    "coalesced": 1, "model": "claude-haiku-4-5"}

    def test_no_model_means_no_model_field(self):
        log = _CapturingLog()
        s = harness._SessionStream(log, "agent_message")
        s.emit(FakeAssistantMessage([TextBlock("hi")]))
        assert "model" not in log.events[0][1]


class TestMessageFields:
    def test_system_message_records_subtype(self):
        f = harness._message_fields(FakeSystemMessage("task_progress"))
        assert f == {"type": "FakeSystemMessage", "subtype": "task_progress"}

    def test_assistant_message_extracts_tools_and_text(self):
        msg = FakeAssistantMessage([
            ToolUseBlock("Bash", input={"command": "git log"}),
            TextBlock("planning the change"),
        ])
        f = harness._message_fields(msg)
        assert f["tools"] == ["Bash"]
        assert f["text"] == "planning the change"

    def test_tool_inputs_are_never_logged(self):
        # invariant #10: names yes, inputs (which could carry secrets) no.
        msg = FakeAssistantMessage([
            ToolUseBlock("Bash", input={"command": "echo $ANTHROPIC_API_KEY"}),
        ])
        f = harness._message_fields(msg)
        assert "ANTHROPIC_API_KEY" not in str(f)
        assert "input" not in f and "command" not in str(f)

    def test_text_is_truncated_to_cap(self):
        msg = FakeAssistantMessage([TextBlock("x" * 5000)])
        f = harness._message_fields(msg)
        assert len(f["text"]) == harness._MSG_TEXT_CAP

    def test_result_metadata(self):
        f = harness._message_fields(FakeResultMessage(num_turns=7, is_error=False))
        assert f["num_turns"] == 7 and f["is_error"] is False

    def test_zero_turns_still_recorded(self):
        f = harness._message_fields(FakeResultMessage(num_turns=0, is_error=True))
        assert f["num_turns"] == 0   # 0 is valid, not "absent"


class _CapturingLog:
    def __init__(self):
        self.events = []

    def emit(self, kind, **data):
        self.events.append((kind, data))


class TestSessionStream:
    def test_heartbeats_are_coalesced_into_one_summary(self):
        log = _CapturingLog()
        s = harness._SessionStream(log, "planner_message")
        for _ in range(1800):
            s.emit(FakeSystemMessage("task_progress"))
        s.close()
        assert log.events == [
            ("planner_message", {"subtype": "task_progress", "coalesced": 1800})
        ]

    def test_thinking_tokens_are_coalesced(self):
        # The subtype that actually floods extended-thinking sessions.
        log = _CapturingLog()
        s = harness._SessionStream(log, "planner_message")
        for _ in range(521):
            s.emit(FakeSystemMessage("thinking_tokens"))
        s.close()
        assert log.events == [
            ("planner_message", {"subtype": "thinking_tokens", "coalesced": 521})
        ]

    def test_real_message_flushes_pending_heartbeats_in_order(self):
        log = _CapturingLog()
        s = harness._SessionStream(log, "planner_message")
        s.emit(FakeSystemMessage("task_progress"))
        s.emit(FakeSystemMessage("task_progress"))
        s.emit(FakeAssistantMessage([TextBlock("done thinking")]))
        s.close()
        kinds = [d for _, d in log.events]
        assert kinds[0] == {"subtype": "task_progress", "coalesced": 2}
        assert kinds[1]["text"] == "done thinking"

    def test_non_heartbeat_system_message_is_not_coalesced(self):
        log = _CapturingLog()
        s = harness._SessionStream(log, "jira_message")
        s.emit(FakeSystemMessage("init"))
        s.close()
        assert log.events == [("jira_message", {"type": "FakeSystemMessage",
                                                "subtype": "init"})]


class TestJiraFetchOk:
    def test_no_tool_call_is_rejected_even_with_text(self):
        # The exact bug: an apology ("I don't have access...") is non-empty but
        # no Atlassian tool ran, so it must not be accepted as a ticket.
        ok, why = harness._jira_fetch_ok(
            "I don't have access to Atlassian MCP tools in this environment.", 0)
        assert ok is False and "no Atlassian MCP tool" in why

    def test_empty_text_is_rejected(self):
        ok, why = harness._jira_fetch_ok("   ", 2)
        assert ok is False and why == "empty result"

    def test_real_fetch_is_accepted(self):
        ok, why = harness._jira_fetch_ok("# PROJ-1234: Add retry", 1)
        assert ok is True and why == ""


class TestMcpServersConfig:
    def test_mcp_servers_section_loads(self, tmp_path):
        cfg = _write_config(tmp_path, MINIMAL_TOML + """
        [mcp_servers.atlassian]
        type = "http"
        url = "https://mcp.atlassian.com/v1/mcp"

        [jira]
        allowed_tool_prefix = "mcp__atlassian"
        """)
        assert cfg.mcp_servers == {
            "atlassian": {"type": "http", "url": "https://mcp.atlassian.com/v1/mcp"}
        }
        assert cfg.jira_allowed_tool_prefix == "mcp__atlassian"


async def _agen(items, delay=0.0):
    for it in items:
        if delay:
            await asyncio.sleep(delay)
        yield it


async def _hangs_forever():
    await asyncio.sleep(3600)
    yield object()   # never reached


class FakeResultThenRaise:
    """Mimics the SDK: yields a ResultMessage, then raises like receive_messages
    does on the trailing control-error message."""
    def __init__(self, subtype):
        self._msgs = [FakeResultMessage(num_turns=16, is_error=True), subtype]

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        yield self._msgs[0]
        raise Exception("Claude Code process exited with error")


class TestDriveSession:
    def _run(self, subtype):
        seen = []
        terminal = {"subtype": None}

        def on_msg(msg):
            seen.append(msg)
            if type(msg).__name__ == "FakeResultMessage":
                terminal["subtype"] = subtype

        async def go():
            it = FakeResultThenRaise(subtype)._gen()
            return await harness._drive_session(it, None, on_msg, terminal)

        return asyncio.run(go()), terminal

    def test_max_turns_terminal_is_swallowed_and_reported(self):
        # The crash bug: a hit turn limit must NOT propagate; returns its subtype.
        sub, terminal = self._run(harness._MAX_TURNS_SUBTYPE)
        assert sub == harness._MAX_TURNS_SUBTYPE
        assert terminal["subtype"] == harness._MAX_TURNS_SUBTYPE

    def test_budget_terminal_is_swallowed(self):
        # A hit budget cap must also not crash — it's a clean ABORT_BUDGET.
        sub, _ = self._run(harness._MAX_BUDGET_SUBTYPE)
        assert sub == harness._MAX_BUDGET_SUBTYPE

    def test_genuine_error_still_propagates(self):
        # A non-benign terminal must still crash loudly (not be masked).
        try:
            self._run("error_during_execution")
            assert False, "expected the genuine error to propagate"
        except Exception as e:
            assert "exited with error" in str(e)


class TestVerificationTimeout:
    def test_timeout_is_a_failure_not_a_crash(self, monkeypatch):
        # F5: subprocess.TimeoutExpired is NOT a TimeoutError, so without the
        # catch it would escape to run_ticket's BaseException handler and crash.
        import subprocess

        def fake_run(*a, **k):
            raise subprocess.TimeoutExpired(cmd="pytest", timeout=600,
                                            output="partial out", stderr="")
        monkeypatch.setattr(subprocess, "run", fake_run)
        res = harness.VerificationResult.run(["pytest"], cwd="/tmp")
        assert res.passed is False
        assert "timeout" in res.failures[0]
        assert "partial out" in res.failures[0]


def _init_repo(path):
    import subprocess
    path.mkdir(parents=True, exist_ok=True)
    env = {**__import__("os").environ,
           "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    run = lambda *a: subprocess.run(["git", *a], cwd=str(path), env=env,
                                    capture_output=True, text=True, check=True)
    run("init", "-b", "base")
    (path / "f.txt").write_text("hi\n")
    run("add", "-A")
    run("commit", "-m", "init")
    return path


class TestWorktreeManager:
    def _cfg(self, tmp_path, repo, base_ref="base"):
        body = f"""
[repo]
cwd = "{repo}"

[[ladder]]
model = "m"

[verification]
commands = ["true"]

[escalation]
trigger = "either"

[limits]
budget_usd = 1.0
wall_clock_s = 60

[worktree]
base_ref = "{base_ref}"
dir = "../wt"
"""
        p = tmp_path / "cfg.toml"
        p.write_text(body)
        return harness.HarnessConfig.load(p)

    def test_missing_base_ref_fails_fast_with_clear_message(self, tmp_path):
        repo = _init_repo(tmp_path / "repo")
        cfg = self._cfg(tmp_path, repo, base_ref="does-not-exist")
        try:
            harness.WorktreeManager(cfg, "proj-1")
            assert False, "expected a clear base_ref error"
        except RuntimeError as e:
            assert "does-not-exist" in str(e) and "base_ref" in str(e)

    def test_branch_name_carries_run_id_so_reruns_dont_collide(self, tmp_path):
        repo = _init_repo(tmp_path / "repo")
        cfg = self._cfg(tmp_path, repo)
        wtm = harness.WorktreeManager(cfg, "proj-1")
        rung = harness.Rung(executor_model="m")
        wt = wtm.create(rung, 1, "base")
        assert wt.branch.startswith("harness/proj-1/")
        assert wtm.run_id in wt.branch          # unique per run
        wtm.finalize(wt, success=False)

    def test_finalize_excludes_venv_from_snapshot(self, tmp_path):
        import subprocess
        repo = _init_repo(tmp_path / "repo")
        cfg = self._cfg(tmp_path, repo)
        wtm = harness.WorktreeManager(cfg, "proj-1")
        rung = harness.Rung(executor_model="m")
        wt = wtm.create(rung, 1, "base")
        (wt.path / "real.py").write_text("x = 1\n")       # a real change
        (wt.path / ".venv").mkdir()
        (wt.path / ".venv" / "big").write_text("z" * 1000)  # ephemera
        branch = wt.branch
        wtm.finalize(wt, success=False)
        files = subprocess.run(["git", "ls-tree", "-r", "--name-only", branch],
                               cwd=str(repo), capture_output=True, text=True).stdout
        assert "real.py" in files
        assert ".venv" not in files

    def test_finalize_survives_gitignored_ephemera(self, tmp_path):
        # Regression: a target repo that gitignores .venv used to crash the whole
        # run — naming a gitignored path in a `git add` exclude pathspec makes
        # add error ("paths are ignored ... use -f"). finalize must snapshot the
        # real change and never raise.
        import subprocess
        repo = _init_repo(tmp_path / "repo")
        cfg = self._cfg(tmp_path, repo)
        wtm = harness.WorktreeManager(cfg, "proj-1")
        rung = harness.Rung(executor_model="m")
        wt = wtm.create(rung, 1, "base")
        (wt.path / ".gitignore").write_text(".venv/\n.coverage\n")
        (wt.path / "real.py").write_text("x = 1\n")
        (wt.path / ".venv").mkdir()
        (wt.path / ".venv" / "big").write_text("z" * 1000)
        (wt.path / ".coverage").write_text("cov")
        branch = wt.branch
        wtm.finalize(wt, success=False)      # must not raise
        files = subprocess.run(["git", "ls-tree", "-r", "--name-only", branch],
                               cwd=str(repo), capture_output=True, text=True).stdout
        assert "real.py" in files
        assert ".venv" not in files and ".coverage" not in files


class TestConsumeQuery:
    def test_consumes_all_without_deadline(self):
        seen = []
        asyncio.run(harness._consume_query(_agen([1, 2, 3]), None, seen.append))
        assert seen == [1, 2, 3]

    def test_consumes_all_before_deadline(self):
        import time
        seen = []
        deadline = time.time() + 30
        asyncio.run(harness._consume_query(_agen([1, 2]), deadline, seen.append))
        assert seen == [1, 2]

    def test_hung_session_times_out_at_deadline(self):
        import time
        deadline = time.time() + 0.05   # already-tight cap
        try:
            asyncio.run(harness._consume_query(
                _hangs_forever(), deadline, lambda _m: None))
            assert False, "expected TimeoutError"
        except TimeoutError:
            pass

    def test_past_deadline_times_out_immediately(self):
        import time
        deadline = time.time() - 1   # already elapsed
        try:
            asyncio.run(harness._consume_query(
                _agen([1], delay=0.2), deadline, lambda _m: None))
            assert False, "expected TimeoutError"
        except TimeoutError:
            pass


class TestEscalationReason:
    ET = harness.EscalationTrigger

    def test_plan_mismatch_always_wins(self):
        for trig in self.ET:
            assert harness._escalation_reason(True, True, trig) == "plan_mismatch"
            assert harness._escalation_reason(True, False, trig) == "plan_mismatch"

    def test_stuck_escalates_only_under_self_report_or_either(self):
        assert harness._escalation_reason(False, True, self.ET.SELF_REPORT) == "stuck"
        assert harness._escalation_reason(False, True, self.ET.EITHER) == "stuck"

    def test_stuck_under_verification_is_rung_exhausted(self):
        # The regression: a turn-limited final attempt under verification_failed
        # escalated via rung exhaustion, not the stuck signal — must not read
        # "stuck".
        assert harness._escalation_reason(
            False, True, self.ET.VERIFICATION) == "rung_exhausted"

    def test_no_signal_is_rung_exhausted(self):
        for trig in self.ET:
            assert harness._escalation_reason(False, False, trig) == "rung_exhausted"


class TestPlanPrompt:
    def test_no_prior_plan_is_unseeded(self):
        p = harness._plan_prompt("TICKET", "", None)
        assert "PREVIOUS PLAN" not in p
        assert "TICKET" in p

    def test_prior_plan_seeds_and_precedes_main_prompt(self):
        p = harness._plan_prompt("TICKET", "", "OLD_PLAN_TEXT")
        assert "OLD_PLAN_TEXT" in p
        assert "PREVIOUS PLAN" in p
        # seed comes first so the planner reads "refine this" before the task
        assert p.index("PREVIOUS PLAN") < p.index("Analyze this repository")


class TestPlanCarryForwardConfig:
    def test_defaults_off(self, tmp_path):
        cfg = _write_config(tmp_path, MINIMAL_TOML)
        assert cfg.plan_carry_forward is False

    def test_reads_from_escalation_section(self, tmp_path):
        cfg = _write_config(tmp_path, MINIMAL_TOML.replace(
            'trigger = "either"',
            'trigger = "either"\nplan_carry_forward = true'))
        assert cfg.plan_carry_forward is True


class TestPlanOverride:
    """A --plan-file plan is used verbatim and the planner pass is skipped."""

    def _split_cfg(self, tmp_path, repo):
        body = f"""
[repo]
cwd = "{repo}"

[[ladder]]
planner_model = "planner-m"
executor_model = "exec-m"
max_attempts = 1

[verification]
commands = ["true"]

[escalation]
trigger = "verification_failed"

[limits]
budget_usd = 5.0
wall_clock_s = 60

[worktree]
base_ref = "base"
dir = "../wt"
"""
        p = tmp_path / "cfg.toml"
        p.write_text(body)
        return harness.HarnessConfig.load(p)

    def test_supplied_plan_skips_planner_and_reaches_executor(self, tmp_path, monkeypatch):
        repo = _init_repo(tmp_path / "repo")
        cfg = self._split_cfg(tmp_path, repo)

        called = {"planner": 0}
        seen = {}

        async def fake_planner(*a, **k):
            called["planner"] += 1
            return ("GENERATED PLAN", 0.0, 5)

        async def fake_attempt(cfg_, rung, prompt, log, **k):
            seen["prompt"] = prompt
            return harness.AttemptResult(
                cost_usd=0.0, self_reported_stuck=False, stuck_reason="",
                hit_turn_limit=False, plan_mismatch=False, num_turns=1)

        monkeypatch.setattr(harness, "run_planning_pass", fake_planner)
        monkeypatch.setattr(harness, "run_attempt", fake_attempt)
        monkeypatch.setattr(
            harness.VerificationResult, "run",
            classmethod(lambda cls, cmds, cwd: harness.VerificationResult(
                passed=True, failures=[])))

        log = harness.EventLog(tmp_path / "ev.jsonl")
        outcome = asyncio.run(harness.run_ticket(
            cfg, "TICKET", "proj-1", log, plan_override="MY VERBATIM PLAN"))

        assert outcome == harness.Outcome.SUCCESS
        assert called["planner"] == 0                    # planner never ran
        assert "MY VERBATIM PLAN" in seen["prompt"]       # used verbatim
        assert "GENERATED PLAN" not in seen["prompt"]

    def test_without_override_split_rung_runs_planner(self, tmp_path, monkeypatch):
        repo = _init_repo(tmp_path / "repo")
        cfg = self._split_cfg(tmp_path, repo)

        called = {"planner": 0}

        async def fake_planner(*a, **k):
            called["planner"] += 1
            return ("GENERATED PLAN", 0.0, 5)

        async def fake_attempt(cfg_, rung, prompt, log, **k):
            return harness.AttemptResult(
                cost_usd=0.0, self_reported_stuck=False, stuck_reason="",
                hit_turn_limit=False, plan_mismatch=False, num_turns=1)

        monkeypatch.setattr(harness, "run_planning_pass", fake_planner)
        monkeypatch.setattr(harness, "run_attempt", fake_attempt)
        monkeypatch.setattr(
            harness.VerificationResult, "run",
            classmethod(lambda cls, cmds, cwd: harness.VerificationResult(
                passed=True, failures=[])))

        log = harness.EventLog(tmp_path / "ev.jsonl")
        asyncio.run(harness.run_ticket(cfg, "TICKET", "proj-1", log))
        assert called["planner"] == 1                    # planner ran as usual


class TestScrubInheritedVenv:
    def test_removes_leaked_venv_markers(self, monkeypatch):
        monkeypatch.setenv("VIRTUAL_ENV", "/harness/.venv")
        monkeypatch.setenv("POETRY_ACTIVE", "1")
        removed = harness._scrub_inherited_venv()
        assert set(removed) == {"VIRTUAL_ENV", "POETRY_ACTIVE"}
        assert "VIRTUAL_ENV" not in os.environ
        assert "POETRY_ACTIVE" not in os.environ

    def test_noop_when_absent(self, monkeypatch):
        monkeypatch.delenv("VIRTUAL_ENV", raising=False)
        monkeypatch.delenv("POETRY_ACTIVE", raising=False)
        assert harness._scrub_inherited_venv() == []
