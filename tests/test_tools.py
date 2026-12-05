import asyncio
import json

from conftest import AssistantMessage, ResultMessage, ToolUseBlock

from lattice import tools
from lattice.utils import load_experts


def run(coro):
    return asyncio.run(coro)


# --- delegate_task ------------------------------------------------------------


def test_success_returns_concise_result_and_logs(fake_sdk, sandbox):
    fake_sdk.messages = [
        AssistantMessage([ToolUseBlock("Write", {"file_path": "plan.md"})]),
        AssistantMessage([ToolUseBlock("Skill", {"skill": "pytorch"}), ToolUseBlock("Write")]),
        ResultMessage(result="Plan saved to plan.md"),
    ]
    out = run(tools.delegate_task("Make a plan", expert="Plan Creator"))

    assert out["status"] == "success"
    assert out["expert"] == "Plan Creator"
    assert out["result"] == "Plan saved to plan.md"
    assert out["session_id"] == "sess-123"
    assert out["cost_usd"] == 0.42
    assert out["tools_used"] == {"Write": 2, "Skill:pytorch": 1}

    log_path = sandbox / out["log_file"]
    events = [json.loads(line)["event"] for line in log_path.read_text().splitlines()]
    assert events == ["start", "tool_use", "tool_use", "tool_use", "result"]


def test_uses_registry_prompt_absolute_cwd_and_turn_limit(fake_sdk, sandbox):
    fake_sdk.messages = [ResultMessage()]
    run(tools.delegate_task("x", expert="code writer", append_system_prompt="Use JAX."))

    opts = fake_sdk.calls[0]["options"]
    assert opts["cwd"] == str(sandbox)
    assert opts["max_turns"] == tools.DEFAULT_MAX_TURNS
    append = opts["system_prompt"]["append"]
    assert append.startswith("You are the Code Writer")
    assert append.endswith("Use JAX.")
    assert "resume" not in opts
    assert fake_sdk.calls[0]["prompt"].startswith(tools.COMMON_INSTRUCTIONS)


def test_resume_passes_session_and_skips_common_instructions(fake_sdk, sandbox):
    fake_sdk.messages = [ResultMessage()]
    run(tools.delegate_task("continue", expert="Code Writer", resume_session_id="abc", max_turns=5))

    call = fake_sdk.calls[0]
    assert call["options"]["resume"] == "abc"
    assert call["options"]["max_turns"] == 5
    assert call["prompt"] == "continue"


def test_max_turns_reports_incomplete_with_resume_hint(fake_sdk, sandbox):
    fake_sdk.messages = [ResultMessage(subtype="error_max_turns", is_error=True, result=None)]
    out = run(tools.delegate_task("x", expert="Code Executor"))
    assert out["status"] == "incomplete"
    assert "resume_session_id" in out["note"]


def test_sdk_exception_becomes_error_result(fake_sdk, sandbox):
    fake_sdk.messages = [AssistantMessage([ToolUseBlock("Bash")])]
    fake_sdk.raise_error = RuntimeError("CLI crashed")
    out = run(tools.delegate_task("x", expert="Code Executor"))
    assert out["status"] == "error"
    assert "CLI crashed" in out["error"]
    assert out["tools_used"] == {"Bash": 1}


def test_custom_expert_and_unknown_expert(fake_sdk, sandbox):
    fake_sdk.messages = [ResultMessage()]
    out = run(tools.delegate_task("x", expert="Security Auditor", append_system_prompt="You audit code."))
    assert out["expert"] == "Security Auditor"
    assert fake_sdk.calls[0]["options"]["system_prompt"]["append"] == "You audit code."

    out = run(tools.delegate_task("x", expert="Nobody"))
    assert out["status"] == "error"
    assert "Plan Creator" in out["available_experts"]


def test_long_result_is_truncated(fake_sdk, sandbox):
    fake_sdk.messages = [ResultMessage(result="a" * (tools.MAX_RESULT_CHARS + 100))]
    out = run(tools.delegate_task("x", expert="Reviewer"))
    assert len(out["result"]) < tools.MAX_RESULT_CHARS + 100
    assert out["result"].endswith("full answer in log_file]")


def test_missing_sandbox_is_reported(fake_sdk, tmp_path, monkeypatch):
    monkeypatch.setenv("LATTICE_SANDBOX", str(tmp_path / "nope"))
    out = run(tools.delegate_task("x", expert="Reviewer"))
    assert out["status"] == "error"
    assert "start.py" in out["error"]
    assert fake_sdk.calls == []


def test_every_listed_expert_is_defined():
    instructions = tools.load_instructions("main_agent")
    for name in load_experts():
        assert f"`{name}`" in instructions, f"{name} is defined but not listed for the main agent"


# --- list_sandbox_files / read_sandbox_file ----------------------------------


def test_list_skips_bulky_folders(sandbox):
    (sandbox / "plan.md").write_text("# plan")
    (sandbox / "experiments" / "run1").mkdir(parents=True)
    (sandbox / "experiments" / "run1" / "metrics.json").write_text("{}")
    (sandbox / ".venv" / "lib").mkdir(parents=True)
    (sandbox / ".claude" / "skills").mkdir(parents=True)

    out = tools.list_sandbox_files()
    paths = [e["path"] for e in out["entries"]]
    assert "plan.md" in paths
    assert "experiments/run1/metrics.json" in paths
    assert not any(p.startswith((".venv", ".claude")) for p in paths)

    assert tools.list_sandbox_files("../")["status"] == "error"


def test_read_ranges_and_safety(sandbox):
    (sandbox / "log.txt").write_text("\n".join(f"line {i}" for i in range(1, 11)))
    out = tools.read_sandbox_file("log.txt", start_line=3, max_lines=2)
    assert out["content"] == "line 3\nline 4"
    assert out["total_lines"] == 10 and out["more"] is True

    (sandbox / ".env").write_text("SECRET=1")
    (sandbox / "logs").mkdir()
    assert tools.read_sandbox_file(".env")["status"] == "error"
    assert tools.read_sandbox_file("logs/../.env")["status"] == "error"
    assert tools.read_sandbox_file("../../etc/passwd")["status"] == "error"

    (sandbox / "model.bin").write_bytes(b"\x00\x01\x02")
    assert "binary" in tools.read_sandbox_file("model.bin")["error"]


def test_agent_registers_all_tools():
    from lattice import agent

    names = {t.__name__ for t in agent.main_agent.tools}
    assert names == {"delegate_task", "list_sandbox_files", "read_sandbox_file"}
