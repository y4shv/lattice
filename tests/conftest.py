"""Test setup: lightweight fakes for the heavy dependencies.

The tests run with only pyyaml, python-dotenv and pytest installed:
google-adk and claude-agent-sdk are replaced by small fakes in sys.modules.
"""
import sys
import types
from dataclasses import dataclass, field

import pytest

# --- Fake google.adk (imported by lattice/__init__.py -> agent.py) ----------


class _FakeLlmAgent:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _FakeLiteLlm:
    def __init__(self, model):
        self.model = model


def _install_fake_adk():
    google = sys.modules.setdefault("google", types.ModuleType("google"))
    adk = types.ModuleType("google.adk")
    agents = types.ModuleType("google.adk.agents")
    models = types.ModuleType("google.adk.models")
    lite_llm = types.ModuleType("google.adk.models.lite_llm")
    agents.LlmAgent = _FakeLlmAgent
    lite_llm.LiteLlm = _FakeLiteLlm
    google.adk = adk
    adk.agents, adk.models, models.lite_llm = agents, models, lite_llm
    sys.modules.update({
        "google.adk": adk,
        "google.adk.agents": agents,
        "google.adk.models": models,
        "google.adk.models.lite_llm": lite_llm,
    })


try:
    import google.adk  # noqa: F401  (use the real one if it is installed)
except ImportError:
    _install_fake_adk()

import os  # noqa: E402

os.environ.setdefault("AGENT_MODEL", "test/fake-model")


# --- Fake claude_agent_sdk ----------------------------------------------------


@dataclass
class ToolUseBlock:
    name: str
    input: dict = field(default_factory=dict)


@dataclass
class AssistantMessage:
    content: list


@dataclass
class ResultMessage:
    subtype: str = "success"
    is_error: bool = False
    result: str | None = "done"
    session_id: str = "sess-123"
    num_turns: int = 3
    total_cost_usd: float = 0.42


class ClaudeAgentOptions:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeSDK(types.ModuleType):
    """Fake SDK whose `query` replays scripted messages and records each call."""

    def __init__(self):
        super().__init__("claude_agent_sdk")
        self.AssistantMessage = AssistantMessage
        self.ResultMessage = ResultMessage
        self.ToolUseBlock = ToolUseBlock
        self.ClaudeAgentOptions = ClaudeAgentOptions
        self.messages: list = []
        self.raise_error: Exception | None = None
        self.calls: list[dict] = []

    def query(self, prompt, options):
        self.calls.append({"prompt": prompt, "options": options.kwargs})
        sdk = self

        async def gen():
            for message in sdk.messages:
                yield message
            if sdk.raise_error:
                raise sdk.raise_error

        return gen()


@pytest.fixture
def fake_sdk(monkeypatch):
    sdk = FakeSDK()
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", sdk)
    return sdk


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    box = tmp_path / "sandbox"
    box.mkdir()
    monkeypatch.setenv("LATTICE_SANDBOX", str(box))
    return box
