import asyncio
import json
import os
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from .utils import get_sandbox_dir, load_experts, load_instructions

load_dotenv(Path(__file__).parent / ".env")

COMMON_INSTRUCTIONS = load_instructions("common_instructions")

# Upper bound on agentic turns for one delegation (override with DELEGATE_MAX_TURNS).
DEFAULT_MAX_TURNS = int(os.getenv("DELEGATE_MAX_TURNS", "50"))
# Longest expert answer handed back to the main agent; the full text is in the log file.
MAX_RESULT_CHARS = 30_000
# Limits for the sandbox inspection tools.
MAX_READ_LINES = 400
MAX_LIST_ENTRIES = 300
# Folders that are large or irrelevant to the work, hidden from listings.
LIST_SKIP_DIRS = {".venv", ".git", "__pycache__", ".claude", "node_modules", ".ipynb_checkpoints"}
# Files the inspection tools refuse to show, so secrets never enter the conversation.
SECRET_FILE_PATTERN = re.compile(r"(^|/)\.env(\..*)?$|\.pem$|\.key$|(^|/)id_(rsa|ed25519)$")


def _normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _resolve_expert(expert: str, append_system_prompt: str) -> tuple[str, str] | dict:
    """Return (expert_name, system_prompt), or an error dict if it cannot be resolved."""
    experts = load_experts()
    if expert:
        by_key = {_normalize(name): name for name in experts}
        name = by_key.get(_normalize(expert))
        if name:
            prompt = experts[name].strip()
            if append_system_prompt:
                prompt += f"\n\nAdditional instructions for this task:\n{append_system_prompt.strip()}"
            return name, prompt
        if append_system_prompt:
            # A new, custom expert defined on the fly by the main agent.
            return expert, append_system_prompt.strip()
        return {
            "status": "error",
            "error": f"Unknown expert '{expert}'. Pass append_system_prompt to define a custom expert.",
            "available_experts": sorted(experts),
        }
    if append_system_prompt:
        return "Custom Expert", append_system_prompt.strip()
    return {
        "status": "error",
        "error": "Specify an expert, or describe one with append_system_prompt.",
        "available_experts": sorted(experts),
    }


def _new_log_file(expert_name: str) -> Path:
    log_dir = get_sandbox_dir() / "logs" / "delegations"
    log_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", expert_name.lower()).strip("-") or "expert"
    return log_dir / f"{datetime.now():%Y%m%d-%H%M%S-%f}-{slug}.jsonl"


def _log(log_file: Path, event: str, **data) -> None:
    record = {"time": datetime.now().isoformat(timespec="seconds"), "event": event, **data}
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def _sandbox_relative(path: Path) -> str:
    return path.resolve().relative_to(get_sandbox_dir().resolve()).as_posix()


async def delegate_task(
    prompt: str,
    expert: str = "",
    append_system_prompt: str = "",
    resume_session_id: str = "",
    max_turns: int = 0,
) -> dict:
    """Delegate a task to an expert, which works autonomously inside the sandbox.

    Args:
        prompt: The task: the concrete subgoal, the inputs (file paths, configs) and
            the expected outputs with where to save them.
        expert: Name of a predefined expert, e.g. "Plan Creator", "Code Writer",
            "Evaluation Agent". Leave empty only when defining a custom expert.
        append_system_prompt: Extra instructions added to the expert's role. If
            `expert` is not a predefined expert, this text defines the custom expert.
        resume_session_id: The session_id returned by an earlier delegation, to
            continue that same expert conversation with its memory of what it did
            (for follow-ups, fixes, or finishing work that ran out of turns).
        max_turns: Maximum agentic turns for this delegation. 0 means the default.

    Returns:
        A dict with status ("success", "incomplete" or "error"), the expert's final
        answer in "result", "session_id" for resuming, number of turns, cost in USD,
        duration, the tools the expert used, and the path of the full log file.
    """
    resolved = _resolve_expert(expert, append_system_prompt)
    if isinstance(resolved, dict):
        return resolved
    expert_name, system_prompt = resolved

    sandbox = get_sandbox_dir()
    if not sandbox.is_dir():
        return {
            "status": "error",
            "error": f"Sandbox directory not found at {sandbox}. Run `python start.py` to set it up.",
        }

    # Import here to avoid Pydantic schema generation issues at module load time
    from claude_agent_sdk import (
        AssistantMessage,
        ClaudeAgentOptions,
        ResultMessage,
        ToolUseBlock,
        query,
    )

    turns_limit = max_turns if max_turns and max_turns > 0 else DEFAULT_MAX_TURNS
    options_kwargs = dict(
        system_prompt={"type": "preset", "preset": "claude_code", "append": system_prompt},
        setting_sources=["user", "project"],
        cwd=str(sandbox),
        permission_mode="bypassPermissions",
        max_turns=turns_limit,
    )
    if resume_session_id:
        options_kwargs["resume"] = resume_session_id
    if os.getenv("EXPERT_MODEL"):
        options_kwargs["model"] = os.getenv("EXPERT_MODEL")

    # A resumed session already has the common instructions in its history.
    full_prompt = prompt if resume_session_id else f"{COMMON_INSTRUCTIONS}\n\nUser Prompt: {prompt}"

    log_file = _new_log_file(expert_name)
    _log(log_file, "start", expert=expert_name, prompt=prompt,
         resume_session_id=resume_session_id or None, max_turns=turns_limit)
    print(f"[{expert_name}] starting" + (f" (resuming {resume_session_id})" if resume_session_id else ""))

    tools_used: Counter[str] = Counter()
    result_message = None
    started = time.monotonic()
    query_gen = query(prompt=full_prompt, options=ClaudeAgentOptions(**options_kwargs))

    try:
        async for message in query_gen:
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, ToolUseBlock):
                        if block.name == "Skill":
                            skill = block.input.get("skill", "unknown")
                            label = f"Skill:{skill}"
                            print(f"[{expert_name}] using the skill: {skill}")
                        else:
                            label = block.name
                            print(f"[{expert_name}] using the tool: {block.name}")
                        tools_used[label] += 1
                        _log(log_file, "tool_use", tool=label, input=block.input)
            elif isinstance(message, ResultMessage):
                result_message = message
    except asyncio.CancelledError:
        _log(log_file, "cancelled")
        raise
    except Exception as e:  # Report the failure to the main agent instead of crashing it.
        _log(log_file, "error", error=repr(e))
        print(f"[{expert_name}] failed: {e}")
        return {
            "status": "error",
            "expert": expert_name,
            "error": f"{type(e).__name__}: {e}",
            "tools_used": dict(tools_used),
            "duration_s": round(time.monotonic() - started, 1),
            "log_file": _sandbox_relative(log_file),
        }
    finally:
        await query_gen.aclose()

    duration = round(time.monotonic() - started, 1)
    if result_message is None:
        _log(log_file, "error", error="no result message")
        return {
            "status": "error",
            "expert": expert_name,
            "error": "The expert finished without returning a result.",
            "tools_used": dict(tools_used),
            "duration_s": duration,
            "log_file": _sandbox_relative(log_file),
        }

    subtype = getattr(result_message, "subtype", "")
    text = getattr(result_message, "result", None) or ""
    if subtype == "error_max_turns":
        status = "incomplete"
    elif getattr(result_message, "is_error", False):
        status = "error"
    else:
        status = "success"

    response = {
        "status": status,
        "expert": expert_name,
        "result": text,
        "session_id": getattr(result_message, "session_id", None),
        "num_turns": getattr(result_message, "num_turns", None),
        "cost_usd": getattr(result_message, "total_cost_usd", None),
        "duration_s": duration,
        "tools_used": dict(tools_used),
        "log_file": _sandbox_relative(log_file),
    }
    if status == "incomplete":
        response["note"] = (
            f"The expert hit the {turns_limit}-turn limit before finishing. "
            "Call delegate_task again with resume_session_id to let it continue."
        )
    if len(text) > MAX_RESULT_CHARS:
        response["result"] = text[:MAX_RESULT_CHARS] + "\n...[truncated; full answer in log_file]"

    _log(log_file, "result", subtype=subtype, result=text,
         **{k: v for k, v in response.items() if k not in ("result", "log_file")})
    print(f"[{expert_name}] {status} in {duration}s")
    return response


def _safe_sandbox_path(path: str) -> Path | None:
    """Resolve `path` inside the sandbox; None if it escapes the sandbox."""
    sandbox = get_sandbox_dir().resolve()
    target = (sandbox / path).resolve()
    if target == sandbox or sandbox in target.parents:
        return target
    return None


def list_sandbox_files(subdir: str = "", max_depth: int = 3) -> dict:
    """List files in the sandbox (or a subfolder of it) with their sizes.

    Fast and free: use this instead of delegating just to see what exists.
    Skips the Python environment, skills and other bulky folders.

    Args:
        subdir: Folder inside the sandbox to list, e.g. "experiments/run1". Empty means the whole sandbox.
        max_depth: How many folder levels deep to list.

    Returns:
        A dict with "entries" (path, type, size in bytes) and whether the list was truncated.
    """
    root = _safe_sandbox_path(subdir)
    if root is None:
        return {"status": "error", "error": "Path is outside the sandbox."}
    if not root.is_dir():
        return {"status": "error", "error": f"Not a folder: {subdir or '.'}"}

    entries: list[dict] = []
    truncated = False
    base_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        dirnames[:] = sorted(d for d in dirnames if d not in LIST_SKIP_DIRS)
        depth = len(current.parts) - base_depth
        if depth >= max(max_depth, 1):
            dirnames[:] = []
        for d in dirnames:
            entries.append({"path": _sandbox_relative(current / d) + "/", "type": "dir"})
        for name in sorted(filenames):
            file_path = current / name
            try:
                size = file_path.stat().st_size
            except OSError:
                continue
            entries.append({"path": _sandbox_relative(file_path), "type": "file", "size": size})
        if len(entries) >= MAX_LIST_ENTRIES:
            truncated = True
            break

    entries.sort(key=lambda e: e["path"])
    return {
        "status": "success",
        "root": _sandbox_relative(root) if root != get_sandbox_dir().resolve() else ".",
        "entries": entries[:MAX_LIST_ENTRIES],
        "truncated": truncated,
    }


def read_sandbox_file(path: str, start_line: int = 1, max_lines: int = 200) -> dict:
    """Read part of a text file in the sandbox (plans, notes, logs, metrics, code).

    Fast and free: use this to check an expert's output instead of delegating.

    Args:
        path: File path relative to the sandbox, e.g. "plan.md".
        start_line: First line to return, counted from 1.
        max_lines: Number of lines to return (at most 400).

    Returns:
        A dict with the requested "content", the line range returned, the file's
        total line count, and whether more lines follow.
    """
    target = _safe_sandbox_path(path)
    if target is None:
        return {"status": "error", "error": "Path is outside the sandbox."}
    if SECRET_FILE_PATTERN.search(target.relative_to(get_sandbox_dir().resolve()).as_posix()):
        return {"status": "error", "error": "Refusing to read a secrets file."}
    if not target.is_file():
        return {"status": "error", "error": f"File not found: {path}"}

    raw = target.read_bytes()
    if b"\x00" in raw[:8192]:
        return {"status": "error", "error": f"{path} looks like a binary file; delegate to an expert to inspect it."}

    lines = raw.decode("utf-8", errors="replace").splitlines()
    start = max(start_line, 1)
    count = min(max(max_lines, 1), MAX_READ_LINES)
    chunk = lines[start - 1 : start - 1 + count]
    end = start + len(chunk) - 1
    return {
        "status": "success",
        "path": path,
        "content": "\n".join(chunk),
        "start_line": start,
        "end_line": end,
        "total_lines": len(lines),
        "more": end < len(lines),
    }


if __name__ == "__main__":
    result = asyncio.run(
        delegate_task(
            "What Skills are available?",
            append_system_prompt="You are a helpful assistant",
        )
    )
    print(json.dumps(result, indent=2, default=str))
