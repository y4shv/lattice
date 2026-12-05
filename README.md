# Lattice

A multi-expert agent for end-to-end machine learning work. You describe an ML goal; a coordinating agent plans it and hands each step to a specialist (planner, data engineer, code writer, evaluator and so on). Every specialist is a Claude Code session working inside an isolated `sandbox/` folder.

## Architecture

```
you ──► coordinator (Google ADK + LiteLLM, any model)
          ├── list_sandbox_files / read_sandbox_file   instant, free inspection
          └── delegate_task ──► expert (Claude Code session in sandbox/)
                                  └── logs, plans, code, experiments, metrics
```

| Path | Purpose |
|---|---|
| `lattice/agent.py` | Builds the coordinator agent |
| `lattice/tools.py` | `delegate_task`, `list_sandbox_files`, `read_sandbox_file` |
| `lattice/prompts.yaml` | Coordinator prompt and the shared rules every expert follows |
| `lattice/experts.yaml` | The expert roster; add an entry to add an expert |
| `lattice/skills/` | Skills the experts use: `check-resources`, `profile-data`, `log-experiment`, `evaluate-model` |
| `lattice/utils.py` | Sandbox setup (skills, Python environment) and config loading |
| `launch.py` | One-command launcher |
| `tests/` | Unit tests that run without the heavy dependencies |

### The tools

| Tool | What it does |
|---|---|
| `delegate_task` | Runs an expert on a subtask. Returns a status (`success`, `incomplete` or `error`), the answer, a `session_id`, turns, cost in USD, the tools used, and a log file path. |
| `list_sandbox_files` | Lists sandbox files without starting an expert. |
| `read_sandbox_file` | Reads part of a text file in the sandbox. Refuses `.env` and other secrets files. |

`delegate_task` details:

- **Predefined experts** come from `lattice/experts.yaml`. The coordinator can also define a custom expert on the fly.
- **Resuming:** passing an earlier `session_id` as `resume_session_id` continues that expert's conversation. This is how work that hit the turn limit is finished.
- **Turn limit:** capped at `DELEGATE_MAX_TURNS` (default 50) per delegation.
- **Logs:** every delegation writes a full log to `sandbox/logs/delegations/`.
- **Errors:** a failure inside an expert comes back as an `error` result instead of stopping the coordinator.

## Skills

Skills are folders with a `SKILL.md` that experts load when relevant. The four in `lattice/skills/` are copied into `sandbox/.claude/skills/` at setup, with no network access. To add one, create `lattice/skills/<name>/SKILL.md` (with `name` and `description` front matter) and run `python launch.py --refresh`.

## Prerequisites

- Python 3.13 or newer
- [uv](https://github.com/astral-sh/uv)
- Claude Code installed and signed in
- An [OpenRouter](https://openrouter.ai/) API key (or any model supported by LiteLLM)

## Setup

```bash
uv sync
cp lattice/.env.example lattice/.env   # then fill in your keys
python launch.py
```

Then open **http://localhost:8000** and choose `lattice` under "Select an agent". Everything the agents produce lands in `sandbox/`. Put any datasets or scripts you want them to use there as well.

`launch.py` copies the bundled skills into the sandbox and creates its Python environment on first run and skips finished steps afterwards:

```bash
python launch.py --refresh      # reinstall skills and ML packages
python launch.py --skip-setup   # start the web UI without touching the sandbox
python launch.py --port 8080    # use another port
```

To set up the sandbox without starting the web UI: `python -m lattice.utils`.

## Configuration

Set these in `lattice/.env`:

```bash
OPENROUTER_API_KEY=...             # required
AGENT_MODEL="openrouter/openai/gpt-5.5"   # model for the coordinator
EXPERT_MODEL="claude-sonnet-5-5"   # optional: model for the experts
DELEGATE_MAX_TURNS=50              # optional: turn limit per delegation
LATTICE_SANDBOX=/path/to/sandbox   # optional: use a different sandbox folder
LATTICE_EXTRA_SKILLS=/path/to/dir  # optional: extra folder of skills to install
```

The `.env` file is copied into the sandbox so experts can use the same keys.

## Tests

The tests replace Google ADK and the Claude Agent SDK with small fakes, so they run without the full install:

```bash
uv run --no-project --with pyyaml --with python-dotenv --with pytest python -m pytest tests
```

## License

MIT. See [LICENSE](LICENSE).
