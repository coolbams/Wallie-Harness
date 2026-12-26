# Wallie-coder

A simple, readable coding agent harness written in plain Python 3.12 — no heavy agent frameworks like LangChain or LangGraph.

It connects to almost any LLM API through `litellm`, gives the model a safe set of file tools locked inside one project folder, and runs a clean multi-step tool loop from your terminal.

---

## Architecture & Project Structure

```text
harness/ (agent loop + CLI)
   ├── connect/ (talks to any LLM API via litellm)
   └── tools/   (workspace-locked file tools + ToolRegistry)
```

```text
Wallie-coder/
├── .env.example                 # Template for model name and API keys
├── pyproject.toml               # Dependencies and `wallie-coder` CLI entry point
├── src/wallie_coder/
│   ├── __init__.py              # Calls harness.run_cli() when running wallie-coder
│   ├── connect/                 # Model connection layer
│   │   ├── client.py            # ModelClient wrapper around litellm.completion()
│   │   ├── config.py            # ModelConfig dataclass + .env loader
│   │   ├── errors.py            # Clean custom errors (ConnectError, ConfigError, etc.)
│   │   └── types.py             # Message, ToolDefinition, ToolCall, ModelResponse
│   ├── tools/                   # Model "hands"
│   │   ├── base.py              # Tool dataclass, ToolError, resolve_safe_path() guard
│   │   ├── file_tools.py        # read_file, list_files, write_file, edit_file
│   │   └── registry.py          # ToolRegistry (lookup, schemas, safe execution)
│   └── harness/                 # Agent brain + terminal UI
│       ├── agent.py             # Agent loop, message history, max_steps limit
│       ├── cli.py               # Argument parser, one-shot mode, interactive REPL
│       └── prompts.py           # DEFAULT_SYSTEM_PROMPT
└── tests/
    ├── test_connect.py          # Offline tests for connect/
    ├── test_tools.py            # Offline tests for tools/
    └── test_harness.py          # Offline tests for harness/ and CLI
```

Every Python file is broken into small blocks with short 3-line comments explaining what each block does and why.

---

## Requirements & Setup

- **Python 3.12+**
- **[uv](https://docs.astral.sh/uv/)** (Python package and project manager)

1. Install dependencies:

   ```bash
   uv sync
   ```

2. Copy `.env.example` to `.env`:

   ```bash
   cp .env.example .env
   ```

3. Set `WALLIE_MODEL` and the API key for your provider inside `.env` (never commit `.env` to git):

   | Provider | `WALLIE_MODEL` example | API key env var |
   | --- | --- | --- |
   | Google Gemini | `gemini/gemini-2.5-flash` | `GEMINI_API_KEY` |
   | OpenAI | `openai/gpt-4o-mini` | `OPENAI_API_KEY` |
   | OpenRouter | `openrouter/openai/gpt-4o-mini` | `OPENROUTER_API_KEY` |
   | Groq | `groq/llama-3.3-70b-versatile` | `GROQ_API_KEY` |
   | DeepSeek | `deepseek/deepseek-chat` | `DEEPSEEK_API_KEY` |
   | Ollama (local) | `ollama_chat/qwen2.5-coder` | *(not needed)* |
   | Custom OpenAI-compatible server | `openai/<model-name>` | `WALLIE_API_KEY` + `WALLIE_BASE_URL` |

   > **Tip:** For local Ollama, use `ollama_chat/` instead of `ollama/` so tool calling works reliably.

   Optional tuning variables in `.env`:
   - `WALLIE_API_KEY` — overrides the provider-specific API key variable.
   - `WALLIE_BASE_URL` — custom endpoint URL (e.g. `http://localhost:11434` for Ollama, or a vLLM / LM Studio / proxy URL).
   - `WALLIE_TEMPERATURE` — sampling temperature (float, e.g. `0.2`).
   - `WALLIE_MAX_TOKENS` — maximum response tokens (integer, e.g. `2048`).
   - `WALLIE_TIMEOUT` — request timeout in seconds (default: `60`).

---

## Usage

### Interactive chat (REPL)

Run with no prompt to start a multi-turn chat in your terminal:

```bash
uv run wallie-coder
```

Inside the chat:
- `/clear` — resets conversation history (keeps the system prompt).
- `exit` or `quit` (or `Ctrl+C`) — leaves the chat.

### One-shot prompt

Pass a single prompt to run it and print the final answer:

```bash
uv run wallie-coder "List the files and explain this repo"
```

### CLI options

```bash
uv run wallie-coder --help
```

| Flag | Default | What it does |
| --- | --- | --- |
| `prompt` | *(none)* | Optional one-shot prompt. Omit to start interactive chat. |
| `-w`, `--workspace` | `.` | Project folder the tools are allowed to access. |
| `-m`, `--model` | `WALLIE_MODEL` | Override the model name (e.g. `gemini/gemini-2.5-flash`). |
| `--max-steps` | `15` | Maximum model turns per prompt before stopping. |

Example combining flags:

```bash
uv run wallie-coder -m gemini/gemini-2.5-flash -w /path/to/project --max-steps 10 "Read README.md and summarize it"
```

Note: when you pass `-m` / `--model`, `.env` is still loaded for API keys (`WALLIE_API_KEY` / provider keys) and `WALLIE_BASE_URL`.

### Use from Python

```python
from wallie_coder.harness import build_agent

agent = build_agent(workspace=".")
result = agent.run("List the files in src/ and summarize what each folder does.")
print(result.text)
print(f"Finished in {result.steps} step(s).")
```

---

## Built-in Tools & Safety

| Tool | What it does |
| --- | --- |
| `read_file` | Reads a UTF-8 file with 1-indexed line numbers (supports optional `start_line` and `end_line`). |
| `list_files` | Lists files and folders up to `max_depth` (default `3`), skipping noisy dirs like `.git`, `.venv`, `__pycache__`, `node_modules`, and `.pytest_cache`. |
| `write_file` | Creates a new file or overwrites an existing one (auto-creates missing parent folders). |
| `edit_file` | Replaces one exact snippet inside an existing file without rewriting the whole file. |

Safety guardrails built in:
- **Workspace lock (`resolve_safe_path`):** Every file path is resolved and checked against the workspace root, blocking `../`, absolute paths like `/etc/passwd`, and symlinks that escape the folder. The model never sees or picks `workspace_root` — it is bound inside Python with `functools.partial`.
- **Single-match edits (`edit_file`):** Refuses to edit if `old_text` is empty, missing, or matches more than once, so the model cannot accidentally edit the wrong spot.
- **Step limit (`max_steps`):** Stops after `15` turns by default so a confused model cannot loop forever and burn API credits.
- **Graceful tool errors:** Unknown tool names, bad arguments, and blocked paths are returned to the model as `"Error: ..."` messages so it can adjust instead of crashing the harness.

---

## Running Tests

All **21** tests run offline using mocks and `tmp_path` — no API key or internet connection needed:

```bash
uv run pytest -v
```

---

## Ideas for What's Next

- Add a `run_command` shell tool with a user confirmation prompt before executing commands.
- Add a `search_files` (grep) tool so the model can search text across the whole repo.
- Add streaming responses so replies print word-by-word as the model generates them.
- Add token usage tracking per turn and per session.
