# Block: Standard library and project imports for the CLI.
# argparse reads terminal flags like --workspace and --model with zero extra packages.
# load_dotenv lets --model overrides still pick up API keys stored in your .env file.
import argparse
from collections.abc import Callable
import os
from pathlib import Path

from dotenv import load_dotenv

from wallie_coder.connect import (
    ConfigError,
    ConnectError,
    ModelClient,
    ModelConfig,
    ToolCall,
)
from wallie_coder.harness.agent import Agent
from wallie_coder.tools import ToolRegistry, create_file_tools


# Block: Format one tool call into a short, readable terminal line.
# Turns newlines into literal "\n" and trims long text so output stays neat on one line.
# Example output: [tool] read_file(path='README.md').
def format_tool_call(tool_call: ToolCall, max_value_len: int = 60) -> str:
    parts: list[str] = []
    for key, value in tool_call.arguments.items():
        if isinstance(value, str):
            one_line = value.replace("\n", "\\n")
            if len(one_line) > max_value_len:
                one_line = f"{one_line[:max_value_len]}..."
            formatted_value = f"'{one_line}'"
        else:
            formatted_value = repr(value)
        parts.append(f"{key}={formatted_value}")

    joined_args = ", ".join(parts)
    return f"[tool] {tool_call.name}({joined_args})"


# Block: Default callback that prints each tool call as it runs.
# Passed into Agent so you can watch which tools the model chooses in real time.
# Keeping it tiny makes it easy to swap out or silence in tests.
def _print_tool_call(tool_call: ToolCall) -> None:
    print(format_tool_call(tool_call))


# Block: Helper to read a blank-safe optional environment variable.
# Returns None when a variable is missing or only contains spaces.
# Avoids passing empty strings as API keys or base URLs.
def _get_optional_env(name: str) -> str | None:
    raw = os.getenv(name)
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped or None


# Block: Wire connect/, tools/, and Agent together into one ready-to-use object.
# Reads ModelConfig from .env, or uses the --model flag if you passed one.
# Registers the 4 file tools locked inside the chosen workspace folder.
def build_agent(
    workspace: str | Path = ".",
    model: str | None = None,
    max_steps: int = 15,
    on_tool_call: Callable[[ToolCall], None] | None = _print_tool_call,
) -> Agent:
    if model is None:
        config = ModelConfig.from_env()
    else:
        load_dotenv()
        config = ModelConfig(
            model=model,
            api_key=_get_optional_env("WALLIE_API_KEY"),
            base_url=_get_optional_env("WALLIE_BASE_URL"),
        )

    client = ModelClient(config)
    registry = ToolRegistry()
    registry.register_many(create_file_tools(workspace))

    return Agent(
        client=client,
        registry=registry,
        max_steps=max_steps,
        on_tool_call=on_tool_call,
    )


# Block: Interactive terminal chat loop (REPL).
# Keeps asking for your next message until you type exit/quit or press Ctrl+C.
# Catches API errors so one failed request doesn't kick you out of the chat.
def run_repl(agent: Agent) -> None:
    print("Wallie-coder ready. Type 'exit' to quit, '/clear' to reset chat.")

    while True:
        try:
            user_input = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Bye!")
            break
        if user_input == "/clear":
            agent.reset()
            print("Chat history cleared.")
            continue

        try:
            result = agent.run(user_input)
        except ConnectError as err:
            print(f"Error: {err}")
            continue

        print(f"\nWallie> {result.text}")


# Block: Build the command-line argument parser.
# Defines an optional prompt plus --workspace, --model, and --max-steps flags.
# Also automatically generates clean help text when you run "wallie-coder --help".
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wallie-coder",
        description="A simple coding agent powered by Wallie-coder.",
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        default=None,
        help="Optional one-shot prompt. Omit to start interactive chat.",
    )
    parser.add_argument(
        "-w",
        "--workspace",
        default=".",
        help="Project folder the tools can access (default: current folder).",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help="Model name (overrides WALLIE_MODEL, e.g. gemini/gemini-2.5-flash).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=15,
        help="Maximum model turns per prompt (default: 15).",
    )
    return parser


# Block: Main CLI entry point returning a terminal exit code (0 = OK, 1 = error).
# Builds the agent, then runs either one prompt directly or starts the interactive REPL.
# Accepting argv makes it super easy to test command-line behavior from pytest.
def run_cli(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        agent = build_agent(
            workspace=args.workspace,
            model=args.model,
            max_steps=args.max_steps,
        )
    except (ConfigError, ValueError) as err:
        print(f"Config error: {err}")
        return 1

    if args.prompt:
        try:
            result = agent.run(args.prompt)
        except ConnectError as err:
            print(f"Error: {err}")
            return 1
        print(result.text)
        return 0

    run_repl(agent)
    return 0
