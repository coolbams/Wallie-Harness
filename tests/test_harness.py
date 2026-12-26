# Block: Test imports and helpers.
# FakeClient returns pre-written ModelResponse objects one by one instead of hitting an API.
# Pairing it with real ToolRegistry + create_file_tools tests the full loop offline.
from pathlib import Path
from unittest.mock import patch

import pytest

from wallie_coder.connect import (
    ConfigError,
    Message,
    ModelResponse,
    ToolCall,
    ToolDefinition,
)
from wallie_coder.harness import (
    Agent,
    AgentResult,
    format_tool_call,
    run_cli,
)
from wallie_coder.tools import ToolRegistry, create_file_tools


# Block: Scripted fake model client for offline testing.
# Stores a list of replies and pops the next one each time Agent calls chat().
# Keeps track of every message snapshot sent so tests can inspect what the model saw.
class FakeClient:
    def __init__(self, responses: list[ModelResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Message]] = []

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> ModelResponse:
        self.calls.append(list(messages))
        return self._responses.pop(0)


# Block: Helper to build a ToolRegistry with the 4 starter file tools.
# Locks the tools inside pytest's throwaway tmp_path folder.
# Keeps each test focused on the agent loop instead of repeating setup lines.
def _make_registry(workspace: Path) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_many(create_file_tools(workspace))
    return registry


# Block: Test a full multi-step write -> read -> answer loop.
# Verifies the agent creates the file, reads it back, notifies on_tool_call,
# and returns the final answer after 3 steps with tool results in history.
def test_agent_multi_step_tool_loop(tmp_path: Path) -> None:
    write_call = ToolCall(
        id="c1",
        name="write_file",
        arguments={"path": "hello.txt", "content": "hi samuel"},
    )
    read_call = ToolCall(
        id="c2",
        name="read_file",
        arguments={"path": "hello.txt"},
    )
    client = FakeClient(
        [
            ModelResponse(message=Message.assistant(tool_calls=[write_call])),
            ModelResponse(message=Message.assistant(tool_calls=[read_call])),
            ModelResponse(message=Message.assistant(content="Done!")),
        ]
    )
    seen_calls: list[ToolCall] = []
    agent = Agent(
        client=client,  # type: ignore[arg-type]
        registry=_make_registry(tmp_path),
        on_tool_call=seen_calls.append,
    )

    result = agent.run("Create hello.txt and read it back.")

    assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "hi samuel"
    assert seen_calls == [write_call, read_call]
    assert result == AgentResult(text="Done!", steps=3, hit_max_steps=False)
    tool_messages = [m for m in agent.messages if m.role == "tool"]
    assert len(tool_messages) == 2
    assert tool_messages[1].content == "1: hi samuel"


# Block: Test that tool errors are fed back to the model instead of crashing.
# Step 1 asks to read a missing file, registry returns "Error: File not found...".
# Step 2 reads that error message and gives the user a clean final answer.
def test_agent_handles_tool_error_and_recovers(tmp_path: Path) -> None:
    bad_read = ToolCall(
        id="c1",
        name="read_file",
        arguments={"path": "missing.txt"},
    )
    client = FakeClient(
        [
            ModelResponse(message=Message.assistant(tool_calls=[bad_read])),
            ModelResponse(
                message=Message.assistant(content="That file does not exist.")
            ),
        ]
    )
    agent = Agent(
        client=client,  # type: ignore[arg-type]
        registry=_make_registry(tmp_path),
    )

    result = agent.run("Read missing.txt")

    assert result.text == "That file does not exist."
    assert result.steps == 2
    assert result.hit_max_steps is False
    error_msgs = [m.content for m in agent.messages if m.role == "tool"]
    assert len(error_msgs) == 1
    assert error_msgs[0] is not None and "Error: File not found" in error_msgs[0]


# Block: Test the max_steps safety stop.
# Uses a fake model that keeps requesting list_files forever.
# Confirms the agent stops cleanly at step 3 with hit_max_steps == True.
def test_agent_stops_at_max_steps(tmp_path: Path) -> None:
    loop_responses = [
        ModelResponse(
            message=Message.assistant(
                tool_calls=[ToolCall(id=f"c{i}", name="list_files", arguments={})]
            )
        )
        for i in range(5)
    ]
    client = FakeClient(loop_responses)
    agent = Agent(
        client=client,  # type: ignore[arg-type]
        registry=_make_registry(tmp_path),
        max_steps=3,
    )

    result = agent.run("Keep looking forever.")

    assert result.hit_max_steps is True
    assert result.steps == 3
    assert "3 steps" in result.text
    assert len(client.calls) == 3


# Block: Test multi-turn history and reset().
# Confirms a second prompt keeps earlier turns in self.messages.
# Confirms reset() wipes everything except the opening system prompt.
def test_agent_keeps_history_and_resets(tmp_path: Path) -> None:
    client = FakeClient(
        [
            ModelResponse(message=Message.assistant(content="First reply.")),
            ModelResponse(message=Message.assistant(content="Second reply.")),
        ]
    )
    agent = Agent(
        client=client,  # type: ignore[arg-type]
        registry=_make_registry(tmp_path),
    )

    agent.run("First question")
    agent.run("Second question")
    # system + user1 + assistant1 + user2 + assistant2 = 5 messages
    assert len(agent.messages) == 5

    agent.reset()
    assert len(agent.messages) == 1
    assert agent.messages[0].role == "system"


# Block: Test tool call formatting for the terminal.
# Short arguments should print cleanly without truncation.
# Long multiline text should stay on one line and end with "...".
def test_format_tool_call_truncates_long_values() -> None:
    short_call = ToolCall(
        id="c1",
        name="read_file",
        arguments={"path": "README.md"},
    )
    assert format_tool_call(short_call) == "[tool] read_file(path='README.md')"

    long_text = "line1\n" + ("a" * 100)
    long_call = ToolCall(
        id="c2",
        name="write_file",
        arguments={"path": "note.txt", "content": long_text},
    )
    formatted = format_tool_call(long_call, max_value_len=20)
    assert "\n" not in formatted
    assert "..." in formatted
    assert formatted.startswith("[tool] write_file(path='note.txt', content='line1\\n")


# Block: Test CLI single-shot output and config error handling.
# Uses patch to swap out build_agent so no real .env or API call is needed.
# Confirms exit code 0 prints the reply and ConfigError returns exit code 1.
def test_cli_single_shot_and_config_error(capsys: pytest.CaptureFixture[str]) -> None:
    fake_agent = type(
        "StubAgent",
        (),
        {"run": lambda self, prompt: AgentResult(text="Hey from stub!", steps=1)},
    )()

    with patch("wallie_coder.harness.cli.build_agent", return_value=fake_agent):
        exit_code = run_cli(["Say hi"])

    assert exit_code == 0
    assert "Hey from stub!" in capsys.readouterr().out

    with patch(
        "wallie_coder.harness.cli.build_agent",
        side_effect=ConfigError("WALLIE_MODEL is not set"),
    ):
        error_code = run_cli(["Say hi"])

    assert error_code == 1
    assert "Config error:" in capsys.readouterr().out
