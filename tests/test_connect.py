# Block: Test imports and fake response helpers.
# SimpleNamespace lets us build tiny fake objects that look like LiteLLM responses.
# patch swaps out the real network call so every test runs fast and offline.
from types import SimpleNamespace
from unittest.mock import patch

import litellm
import pytest

from wallie_coder.connect import (
    AuthenticationError,
    ConfigError,
    InvalidResponseError,
    Message,
    ModelClient,
    ModelConfig,
    ModelConnectionError,
    RateLimitError,
    ToolCall,
    ToolDefinition,
)


# Block: Helper to build a fake LiteLLM response object.
# Mimics the shape litellm.completion() returns (choices -> message -> content / tool_calls).
# Lets each test choose the exact reply it wants to simulate without calling a real API.
def _make_fake_response(
    content: str | None = "Hello!",
    tool_calls: list[SimpleNamespace] | None = None,
    finish_reason: str = "stop",
    model: str = "gemini/gemini-2.5-flash",
) -> SimpleNamespace:
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], model=model)


# Block: Tests for Message helpers and dictionary formatting.
# Checks that system, user, plain assistant, assistant tool calls, and tool results
# all convert into the exact dict format LiteLLM expects.
def test_message_factories_and_serialization() -> None:
    sys_msg = Message.system("You are a coding assistant.")
    assert sys_msg.to_litellm_dict() == {
        "role": "system",
        "content": "You are a coding assistant.",
    }

    user_msg = Message.user("Hi!")
    assert user_msg.to_litellm_dict() == {
        "role": "user",
        "content": "Hi!",
    }

    # Plain assistant replies must NOT include an empty tool_calls key.
    plain_assistant = Message.assistant("Hello Samuel!")
    assert plain_assistant.to_litellm_dict() == {
        "role": "assistant",
        "content": "Hello Samuel!",
    }
    assert "tool_calls" not in plain_assistant.to_litellm_dict()

    tc = ToolCall(id="call_1", name="read_file", arguments={"path": "README.md"})
    assistant_with_tools = Message.assistant(content=None, tool_calls=[tc])
    assert assistant_with_tools.to_litellm_dict() == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": '{"path": "README.md"}',
                },
            }
        ],
    }

    tool_msg = Message.tool_result("call_1", "file contents", name="read_file")
    assert tool_msg.to_litellm_dict() == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "file contents",
        "name": "read_file",
    }


# Block: Test for ToolDefinition schema conversion.
# Confirms our simple ToolDefinition converts cleanly to the OpenAI/LiteLLM shape.
# LiteLLM then translates this same shape for Gemini and other providers.
def test_tool_definition_to_openai_schema() -> None:
    tool = ToolDefinition(
        name="read_file",
        description="Read a file from disk.",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    )

    assert tool.to_openai_schema() == {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from disk.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }


# Block: Tests for loading ModelConfig from environment variables.
# monkeypatch sets temporary env vars for one test and automatically cleans them up.
# load_dotenv_file=False ensures a real .env file never interferes with test results.
def test_config_from_env_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WALLIE_MODEL", "gemini/gemini-2.5-flash")
    monkeypatch.setenv("WALLIE_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("WALLIE_API_KEY", "test-key")
    monkeypatch.setenv("WALLIE_TEMPERATURE", "0.3")
    monkeypatch.setenv("WALLIE_MAX_TOKENS", "512")

    config = ModelConfig.from_env(load_dotenv_file=False)

    assert config.model == "gemini/gemini-2.5-flash"
    assert config.base_url == "http://localhost:8000/v1"
    assert config.api_key == "test-key"
    assert config.temperature == 0.3
    assert config.max_tokens == 512
    assert config.timeout == 60.0


# Block: Tests for invalid environment configs.
# Missing WALLIE_MODEL or putting text in WALLIE_TEMPERATURE should raise ConfigError.
# Failing early keeps bad settings from causing confusing API errors later.
def test_config_from_env_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WALLIE_MODEL", raising=False)
    with pytest.raises(ConfigError, match="WALLIE_MODEL"):
        ModelConfig.from_env(load_dotenv_file=False)

    monkeypatch.setenv("WALLIE_MODEL", "openai/gpt-4o-mini")
    monkeypatch.setenv("WALLIE_TEMPERATURE", "not-a-number")
    with pytest.raises(ConfigError, match="WALLIE_TEMPERATURE"):
        ModelConfig.from_env(load_dotenv_file=False)


# Block: Test for a plain text chat call.
# Confirms ModelClient maps base_url -> api_base, skips unset optional settings,
# and returns a clean ModelResponse with text and has_tool_calls == False.
def test_client_chat_plain_text() -> None:
    config = ModelConfig(
        model="openai/my-local-model",
        api_key="local-key",
        base_url="http://localhost:8000/v1",
    )
    client = ModelClient(config)
    fake_response = _make_fake_response(
        content="Hey there!",
        model="openai/my-local-model",
    )

    with patch(
        "wallie_coder.connect.client.litellm.completion",
        return_value=fake_response,
    ) as mock_completion:
        response = client.chat([Message.user("Say hi.")])

    mock_completion.assert_called_once_with(
        model="openai/my-local-model",
        messages=[{"role": "user", "content": "Say hi."}],
        timeout=60.0,
        api_key="local-key",
        api_base="http://localhost:8000/v1",
    )
    assert response.text == "Hey there!"
    assert response.has_tool_calls is False
    assert response.message.role == "assistant"
    assert response.finish_reason == "stop"
    assert response.model == "openai/my-local-model"


# Block: Test for tool calling and JSON argument parsing.
# Checks that tool schemas are sent to LiteLLM, JSON strings are parsed into dicts,
# and a missing tool call ID falls back to "call_0".
def test_client_chat_tool_calling_and_fallback_id() -> None:
    config = ModelConfig(model="gemini/gemini-2.5-flash")
    client = ModelClient(config)
    tool = ToolDefinition(
        name="read_file",
        description="Read a file.",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
    )

    fake_tool_calls = [
        SimpleNamespace(
            id=None,
            function=SimpleNamespace(
                name="read_file",
                arguments='{"path": "README.md"}',
            ),
        )
    ]
    fake_response = _make_fake_response(
        content=None,
        tool_calls=fake_tool_calls,
        finish_reason="tool_calls",
    )

    with patch(
        "wallie_coder.connect.client.litellm.completion",
        return_value=fake_response,
    ) as mock_completion:
        response = client.chat([Message.user("Read README.md")], tools=[tool])

    sent_kwargs = mock_completion.call_args.kwargs
    assert sent_kwargs["tools"] == [tool.to_openai_schema()]
    assert response.has_tool_calls is True
    assert response.text == ""
    assert response.tool_calls == [
        ToolCall(id="call_0", name="read_file", arguments={"path": "README.md"})
    ]


# Block: Tests for broken model responses.
# Invalid JSON in tool arguments and empty choices lists must raise InvalidResponseError.
# Protects your future harness from crashing on unexpected model output.
def test_client_invalid_responses() -> None:
    client = ModelClient(ModelConfig(model="gemini/gemini-2.5-flash"))

    bad_json_call = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name="read_file", arguments="{bad json"),
    )
    with patch(
        "wallie_coder.connect.client.litellm.completion",
        return_value=_make_fake_response(content=None, tool_calls=[bad_json_call]),
    ):
        with pytest.raises(InvalidResponseError, match="invalid JSON"):
            client.chat([Message.user("Read file")])

    empty_response = SimpleNamespace(choices=[], model="gemini/gemini-2.5-flash")
    with patch(
        "wallie_coder.connect.client.litellm.completion",
        return_value=empty_response,
    ):
        with pytest.raises(InvalidResponseError, match="no choices"):
            client.chat([Message.user("Hello")])


# Block: Tests for translating LiteLLM exceptions into connect errors.
# Ensures AuthenticationError, RateLimitError, and APIConnectionError all map
# to our own custom exceptions so the harness never imports litellm directly.
@pytest.mark.parametrize(
    ("litellm_error", "expected_error"),
    [
        (
            litellm.AuthenticationError("bad key", "openai", "gpt-4o-mini"),
            AuthenticationError,
        ),
        (
            litellm.RateLimitError("slow down", "openai", "gpt-4o-mini"),
            RateLimitError,
        ),
        (
            litellm.APIConnectionError("offline", "openai", "gpt-4o-mini"),
            ModelConnectionError,
        ),
    ],
)
def test_client_error_translation(
    litellm_error: Exception,
    expected_error: type[Exception],
) -> None:
    client = ModelClient(ModelConfig(model="openai/gpt-4o-mini"))

    with patch(
        "wallie_coder.connect.client.litellm.completion",
        side_effect=litellm_error,
    ):
        with pytest.raises(expected_error):
            client.chat([Message.user("Hello")])
