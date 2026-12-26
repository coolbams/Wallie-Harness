# Block: Standard library imports.
# dataclasses gives us clean containers for data without boilerplate __init__ methods.
# json turns Python dicts into JSON strings (and back) for tool calling.
from dataclasses import dataclass, field
import json
from typing import Any, Literal


# Block: ToolDefinition data container.
# Describes one tool your harness can run so the model knows when and how to call it.
# parameters holds a JSON Schema dict describing the inputs the tool expects.
@dataclass
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]

    # Block: Convert a tool definition to OpenAI/LiteLLM format.
    # LiteLLM expects this exact nested dict shape for every tool you pass in.
    # Under the hood LiteLLM automatically adapts it for Gemini and other providers.
    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# Block: ToolCall data container.
# Represents one request from the model asking your harness to run a tool.
# arguments is already parsed into a plain Python dict so your code can use it directly.
@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    # Block: Convert a tool call back into OpenAI/LiteLLM format.
    # When we send chat history back to the model, arguments must be a JSON string again.
    # This keeps replaying past assistant tool requests simple and consistent.
    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments),
            },
        }


# Block: Message data container.
# Holds one turn in a conversation (system instructions, user prompt, model reply, or tool output).
# Keeping one shared shape means every part of Wallie-coder speaks the same language.
@dataclass
class Message:
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    # Block: Helper for creating a system message.
    # System messages give the model overall instructions or personality rules.
    # Calling Message.system("...") reads cleaner than passing role="system" every time.
    @classmethod
    def system(cls, content: str) -> "Message":
        return cls(role="system", content=content)

    # Block: Helper for creating a user message.
    # User messages represent what the human typed or asked the harness to do.
    # Keeps your future harness code short and easy to scan.
    @classmethod
    def user(cls, content: str) -> "Message":
        return cls(role="user", content=content)

    # Block: Helper for creating an assistant message.
    # Assistant messages hold the model's reply text, any requested tool calls, or both.
    # Defaults tool_calls to an empty list when none are passed in.
    @classmethod
    def assistant(
        cls,
        content: str | None = None,
        tool_calls: list[ToolCall] | None = None,
    ) -> "Message":
        return cls(role="assistant", content=content, tool_calls=tool_calls or [])

    # Block: Helper for creating a tool result message.
    # After your harness runs a tool, it wraps the output with the matching tool_call_id.
    # That ID lets the model know which specific tool request this answer belongs to.
    @classmethod
    def tool_result(
        cls,
        tool_call_id: str,
        content: str,
        name: str | None = None,
    ) -> "Message":
        return cls(
            role="tool",
            content=content,
            tool_call_id=tool_call_id,
            name=name,
        )

    # Block: Convert a Message into the dict format LiteLLM expects.
    # Handles the three shapes APIs care about: tool results, assistant tool calls, and plain text.
    # We skip the "tool_calls" key when empty because some providers reject empty lists.
    def to_litellm_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": self.role}

        if self.role == "tool":
            payload["tool_call_id"] = self.tool_call_id
            payload["content"] = self.content or ""
            if self.name is not None:
                payload["name"] = self.name
            return payload

        if self.role == "assistant" and self.tool_calls:
            payload["content"] = self.content
            payload["tool_calls"] = [tc.to_openai_dict() for tc in self.tool_calls]
            return payload

        payload["content"] = self.content or ""
        return payload


# Block: ModelResponse data container.
# Wraps the model's reply along with extra info like why it stopped and which model answered.
# Storing message directly as a Message lets your agent loop simply append response.message.
@dataclass
class ModelResponse:
    message: Message
    finish_reason: str | None = None
    model: str = ""

    # Block: Convenience property for the reply text.
    # Returns an empty string instead of None when the model only sent tool calls.
    # Saves callers from writing "response.message.content or ''" everywhere.
    @property
    def text(self) -> str:
        return self.message.content or ""

    # Block: Convenience property for tool calls.
    # Shortcuts straight to the list of ToolCall objects inside the message.
    # Makes checking and looping over requested tools clean and readable.
    @property
    def tool_calls(self) -> list[ToolCall]:
        return self.message.tool_calls

    # Block: Convenience check for whether tools were requested.
    # Your future agent loop can simply write "if response.has_tool_calls:" to decide what to do next.
    # Returns True if at least one tool call is present, otherwise False.
    @property
    def has_tool_calls(self) -> bool:
        return bool(self.message.tool_calls)
