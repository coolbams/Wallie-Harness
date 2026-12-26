# Block: Imports for the core agent loop.
# Callable types the optional callback that notifies the terminal when a tool runs.
# Reuses our connect/ types and tools/ registry so this file stays tiny and clean.
from collections.abc import Callable
from dataclasses import dataclass

from wallie_coder.connect import Message, ModelClient, ToolCall
from wallie_coder.harness.prompts import DEFAULT_SYSTEM_PROMPT
from wallie_coder.tools import ToolRegistry


# Block: AgentResult data container.
# Bundles the model's final text answer, how many steps it took, and if it hit the limit.
# Returning a neat object makes both the terminal CLI and tests easy to read.
@dataclass
class AgentResult:
    text: str
    steps: int
    hit_max_steps: bool = False


# Block: Agent class — the brain that runs the think -> tool -> think loop.
# Holds the conversation history so multi-turn chats remember earlier messages and tool outputs.
# Keeps calling the model until it gives a plain text reply or hits max_steps.
class Agent:
    # Block: Set up the agent with its model client, tool registry, and safety limit.
    # Validates max_steps so a typo like 0 or -1 fails right away instead of skipping the loop.
    # Starts message history with the system prompt so the model always knows its job.
    def __init__(
        self,
        client: ModelClient,
        registry: ToolRegistry,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_steps: int = 15,
        on_tool_call: Callable[[ToolCall], None] | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")

        self.client = client
        self.registry = registry
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.on_tool_call = on_tool_call
        self.messages: list[Message] = [Message.system(system_prompt)]

    # Block: Wipe the conversation back to a fresh start.
    # Keeps the system prompt at index 0 so the agent still follows its rules.
    # Used by the /clear command inside interactive chat.
    def reset(self) -> None:
        self.messages = [Message.system(self.system_prompt)]

    # Block: Run one user prompt through the agent loop.
    # Sends history + tool schemas to the model, runs any requested tools, and repeats.
    # Stops cleanly when the model replies without tool calls or reaches max_steps.
    def run(self, user_prompt: str) -> AgentResult:
        self.messages.append(Message.user(user_prompt))
        tool_defs = self.registry.definitions()

        for step in range(1, self.max_steps + 1):
            response = self.client.chat(self.messages, tools=tool_defs or None)
            self.messages.append(response.message)

            if not response.has_tool_calls:
                return AgentResult(
                    text=response.text,
                    steps=step,
                    hit_max_steps=False,
                )

            for tool_call in response.tool_calls:
                if self.on_tool_call is not None:
                    self.on_tool_call(tool_call)
                result_msg = self.registry.execute(tool_call)
                self.messages.append(result_msg)

        return AgentResult(
            text=f"Stopped after reaching the safety limit of {self.max_steps} steps.",
            steps=self.max_steps,
            hit_max_steps=True,
        )
