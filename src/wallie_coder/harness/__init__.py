# Block: Public exports for wallie_coder.harness.
# Re-exports the agent loop, prompt, and CLI helpers from one clean import path.
# Example: "from wallie_coder.harness import Agent, build_agent, run_cli".
from wallie_coder.harness.agent import Agent, AgentResult
from wallie_coder.harness.cli import build_agent, format_tool_call, run_cli
from wallie_coder.harness.prompts import DEFAULT_SYSTEM_PROMPT

# Block: Explicit list of public names for this package.
# Tells Python and code editors which items are meant to be imported from outside.
# Keeps internal helpers like _print_tool_call cleanly tucked away.
__all__ = [
    "Agent",
    "AgentResult",
    "DEFAULT_SYSTEM_PROMPT",
    "build_agent",
    "format_tool_call",
    "run_cli",
]
