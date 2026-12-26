# Block: Standard library and connect imports.
# Path handles file paths safely across operating systems instead of gluing strings together.
# ToolDefinition lets each tool advertise itself to the model in connect/'s shared format.
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wallie_coder.connect import ToolDefinition


# Block: Tool error class.
# Raised when a tool hits an expected problem (missing file, blocked path, bad edit).
# Keeping these separate lets the registry turn them into readable error text for the model.
class ToolError(Exception):
    """Raised when a tool cannot safely complete its requested action."""


# Block: Safe path guard helper.
# Turns a user/model path into a full real path and checks it stays inside workspace_root.
# Blocks tricks like "../secret.txt", "/etc/passwd", or shortcuts pointing outside the project.
def resolve_safe_path(workspace_root: str | Path, user_path: str) -> Path:
    if not user_path.strip():
        raise ToolError("Path cannot be empty.")

    root = Path(workspace_root).resolve()
    target = (root / user_path).resolve()

    if not target.is_relative_to(root):
        raise ToolError(f"Access denied: '{user_path}' is outside the workspace.")

    return target


# Block: Tool data container.
# Bundles what the model needs to see (name, description, parameters) with the Python handler.
# One object keeps the tool's instructions and its actual code from drifting out of sync.
@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., str]

    # Block: Convert this Tool into a ToolDefinition for connect/.
    # Strips away the Python function so only the JSON-friendly description goes to the API.
    # ModelClient.chat() then forwards these definitions straight to the model.
    def to_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=self.parameters,
        )

    # Block: Run the tool's Python function with keyword arguments.
    # Takes the parsed arguments dict from ToolCall and unpacks it with **arguments.
    # Returns a plain string because models can only read text back as tool results.
    def run(self, arguments: dict[str, Any]) -> str:
        return self.handler(**arguments)
