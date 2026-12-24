# Block: Imports from connect/ and tools/base.py.
# ToolCall and Message let the registry plug directly into your future agent loop.
# ToolDefinition lets it hand all tool schemas straight to ModelClient.chat().
from wallie_coder.connect import Message, ToolCall, ToolDefinition
from wallie_coder.tools.base import Tool, ToolError


# Block: ToolRegistry class — a phonebook of all tools your harness can run.
# Stores each Tool under its name so we can list them for the model and run them by name.
# Keeps tool lookup and error catching in one tiny, easy-to-follow place.
class ToolRegistry:
    # Block: Start with an empty dict of tools.
    # Keys are tool names like "read_file"; values are Tool objects.
    # Keeping it private (_tools) encourages callers to use register() for duplicate checks.
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    # Block: Add one tool to the registry.
    # Refuses duplicate names so one tool never silently overwrites another.
    # Raises ToolError with a clear message if the name is already taken.
    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ToolError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    # Block: Add a list of tools at once.
    # Handy shortcut for passing the result of create_file_tools(workspace_root).
    # Still runs duplicate checks because it calls register() for each tool.
    def register_many(self, tools: list[Tool]) -> None:
        for tool in tools:
            self.register(tool)

    # Block: Look up one tool by name.
    # Returns the matching Tool object if it exists.
    # Raises ToolError if the model asks for a tool name we don't have.
    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise ToolError(f"Unknown tool: '{name}'.")
        return self._tools[name]

    # Block: List all registered tool names.
    # Useful for logging, debugging, or checking what tools your harness currently has.
    # Returns a plain list in the order the tools were registered.
    def names(self) -> list[str]:
        return list(self._tools.keys())

    # Block: Export all tools as ToolDefinition objects for ModelClient.chat().
    # Strips out the Python handlers and keeps only the descriptions and JSON schemas.
    # Your future harness loop can pass registry.definitions() straight to the model.
    def definitions(self) -> list[ToolDefinition]:
        return [tool.to_definition() for tool in self._tools.values()]

    # Block: Run a ToolCall from the model and wrap the result as a tool Message.
    # Catches ToolError and TypeError (bad arguments) and returns them as readable "Error: ..." text.
    # That lets the model see its mistake and try again instead of crashing your whole harness.
    def execute(self, tool_call: ToolCall) -> Message:
        try:
            tool = self.get(tool_call.name)
            output = tool.run(tool_call.arguments)
        except (ToolError, TypeError) as err:
            output = f"Error: {err}"

        return Message.tool_result(
            tool_call_id=tool_call.id,
            content=output,
            name=tool_call.name,
        )
