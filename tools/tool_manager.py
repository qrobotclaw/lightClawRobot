"""Tool manager: routes LLM function-calls to built-in plugins or device MCP tools."""

import json
from enum import Enum

from tools.mcp_client import call_mcp_tool
from utils.logger import setup_logging

TAG = __name__
logger = setup_logging()


class Action(Enum):
    RESPONSE = "response"   # Speak this text directly to the user
    REQLLM = "reqllm"       # Feed tool result back to LLM for further processing
    NOTFOUND = "notfound"   # No tool matched the name
    ERROR = "error"         # Tool execution failed


class ActionResponse:
    def __init__(self, action: Action, result: str = "", response: str = ""):
        self.action = action
        self.result = result
        self.response = response


class ToolManager:
    def __init__(self):
        self.mcp_client = None   # Set when device connects
        self.plugins = {}        # name → (handler_func, function_def)

    def register_plugin(
        self,
        name: str,
        description: str,
        handler_func,
        parameters: dict = None,
    ):
        """Register a built-in async plugin handler.

        Args:
            name:         Tool name (must be unique).
            description:  Human-readable description shown to the LLM.
            handler_func: Async callable ``(conn, arguments_str) → ActionResponse``.
            parameters:   JSON Schema object for the tool parameters.
                          Defaults to an empty object schema.
        """
        func_def = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters or {"type": "object", "properties": {}},
            },
        }
        self.plugins[name] = (handler_func, func_def)
        logger.bind(tag=TAG).debug(f"注册插件: {name}")

    def set_mcp_client(self, mcp_client):
        """Attach the MCPClient once a device has connected and negotiated tools."""
        self.mcp_client = mcp_client

    def get_functions(self) -> list:
        """Return all tool definitions (plugins + MCP tools) in OpenAI function format."""
        functions = []
        # Built-in plugins first
        for name, (handler, func_def) in self.plugins.items():
            functions.append(func_def)
        # Device MCP tools (only when client is ready)
        if self.mcp_client and self.mcp_client.ready:
            functions.extend(self.mcp_client.get_available_tools())
        return functions

    async def execute_tool(self, conn, tool_name: str, arguments_str: str) -> ActionResponse:
        """Execute a tool by name, routing to a plugin or device MCP.

        Args:
            conn:           Active connection object (carries .websocket, config, etc.)
            tool_name:      Sanitized tool name as returned by the LLM.
            arguments_str:  JSON-encoded argument string from the LLM.

        Returns:
            ActionResponse describing what to do next.
        """
        # 1. Built-in plugins have priority
        if tool_name in self.plugins:
            handler, _ = self.plugins[tool_name]
            try:
                return await handler(conn, arguments_str)
            except Exception as e:
                logger.bind(tag=TAG).error(f"插件 {tool_name} 执行异常: {e}")
                return ActionResponse(Action.ERROR, str(e))

        # 2. Device MCP tools
        if self.mcp_client and self.mcp_client.has_tool(tool_name):
            try:
                result = await call_mcp_tool(
                    conn.websocket, self.mcp_client, tool_name, arguments_str
                )
                return ActionResponse(Action.REQLLM, result)
            except Exception as e:
                logger.bind(tag=TAG).error(f"MCP工具 {tool_name} 调用异常: {e}")
                return ActionResponse(Action.ERROR, str(e))

        logger.bind(tag=TAG).warning(f"未找到工具: {tool_name}")
        return ActionResponse(Action.NOTFOUND, f"工具 {tool_name} 不存在")
