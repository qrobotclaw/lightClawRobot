"""设备端MCP客户端支持模块"""

import json
import asyncio
import re
from utils.logger import setup_logging
from utils.auth import AuthToken

TAG = __name__
logger = setup_logging()


def sanitize_tool_name(name: str) -> str:
    """Sanitize tool names for OpenAI compatibility.

    Replaces any character that is not alphanumeric, underscore, hyphen,
    or a CJK character with an underscore. Mirrors the original utility.
    e.g. self.camera.take_photo → self_camera_take_photo
    """
    return re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff]", "_", name)


class MCPClient:
    """设备端MCP客户端，用于管理MCP状态和工具"""

    def __init__(self):
        self.tools = {}          # sanitized_name → tool_data
        self.name_mapping = {}   # sanitized_name → original_name
        self.ready = False
        self.call_results = {}   # id → asyncio.Future
        self.next_id = 1
        self.lock = asyncio.Lock()
        self._cached_available_tools = None  # Cache for get_available_tools

    def has_tool(self, name: str) -> bool:
        return name in self.tools

    def get_available_tools(self) -> list:
        """Return all registered tools in OpenAI function-call format."""
        if self._cached_available_tools is not None:
            return self._cached_available_tools

        result = []
        for tool_name, tool_data in self.tools.items():
            function_def = {
                "name": tool_name,
                "description": tool_data["description"],
                "parameters": {
                    "type": tool_data["inputSchema"].get("type", "object"),
                    "properties": tool_data["inputSchema"].get("properties", {}),
                    "required": tool_data["inputSchema"].get("required", []),
                },
            }
            result.append({"type": "function", "function": function_def})

        self._cached_available_tools = result
        return result

    async def is_ready(self) -> bool:
        async with self.lock:
            return self.ready

    async def set_ready(self, status: bool):
        async with self.lock:
            self.ready = status

    async def add_tool(self, tool_data: dict):
        async with self.lock:
            sanitized_name = sanitize_tool_name(tool_data["name"])
            self.tools[sanitized_name] = tool_data
            self.name_mapping[sanitized_name] = tool_data["name"]
            self._cached_available_tools = None  # Invalidate cache

    async def get_next_id(self) -> int:
        async with self.lock:
            current_id = self.next_id
            self.next_id += 1
            return current_id

    async def register_call_result_future(self, id: int, future: asyncio.Future):
        async with self.lock:
            self.call_results[id] = future

    async def resolve_call_result(self, id: int, result):
        async with self.lock:
            if id in self.call_results:
                future = self.call_results.pop(id)
                if not future.done():
                    future.set_result(result)

    async def reject_call_result(self, id: int, exception: Exception):
        async with self.lock:
            if id in self.call_results:
                future = self.call_results.pop(id)
                if not future.done():
                    future.set_exception(exception)

    async def cleanup_call_result(self, id: int):
        async with self.lock:
            if id in self.call_results:
                self.call_results.pop(id)


# ---------------------------------------------------------------------------
# Low-level message senders
# ---------------------------------------------------------------------------

async def send_mcp_message(websocket, payload: dict):
    """Send a raw MCP envelope: {"type": "mcp", "payload": payload}."""
    message = json.dumps({"type": "mcp", "payload": payload})
    try:
        await websocket.send(message)
        logger.bind(tag=TAG).debug(f"成功发送MCP消息: {message[:120]}")
    except Exception as e:
        logger.bind(tag=TAG).error(f"发送MCP消息失败: {e}")


async def send_mcp_initialize(websocket, config: dict):
    """Send MCP initialize request (id=1).

    Embeds vision URL and per-device auth token into the capabilities.
    ``config`` must expose server.vision_explain and server.auth_key.
    The device-id header is not available here, so the token is generated
    with an empty device_id — the device will supply its own identity on
    the wire.
    """
    vision_url = config.get("server", {}).get("vision_explain", "")
    auth_key = config.get("server", {}).get("auth_key", "")

    token = ""
    if auth_key:
        try:
            auth = AuthToken(auth_key)
            token = auth.generate_token("")  # device_id not known at init time
        except Exception as e:
            logger.bind(tag=TAG).warning(f"生成MCP初始化token失败: {e}")

    payload = {
        "jsonrpc": "2.0",
        "id": 1,  # mcpInitializeID
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "roots": {"listChanged": True},
                "sampling": {},
                "vision": {
                    "url": vision_url,
                    "token": token,
                },
            },
            "clientInfo": {
                "name": "OpenClawClient",
                "version": "1.0.0",
            },
        },
    }
    logger.bind(tag=TAG).debug("发送MCP初始化消息")
    await send_mcp_message(websocket, payload)


async def send_mcp_tools_list(websocket):
    """Send tools/list request (id=2)."""
    payload = {
        "jsonrpc": "2.0",
        "id": 2,  # mcpToolsListID
        "method": "tools/list",
    }
    logger.bind(tag=TAG).debug("发送MCP工具列表请求")
    await send_mcp_message(websocket, payload)


async def send_mcp_tools_list_continue(websocket, cursor: str):
    """Send paginated tools/list continuation request (id=2, with cursor)."""
    payload = {
        "jsonrpc": "2.0",
        "id": 2,  # mcpToolsListID (same ID for continuation)
        "method": "tools/list",
        "params": {"cursor": cursor},
    }
    logger.bind(tag=TAG).info(f"发送带cursor的MCP工具列表请求: {cursor}")
    await send_mcp_message(websocket, payload)


# ---------------------------------------------------------------------------
# High-level message handler
# ---------------------------------------------------------------------------

async def handle_mcp_message(websocket, mcp_client: MCPClient, payload: dict):
    """Route inbound MCP messages from the device.

    id=1  → initialize response: wait 1 s then request tools list
    id=2  → tools/list response: register tools, handle pagination
    other → resolve pending call_result futures
    error → reject pending futures
    """
    logger.bind(tag=TAG).debug(f"处理MCP消息: {str(payload)[:120]}")

    if not isinstance(payload, dict):
        logger.bind(tag=TAG).error("MCP消息格式错误（非字典）")
        return

    if "result" in payload:
        result = payload["result"]
        msg_id = int(payload.get("id", 0))

        # Pending tool-call response — resolve the future first.
        if msg_id in mcp_client.call_results:
            logger.bind(tag=TAG).debug(
                f"收到工具调用响应，ID: {msg_id}, 结果: {result}"
            )
            await mcp_client.resolve_call_result(msg_id, result)
            return

        if msg_id == 1:  # mcpInitializeID
            logger.bind(tag=TAG).debug("收到MCP初始化响应")
            server_info = result.get("serverInfo") if isinstance(result, dict) else None
            if isinstance(server_info, dict):
                name = server_info.get("name")
                version = server_info.get("version")
                logger.bind(tag=TAG).debug(
                    f"客户端MCP服务器信息: name={name}, version={version}"
                )
            await asyncio.sleep(1)
            logger.bind(tag=TAG).debug("初始化完成，开始请求MCP工具列表")
            await send_mcp_tools_list(websocket)
            return

        elif msg_id == 2:  # mcpToolsListID
            logger.bind(tag=TAG).debug("收到MCP工具列表响应")
            if not (isinstance(result, dict) and "tools" in result):
                logger.bind(tag=TAG).error("工具列表响应格式错误")
                return

            tools_data = result["tools"]
            if not isinstance(tools_data, list):
                logger.bind(tag=TAG).error("工具列表字段格式错误")
                return

            logger.bind(tag=TAG).info(
                f"客户端设备支持的工具数量（本批）: {len(tools_data)}"
            )

            for i, tool in enumerate(tools_data):
                if not isinstance(tool, dict):
                    continue

                name = tool.get("name", "")
                description = tool.get("description", "")
                input_schema = {"type": "object", "properties": {}, "required": []}

                if "inputSchema" in tool and isinstance(tool["inputSchema"], dict):
                    schema = tool["inputSchema"]
                    input_schema["type"] = schema.get("type", "object")
                    input_schema["properties"] = schema.get("properties", {})
                    input_schema["required"] = [
                        s for s in schema.get("required", []) if isinstance(s, str)
                    ]

                new_tool = {
                    "name": name,
                    "description": description,
                    "inputSchema": input_schema,
                }
                await mcp_client.add_tool(new_tool)
                logger.bind(tag=TAG).debug(f"客户端工具 #{i + 1}: {name}")

            # Replace original tool names in descriptions with sanitized names.
            for tool_data in mcp_client.tools.values():
                if "description" in tool_data:
                    description = tool_data["description"]
                    for sanitized_name, original_name in mcp_client.name_mapping.items():
                        description = description.replace(original_name, sanitized_name)
                    tool_data["description"] = description

            next_cursor = result.get("nextCursor", "")
            if next_cursor:
                logger.bind(tag=TAG).debug(f"有更多工具，nextCursor: {next_cursor}")
                await send_mcp_tools_list_continue(websocket, next_cursor)
            else:
                await mcp_client.set_ready(True)
                logger.bind(tag=TAG).info("所有工具已获取，MCP客户端准备就绪")
            return

    elif "method" in payload:
        method = payload["method"]
        logger.bind(tag=TAG).info(f"收到MCP客户端请求: {method}")

    elif "error" in payload:
        error_data = payload["error"]
        error_msg = error_data.get("message", "未知错误") if isinstance(error_data, dict) else str(error_data)
        logger.bind(tag=TAG).error(f"收到MCP错误响应: {error_msg}")

        msg_id = int(payload.get("id", 0))
        if msg_id in mcp_client.call_results:
            await mcp_client.reject_call_result(
                msg_id, Exception(f"MCP错误: {error_msg}")
            )


# ---------------------------------------------------------------------------
# Tool invocation
# ---------------------------------------------------------------------------

async def call_mcp_tool(
    websocket,
    mcp_client: MCPClient,
    tool_name: str,
    args: str = "{}",
    timeout: int = 30,
) -> str:
    """Call a device MCP tool by sanitized name and wait for the result.

    Returns a string:
    - For image results: JSON with ``{"__type": "image", "mime_type": ..., "data": ...}``
    - For text results:  the raw text string
    - Otherwise:         str(raw_result)

    Raises:
        RuntimeError: if MCP client is not ready
        ValueError:   if tool does not exist or args cannot be parsed
        TimeoutError: if device does not respond within ``timeout`` seconds
    """
    if not await mcp_client.is_ready():
        raise RuntimeError("MCP客户端尚未准备就绪")

    if not mcp_client.has_tool(tool_name):
        raise ValueError(f"工具 {tool_name} 不存在")

    tool_call_id = await mcp_client.get_next_id()
    result_future: asyncio.Future = asyncio.get_running_loop().create_future()
    await mcp_client.register_call_result_future(tool_call_id, result_future)

    # --- Parse arguments ---
    try:
        if isinstance(args, str):
            if not args.strip():
                arguments = {}
            else:
                try:
                    arguments = json.loads(args)
                except json.JSONDecodeError:
                    # Try merging multiple JSON objects in one string
                    try:
                        json_objects = re.findall(r"\{[^{}]*\}", args)
                        if len(json_objects) > 1:
                            merged_dict: dict = {}
                            for json_str in json_objects:
                                try:
                                    obj = json.loads(json_str)
                                    if isinstance(obj, dict):
                                        merged_dict.update(obj)
                                except json.JSONDecodeError:
                                    continue
                            if merged_dict:
                                arguments = merged_dict
                            else:
                                raise ValueError(f"无法解析任何有效的JSON对象: {args}")
                        else:
                            raise ValueError(f"参数JSON解析失败: {args}")
                    except Exception as e:
                        logger.bind(tag=TAG).error(
                            f"参数JSON解析失败: {str(e)}, 原始参数: {args}"
                        )
                        raise ValueError(f"参数JSON解析失败: {str(e)}")
        elif isinstance(args, dict):
            arguments = args
        else:
            raise ValueError(
                f"参数类型错误，期望字符串或字典，实际类型: {type(args)}"
            )

        if not isinstance(arguments, dict):
            raise ValueError(
                f"参数必须是字典类型，实际类型: {type(arguments)}"
            )

    except Exception as e:
        await mcp_client.cleanup_call_result(tool_call_id)
        if not isinstance(e, ValueError):
            raise ValueError(f"参数处理失败: {str(e)}")
        raise

    actual_name = mcp_client.name_mapping.get(tool_name, tool_name)
    payload = {
        "jsonrpc": "2.0",
        "id": tool_call_id,
        "method": "tools/call",
        "params": {"name": actual_name, "arguments": arguments},
    }

    logger.bind(tag=TAG).info(
        f"发送客户端mcp工具调用请求: {actual_name}，参数: {args}"
    )
    await send_mcp_message(websocket, payload)

    try:
        raw_result = await asyncio.wait_for(result_future, timeout=timeout)
        logger.bind(tag=TAG).info(
            f"客户端mcp工具调用 {actual_name} 成功，原始结果: {raw_result}"
        )

        if isinstance(raw_result, dict):
            if raw_result.get("isError") is True:
                error_msg = raw_result.get(
                    "error", "工具调用返回错误，但未提供具体错误信息"
                )
                raise RuntimeError(f"工具调用错误: {error_msg}")

            content = raw_result.get("content")
            if isinstance(content, list) and len(content) > 0:
                first_item = content[0]
                if isinstance(first_item, dict):
                    # Handle image content (e.g. camera snapshot)
                    if first_item.get("type") == "image":
                        try:
                            image_json_str = first_item.get("image", "")
                            if isinstance(image_json_str, str):
                                image_info = json.loads(image_json_str)
                            else:
                                image_info = image_json_str
                            return json.dumps({
                                "__type": "image",
                                "mime_type": image_info.get("mimeType", "image/jpeg"),
                                "data": image_info.get("data", ""),
                            })
                        except (json.JSONDecodeError, TypeError) as e:
                            logger.bind(tag=TAG).error(f"解析图片内容失败: {e}")
                            return str(raw_result)
                    # Handle text content
                    elif "text" in first_item:
                        return first_item["text"]

        return str(raw_result)

    except asyncio.TimeoutError:
        await mcp_client.cleanup_call_result(tool_call_id)
        raise TimeoutError("工具调用请求超时")
    except Exception as e:
        await mcp_client.cleanup_call_result(tool_call_id)
        raise
