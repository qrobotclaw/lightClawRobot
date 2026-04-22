import json
import time
import httpx
import openai

from utils.logger import setup_logging

TAG = "llm.openclaw"
logger = setup_logging()


class ToolCallDelta:
    """将 Responses API 的 function_call 事件适配为 OpenAI tool_call delta 格式。

    connection.py 的 _merge_tool_calls() 期望 tool_call 对象具有:
        .index, .id, .function.name, .function.arguments
    """

    def __init__(self, index, call_id, name, arguments):
        self.index = index
        self.id = call_id
        self.function = type("Function", (), {"name": name, "arguments": arguments})()


class OpenClawLLM:
    def __init__(self, config):
        self.base_url = config.get("base_url", "").rstrip("/")
        self.api_key = config.get("api_key")
        self.agent_id = config.get("agent_id", "main")
        # 避免双重前缀：如果 agent_id 已经包含 "openclaw:" 则直接使用
        if self.agent_id.startswith("openclaw:") or self.agent_id.startswith("agent:"):
            self.model_name = self.agent_id
        else:
            self.model_name = f"openclaw:{self.agent_id}"
        timeout = config.get("timeout", 300)
        self.timeout = int(timeout) if timeout else 300

        self.client = openai.OpenAI(
            api_key=self.api_key,
            base_url=f"{self.base_url}/v1",
            timeout=httpx.Timeout(self.timeout),
        )

    def _try_parse_image(self, content):
        """尝试从工具调用结果中解析图片数据。

        Returns:
            包含 mime_type 和 data 的字典，或 None
        """
        try:
            data = json.loads(content)
            if isinstance(data, dict) and data.get("__type") == "image":
                return data
        except (json.JSONDecodeError, TypeError):
            pass
        return None

    def _convert_dialogue(self, dialogue):
        """将 messages 格式的 dialogue 转换为 Responses API 的 instructions + input。

        由于 OpenClaw 通过 user 参数维持 session 历史，这里只发送当前轮的消息，
        避免与 OpenClaw 端的历史重复，减少 token 消耗和延迟。

        Returns:
            (instructions, input_items) 元组
        """
        system_parts = []
        input_items = []

        # 提取 system prompt → instructions
        for msg in dialogue:
            if msg.get("role") == "system" and msg.get("content"):
                system_parts.append(msg["content"])

        # 只取最新一轮：从末尾向前找，取最后一条 user message 及其后的所有消息
        # （包括 tool_call_reminder 等紧跟在 user 后面的消息）
        last_user_idx = -1
        for i in range(len(dialogue) - 1, -1, -1):
            if dialogue[i].get("role") == "user":
                last_user_idx = i
                break

        if last_user_idx >= 0:
            current_round = dialogue[last_user_idx:]
        else:
            # 没有 user message（不太可能），兜底发全部非 system 消息
            current_round = [m for m in dialogue if m.get("role") != "system"]

        for msg in current_round:
            role = msg.get("role", "")
            content = msg.get("content", "")

            if role == "system":
                continue

            elif role == "tool":
                content_str = content or ""
                # 检查工具结果是否包含图片数据（来自摄像头拍照）
                image_data = self._try_parse_image(content_str)
                if image_data:
                    # 先发送 function_call_output 完成工具调用链
                    input_items.append({
                        "type": "function_call_output",
                        "call_id": msg.get("tool_call_id", ""),
                        "output": "拍照成功，请分析图片内容。",
                    })
                    # 再以 user message 形式嵌入图片，让 OpenClaw 直接看到
                    input_items.append({
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "这是我刚刚拍的照片，请根据之前的问题分析图片内容："},
                            {
                                "type": "input_image",
                                "source": {
                                    "type": "base64",
                                    "media_type": image_data.get("mime_type", "image/jpeg"),
                                    "data": image_data.get("data", ""),
                                },
                            },
                        ],
                    })
                else:
                    input_items.append({
                        "type": "function_call_output",
                        "call_id": msg.get("tool_call_id", ""),
                        "output": content_str,
                    })

            elif role == "assistant" and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    func = tc.get("function", {})
                    input_items.append({
                        "type": "function_call",
                        "call_id": tc.get("id", ""),
                        "name": func.get("name", ""),
                        "arguments": func.get("arguments", "{}"),
                    })

            else:
                if content:
                    input_items.append({
                        "type": "message",
                        "role": role,
                        "content": content,
                    })

        instructions = "\n".join(system_parts) if system_parts else None
        return instructions, input_items

    def response(self, session_id, dialogue_dicts):
        """纯文本流式对话"""
        instructions, input_items = self._convert_dialogue(dialogue_dicts)

        request_params = {
            "model": self.model_name,
            "input": input_items,
            "stream": True,
            "store": False,
        }
        if instructions:
            request_params["instructions"] = instructions
        if session_id:
            request_params["user"] = session_id

        stream = self.client.responses.create(**request_params)

        is_active = True
        for event in stream:
            if event.type == "response.output_text.delta":
                content = event.delta or ""
                if content:
                    if "<think>" in content:
                        is_active = False
                        content = content.split("<think>")[0]
                    if "</think>" in content:
                        is_active = True
                        content = content.split("</think>")[-1]
                    if is_active and content:
                        yield content
            elif event.type == "response.failed":
                error_msg = getattr(event, "error", "unknown error")
                raise RuntimeError(f"OpenClaw Responses API failed: {error_msg}")

    def response_with_functions(self, session_id, dialogue_dicts, functions=None):
        """带工具调用的流式对话。

        将 Responses API 的 function_call 事件转换为 connection.py 期望的
        (content, tool_calls) 元组格式。
        """
        instructions, input_items = self._convert_dialogue(dialogue_dicts)

        request_params = {
            "model": self.model_name,
            "input": input_items,
            "stream": True,
            "store": False,
        }
        if instructions:
            request_params["instructions"] = instructions
        if session_id:
            request_params["user"] = session_id
        if functions:
            # Chat Completions 格式: {"type": "function", "function": {"name": ..., "parameters": ...}}
            # Responses API 格式:    {"type": "function", "name": ..., "parameters": ...}
            converted_tools = []
            for f in functions:
                func_def = f.get("function", {})
                converted_tools.append({
                    "type": "function",
                    "name": func_def.get("name", ""),
                    "description": func_def.get("description", ""),
                    "parameters": func_def.get("parameters", {}),
                })
            request_params["tools"] = converted_tools

        stream = self.client.responses.create(**request_params)

        logger.bind(tag=TAG).debug(
            f"Responses API request user={request_params.get('user')!r} "
            f"instructions_len={len(instructions) if instructions else 0} "
            f"input_items={len(input_items)} "
            f"tools={len(request_params.get('tools', []))}"
        )

        # TRUE STREAMING MODE
        # --------------------------------------------------------------
        # 事件顺序：先 output_text.delta（文本），再 output_item.done(function_call)。
        # 为最小化首字节延迟，我们立即把文本片段 yield 给上游，让 TTS 可以
        # 边出边合成。function_call 仍然作为独立事件 yield，上游负责在
        # 遇到 tool_call 时打断已经开播的 TTS（client_abort）。
        #
        # 这会复现 "说两遍" 的问题（上游递归调 LLM 会再回答一遍），
        # 本次重构故意先不处理，留给后续优化。
        is_active = True
        tool_index = 0
        t_start = time.time()
        first_token_logged = False
        event_count = 0
        text_chunks_out = 0
        tool_calls_out = 0

        for event in stream:
            event_count += 1
            if not first_token_logged:
                logger.bind(tag=TAG).debug(
                    f"首个事件耗时 {int((time.time() - t_start) * 1000)}ms type={event.type}"
                )
                first_token_logged = True

            if event.type == "response.output_text.delta":
                content = event.delta or ""
                if not content:
                    continue
                if "<think>" in content:
                    is_active = False
                    content = content.split("<think>")[0]
                if "</think>" in content:
                    is_active = True
                    content = content.split("</think>")[-1]
                if is_active and content:
                    text_chunks_out += 1
                    yield content, None

            elif event.type == "response.output_item.done":
                item = event.item
                item_type = getattr(item, "type", None)
                if item_type == "function_call":
                    tool_delta = ToolCallDelta(
                        index=tool_index,
                        call_id=getattr(item, "call_id", ""),
                        name=getattr(item, "name", ""),
                        arguments=getattr(item, "arguments", "{}"),
                    )
                    tool_index += 1
                    tool_calls_out += 1
                    logger.bind(tag=TAG).debug(
                        f"收到 function_call: {tool_delta.function.name}"
                        f"({tool_delta.function.arguments})"
                    )
                    yield None, [tool_delta]

            elif event.type == "response.failed":
                error_msg = getattr(event, "error", "unknown error")
                raise RuntimeError(f"OpenClaw Responses API failed: {error_msg}")

        logger.bind(tag=TAG).debug(
            f"流结束 events={event_count} text_chunks={text_chunks_out} "
            f"tool_calls={tool_calls_out} "
            f"total={int((time.time() - t_start) * 1000)}ms"
        )
