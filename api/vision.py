import json
import base64
import httpx
from aiohttp import web
from loguru import logger

from utils.auth import AuthToken

TAG = "api.vision"

MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB


def _is_valid_image(data: bytes) -> bool:
    """Basic magic-byte check for common image formats."""
    signatures = [
        b"\xff\xd8\xff",           # JPEG
        b"\x89PNG\r\n\x1a\n",     # PNG
        b"GIF87a", b"GIF89a",     # GIF
        b"BM",                     # BMP
        b"II\x2a\x00", b"MM\x00\x2a",  # TIFF
        b"RIFF",                   # WEBP (RIFF....WEBP)
    ]
    for sig in signatures:
        if data[:len(sig)] == sig:
            return True
    return False


async def handle_vision(request, config):
    """Handle vision/image-analysis POST requests.

    Expects multipart/form-data with:
      - question  (text field)
      - file      (image bytes, max 5 MB)

    Verifies Bearer token from Authorization header (skipped if auth not enabled).
    Calls the OpenClaw Responses API to analyze the image and returns the text result.
    """
    try:
        server_config = config["server"]
        auth_key = server_config.get("auth_key", "")
        auth_enabled = config.get("auth", {}).get("enabled", False)

        # --- Auth check ---
        if auth_enabled and auth_key:
            auth_header = request.headers.get("Authorization", "")
            device_id = request.headers.get("Device-Id", "")

            # Allow web test client to bypass
            client_id = request.headers.get("Client-Id", "")
            if client_id != "web_test_client":
                if not auth_header.startswith("Bearer "):
                    return web.json_response(
                        {"error": "Unauthorized"}, status=401
                    )
                token = auth_header[7:]
                auth = AuthToken(auth_key)
                if not auth.verify_token(token, device_id):
                    return web.json_response(
                        {"error": "Unauthorized"}, status=401
                    )

        # --- Parse multipart/form-data ---
        if not request.content_type.startswith("multipart/"):
            return web.json_response(
                {"error": "Expected multipart/form-data"}, status=400
            )

        reader = await request.multipart()
        question = ""
        image_data = None

        async for part in reader:
            if part.name == "question":
                question = await part.text()
            elif part.name == "file":
                image_data = await part.read(decode=True)
                if len(image_data) > MAX_FILE_SIZE:
                    return web.json_response(
                        {
                            "error": (
                                f"图片大小超过限制，最大允许"
                                f"{MAX_FILE_SIZE // 1024 // 1024}MB"
                            )
                        },
                        status=400,
                    )

        if not image_data:
            return web.json_response({"error": "No image provided"}, status=400)

        if not _is_valid_image(image_data):
            return web.json_response(
                {"error": "不支持的文件格式，请上传有效的图片文件"},
                status=400,
            )

        logger.bind(tag=TAG).info(
            f"视觉分析请求: question={question!r} image_size={len(image_data)}"
        )

        # --- Call OpenClaw Responses API ---
        base64_image = base64.b64encode(image_data).decode()

        llm_config = config["llm"]
        agent_id = llm_config.get("agent_id", "main")
        if agent_id.startswith("openclaw:") or agent_id.startswith("agent:"):
            model_name = agent_id
        else:
            model_name = f"openclaw:{agent_id}"

        payload = {
            "model": model_name,
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": question or "请描述这张图片",
                        },
                        {
                            "type": "input_image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": base64_image,
                            },
                        },
                    ],
                }
            ],
            "stream": False,
            "store": False,
        }

        headers = {
            "Authorization": f"Bearer {llm_config.get('api_key', '')}",
            "Content-Type": "application/json",
        }

        timeout = int(llm_config.get("timeout", 60))
        base_url = llm_config.get("base_url", "").rstrip("/")

        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                f"{base_url}/v1/responses",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            result = resp.json()

        # Extract text from Responses API output
        text = ""
        for item in result.get("output", []):
            if item.get("type") == "message":
                for content in item.get("content", []):
                    if content.get("type") == "output_text":
                        text += content.get("text", "")

        if not text:
            # Fallback: try output_text at top level (some API versions)
            text = result.get("output_text", "")

        logger.bind(tag=TAG).info(f"视觉分析完成: response_len={len(text)}")

        return web.json_response({"success": True, "response": text})

    except httpx.HTTPStatusError as e:
        logger.bind(tag=TAG).error(
            f"OpenClaw API HTTP错误: {e.response.status_code} {e.response.text}"
        )
        return web.json_response(
            {"error": f"上游API错误: {e.response.status_code}"}, status=502
        )
    except httpx.RequestError as e:
        logger.bind(tag=TAG).error(f"OpenClaw API请求失败: {e}")
        return web.json_response({"error": "上游API无法访问"}, status=502)
    except Exception as e:
        logger.bind(tag=TAG).error(f"视觉分析处理异常: {e}")
        return web.json_response({"error": "处理请求时发生错误"}, status=500)


async def handle_vision_get(request, config):
    """Health-check GET handler for the vision endpoint."""
    vision_url = config["server"].get("vision_explain", "")
    return web.Response(
        text=f"Vision接口运行正常，视觉解释接口地址是：{vision_url}",
        content_type="text/plain",
    )
