import asyncio
import signal
import uuid
import yaml
import os
import sys
from utils.logger import setup_logging

TAG = "main"


def load_config():
    """Load config.yaml, merge with data/.config.yaml overrides"""
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # Load default config
    config_path = os.path.join(base_dir, "config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Merge user overrides
    override_path = os.path.join(base_dir, "data", ".config.yaml")
    if os.path.exists(override_path):
        with open(override_path, "r", encoding="utf-8") as f:
            overrides = yaml.safe_load(f) or {}
        config = deep_merge(config, overrides)

    return config


def deep_merge(base, override):
    """Deep merge override into base dict"""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


async def main():
    config = load_config()

    # Setup logging — default to DEBUG for easier troubleshooting
    log_level = config.get("log", {}).get("level", "DEBUG")
    logger = setup_logging(log_level)

    # Generate auth_key if not configured
    auth_key = config.get("server", {}).get("auth_key", "")
    if not auth_key:
        auth_key = uuid.uuid4().hex
        config["server"]["auth_key"] = auth_key

    logger.bind(tag=TAG).info(f"OpenClaw Server starting... (log_level={log_level})")

    ws_port = config["server"]["ws_port"]
    http_port = config["server"]["http_port"]
    ws_url = config["server"]["websocket"]
    vision_url = config["server"]["vision_explain"]

    logger.bind(tag=TAG).info(f"WebSocket 地址: {ws_url}")
    logger.bind(tag=TAG).info(f"OTA 接口: http://{config['server']['ip']}:{http_port}/openclaw/ota/")
    logger.bind(tag=TAG).info(f"视觉分析接口: {vision_url}")
    logger.bind(tag=TAG).debug(
        f"配置摘要: llm={config.get('llm', {}).get('agent_id')} "
        f"tts_voice={config.get('tts', {}).get('voice')} "
        f"exit_commands={config.get('exit_commands')}"
    )

    # Start servers
    from server.websocket_server import WebSocketServer
    from server.http_server import HttpServer

    ws_server = WebSocketServer(config)
    http_server = HttpServer(config)

    # Launch both servers as tasks
    ws_task = asyncio.create_task(ws_server.start())
    http_task = asyncio.create_task(http_server.start())

    logger.bind(tag=TAG).info("服务器启动完成")
    logger.bind(tag=TAG).info("=" * 60)

    # Wait for shutdown signal
    stop_event = asyncio.Event()

    def _signal_handler():
        logger.bind(tag=TAG).info("收到停止信号，正在关闭...")
        stop_event.set()

    loop = asyncio.get_event_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _signal_handler)
        except NotImplementedError:
            pass  # Windows

    await stop_event.wait()

    # Cleanup
    ws_task.cancel()
    http_task.cancel()
    try:
        await asyncio.gather(ws_task, http_task, return_exceptions=True)
    except Exception:
        pass

    logger.bind(tag=TAG).info("OpenClaw Server 已停止")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
