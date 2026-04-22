import asyncio
from aiohttp import web
from utils.logger import setup_logging
from api.ota import handle_ota, handle_ota_download, handle_ota_activate
from api.vision import handle_vision, handle_vision_get

TAG = "http_server"
logger = setup_logging()


class HttpServer:
    def __init__(self, config: dict):
        self.config = config

    async def start(self):
        app = web.Application(client_max_size=10 * 1024 * 1024)  # 10 MB max
        config = self.config

        # OTA routes
        app.router.add_get("/openclaw/ota/", lambda r: handle_ota(r, config))
        app.router.add_post("/openclaw/ota/", lambda r: handle_ota(r, config))
        app.router.add_post(
            "/openclaw/ota/activate", lambda r: handle_ota_activate(r, config)
        )
        app.router.add_get(
            "/openclaw/ota/download/{filename}",
            lambda r: handle_ota_download(r, config),
        )

        # Vision routes
        app.router.add_post(
            "/mcp/vision/explain", lambda r: handle_vision(r, config)
        )
        app.router.add_get(
            "/mcp/vision/explain", lambda r: handle_vision_get(r, config)
        )

        ip = self.config["server"]["ip"]
        port = self.config["server"]["http_port"]

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, ip, port)
        await site.start()

        logger.bind(tag=TAG).info(f"HTTP 服务器启动在 {ip}:{port}")

        # Keep alive
        await asyncio.Future()
