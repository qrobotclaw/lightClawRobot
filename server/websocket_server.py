import asyncio
import websockets
from utils.logger import setup_logging
from utils.auth import AuthToken

TAG = "websocket_server"
logger = setup_logging()


class WebSocketServer:
    def __init__(self, config: dict):
        self.config = config
        self.auth_token = AuthToken(config["server"]["auth_key"])
        self.auth_enabled = config.get("auth", {}).get("enabled", False)
        self.allowed_devices = set(config.get("auth", {}).get("allowed_devices", []))

    async def start(self):
        ip = self.config["server"]["ip"]
        port = self.config["server"]["ws_port"]

        logger.bind(tag=TAG).info(f"WebSocket 服务器启动在 {ip}:{port}")

        async with websockets.serve(
            self._handle_connection,
            ip,
            port,
            process_request=self._process_request,
        ):
            await asyncio.Future()  # run forever

    async def _process_request(self, connection, request):
        """Handle HTTP upgrade requests.

        websockets >= 12.0 signature: (connection, request).
        Return None to allow the WebSocket handshake to proceed.
        Return a Response to short-circuit with a plain HTTP reply.
        """
        connection_header = request.headers.get("connection", "").lower()
        if "upgrade" in connection_header:
            return None  # Allow WebSocket handshake
        # Plain HTTP request — return a simple status page
        return connection.respond(200, "OpenClaw Server is running\n")

    async def _handle_connection(self, websocket):
        """Handle a new WebSocket connection.

        websockets >= 12.0 handler signature is handler(websocket) — no path arg.
        Headers are available on websocket.request.headers (case-insensitive mapping).
        """
        headers = websocket.request.headers
        remote = getattr(websocket, "remote_address", None)

        # websockets Headers object is case-insensitive; lower-case lookups suffice
        device_id = headers.get("device-id", "unknown")
        client_id = headers.get("client-id", "")
        try:
            protocol_version = int(headers.get("protocol-version", "1"))
        except (ValueError, TypeError):
            protocol_version = 1
        auth_header = headers.get("authorization", "")

        logger.bind(tag=TAG).info(
            f"🔌 新 WS 连接 device_id={device_id} client_id={client_id} "
            f"protocol_version={protocol_version} from={remote}"
        )
        # Dump every request header at DEBUG for troubleshooting
        try:
            hdr_dump = {k.lower(): v for k, v in headers.raw_items()}
        except Exception:
            hdr_dump = dict(headers)
        logger.bind(tag=TAG).debug(f"请求头: {hdr_dump}")

        # Authentication
        if self.auth_enabled:
            if device_id not in self.allowed_devices:
                token = (
                    auth_header[7:]  # strip "Bearer "
                    if auth_header.startswith("Bearer ")
                    else auth_header
                )
                if not token or not self.auth_token.verify_token(token, device_id):
                    logger.bind(tag=TAG).warning(f"认证失败: device_id={device_id}")
                    await websocket.close(4001, "Authentication failed")
                    return
                logger.bind(tag=TAG).debug(
                    f"Token 验证通过 device_id={device_id}"
                )
            else:
                logger.bind(tag=TAG).debug(
                    f"设备在白名单, 跳过 token 验证: {device_id}"
                )

        # Create and run connection handler (lazy import avoids circular imports)
        try:
            from server.connection import Connection

            conn = Connection(
                websocket, self.config, device_id, client_id, protocol_version
            )
            await conn.run()
        except websockets.exceptions.ConnectionClosed as e:
            logger.bind(tag=TAG).info(
                f"🔌 WS 连接关闭 device_id={device_id} code={getattr(e, 'code', '?')} "
                f"reason={getattr(e, 'reason', '')!r}"
            )
        except Exception as e:
            logger.bind(tag=TAG).error(
                f"🔌 WS 连接异常 device_id={device_id}: {e}"
            )
        finally:
            logger.bind(tag=TAG).info(f"🔌 WS 连接结束 device_id={device_id}")
