import json
import os
import re
import glob
import time
from aiohttp import web
from loguru import logger

from utils.auth import AuthToken

TAG = "api.ota"

# Firmware cache: avoid hitting the filesystem on every OTA request
_bin_cache = {
    "updated_at": 0,
    "ttl": 30,       # seconds
    "files_by_model": {},  # { model: [(version, fname), ...] sorted descending }
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_basename(filename: str) -> str:
    return os.path.basename(filename)


def _parse_version(ver: str):
    parts = re.findall(r"\d+", ver)
    return tuple(int(p) for p in parts) if parts else (0,)


def _is_higher_version(a: str, b: str) -> bool:
    """Return True if version string a > b (semver-like numeric compare)."""
    ta = _parse_version(a)
    tb = _parse_version(b)
    maxlen = max(len(ta), len(tb))
    for i in range(maxlen):
        ai = ta[i] if i < len(ta) else 0
        bi = tb[i] if i < len(tb) else 0
        if ai > bi:
            return True
        if ai < bi:
            return False
    return False


def _bin_dir_path():
    """Return the absolute path to data/bin/ next to this package's root."""
    # __file__ is  .../openclaw/api/ota.py → go up two levels to openclaw/
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "data", "bin")


def _refresh_bin_cache(bin_dir: str):
    global _bin_cache
    now = int(time.time())
    if (now - _bin_cache["updated_at"] < _bin_cache["ttl"]
            and _bin_cache["files_by_model"]):
        return

    files_by_model = {}
    try:
        if not os.path.isdir(bin_dir):
            os.makedirs(bin_dir, exist_ok=True)

        for path in glob.glob(os.path.join(bin_dir, "*.bin")):
            fname = os.path.basename(path)
            # Expected filename format: {model}_{version}.bin
            m = re.match(r"^(.+?)_([0-9][A-Za-z0-9.\-_]*)\.bin$", fname)
            if not m:
                continue
            model = m.group(1)
            version = m.group(2)
            files_by_model.setdefault(model, []).append((version, fname))

        for model_files in files_by_model.values():
            model_files.sort(key=lambda it: _parse_version(it[0]), reverse=True)

        _bin_cache["files_by_model"] = files_by_model
        _bin_cache["updated_at"] = now
        logger.bind(tag=TAG).info(
            f"Firmware cache refreshed: {len(files_by_model)} models"
        )
    except Exception as e:
        logger.bind(tag=TAG).error(f"刷新固件缓存失败: {e}")


def scan_firmware(config, device_model: str, device_version: str, http_base_url: str):
    """Scan data/bin/ for a newer firmware for device_model.

    Returns a dict {"version": ..., "url": ...} or None.
    """
    bin_dir = _bin_dir_path()
    _refresh_bin_cache(bin_dir)

    files_by_model = _bin_cache.get("files_by_model", {})
    candidates = files_by_model.get(device_model, [])

    for ver, fname in candidates:
        if _is_higher_version(ver, device_version):
            url = f"{http_base_url.rstrip('/')}/openclaw/ota/download/{fname}"
            return {"version": ver, "url": url}

    return None


# ---------------------------------------------------------------------------
# Request handlers
# ---------------------------------------------------------------------------

async def handle_ota(request, config):
    """Handle OTA POST (and GET) requests from ESP32 devices.

    POST: device sends JSON body with current firmware info.
    GET:  health-check / browser sanity check.
    """
    try:
        server_config = config["server"]
        auth_key = server_config.get("auth_key", "")
        auth_enabled = config.get("auth", {}).get("enabled", False)

        if request.method == "GET":
            ws_url = server_config.get("websocket", "")
            return web.Response(
                text=f"OTA接口运行正常，向设备发送的websocket地址是：{ws_url}",
                content_type="text/plain",
            )

        # --- POST ---
        device_id = request.headers.get("device-id", "")
        if not device_id:
            raise ValueError("OTA请求缺少 device-id 头")
        client_id = request.headers.get("client-id", "")
        if not client_id:
            raise ValueError("OTA请求缺少 client-id 头")

        logger.bind(tag=TAG).info(
            f"OTA请求 device_id={device_id} client_id={client_id}"
        )

        # Parse optional JSON body
        data_json = {}
        try:
            raw = await request.text()
            if raw:
                data_json = json.loads(raw)
        except Exception:
            data_json = {}

        # Determine device model (header → body fallback)
        device_model = ""
        for h in ("device-model", "device_model", "model"):
            if h in request.headers:
                device_model = request.headers.get(h, "").strip()
                break
        if not device_model:
            try:
                board = data_json.get("board", {})
                device_model = (
                    board.get("type", "") if isinstance(board, dict) else ""
                ) or data_json.get("model", "")
            except Exception:
                pass
        if not device_model:
            device_model = "default"

        # Determine current firmware version (header → body fallback)
        device_version = ""
        for h in (
            "device-version",
            "device_version",
            "firmware-version",
            "app-version",
            "application-version",
        ):
            if h in request.headers:
                device_version = request.headers.get(h, "").strip()
                break
        if not device_version:
            try:
                device_version = (
                    data_json.get("application", {}).get("version", "")
                )
            except Exception:
                pass
        if not device_version:
            device_version = "0.0.0"

        # Build base response
        tz_raw = server_config.get("timezone_offset", "+8")
        try:
            tz_hours = int(str(tz_raw).replace("+", ""))
        except (ValueError, TypeError):
            tz_hours = 8

        return_json = {
            "server_time": {
                "timestamp": int(round(time.time() * 1000)),
                "timezone_offset": tz_hours * 60,
            },
            "firmware": {
                "version": device_version,
                "url": "",
            },
        }

        # WebSocket section (with optional auth token)
        token = ""
        if auth_enabled and auth_key:
            allowed = config.get("auth", {}).get("allowed_devices", [])
            if not allowed or device_id not in allowed:
                auth = AuthToken(auth_key)
                token = auth.generate_token(device_id)

        return_json["websocket"] = {
            "url": server_config.get("websocket", ""),
            "token": token,
            "version": 3,
        }

        # Firmware update check
        try:
            vision_explain = server_config.get("vision_explain", "")
            # Derive HTTP base URL from vision_explain (strip path) or fall back
            if vision_explain and "your-ip" not in vision_explain:
                from urllib.parse import urlparse
                parsed = urlparse(vision_explain)
                http_base_url = f"{parsed.scheme}://{parsed.netloc}"
            else:
                ip = server_config.get("ip", "127.0.0.1")
                http_port = server_config.get("http_port", 8003)
                http_base_url = f"http://{ip}:{http_port}"

            firmware_info = scan_firmware(
                config, device_model, device_version, http_base_url
            )
            if firmware_info:
                return_json["firmware"] = firmware_info
                logger.bind(tag=TAG).info(
                    f"下发固件更新给 {device_id}: {firmware_info['version']} → {firmware_info['url']}"
                )
            else:
                logger.bind(tag=TAG).info(
                    f"设备 {device_id} 固件已是最新: {device_version}"
                )
        except Exception as e:
            logger.bind(tag=TAG).error(f"固件版本检查失败: {e}")

        return web.Response(
            text=json.dumps(return_json, separators=(",", ":")),
            content_type="application/json",
        )

    except Exception as e:
        logger.bind(tag=TAG).error(f"OTA处理异常: {e}")
        return web.Response(
            text=json.dumps({"success": False, "message": "request error."},
                            separators=(",", ":")),
            content_type="application/json",
        )


async def handle_ota_download(request, config):
    """Serve firmware .bin files from data/bin/.

    URL pattern: /ota/download/{filename}
    """
    try:
        fname = request.match_info.get("filename", "")
        if not fname:
            return web.Response(text="filename required", status=400)

        # Path traversal protection
        if ".." in fname:
            return web.Response(text="forbidden", status=403)

        fname = _safe_basename(fname)
        if not re.match(r"^[A-Za-z0-9.\-_]+\.bin$", fname):
            return web.Response(text="invalid filename", status=400)

        bin_dir = _bin_dir_path()
        file_path = os.path.join(bin_dir, fname)

        # Realpath check: ensure the resolved path is inside bin_dir
        file_real = os.path.realpath(file_path)
        bin_dir_real = os.path.realpath(bin_dir)
        if not file_real.startswith(bin_dir_real + os.sep):
            return web.Response(text="forbidden", status=403)

        if not os.path.isfile(file_real):
            logger.bind(tag=TAG).warning(f"固件文件不存在: {fname}")
            return web.Response(text="file not found", status=404)

        logger.bind(tag=TAG).info(f"下载固件: {fname}")
        return web.FileResponse(path=file_real)

    except Exception as e:
        logger.bind(tag=TAG).error(f"固件下载异常: {e}")
        return web.Response(text="download error", status=500)


async def handle_ota_activate(request, config):
    """Simplified activation endpoint.

    Reads JSON body with algorithm, serial_number, challenge, hmac fields.
    Returns 200 success (full activation logic is handled by the OpenClaw cloud).
    """
    try:
        body = {}
        try:
            raw = await request.text()
            if raw:
                body = json.loads(raw)
        except Exception:
            pass

        logger.bind(tag=TAG).debug(
            f"OTA激活请求: algorithm={body.get('algorithm')} "
            f"serial={body.get('serial_number')}"
        )

        return web.Response(
            text=json.dumps({"success": True}, separators=(",", ":")),
            content_type="application/json",
        )

    except Exception as e:
        logger.bind(tag=TAG).error(f"OTA激活异常: {e}")
        return web.Response(
            text=json.dumps({"success": False, "message": "activation error."},
                            separators=(",", ":")),
            content_type="application/json",
        )
