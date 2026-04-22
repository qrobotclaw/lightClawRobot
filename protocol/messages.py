import json
import uuid

# ---------------------------------------------------------------------------
# Device → Server message type constants (for parsing/matching)
# ---------------------------------------------------------------------------

MSG_TYPE_HELLO = "hello"     # connection handshake
MSG_TYPE_LISTEN = "listen"   # start / stop / detect listening
MSG_TYPE_ABORT = "abort"     # interrupt TTS playback
MSG_TYPE_MCP = "mcp"         # MCP tool response

# ---------------------------------------------------------------------------
# Server → Device message builders
# ---------------------------------------------------------------------------

def build_server_hello(session_id: str, sample_rate: int = 24000, frame_duration: int = 60) -> str:
    """Build server hello response JSON string.

    Must match the format expected by the ESP32 device firmware.
    Reference: xiaozhi-server config.yaml 'xiaozhi' section.
    """
    return json.dumps({
        "type": "hello",
        "version": 1,
        "transport": "websocket",
        "session_id": session_id,
        "audio_params": {
            "format": "opus",
            "sample_rate": sample_rate,
            "channels": 1,
            "frame_duration": frame_duration,
        }
    })


def build_tts_start() -> str:
    return json.dumps({"type": "tts", "state": "start"})


def build_tts_stop() -> str:
    return json.dumps({"type": "tts", "state": "stop"})


def build_tts_sentence_start(text: str) -> str:
    return json.dumps({"type": "tts", "state": "sentence_start", "text": text})


def build_stt(text: str) -> str:
    return json.dumps({"type": "stt", "text": text})


def build_llm_emotion(emotion: str) -> str:
    return json.dumps({"type": "llm", "emotion": emotion})


def build_mcp_message(session_id: str, payload: dict) -> str:
    return json.dumps({"type": "mcp", "session_id": session_id, "payload": payload})


def build_alert(status: str, message: str, emotion: str = "") -> str:
    msg = {"type": "alert", "status": status, "message": message}
    if emotion:
        msg["emotion"] = emotion
    return json.dumps(msg)


def new_session_id() -> str:
    return str(uuid.uuid4())
