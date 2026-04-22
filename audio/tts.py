import base64
import hashlib
import hmac
import json
import time
import uuid
from datetime import datetime, timezone

import httpx


class TencentTTS:
    API_URL = "https://tts.tencentcloudapi.com"
    API_VERSION = "2019-08-23"

    def __init__(self, config: dict):
        self.appid = config.get("appid")
        self.secret_id = config.get("secret_id")
        self.secret_key = config.get("secret_key")
        self.voice = config.get("voice", "101027")
        self.sample_rate = int(config.get("sample_rate", 16000))
        self.region = config.get("region", "ap-guangzhou")

    async def text_to_audio(self, text: str) -> bytes:
        """Convert text to WAV audio bytes via Tencent Cloud TTS."""
        request_body = {
            "Text": text,
            "SessionId": str(uuid.uuid4()),
            "VoiceType": int(self.voice),
            "Codec": "wav",
            "Volume": 5,
            "Speed": 0,
            "SampleRate": self.sample_rate,
            "ProjectId": 0,
        }

        payload = json.dumps(request_body)
        headers = self._get_auth_headers(payload)

        async with httpx.AsyncClient() as client:
            response = await client.post(self.API_URL, content=payload, headers=headers)

        if response.is_error:
            raise IOError(f"TTS request failed: {response.status_code} {response.reason_phrase}")

        response_json = response.json()

        if response_json.get("Response", {}).get("Error") is not None:
            error = response_json["Response"]["Error"]
            raise IOError(f"TTS API error: {error['Code']}: {error['Message']}")

        audio_b64 = response_json.get("Response", {}).get("Audio")
        if not audio_b64:
            raise IOError(f"TTS API returned no audio data: {response_json}")

        return base64.b64decode(audio_b64)

    def _get_auth_headers(self, payload: str) -> dict:
        """Generate TC3-HMAC-SHA256 authorization headers."""
        timestamp = int(time.time())
        date = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%d")

        service = "tts"
        credential_scope = f"{date}/{service}/tc3_request"
        algorithm = "TC3-HMAC-SHA256"

        payload_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()

        canonical_headers = (
            "content-type:application/json\n"
            "host:tts.tencentcloudapi.com\n"
        )
        signed_headers = "content-type;host"

        canonical_request = (
            f"POST\n"
            f"/\n"
            f"\n"
            f"{canonical_headers}\n"
            f"{signed_headers}\n"
            f"{payload_hash}"
        )

        hashed_canonical_request = hashlib.sha256(
            canonical_request.encode("utf-8")
        ).hexdigest()

        string_to_sign = (
            f"{algorithm}\n"
            f"{timestamp}\n"
            f"{credential_scope}\n"
            f"{hashed_canonical_request}"
        )

        secret_date = self._hmac_sha256(f"TC3{self.secret_key}".encode("utf-8"), date)
        secret_service = self._hmac_sha256(secret_date, service)
        secret_signing = self._hmac_sha256(secret_service, "tc3_request")
        signature = hmac.new(
            secret_signing, string_to_sign.encode("utf-8"), hashlib.sha256
        ).hexdigest()

        authorization = (
            f"{algorithm} "
            f"Credential={self.secret_id}/{credential_scope}, "
            f"SignedHeaders={signed_headers}, "
            f"Signature={signature}"
        )

        return {
            "Content-Type": "application/json",
            "Host": "tts.tencentcloudapi.com",
            "Authorization": authorization,
            "X-TC-Action": "TextToVoice",
            "X-TC-Timestamp": str(timestamp),
            "X-TC-Version": self.API_VERSION,
            "X-TC-Region": self.region,
        }

    def _hmac_sha256(self, key, msg: str) -> bytes:
        if isinstance(key, str):
            key = key.encode("utf-8")
        if isinstance(msg, str):
            msg = msg.encode("utf-8")
        return hmac.new(key, msg, hashlib.sha256).digest()
