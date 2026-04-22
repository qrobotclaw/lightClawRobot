import base64
import hashlib
import hmac
import json
from datetime import datetime, timezone

import httpx


class TencentASR:
    API_URL = "https://asr.tencentcloudapi.com"
    API_VERSION = "2019-06-14"

    def __init__(self, config: dict):
        self.appid = config.get("appid")
        self.secret_id = config.get("secret_id")
        self.secret_key = config.get("secret_key")

    async def speech_to_text(self, pcm_bytes: bytes) -> str:
        """Convert PCM audio bytes to text via Tencent Cloud ASR."""
        base64_audio = base64.b64encode(pcm_bytes).decode("utf-8")

        request_body = json.dumps({
            "ProjectId": 0,
            "SubServiceType": 2,
            "EngSerViceType": "16k_zh",
            "SourceType": 1,
            "VoiceFormat": "pcm",
            "Data": base64_audio,
            "DataLen": len(base64_audio),  # length of the base64 string, per Tencent API spec
        })

        timestamp, authorization = self._get_auth_headers(request_body)

        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Host": "asr.tencentcloudapi.com",
            "Authorization": authorization,
            "X-TC-Action": "SentenceRecognition",
            "X-TC-Version": self.API_VERSION,
            "X-TC-Timestamp": timestamp,
        }

        async with httpx.AsyncClient() as client:
            response = await client.post(self.API_URL, content=request_body, headers=headers)

        if response.is_error:
            raise IOError(f"ASR request failed: {response.status_code} {response.reason_phrase}")

        response_json = response.json()

        if "Response" in response_json and "Error" in response_json["Response"]:
            error = response_json["Response"]["Error"]
            raise IOError(f"ASR API error: {error['Code']}: {error['Message']}")

        return response_json.get("Response", {}).get("Result", "")

    def _get_auth_headers(self, request_body: str):
        """Generate TC3-HMAC-SHA256 authorization header."""
        now = datetime.now(timezone.utc)
        timestamp = str(int(now.timestamp()))
        date = now.strftime("%Y-%m-%d")

        service = "asr"
        credential_scope = f"{date}/{service}/tc3_request"
        algorithm = "TC3-HMAC-SHA256"

        action = "SentenceRecognition"
        canonical_headers = (
            f"content-type:application/json; charset=utf-8\n"
            f"host:asr.tencentcloudapi.com\n"
            f"x-tc-action:{action.lower()}\n"
        )
        signed_headers = "content-type;host;x-tc-action"

        payload_hash = hashlib.sha256(request_body.encode("utf-8")).hexdigest()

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

        return timestamp, authorization

    def _hmac_sha256(self, key, msg: str) -> bytes:
        if isinstance(key, str):
            key = key.encode("utf-8")
        if isinstance(msg, str):
            msg = msg.encode("utf-8")
        return hmac.new(key, msg, hashlib.sha256).digest()
