import jwt
import time
import json
import os
from datetime import datetime, timedelta, timezone
from typing import Tuple, Optional
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend
import base64


class AuthToken:
    def __init__(self, secret_key: str):
        self.secret_key = secret_key.encode()  # 转换为字节
        # 从密钥派生固定长度的加密密钥 (32字节 for AES-256)
        self.encryption_key = self._derive_key(32)

    def _derive_key(self, length: int) -> bytes:
        """使用 PBKDF2-SHA256 派生固定长度的密钥"""
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

        salt = b"fixed_salt_placeholder"
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=length,
            salt=salt,
            iterations=100000,
            backend=default_backend(),
        )
        return kdf.derive(self.secret_key)

    def _encrypt_payload(self, payload: dict) -> str:
        """使用 AES-256-GCM 加密 payload，返回 base64url 编码字符串"""
        payload_json = json.dumps(payload)

        iv = os.urandom(12)
        cipher = Cipher(
            algorithms.AES(self.encryption_key),
            modes.GCM(iv),
            backend=default_backend(),
        )
        encryptor = cipher.encryptor()

        ciphertext = encryptor.update(payload_json.encode()) + encryptor.finalize()
        tag = encryptor.tag

        # 格式: IV (12 bytes) + ciphertext + tag (16 bytes)
        encrypted_data = iv + ciphertext + tag
        return base64.urlsafe_b64encode(encrypted_data).decode()

    def _decrypt_payload(self, encrypted_data: str) -> dict:
        """解密 AES-256-GCM 加密的 payload"""
        data = base64.urlsafe_b64decode(encrypted_data.encode())
        iv = data[:12]
        tag = data[-16:]
        ciphertext = data[12:-16]

        cipher = Cipher(
            algorithms.AES(self.encryption_key),
            modes.GCM(iv, tag),
            backend=default_backend(),
        )
        decryptor = cipher.decryptor()

        plaintext = decryptor.update(ciphertext) + decryptor.finalize()
        return json.loads(plaintext.decode())

    def generate_token(self, device_id: str) -> str:
        """
        生成 JWT token（含 AES-256-GCM 加密的 device_id，1 小时有效期）
        :param device_id: 设备 ID
        :return: JWT token 字符串
        """
        expire_time = datetime.now(timezone.utc) + timedelta(hours=1)

        payload = {"device_id": device_id, "exp": expire_time.timestamp()}
        encrypted_payload = self._encrypt_payload(payload)

        outer_payload = {"data": encrypted_payload}
        token = jwt.encode(outer_payload, self.secret_key, algorithm="HS256")
        return token

    def verify_token(self, token: str, device_id: str) -> bool:
        """
        验证 token 是否有效且与指定 device_id 匹配
        :param token: JWT token 字符串
        :param device_id: 期望的设备 ID
        :return: True 表示有效且匹配，False 表示无效
        """
        try:
            # 验证外层 JWT 签名
            outer_payload = jwt.decode(token, self.secret_key, algorithms=["HS256"])

            # 解密内层 payload
            inner_payload = self._decrypt_payload(outer_payload["data"])

            # 检查过期时间（双重验证）
            if inner_payload["exp"] < time.time():
                return False

            # 验证 device_id 匹配
            return inner_payload.get("device_id") == device_id

        except jwt.InvalidTokenError:
            return False
        except json.JSONDecodeError:
            return False
        except Exception as e:
            print(f"Token verification failed: {str(e)}")
            return False
