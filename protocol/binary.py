import struct


def encode_audio_frame(payload: bytes, protocol_version: int, timestamp: int = 0) -> bytes:
    """Encode audio payload into binary frame for sending to device.

    Protocol v1: raw payload (no header)
    Protocol v2: 16-byte header + payload
        uint16 version(2) | uint16 type(0=audio) | uint32 reserved | uint32 timestamp | uint32 payload_size
    Protocol v3: 4-byte header + payload
        uint8 type(0=audio) | uint8 reserved | uint16 payload_size

    All multi-byte integer fields use network byte order (big-endian).
    """
    if protocol_version == 1:
        return payload
    elif protocol_version == 2:
        header = struct.pack("!HHIII", 2, 0, 0, timestamp, len(payload))
        return header + payload
    elif protocol_version == 3:
        header = struct.pack("!BBH", 0, 0, len(payload))
        return header + payload
    else:
        return payload  # fallback to v1


def decode_audio_frame(data: bytes, protocol_version: int) -> bytes:
    """Decode binary frame received from device to extract raw opus audio bytes.

    Protocol v1: no header — return data as-is
    Protocol v2: skip 16-byte header
    Protocol v3: skip 4-byte header

    All multi-byte integer fields use network byte order (big-endian).
    """
    if protocol_version == 1:
        return data
    elif protocol_version == 2:
        if len(data) < 16:
            return data
        # Skip 16-byte header
        return data[16:]
    elif protocol_version == 3:
        if len(data) < 4:
            return data
        # Skip 4-byte header
        return data[4:]
    else:
        return data
