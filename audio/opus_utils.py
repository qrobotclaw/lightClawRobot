"""
Opus audio codec utilities.
Wraps opuslib for encoding PCM→Opus and decoding Opus→PCM.

Reference: Opus codec utilities for OpenClaw server
"""

import opuslib_next as opuslib


class OpusDecoder:
    """Decode Opus frames to PCM."""

    def __init__(self, sample_rate: int = 16000, channels: int = 1):
        self.decoder = opuslib.Decoder(sample_rate, channels)
        self.sample_rate = sample_rate
        self.channels = channels

    def decode(self, opus_data: bytes, frame_size: int = 960) -> bytes:
        """Decode a single Opus frame to PCM bytes (16-bit LE mono).

        Args:
            opus_data:  Encoded Opus packet bytes.
            frame_size: Expected output frame size in samples (default 960 = 60 ms
                        at 16 kHz).

        Returns:
            Raw PCM bytes (16-bit signed little-endian).
        """
        return self.decoder.decode(opus_data, frame_size)


class OpusEncoder:
    """Encode PCM frames to Opus packets."""

    def __init__(self, sample_rate: int = 16000, channels: int = 1,
                 bitrate: int = 24000):
        self.encoder = opuslib.Encoder(sample_rate, channels,
                                       opuslib.APPLICATION_AUDIO)
        self.encoder.bitrate = bitrate
        self.sample_rate = sample_rate
        self.channels = channels
        # 60 ms frames → 960 samples at 16 kHz
        self.frame_size = sample_rate // 1000 * 60

    def encode(self, pcm_data: bytes) -> bytes:
        """Encode one PCM frame to an Opus packet.

        Args:
            pcm_data: Raw 16-bit LE mono PCM bytes for exactly one frame
                      (``frame_size * 2`` bytes).

        Returns:
            Encoded Opus packet bytes.
        """
        return self.encoder.encode(pcm_data, self.frame_size)


def pcm_to_opus_frames(pcm_data: bytes, sample_rate: int = 16000,
                       frame_duration_ms: int = 60) -> list:
    """Split PCM data into Opus-encoded frames.

    Args:
        pcm_data:         Raw PCM bytes (16-bit signed mono).
        sample_rate:      Sample rate in Hz (default 16000).
        frame_duration_ms: Frame duration in milliseconds (default 60).

    Returns:
        List of Opus-encoded frame bytes.
    """
    encoder = OpusEncoder(sample_rate=sample_rate)
    frame_size = sample_rate * frame_duration_ms // 1000  # samples per frame
    frame_bytes = frame_size * 2  # 16-bit = 2 bytes per sample

    frames: list[bytes] = []
    for i in range(0, len(pcm_data), frame_bytes):
        chunk = pcm_data[i:i + frame_bytes]
        if len(chunk) < frame_bytes:
            chunk += b'\x00' * (frame_bytes - len(chunk))  # pad last frame
        frames.append(encoder.encode(chunk))

    return frames
