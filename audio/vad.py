"""
SileroVAD wrapper using ONNX Runtime.
Provides per-connection VAD state via VADSession objects.

Uses a deque(maxlen=5) sliding window and dual-threshold hysteresis for
speech/silence transitions.
"""

import time
from collections import deque
import numpy as np
import onnxruntime
import opuslib_next

from utils.logger import setup_logging

TAG = "audio.vad"
logger = setup_logging()

from utils.logger import setup_logging

TAG = "audio.vad"
logger = setup_logging()

_CHUNK_SAMPLES = 512
_CHUNK_BYTES = _CHUNK_SAMPLES * 2  # 16-bit = 2 bytes/sample
_CONTEXT_SIZE = 64


class VADSession:
    """Per-connection VAD state, mirrors the conn.* fields in the original."""

    def __init__(self, session, threshold, threshold_low, silence_threshold_ms, frame_window_threshold):
        self._session = session
        self._threshold = threshold
        self._threshold_low = threshold_low
        self._silence_threshold_ms = silence_threshold_ms
        self._frame_window_threshold = frame_window_threshold

        # ONNX state
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, _CONTEXT_SIZE), dtype=np.float32)

        # Internal PCM buffer for 512-sample chunking
        self._buffer = bytearray()

        # Per-chunk hysteresis
        self.last_is_voice = False

        # Sliding window — matches original: deque(maxlen=5)
        self.client_voice_window = deque(maxlen=5)

        # State flags — exact same names as original conn.*
        self.client_have_voice = False   # True once voice was ever detected in this session
        self.client_voice_stop = False   # True when silence threshold crossed after speech
        self.last_activity_time = 0.0    # ms timestamp of last voice frame
        self.speech_ended = False        # alias checked by connection.py
        self._chunk_count = 0            # debug counter
        # Own opus decoder — matches original where VAD decodes opus internally
        self._opus_decoder = opuslib_next.Decoder(16000, 1)
        # PCM buffer from VAD's own decoding (separate from connection's ASR buffer)
        self._client_audio_buffer = bytearray()

    def process_opus(self, opus_packet: bytes) -> bool:
        """Process a raw opus packet (potentially with protocol header).

        This mirrors the original is_vad() flow exactly:
        1. Decode opus -> PCM using VAD's own decoder
        2. Buffer and process 512-sample chunks through ONNX
        3. Return whether voice is currently detected

        The opus_packet may include a binary protocol header — opuslib_next
        handles this the same way the original server does.
        """
        try:
            pcm_frame = self._opus_decoder.decode(opus_packet, 960)
        except Exception:
            # Try stripping protocol v3 header (4 bytes)
            if len(opus_packet) > 4:
                try:
                    pcm_frame = self._opus_decoder.decode(opus_packet[4:], 960)
                except Exception:
                    return False
            else:
                return False

        self._client_audio_buffer.extend(pcm_frame)
        return self._process_buffered_audio()

    def is_speech(self, pcm_bytes: bytes) -> bool:
        """Process pre-decoded PCM audio (alternative to process_opus)."""
        self._client_audio_buffer.extend(pcm_bytes)
        return self._process_buffered_audio()

    def _process_buffered_audio(self) -> bool:
        """Process buffered audio through VAD model."""
        client_have_voice = False

        while len(self._client_audio_buffer) >= _CHUNK_BYTES:
            chunk = bytes(self._client_audio_buffer[:_CHUNK_BYTES])
            self._client_audio_buffer = self._client_audio_buffer[_CHUNK_BYTES:]

            audio_int16 = np.frombuffer(chunk, dtype=np.int16)
            audio_float32 = audio_int16.astype(np.float32) / 32768.0

            # Prepend rolling context
            audio_input = np.concatenate(
                [self._context, audio_float32.reshape(1, -1)], axis=1
            ).astype(np.float32)

            ort_inputs = {
                "input": audio_input,
                "state": self._state,
                "sr": np.array(16000, dtype=np.int64),
            }
            out, state = self._session.run(None, ort_inputs)

            self._state = state
            self._context = audio_input[:, -_CONTEXT_SIZE:]
            speech_prob = out.item()

            self._chunk_count += 1
            # Low-volume probability trace — only every 20th chunk once past warm-up
            if self._chunk_count <= 3 or self._chunk_count % 20 == 0:
                logger.bind(tag=TAG).debug(
                    f"chunk#{self._chunk_count} prob={speech_prob:.4f} "
                    f"is_voice={speech_prob >= self._threshold} "
                    f"window={list(self.client_voice_window)}"
                )

            # Dual-threshold hysteresis
            if speech_prob >= self._threshold:
                is_voice = True
            elif speech_prob <= self._threshold_low:
                is_voice = False
            else:
                is_voice = self.last_is_voice
            self.last_is_voice = is_voice

            # Sliding window (deque auto-trims to maxlen=5)
            self.client_voice_window.append(is_voice)
            client_have_voice = (
                self.client_voice_window.count(True) >= self._frame_window_threshold
            )

            # Speech end detection — matches original exactly:
            # "如果之前有声音，但本次没有声音，且时间差超过静默阈值"
            if self.client_have_voice and not client_have_voice:
                stop_duration = time.time() * 1000 - self.last_activity_time
                if stop_duration >= self._silence_threshold_ms:
                    self.client_voice_stop = True
                    self.speech_ended = True

            if client_have_voice:
                self.client_have_voice = True
                self.last_activity_time = time.time() * 1000

        return client_have_voice

    def reset(self):
        """Reset for a new utterance."""
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, _CONTEXT_SIZE), dtype=np.float32)
        self._buffer = bytearray()
        self.last_is_voice = False
        self.client_voice_window = deque(maxlen=5)
        self.client_have_voice = False
        self.client_voice_stop = False
        self.last_activity_time = 0.0
        self.speech_ended = False


class SileroVAD:
    """Load the Silero VAD ONNX model and create per-connection sessions."""

    def __init__(self, config: dict):
        model_path = config["model_path"]

        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )

        threshold = config.get("threshold", 0.5)
        threshold_low = config.get("threshold_low", 0.2)
        # Original default: 1000ms (not 200ms)
        silence_threshold_ms = config.get("min_silence_duration_ms", 1000)

        self._threshold = float(threshold)
        self._threshold_low = float(threshold_low)
        self._silence_threshold_ms = int(silence_threshold_ms)
        self._frame_window_threshold = 3

    def create_session(self) -> VADSession:
        return VADSession(
            session=self._session,
            threshold=self._threshold,
            threshold_low=self._threshold_low,
            silence_threshold_ms=self._silence_threshold_ms,
            frame_window_threshold=self._frame_window_threshold,
        )
