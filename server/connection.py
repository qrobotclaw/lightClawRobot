"""
Core connection handler — one instance per connected ESP32 device.

Manages the full audio/AI pipeline:
  Audio in:  Opus decode -> PCM -> VAD -> ASR -> text
  LLM:       Dialogue management, tool calling, recursive function handling
  Audio out: TTS -> PCM -> Opus encode -> binary frame -> device
"""

import asyncio
import json
import uuid
import traceback
from concurrent.futures import ThreadPoolExecutor

from protocol.messages import (
    build_server_hello,
    build_tts_start,
    build_tts_stop,
    build_tts_sentence_start,
    build_stt,
    new_session_id,
)
from protocol.binary import encode_audio_frame, decode_audio_frame
from audio.vad import SileroVAD
from audio.asr import TencentASR
from audio.tts import TencentTTS
from audio.opus_utils import OpusDecoder, pcm_to_opus_frames
from llm.openclaw import OpenClawLLM
from llm.dialogue import Message, Dialogue
from tools.mcp_client import MCPClient, send_mcp_initialize, handle_mcp_message
from tools.tool_manager import ToolManager, Action, ActionResponse
from tools.plugins import register_plugins
from utils.prompt import build_system_prompt
from utils.logger import setup_logging

TAG = "connection"
logger = setup_logging()

# Max recursion depth for tool-calling chat loops
MAX_CHAT_DEPTH = 5
# Standard WAV header size (bytes) — stripped before Opus encoding
WAV_HEADER_SIZE = 44
# Minimum PCM bytes to bother sending to ASR (~100 ms at 16 kHz mono 16-bit)
MIN_ASR_AUDIO_BYTES = 3200


class Connection:
    """Per-device session manager.

    Created by the WebSocket server for each authenticated device connection.
    All mutable state lives here so concurrent connections are fully isolated.
    """

    def __init__(self, websocket, config, device_id, client_id, protocol_version):
        self.websocket = websocket
        self.config = config
        self.device_id = device_id
        self.client_id = client_id
        self.protocol_version = protocol_version
        self.session_id = new_session_id()
        self.loop = asyncio.get_event_loop()

        # Audio params (negotiated during hello)
        self.sample_rate = 16000       # input sample rate from device
        self.frame_duration = 60       # ms per audio frame
        self.output_sample_rate = int( # TTS output rate
            config.get("tts", {}).get("sample_rate", 16000)
        )

        # Components
        self.vad = SileroVAD(config.get("vad", {}))
        self.vad_session = self.vad.create_session()
        self.asr = TencentASR(config.get("asr", {}))
        self.tts = TencentTTS(config.get("tts", {}))
        self.llm = OpenClawLLM(config.get("llm", {}))
        self.opus_decoder = OpusDecoder(sample_rate=16000, channels=1)

        # MCP + Tools
        self.mcp_client = MCPClient()
        self.tool_manager = ToolManager()
        self.tool_manager.set_mcp_client(self.mcp_client)
        register_plugins(self.tool_manager)

        # Dialogue history
        self.dialogue = Dialogue()

        # Runtime state
        self.listening = False         # currently receiving audio from device
        self.speaking = False          # currently sending TTS audio to device
        self.client_abort = False      # device requested TTS interruption
        self.close_after_reply = False # set by exit plugin to close after TTS
        self.audio_buffer = bytearray()  # accumulated PCM for ASR
        self._audio_frame_count = 0      # debug counter
        self.executor = ThreadPoolExecutor(max_workers=2)

        # Device features (populated during hello handshake)
        self.features = {}

    # ------------------------------------------------------------------
    # Main message loop
    # ------------------------------------------------------------------

    async def run(self):
        """Receive and dispatch messages until the connection closes."""
        msg_count = 0
        logger.bind(tag=TAG).info(
            f"[{self.device_id}] 新会话开启 session_id={self.session_id} "
            f"protocol_version={self.protocol_version}"
        )
        try:
            async for message in self.websocket:
                msg_count += 1
                try:
                    if isinstance(message, bytes):
                        # Binary = audio frames. Noisy at INFO, only first few + sampled.
                        if msg_count <= 3 or msg_count % 200 == 0:
                            logger.bind(tag=TAG).debug(
                                f"[{self.device_id}] 二进制帧 #{msg_count} len={len(message)}"
                            )
                        await self.handle_audio(message)
                    else:
                        logger.bind(tag=TAG).debug(
                            f"[{self.device_id}] 文本消息 #{msg_count} len={len(message)}: {message[:200]}"
                        )
                        await self._dispatch_text(json.loads(message))
                except Exception as e:
                    logger.bind(tag=TAG).error(
                        f"[{self.device_id}] Message handling error: {e}\n"
                        f"{traceback.format_exc()}"
                    )
            logger.bind(tag=TAG).info(
                f"[{self.device_id}] WebSocket 循环正常结束, 共收到 {msg_count} 条消息"
            )
        except Exception as e:
            logger.bind(tag=TAG).info(
                f"[{self.device_id}] Connection ended: {e}, 共收到 {msg_count} 条消息"
            )
        finally:
            await self.cleanup()

    async def _dispatch_text(self, data: dict):
        """Route a parsed JSON message to the appropriate handler."""
        msg_type = data.get("type")
        logger.bind(tag=TAG).info(
            f"[{self.device_id}] ← {msg_type}  "
            f"{json.dumps({k: v for k, v in data.items() if k != 'payload'}, ensure_ascii=False)[:200]}"
        )
        if msg_type == "hello":
            await self.handle_hello(data)
        elif msg_type == "listen":
            await self.handle_listen(data)
        elif msg_type == "abort":
            await self.handle_abort(data)
        elif msg_type == "mcp":
            await self.handle_mcp(data)
        elif msg_type == "ping":
            pass  # device keepalive — no response needed
        else:
            logger.bind(tag=TAG).debug(f"[{self.device_id}] Unknown type: {msg_type}")

    # ------------------------------------------------------------------
    # Hello handshake
    # ------------------------------------------------------------------

    async def handle_hello(self, data: dict):
        """Negotiate audio parameters, send server hello, optionally init MCP."""
        audio_params = data.get("audio_params", {})
        if audio_params:
            self.sample_rate = audio_params.get("sample_rate", self.sample_rate)
            self.frame_duration = audio_params.get(
                "frame_duration", self.frame_duration
            )

        self.features = data.get("features", {})

        # Respond with server capabilities
        hello_resp = build_server_hello(
            self.session_id, self.output_sample_rate, self.frame_duration
        )
        await self.send_text(hello_resp)
        logger.bind(tag=TAG).info(
            f"[{self.device_id}] Hello 完成  "
            f"in={self.sample_rate}Hz out={self.output_sample_rate}Hz "
            f"frame={self.frame_duration}ms features={self.features}"
        )
        logger.bind(tag=TAG).debug(
            f"[{self.device_id}] → hello {hello_resp}"
        )

        # Start MCP negotiation if the device advertises support
        if self.features.get("mcp"):
            logger.bind(tag=TAG).info(
                f"[{self.device_id}] 设备支持 MCP, 发送 initialize"
            )
            await send_mcp_initialize(self.websocket, self.config)

    # ------------------------------------------------------------------
    # Listen state management
    # ------------------------------------------------------------------

    async def handle_listen(self, data: dict):
        """Respond to listen start / stop / detect from the device."""
        state = data.get("state")

        if state == "start":
            self.listening = True
            self.audio_buffer.clear()
            self.vad_session.reset()
            self.client_abort = False
            logger.bind(tag=TAG).info(f"[{self.device_id}] Listen start, mode={data.get('mode')}")

        elif state == "stop":
            self.listening = False
            logger.bind(tag=TAG).info(f"[{self.device_id}] Listen stop (manual)")
            await self.process_asr()

        elif state == "detect":
            # Wake-word detected — begin collecting audio
            logger.bind(tag=TAG).info(f"[{self.device_id}] Wake word detected")
            self.listening = True
            self.audio_buffer.clear()
            self.vad_session.reset()
            self.client_abort = False

    # ------------------------------------------------------------------
    # Abort
    # ------------------------------------------------------------------

    async def handle_abort(self, data: dict):
        """Client requested interruption of ongoing TTS playback."""
        logger.bind(tag=TAG).info(f"[{self.device_id}] Client abort")
        self.client_abort = True
        self.speaking = False

    # ------------------------------------------------------------------
    # MCP forwarding
    # ------------------------------------------------------------------

    async def handle_mcp(self, data: dict):
        """Forward an MCP envelope to the protocol handler."""
        payload = data.get("payload", {})
        await handle_mcp_message(self.websocket, self.mcp_client, payload)

    # ------------------------------------------------------------------
    # Audio input pipeline
    # ------------------------------------------------------------------

    async def handle_audio(self, raw_data: bytes):
        """Process incoming audio: VAD uses raw opus (like original server),
        decoded PCM is buffered separately for ASR."""
        if not self.listening:
            return

        self._audio_frame_count += 1
        if self._audio_frame_count <= 2 or self._audio_frame_count % 100 == 0:
            logger.bind(tag=TAG).debug(
                f"[{self.device_id}] 音频帧 #{self._audio_frame_count} raw_len={len(raw_data)}"
            )

        # 1. Strip protocol header -> raw opus bytes
        opus_data = decode_audio_frame(raw_data, self.protocol_version)
        if not opus_data:
            return

        # 2. Feed raw opus to VAD (VAD has its own internal opus decoder,
        #    matching the original server's is_vad() flow)
        have_voice = self.vad_session.process_opus(opus_data)

        # 3. Also decode PCM for ASR buffer (using connection's decoder)
        frame_size = self.sample_rate * self.frame_duration // 1000  # e.g. 960
        try:
            pcm = self.opus_decoder.decode(opus_data, frame_size=frame_size)
            self.audio_buffer.extend(pcm)
        except Exception as e:
            logger.bind(tag=TAG).error(f"[{self.device_id}] Opus decode error: {e}")

        # Log state transitions at INFO, per-frame state at DEBUG (sampled)
        if self._audio_frame_count <= 3 or self._audio_frame_count % 50 == 0:
            logger.bind(tag=TAG).debug(
                f"[{self.device_id}] VAD#{self._audio_frame_count} "
                f"have_voice={have_voice} in_speech={self.vad_session.client_have_voice} "
                f"speech_ended={self.vad_session.speech_ended} "
                f"buffer={len(self.audio_buffer)}B"
            )

        if self.vad_session.speech_ended:
            logger.bind(tag=TAG).info(
                f"[{self.device_id}] VAD 检测到语音结束 → 触发 ASR "
                f"(共 {self._audio_frame_count} 帧, buffer={len(self.audio_buffer)}B)"
            )
            self.listening = False
            self.vad_session.reset()
            await self.process_asr()

    # ------------------------------------------------------------------
    # ASR: audio -> text
    # ------------------------------------------------------------------

    async def process_asr(self):
        """Run speech-to-text on the buffered PCM and kick off a chat."""
        pcm_bytes = bytes(self.audio_buffer)
        self.audio_buffer.clear()

        if len(pcm_bytes) < MIN_ASR_AUDIO_BYTES:
            logger.bind(tag=TAG).debug(
                f"[{self.device_id}] Audio too short for ASR "
                f"({len(pcm_bytes)} bytes), skipping"
            )
            return

        import time as _t
        t0 = _t.time()
        logger.bind(tag=TAG).debug(
            f"[{self.device_id}] ASR 开始: pcm_len={len(pcm_bytes)}"
        )
        try:
            text = await self.asr.speech_to_text(pcm_bytes)
        except Exception as e:
            logger.bind(tag=TAG).error(f"[{self.device_id}] ASR error: {e}")
            return
        asr_ms = int((_t.time() - t0) * 1000)

        text = (text or "").strip()
        if not text:
            logger.bind(tag=TAG).info(
                f"[{self.device_id}] ASR 返回空文本 ({asr_ms}ms), 忽略"
            )
            return

        logger.bind(tag=TAG).info(f"[{self.device_id}] 👤 用户: {text}  (ASR {asr_ms}ms)")

        # Show recognized text on device screen
        await self.send_text(build_stt(text))

        # IMPORTANT: Immediately send tts start so the device transitions out
        # of listening state. Otherwise it keeps streaming audio and will time
        # out while waiting for the LLM/TTS pipeline.
        await self.send_text(build_tts_start())
        self.speaking = True

        # Short-circuit: if the user clearly said an exit keyword, say goodbye
        # and close the session without bothering the LLM.
        if self._is_exit_command(text):
            logger.bind(tag=TAG).info(
                f"[{self.device_id}] 识别到明确的退出命令: {text}"
            )
            self.close_after_reply = True
            self.executor.submit(self._say_and_close, "好的，再见！")
            return

        # LLM streaming is synchronous -> run in thread pool
        self.executor.submit(self._chat_safe, text)

    def _is_exit_command(self, text: str) -> bool:
        """Return True if *text* matches a configured exit keyword.

        Matching is done after stripping punctuation/whitespace so that the
        user saying just "退出。" or "再见！" still counts as an exit.
        """
        if not text:
            return False
        # Strip common Chinese + English punctuation and whitespace
        import re
        stripped = re.sub(r"[\s。！？，、,.!?~～…\-_]+", "", text).strip()
        if not stripped:
            return False
        exit_commands = self.config.get("exit_commands") or [
            "退出", "关闭", "再见", "拜拜", "结束对话",
        ]
        return stripped in exit_commands

    def _say_and_close(self, farewell: str):
        """Speak a farewell message, then close the websocket."""
        try:
            self.speak(farewell)
        except Exception as e:
            logger.bind(tag=TAG).error(
                f"[{self.device_id}] farewell speak error: {e}"
            )
        # Close the connection after TTS finishes
        try:
            asyncio.run_coroutine_threadsafe(
                self.websocket.close(), self.loop
            )
        except Exception as e:
            logger.bind(tag=TAG).error(
                f"[{self.device_id}] websocket close error: {e}"
            )

    def _chat_safe(self, text: str):
        """Thread entry-point that wraps chat() with error handling."""
        try:
            self.chat(text)
        except Exception as e:
            logger.bind(tag=TAG).error(
                f"[{self.device_id}] Chat thread error: {e}\n"
                f"{traceback.format_exc()}"
            )

    # ------------------------------------------------------------------
    # LLM Chat  (runs in a worker thread)
    # ------------------------------------------------------------------

    def chat(self, text, depth=0):
        """Core LLM interaction with tool-calling support.

        Args:
            text:  User utterance (``None`` for tool-result follow-ups).
            depth: Current recursion depth — capped at ``MAX_CHAT_DEPTH``.
        """
        if depth >= MAX_CHAT_DEPTH:
            logger.bind(tag=TAG).warning(
                f"[{self.device_id}] Max tool depth {MAX_CHAT_DEPTH} reached"
            )
            self.speak("抱歉，处理过程太复杂了，请重新描述您的需求。")
            return

        # Record user message (skip for recursive tool follow-ups)
        if text is not None:
            self.dialogue.put(Message(role="user", content=text))

        # Build messages: system prompt + conversation history
        system_prompt = build_system_prompt(self.config)
        messages = (
            [{"role": "system", "content": system_prompt}]
            + self.dialogue.get_messages()
        )

        # Collect available tools
        functions = self.tool_manager.get_functions()

        self.client_abort = False

        logger.bind(tag=TAG).info(
            f"[{self.device_id}] 🤖 LLM 调用 depth={depth} "
            f"messages={len(messages)} tools={len(functions) if functions else 0}"
        )
        if depth == 0:
            # Dump full dialogue state once per turn, not per tool recursion
            for i, m in enumerate(messages):
                role = m.get("role", "?")
                content = m.get("content", "")
                if isinstance(content, str):
                    preview = content[:200].replace("\n", " ")
                else:
                    preview = str(content)[:200]
                logger.bind(tag=TAG).debug(
                    f"[{self.device_id}]   msg[{i}] {role}: {preview}"
                )

        # --- Call LLM ---
        import time as _t
        t0 = _t.time()
        try:
            if functions:
                responses = self.llm.response_with_functions(
                    self.device_id, messages, functions
                )
            else:
                responses = self.llm.response(self.device_id, messages)
        except Exception as e:
            logger.bind(tag=TAG).error(f"[{self.device_id}] LLM error: {e}")
            self.speak("抱歉，我遇到了一些问题，请稍后再试。")
            return

        # --- Stream responses with *streaming TTS* ---
        # We flush each sentence to TTS as soon as we see a sentence-ender.
        # Tool calls are collected and handled only after the stream ends.
        content_parts: list[str] = []          # entire assistant text (for dialogue history)
        tool_calls_list: list[dict] = []       # [{"id": str, "name": str, "arguments": str}, ...]
        pending = ""                            # text not yet flushed to TTS
        stream_speaking_started = False         # True after first TTS segment was sent
        first_text_logged = False
        first_flush_ms: int | None = None

        try:
            for chunk in responses:
                if self.client_abort:
                    logger.bind(tag=TAG).info(
                        f"[{self.device_id}] LLM 流被客户端打断"
                    )
                    break
                if functions:
                    content, tool_call_deltas = chunk
                else:
                    content, tool_call_deltas = (chunk, None)

                if tool_call_deltas:
                    self._merge_tool_calls(tool_calls_list, tool_call_deltas)

                if content:
                    content_parts.append(content)
                    pending += content

                    if not first_text_logged:
                        logger.bind(tag=TAG).debug(
                            f"[{self.device_id}] LLM 首个文本片段: {content!r}"
                        )
                        first_text_logged = True

                    # Try to flush completed sentences
                    flushable, pending = self._split_flushable(pending)
                    for sentence in flushable:
                        if self.client_abort:
                            break
                        if not sentence.strip():
                            continue

                        # Ensure tts start was sent (process_asr already did it for
                        # the user path; plugin/error path needs it here)
                        if not self.speaking:
                            self._send_text_sync(build_tts_start())
                            self.speaking = True

                        if first_flush_ms is None:
                            first_flush_ms = int((_t.time() - t0) * 1000)
                            logger.bind(tag=TAG).info(
                                f"[{self.device_id}] ⚡ 首句送 TTS, "
                                f"距 LLM 调用 {first_flush_ms}ms: {sentence}"
                            )

                        self._stream_speak_segment(sentence)
                        stream_speaking_started = True

        except Exception as e:
            logger.bind(tag=TAG).error(
                f"[{self.device_id}] LLM stream error: {e}"
            )
            # Send a tts_stop if we started streaming, then speak the error
            if stream_speaking_started:
                self._send_text_sync(build_tts_stop())
                self.speaking = False
            self.speak("抱歉，生成回复时出错了。")
            return

        # Flush any remaining text (last sentence without punctuation)
        tail = pending.strip()
        if tail and not self.client_abort:
            if not self.speaking:
                self._send_text_sync(build_tts_start())
                self.speaking = True
            if first_flush_ms is None:
                first_flush_ms = int((_t.time() - t0) * 1000)
                logger.bind(tag=TAG).info(
                    f"[{self.device_id}] ⚡ 首句送 TTS (无标点, 尾部冲刷), "
                    f"距 LLM 调用 {first_flush_ms}ms: {tail}"
                )
            self._stream_speak_segment(tail)
            stream_speaking_started = True

        llm_ms = int((_t.time() - t0) * 1000)
        logger.bind(tag=TAG).info(
            f"[{self.device_id}] 🤖 LLM 返回 ({llm_ms}ms) "
            f"text_chars={sum(len(p) for p in content_parts)} "
            f"tool_calls={len(tool_calls_list)}"
        )

        # --- Handle tool calls ---
        if tool_calls_list:
            # If we streamed any text before the tool call, close that TTS block
            # so the device finishes playback before tool results come back.
            if stream_speaking_started:
                self._send_text_sync(build_tts_stop())
                self.speaking = False
            self._handle_tool_calls(tool_calls_list, content_parts, depth)
            return

        # --- Plain text response: record to dialogue history and close TTS ---
        full_text = "".join(content_parts).strip()
        if full_text:
            logger.bind(tag=TAG).info(
                f"[{self.device_id}] 🗣️ 助手: {full_text}"
            )
            self.dialogue.put(Message(role="assistant", content=full_text))

        if stream_speaking_started:
            self._send_text_sync(build_tts_stop())
            self.speaking = False
            logger.bind(tag=TAG).info(
                f"[{self.device_id}] 🔊 流式 TTS 播放结束"
            )

        # Close connection if the exit plugin requested it
        if self.close_after_reply:
            logger.bind(tag=TAG).info(
                f"[{self.device_id}] Closing connection after reply"
            )
            asyncio.run_coroutine_threadsafe(self.websocket.close(), self.loop)

    @staticmethod
    def _split_flushable(buf: str, max_len: int = 80) -> tuple[list[str], str]:
        """Return (ready_sentences, remaining_buffer) from *buf*.

        A sentence is "ready" when:
          - It ends with a hard terminator (. ! ? 。 ！ ？ ；; \\n), OR
          - The running buffer has grown past ``max_len`` chars and contains
            a soft break (, 、 ，) we can split at.
        The remainder (no hard terminator yet) stays in the buffer.
        """
        HARD = set("。！？；.!?;\n")
        SOFT = set("，、,")

        sentences: list[str] = []
        start = 0
        i = 0
        n = len(buf)
        while i < n:
            ch = buf[i]
            if ch in HARD:
                sentences.append(buf[start:i + 1])
                start = i + 1
            elif ch in SOFT and (i - start + 1) >= max_len:
                sentences.append(buf[start:i + 1])
                start = i + 1
            i += 1
        return sentences, buf[start:]

    def _stream_speak_segment(self, sentence: str):
        """Synthesize one sentence and stream its opus frames to the device.

        Unlike ``speak()``, this does NOT send ``tts_start`` or ``tts_stop``
        — those are managed by the streaming caller so the device experiences
        a single continuous speaking session.
        """
        sentence = (sentence or "").strip()
        if not sentence or self.client_abort:
            return

        # Notify device which sentence is about to play
        self._send_text_sync(build_tts_sentence_start(sentence))

        import time as _t
        t0 = _t.time()
        try:
            wav_bytes = asyncio.run_coroutine_threadsafe(
                self.tts.text_to_audio(sentence), self.loop
            ).result(timeout=30)
        except Exception as e:
            logger.bind(tag=TAG).error(
                f"[{self.device_id}] 流式 TTS 合成失败: {e}"
            )
            return

        if not wav_bytes or len(wav_bytes) <= WAV_HEADER_SIZE:
            logger.bind(tag=TAG).warning(
                f"[{self.device_id}] 流式 TTS 返回空音频 len={len(wav_bytes) if wav_bytes else 0}"
            )
            return

        pcm_data = wav_bytes[WAV_HEADER_SIZE:]
        opus_frames = pcm_to_opus_frames(
            pcm_data,
            sample_rate=self.output_sample_rate,
            frame_duration_ms=self.frame_duration,
        )
        if not opus_frames:
            return

        synth_ms = int((_t.time() - t0) * 1000)
        logger.bind(tag=TAG).debug(
            f"[{self.device_id}] 流式 TTS 句 合成 {synth_ms}ms "
            f"opus={len(opus_frames)} frames text={sentence!r}"
        )

        for j, frame in enumerate(opus_frames):
            if self.client_abort:
                break
            timestamp = j * self.frame_duration
            self._send_audio_sync(frame, timestamp)

    # ------------------------------------------------------------------
    # Tool-call helpers  (called from chat thread)
    # ------------------------------------------------------------------

    def _merge_tool_calls(self, tool_calls_list, deltas):
        """Accumulate streaming ToolCallDelta objects into a flat list.

        Each delta carries ``.index``, ``.id``, ``.function.name``, and
        ``.function.arguments`` which are incrementally appended.
        """
        for tc in deltas:
            idx = getattr(tc, "index", None)
            if idx is None:
                # Heuristic: new call if it has a function name, else append
                idx = (
                    len(tool_calls_list)
                    if tc.function.name
                    else max(len(tool_calls_list) - 1, 0)
                )

            # Grow list to accommodate the index
            while idx >= len(tool_calls_list):
                tool_calls_list.append({"id": "", "name": "", "arguments": ""})

            if tc.id:
                tool_calls_list[idx]["id"] = tc.id
            if tc.function.name:
                tool_calls_list[idx]["name"] = tc.function.name
            if tc.function.arguments:
                tool_calls_list[idx]["arguments"] += tc.function.arguments

    def _handle_tool_calls(self, tool_calls_list, content_parts, depth):
        """Execute tool calls, handle results, and recurse if needed."""
        # Persist any text the LLM emitted before the tool calls
        pre_text = "".join(content_parts).strip()
        if pre_text:
            logger.bind(tag=TAG).debug(
                f"[{self.device_id}] 工具调用前的文本片段已丢弃: {pre_text[:120]}"
            )
            self.dialogue.put(Message(role="assistant", content=pre_text))

        logger.bind(tag=TAG).info(
            f"[{self.device_id}] 🔧 执行 {len(tool_calls_list)} 个工具"
        )

        # Execute each tool serially (order matters for device commands)
        tool_results = []
        for idx, tc in enumerate(tool_calls_list):
            # Ensure every call has an ID
            if not tc["id"]:
                tc["id"] = uuid.uuid4().hex

            logger.bind(tag=TAG).info(
                f"[{self.device_id}] 🔧 [{idx+1}/{len(tool_calls_list)}] "
                f"{tc['name']}  args={tc['arguments']}"
            )
            try:
                future = asyncio.run_coroutine_threadsafe(
                    self.tool_manager.execute_tool(
                        self, tc["name"], tc["arguments"]
                    ),
                    self.loop,
                )
                result = future.result(timeout=60)
            except Exception as e:
                logger.bind(tag=TAG).error(
                    f"[{self.device_id}] Tool {tc['name']} error: {e}"
                )
                result = ActionResponse(
                    Action.ERROR, str(e), f"工具 {tc['name']} 执行失败。"
                )
            result_preview = (result.result or "")[:200] if result.result else ""
            logger.bind(tag=TAG).info(
                f"[{self.device_id}] 🔧 [{idx+1}/{len(tool_calls_list)}] "
                f"{tc['name']} → action={result.action.name} "
                f"response={result.response!r} result={result_preview!r}"
            )
            tool_results.append((result, tc))

        # Partition results by required action
        need_llm = []
        for result, tc in tool_results:
            if result.action == Action.RESPONSE:
                response_text = result.response or result.result
                self.dialogue.put(
                    Message(role="assistant", content=response_text)
                )
                self.speak(response_text)

            elif result.action == Action.REQLLM:
                need_llm.append((result, tc))

            elif result.action in (Action.ERROR, Action.NOTFOUND):
                err_text = result.response or result.result or "工具执行出错了。"
                self.dialogue.put(Message(role="assistant", content=err_text))
                self.speak(err_text)

        # Feed REQLLM results back to the LLM for a follow-up response
        if need_llm:
            # 1. Record assistant message with all tool_calls
            assistant_tool_calls = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "index": i,
                    "function": {
                        "name": tc["name"],
                        "arguments": tc["arguments"] or "{}",
                    },
                }
                for i, (_, tc) in enumerate(need_llm)
            ]
            self.dialogue.put(
                Message(role="assistant", tool_calls=assistant_tool_calls)
            )

            # 2. Record each tool result
            for result, tc in need_llm:
                if result.result:
                    self.dialogue.put(
                        Message(
                            role="tool",
                            tool_call_id=tc["id"],
                            content=result.result,
                        )
                    )

            # 3. Recurse — LLM will see the tool results and compose a reply
            self.chat(None, depth=depth + 1)

    # ------------------------------------------------------------------
    # TTS + audio output  (called from chat thread)
    # ------------------------------------------------------------------

    def speak(self, text: str):
        """Synthesize speech and stream opus frames to the device.

        Runs synchronously in the chat worker thread; uses
        ``run_coroutine_threadsafe`` to call async send methods.

        Long text is split into sentences to stay within TTS API limits.
        """
        if not text or not text.strip():
            return
        if self.client_abort:
            return

        logger.bind(tag=TAG).info(f"[{self.device_id}] 🔊 TTS 合成: {text}")

        # Split long text into sentences for TTS
        sentences = self._split_sentences(text)
        if not sentences:
            return
        if len(sentences) > 1:
            logger.bind(tag=TAG).debug(
                f"[{self.device_id}] TTS 分句 → {len(sentences)} 段"
            )

        import time as _t
        try:
            for i, sentence in enumerate(sentences):
                if self.client_abort:
                    logger.bind(tag=TAG).info(
                        f"[{self.device_id}] TTS 被客户端打断 (第 {i+1}/{len(sentences)} 句)"
                    )
                    break
                if not sentence.strip():
                    continue

                # Notify device which sentence is about to be spoken
                self._send_text_sync(build_tts_sentence_start(sentence))
                logger.bind(tag=TAG).debug(
                    f"[{self.device_id}] TTS 句 [{i+1}/{len(sentences)}]: {sentence}"
                )

                # Generate WAV audio via TTS API
                t0 = _t.time()
                try:
                    wav_bytes = asyncio.run_coroutine_threadsafe(
                        self.tts.text_to_audio(sentence), self.loop
                    ).result(timeout=30)
                except Exception as e:
                    logger.bind(tag=TAG).error(f"[{self.device_id}] TTS error: {e}")
                    continue

                if not wav_bytes or len(wav_bytes) <= WAV_HEADER_SIZE:
                    logger.bind(tag=TAG).warning(
                        f"[{self.device_id}] TTS 返回空音频 (len={len(wav_bytes) if wav_bytes else 0})"
                    )
                    continue

                # Strip WAV header -> raw PCM
                pcm_data = wav_bytes[WAV_HEADER_SIZE:]

                # Encode PCM into opus frames
                opus_frames = pcm_to_opus_frames(
                    pcm_data,
                    sample_rate=self.output_sample_rate,
                    frame_duration_ms=self.frame_duration,
                )
                if not opus_frames:
                    continue
                logger.bind(tag=TAG).debug(
                    f"[{self.device_id}] TTS 句 [{i+1}/{len(sentences)}] "
                    f"合成完成 {int((_t.time() - t0) * 1000)}ms, "
                    f"opus={len(opus_frames)} frames, pcm={len(pcm_data)}B"
                )

                # Signal start of TTS audio stream (first sentence only).
                # Note: process_asr() already sends the initial tts_start so
                # the device leaves listening mode promptly. Re-send here only
                # if we weren't marked speaking (e.g. standalone plugin reply
                # that didn't go through ASR path).
                if i == 0 and not self.speaking:
                    self._send_text_sync(build_tts_start())
                    self.speaking = True

                # Stream each opus frame
                for j, frame in enumerate(opus_frames):
                    if self.client_abort:
                        break
                    timestamp = j * self.frame_duration
                    self._send_audio_sync(frame, timestamp)
        finally:
            # ALWAYS send tts_stop so the device exits listening/speaking state
            self.speaking = False
            self._send_text_sync(build_tts_stop())
            logger.bind(tag=TAG).info(f"[{self.device_id}] 🔊 TTS 播放结束")

    @staticmethod
    def _split_sentences(text: str, max_len: int = 100) -> list:
        """Split text into sentences suitable for TTS.

        Splits on Chinese/English punctuation, keeps each chunk under max_len chars.
        """
        import re
        # Split on sentence-ending punctuation
        parts = re.split(r'([。！？；\n.!?;])', text)

        sentences = []
        current = ""
        for part in parts:
            if not part:
                continue
            if current and len(current) + len(part) > max_len:
                sentences.append(current)
                current = part
            else:
                current += part
        if current.strip():
            sentences.append(current)

        # Further split any remaining long chunks
        result = []
        for s in sentences:
            while len(s) > max_len:
                # Find a comma or space to break at
                idx = -1
                for sep in ['，', '、', ',', ' ']:
                    idx = s.rfind(sep, 0, max_len)
                    if idx > 0:
                        break
                if idx <= 0:
                    idx = max_len
                result.append(s[:idx+1])
                s = s[idx+1:]
            if s.strip():
                result.append(s)

        return result

    # ------------------------------------------------------------------
    # Synchronous send wrappers  (for use from worker threads)
    # ------------------------------------------------------------------

    def _send_text_sync(self, text_json: str):
        """Send a JSON text message from a non-async context."""
        try:
            asyncio.run_coroutine_threadsafe(
                self.send_text(text_json), self.loop
            ).result(timeout=10)
        except Exception as e:
            logger.bind(tag=TAG).error(f"[{self.device_id}] send_text error: {e}")

    def _send_audio_sync(self, opus_frame: bytes, timestamp: int = 0):
        """Send an opus audio frame from a non-async context."""
        try:
            asyncio.run_coroutine_threadsafe(
                self.send_audio(opus_frame, timestamp), self.loop
            ).result(timeout=10)
        except Exception as e:
            logger.bind(tag=TAG).error(f"[{self.device_id}] send_audio error: {e}")

    # ------------------------------------------------------------------
    # Async send primitives
    # ------------------------------------------------------------------

    async def send_text(self, text_json: str):
        """Send a JSON text message to the device."""
        await self.websocket.send(text_json)

    async def send_audio(self, opus_frame: bytes, timestamp: int = 0):
        """Encode and send a single opus frame to the device."""
        frame = encode_audio_frame(opus_frame, self.protocol_version, timestamp)
        await self.websocket.send(frame)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    async def cleanup(self):
        """Release all resources when the connection ends."""
        logger.bind(tag=TAG).info(f"[{self.device_id}] Cleaning up")

        # Shut down the thread pool (don't block waiting for tasks)
        if self.executor:
            try:
                self.executor.shutdown(wait=False)
            except Exception as e:
                logger.bind(tag=TAG).error(
                    f"[{self.device_id}] Executor shutdown error: {e}"
                )
            self.executor = None

        # Close the WebSocket gracefully
        try:
            await self.websocket.close()
        except Exception:
            pass

        self.audio_buffer.clear()
        logger.bind(tag=TAG).info(f"[{self.device_id}] Resources released")
