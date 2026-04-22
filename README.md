# qRobotClaw Server

一个面向 ESP32 智能硬件的轻量语音后端，单 Python 进程同时提供 WebSocket 语音通道与 HTTP OTA / 视觉分析接口。

- 🧠 **LLM / VLM**：[OpenClaw](https://github.com/OpenClaw) Responses API
- 🎙 **ASR / TTS**：腾讯云
- 🔊 **VAD**：Silero ONNX
- 🔁 **流式**：LLM 边出边送 TTS，首字节延迟通常 ≤ 500 ms
- 🧩 **MCP**：内置 MCP 客户端，支持设备端工具调用（拍照、底盘控制、灯效等）
- 🔌 **零固件改动**：与 [xiaozhi-esp32](https://github.com/78/xiaozhi-esp32) 协议兼容，只需改设备端 OTA URL 指向本服务

---


## 特性

- ✅ 设备 WebSocket 语音主通道（`/openclaw/v1/`）
- ✅ HTTP OTA 接口（`/openclaw/ota/`），含固件版本比较与下载
- ✅ 视觉分析接口（`/mcp/vision/explain`），multipart 直连上游 VLM
- ✅ 流式 LLM → 流式 TTS，按句边合成边播
---

## 架构

```
┌─────────┐   WebSocket   ┌────────────────────────────────────┐
│ ESP32   │◀─────────────▶│        qrobotclaw server           │
│ 硬件    │    Opus PCM   │ ┌────────────────────────────────┐  │
└─────────┘               │ │ handle_audio (VAD + opus→PCM)  │  │
                          │ └───────────────┬────────────────┘  │
                          │                 ▼                   │
                          │ ┌────────────────────────────────┐  │
                          │ │ TencentASR.speech_to_text()    │  │
                          │ └───────────────┬────────────────┘  │
                          │                 ▼                   │
                          │ ┌────────────────────────────────┐  │   LLM (SSE stream)
                          │ │ OpenClawLLM.response_with_...  │◀─┼──────────────────▶  OpenClaw Gateway
                          │ └───────────────┬────────────────┘  │
                          │                 ▼                   │
                          │ ┌────────────────────────────────┐  │
                          │ │ tools.execute_tool() (MCP)     │──┼──▶  设备端 MCP 服务
                          │ └───────────────┬────────────────┘  │
                          │                 ▼                   │
                          │ ┌────────────────────────────────┐  │
                          │ │ TencentTTS → opus frames       │──┼──▶ (回送设备)
                          │ └────────────────────────────────┘  │
                          └────────────────────────────────────┘
```

- WebSocket 入口：`server/websocket_server.py` + `server/connection.py`
- HTTP 入口：`server/http_server.py` + `api/ota.py` + `api/vision.py`
- LLM 客户端：`llm/openclaw.py`（SSE `response_with_functions` + `ToolCallDelta` 适配）
- 音频：`audio/vad.py` · `audio/asr.py` · `audio/tts.py` · `audio/opus_utils.py`
- 工具：`tools/mcp_client.py` · `tools/tool_manager.py` · `tools/plugins.py`

---

## 快速开始

### 1. 环境

- Ubuntu 22.04 / Debian 12（或同代 Linux）
- Python ≥ 3.10（建议 3.12）

```bash
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip ffmpeg libopus-dev build-essential
```

### 2. 安装

```bash
git clone https://github.com/<your-org>/openclaw-server.git
cd openclaw-server
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. 配置

复制示例并填入凭据：

```bash
mkdir -p data
cp config.yaml data/.config.yaml
vim data/.config.yaml
```

必填字段：

| 字段 | 说明 |
|---|---|
| `server.websocket` | 设备将连接的 URL，例如 `ws://<公网IP>:8000/openclaw/v1/` |
| `server.vision_explain` | 视觉分析 URL，例如 `http://<公网IP>:8003/mcp/vision/explain` |
| `llm.base_url` | OpenClaw 网关地址（**端口由网关部署决定，非固定**） |
| `llm.api_key` | OpenClaw 网关 API key |
| `asr.appid / secret_id / secret_key` | 腾讯云 ASR 凭据 |
| `tts.appid / secret_id / secret_key` | 腾讯云 TTS 凭据 |

### 4. 启动

```bash
python app.py
```

看到下面四行即成功：

```
INFO  [main] OpenClaw Server starting... (log_level=DEBUG)
INFO  [main] WebSocket 地址: ws://<你的IP>:8000/openclaw/v1/
INFO  [websocket_server] WebSocket 服务器启动在 0.0.0.0:8000
INFO  [http_server] HTTP 服务器启动在 0.0.0.0:8003
```

### 5. 验证

```bash
# OTA 接口存活
curl http://127.0.0.1:8003/openclaw/ota/
# → OTA接口运行正常，向设备发送的websocket地址是：ws://...
```

### 6. 设备指向

改 ESP32 固件的 OTA URL 指向本服务。两种方法：

**编译期（推荐）**：`idf.py menuconfig → Xiaozhi Assistant → Default OTA URL`：

```
http://<你的IP>:8003/openclaw/ota/
```

**运行期**（不重刷固件）：在设备代码里写

在配网模式下，选择 `高级选项` -> `自定义OTA地址`，填入下面的地址
```cpp
http://<你的IP>:8003/openclaw/ota/");
```

设备下次启动就会连到本服务。

> 完整部署/运维文档请见 [`DEPLOY.md`](./DEPLOY.md)（含 systemd、Nginx TLS、升级、排障）。

---

## 配置参考

```yaml
server:
  ip: 0.0.0.0
  ws_port: 8000
  http_port: 8003
  websocket: ws://YOUR_PUBLIC_IP:8000/openclaw/v1/
  vision_explain: http://YOUR_PUBLIC_IP:8003/mcp/vision/explain

llm:
  base_url: http://127.0.0.1:PORT        # OpenClaw 网关，端口由部署决定
  api_key: <your-openclaw-key>
  agent_id: openclaw:main
  timeout: 300

asr:
  appid: "<tencent-appid>"
  secret_id: <tencent-sid>
  secret_key: <tencent-skey>

tts:
  appid: "<tencent-appid>"
  secret_id: <tencent-sid>
  secret_key: <tencent-skey>
  voice: "101027"
  sample_rate: 16000
  region: ap-guangzhou

vad:
  threshold: 0.5
  threshold_low: 0.3
  model_path: models/silero_vad.onnx
  min_silence_duration_ms: 200

log:
  level: DEBUG

exit_commands: ["退出", "关闭", "结束对话", "再见", "拜拜"]
```

字段覆盖顺序：`config.yaml` ← `data/.config.yaml`（深合并，后者优先）。

---

## 接口

### HTTP

| 方法 | 路径 | 用途 |
|---|---|---|
| `GET` | `/openclaw/ota/` | 存活探活，返回 `websocket` URL |
| `POST` | `/openclaw/ota/` | 设备 OTA 查询：返回服务器时间、websocket 配置、可选固件更新 |
| `POST` | `/openclaw/ota/activate` | 设备激活（简化实现，返回成功） |
| `GET` | `/openclaw/ota/download/{filename}` | 固件下载（需 `data/bin/*.bin`，文件名 `{model}_{version}.bin`） |
| `GET/POST` | `/mcp/vision/explain` | 视觉分析 multipart 入口（图片 + question） |

### WebSocket

| 路径 | 说明 |
|---|---|
| `/openclaw/v1/` | 语音主通道，消息类型：`hello` · `listen` · `abort` · `mcp` · `ping` |

二进制帧为 Opus PCM，支持协议 v1（裸）/ v2（16-byte 头）/ v3（4-byte 头），详见 `protocol/binary.py`。

---

## 目录结构

```
openclaw-server/
├── app.py                 # 入口：启动 WS + HTTP 两个 asyncio 服务
├── config.yaml            # 默认配置
├── requirements.txt
├── api/                   # HTTP 路由：OTA / 视觉分析
├── audio/                 # VAD / ASR / TTS / Opus 编解码
├── llm/                   # OpenClaw Responses API 客户端
├── models/                # silero_vad.onnx
├── protocol/              # 二进制帧、JSON 消息构建
├── server/                # WS / HTTP 服务 + 每设备会话管理
├── tools/                 # MCP 客户端、工具注册、内置插件
└── utils/                 # 日志、HMAC+JWT、prompt 构造
```

会话核心逻辑在 `server/connection.py`（约 750 行）。

---

## 流式 TTS 延迟实测

```
10:49:54.812  👤 用户: 今天天气怎么样？  (ASR 502ms)
10:49:55.201  ⚡ 首句送 TTS, 距 LLM 调用 388ms: 今天广州晴天，二十八度。
10:49:55.398  流式 TTS 句 合成 197ms opus=43 frames
10:49:55.990  🤖 LLM 返回 (1177ms) text_chars=42 tool_calls=0
```

从"说完话"到"听到回复首字节"通常在 **1.1~1.5 秒**（ASR ~500ms + LLM 首句 ~400ms + TTS ~200ms）。

---

## 开发

```bash
# 在虚拟环境里调试
source venv/bin/activate
python app.py

# 实时看对话要点
tail -F logs/server.log | grep --line-buffered -E '用户|助手|LLM|TTS|工具|WS 连接'

# 降噪观察（过滤 VAD 概率打印）
tail -F logs/server.log | grep --line-buffered -v 'VAD] chunk'
```

修改源码后 Ctrl+C 重启进程；没有热重载。

---

## Roadmap

- [ ] 流式 TTS：解决"工具调用时 LLM 先产出文本 → 工具结果再产文本"导致的"说两遍"问题
- [ ] 多用户并发稳定性长跑验证
- [ ] 更多内置插件（天气、HomeAssistant）
- [ ] 可选本地 ASR（FunASR / Sherpa-ONNX）以脱离腾讯云

---

## 致谢

- [xiaozhi-esp32](https://github.com/78/xiaozhi-esp32) — 设备端固件、协议设计
- [xiaozhi-esp32-server](https://github.com/xinnan-tech/xiaozhi-esp32-server) — 协议参考实现、VAD / ASR / TTS / MCP 的 Provider 设计
- [Silero VAD](https://github.com/snakers4/silero-vad) — 轻量 VAD 模型

---

## License

MIT
