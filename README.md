# Subber

多语种视频听译 → 中文字幕，命令行工具。

## 用法

```bash
# 完整听译 + 翻译
subber run movie.mp4

# 只听译
subber transcribe movie.wav

# 只翻译已有字幕
subber translate movie.ja.srt

# 只做人声分离，输出 movie.vocals.wav
subber demucs movie.wav

# 指定输出前缀
subber run movie.mp4 --output-prefix ./out/movie

# 多文件队列，按顺序串行处理
subber run *.mp4 --output-dir ./out

# 选择人声分离模式
subber run movie.mp4 --demucs off     # 最快，不跑 Demucs
subber run movie.mp4 --demucs fast    # htdemucs
subber run movie.mp4 --demucs best    # 最慢，htdemucs_ft
```

## 部署远端服务

```bash
# Windows 服务器
python3 deploy_windows.py --proxy http://proxy:8080 192.168.1.6

# macOS 服务器
python3 deploy_macos.py 192.168.1.31
```

## 配置

所有配置在 `config.yaml`，环境变量优先级更高。部署脚本会自动写入远端 IP 和路径。

CLI 输出默认最大宽度为 `110` 列，可用 `SUBBER_UI_MAX_WIDTH=100` 调整；终端更窄时会按当前终端宽度收缩。

Demucs 可用 `--demucs off|fast|best|custom` 或 `DEMUCS_MODE=off|fast|best|custom` 覆盖。

音频上传可用 `audio.upload_format` 或 `AUDIO_UPLOAD_FORMAT` 控制：

- `auto`: 默认值。启用 Demucs 时上传 48k stereo FLAC，远端再解码成 WAV；关闭 Demucs 时保持 16k mono WAV。
- `wav`: 保持旧行为，上传 WAV。
- `flac`: 准备音频时优先上传 FLAC。

翻译服务按 OpenAI-compatible Chat Completions provider 接入，客户端优先读取 `translate.api`：

```yaml
translate:
  api:
    base_url: "http://192.168.1.6:8081/v1"
    model: "sakura-galtransl-14b"
    api_key: "test"
    stream: true
    ctx: 32768
```

只要服务提供 `/v1/models` 和 `/v1/chat/completions`，后端可以是 llama.cpp、vLLM、SGLang 或其他兼容实现。旧的 `translate.remote/model/server` 仍保留给部署脚本和兼容配置使用。

客户端用子命令拆开评估：

- `run`: 全流程。视频/音频输入执行音频预处理、听译、翻译；SRT 输入只翻译。
- `demucs`: 只做人声分离，必须启用 Demucs，输出 `<prefix>.vocals.wav`。
- `transcribe`: 只做听译，支持视频/音频/`.vocals.wav`；是否做人声分离由 `--demucs` 或配置决定。
- `translate`: 只翻译已有 `.srt` / `.ja.srt`。

通用参数：

- `INPUT...`: 一个或多个输入文件，队列按顺序串行处理。
- `--output-dir DIR`: 多文件输出目录；每个文件使用自己的默认前缀。
- `--output-prefix PREFIX`: 单文件输出前缀，不能和 `--output-dir` 同时使用。
- `--fail-fast`: 队列中遇到第一个失败就停止。
- `--dry-run`: 只显示执行计划，不调用远端服务。
- `--whisper-api URL`: 覆盖远端听译服务，例如 `http://192.168.1.6:8082`。
- `--audio-upload auto|wav|flac`: 覆盖上传格式。
- `--translate-api URL`、`--translate-model MODEL`、`--translate-api-key-env ENV`、`--translate-stream on|off`、`--translate-ctx N`: 覆盖 OpenAI-compatible 翻译服务。

VAD 可用 `whisper.quality.profile` 自动选择参数：

- `auto`: 未启用 Demucs 用 `normal`，启用 Demucs 用 `demucs`
- `normal`: 原始混音参数
- `demucs`: 人声分离后的防漏听参数
- `aggressive`: 更激进的防漏听参数
- `custom`: 使用 YAML/环境变量中写死的数值

`threshold`、`min_silence_ms`、`speech_pad_ms`、`duplicate_window_ms` 可设为 `auto`，也可写具体数字覆盖 profile。环境变量 `VAD_PROFILE`、`VAD_THRESHOLD`、`VAD_MIN_SILENCE_MS`、`VAD_SPEECH_PAD_MS`、`DUPLICATE_WINDOW_MS` 优先级更高。

长音频默认启用听译分段，避免整段 Whisper 在后半段上下文漂移。配置在 `whisper.segmentation`：

- `segment_seconds`: 目标段长，默认 `900` 秒。
- `search_window_seconds`: 在目标切点前后寻找静音，默认 `60` 秒。
- `min_silence_ms`: 最短静音，默认 `700` ms。
- `silence_threshold_db`: 静音阈值，默认 `-40` dB。
- `overlap_seconds`: 分段重叠，默认 `30` 秒。

切点会优先落在静音中点；找不到静音才按目标时间硬切。每段独立调用 Whisper，输出时间轴会按段起点合并。

## 依赖

- Python 3.11+
- ffmpeg
- 远端: whisper.cpp + llama.cpp + CUDA/NVIDIA GPU
