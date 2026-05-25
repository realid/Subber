# Subber

多语种视频听译 → 中文字幕，命令行工具。

## 用法

```bash
# 完整听译 + 翻译
subber movie.mp4

# 只听译
DO_TRANSLATE=0 subber movie.wav

# 只翻译已有字幕
subber movie.ja.srt

# 指定输出前缀
subber movie.mp4 ./out/movie

# 选择人声分离模式
subber movie.mp4 --demucs off     # 最快，不跑 Demucs
subber movie.mp4 --demucs fast    # 默认，htdemucs
subber movie.mp4 --demucs best    # 最慢，htdemucs_ft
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

VAD 可用 `whisper.quality.profile` 自动选择参数：

- `auto`: 未启用 Demucs 用 `normal`，启用 Demucs 用 `demucs`
- `normal`: 原始混音参数
- `demucs`: 人声分离后的防漏听参数
- `aggressive`: 更激进的防漏听参数
- `custom`: 使用 YAML/环境变量中写死的数值

`threshold`、`min_silence_ms`、`speech_pad_ms`、`duplicate_window_ms` 可设为 `auto`，也可写具体数字覆盖 profile。环境变量 `VAD_PROFILE`、`VAD_THRESHOLD`、`VAD_MIN_SILENCE_MS`、`VAD_SPEECH_PAD_MS`、`DUPLICATE_WINDOW_MS` 优先级更高。

长音频默认启用听译分段，避免整段 Whisper 在后半段上下文漂移。配置在 `whisper.segmentation`：

- `segment_seconds`: 目标段长，默认 `1200` 秒。
- `search_window_seconds`: 在目标切点前后寻找静音，默认 `60` 秒。
- `min_silence_ms`: 最短静音，默认 `700` ms。
- `silence_threshold_db`: 静音阈值，默认 `-40` dB。
- `overlap_seconds`: 分段重叠，默认 `20` 秒。

切点会优先落在静音中点；找不到静音才按目标时间硬切。每段独立调用 Whisper，输出时间轴会按段起点合并。

## 依赖

- Python 3.11+
- ffmpeg
- 远端: whisper.cpp + llama.cpp + CUDA/NVIDIA GPU
