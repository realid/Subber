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

## 依赖

- Python 3.11+
- ffmpeg
- 远端: whisper.cpp + llama.cpp + CUDA/NVIDIA GPU
