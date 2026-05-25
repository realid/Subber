# CLAUDE.md

## 规则

**用户提问时只回答问题，不要顺手改代码。** 用户明确要求修改时才动手。问"为什么"就解释为什么，问"怎么回事"就排查原因，不要自己加戏。

## 项目

Subber — 多语种视频听译生成中文字幕。

## 坑

### macOS 文件系统大小写不敏感

APFS 默认大小写不敏感。`rm -rf subber` 会同时删除 `Subber` 目录。**永远不要用 `rm -rf` 清理同名的不同大小写目录**。用 `git clean -fd` 或在 Finder 里删。

### 部署脚本和 CLI 职责分离

- `deploy_windows.py` / `deploy_macos.py` — 独立部署脚本，SSH 到远端，探测环境，安装所有依赖，生成启动脚本，更新 config.yaml。**所有路径动态生成，不写死。**
- `subber/cli.py` — 只检查服务可达性，执行听译/翻译。**不做任何部署操作**（不 SCP、不 SSH 启动服务、不管计划任务）。

### 远端路径不是写死的

`D:\ai` 是部署脚本根据远端磁盘空间自动选的，不是硬编码。换了机器可能变成 `C:\ai` 或 `E:\ai`。所有远端路径只存在于远端机器上由部署脚本动态生成的 PS1 文件中，不存在于项目源码里。

### Windows PowerShell SSH 编码

从 macOS SSH 到 Windows PowerShell 时，`$` 符号会被 shell 吃掉。必须用 base64 编码的 `-EncodedCommand`（UTF-16-LE），或者用 `cmd /c` 包装。

### whisper.cpp 下载 URL 格式

GitHub release asset 命名格式：`whisper-cublas-{CUDA_VER}-bin-x64.zip`，不是 `whisper-bin-x64-cublas.zip`。最新版用 v1.8.4 + CUDA 12.4.0。

### Demucs 需要 CUDA 版 PyTorch

`pip install demucs` 默认装 CPU 版 PyTorch，运行时会报 `Torch not compiled with CUDA enabled`。必须先 `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121`。

### 计划任务用户账户

SYSTEM 账户的 `.cache` 目录和用户不同，Demucs 模型缓存找不到。计划任务用 `-UserId $env:USERNAME -LogonType Interactive`。

### Python 3.10+ union 类型标注

文件缺少 `from __future__ import annotations` 时，`X | None` 在运行时会被当作 `|` 运算符求值，报 `TypeError: unsupported operand type(s) for |`。

### hf download 非 UTF-8 输出

`hf download` 输出含 ANSI 进度条，`subprocess.run` 要用 `encoding="utf-8", errors="replace"`。

### 修改了远端脚本要重启服务

修改 `whisper_remote_service.py` 等文件后必须 `scp` 到远端然后重启服务。计划任务用 `schtasks /run /tn KotobaWhisper` 触发。

### XV874 测试文件

视频 `XV874.avi`（~1.3GB）不在 git 中（`.gitignore` 排除了 `*.avi`、`*.wav`、`*.srt`）。需要在项目目录准备测试视频。

## 常用命令

```bash
# 安装
pip install -e .
export PATH="$HOME/Src/Subber/.venv/bin:$PATH"

# 运行
subber movie.avi                    # 听译+翻译
DO_TRANSLATE=0 subber movie.wav     # 只听译
subber movie.ja.srt                 # 只翻译

# 部署
python3 deploy_windows.py --proxy http://proxy:8080 192.168.1.6
python3 deploy_macos.py 192.168.1.31

# 远端服务管理（SSH 到 Windows）
schtasks /run /tn KotobaWhisper     # 启动听译服务
schtasks /run /tn KotobaTranslate   # 启动翻译服务
taskkill /F /IM python.exe          # 停止听译服务
taskkill /F /IM llama-server.exe    # 停止翻译服务
```
