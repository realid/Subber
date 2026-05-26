#!/usr/bin/env python3
"""Deploy Subber services to a remote macOS machine via SSH.

Usage: python3 deploy_macos.py [user@]host
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

WHISPER_MODEL_FILE = "ggml-large-v3.bin"
VAD_MODEL_FILE = "ggml-silero-v6.2.0.bin"
TRANSLATE_MODEL_FILE = "Sakura-Galtransl-14B-v3.8-Q4_K_M.gguf"
TRANSLATE_MODEL_REPO = "SakuraLLM/Sakura-GalTransl-14B-v3.8"
TRANSLATE_MODEL_ALIAS = "sakura-galtransl-14b"
PROJECT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_DIR / "config.yaml"
ssh_target = ""


def _ssh(cmd: str, **kw) -> subprocess.CompletedProcess:
    kw.setdefault("check", True); kw.setdefault("text", True); kw.setdefault("capture_output", True)
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh_target, cmd], **kw)

def _sh(cmd: str) -> str: return _ssh(cmd).stdout

def _sh_ok(cmd: str) -> bool:
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh_target, cmd], capture_output=True, text=True)
    return r.returncode == 0

def _scp(local: Path, remote_path: str) -> None:
    subprocess.run(["scp", str(local), f"{ssh_target}:{remote_path}"], check=True, capture_output=True, text=True)

def info(msg): print(f"  {msg}", flush=True)
def ok(msg): print(f"  [OK] {msg}", flush=True)
def warn(msg): print(f"  [WARN] {msg}", flush=True)
def die(msg): print(f"  [FAIL] {msg}", flush=True); sys.exit(1)


def preflight() -> None:
    ver = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh_target, "cmd /c ver 2>&1"], capture_output=True, text=True).stdout
    if "Windows" in ver or "Microsoft" in ver:
        die(f"目标是 Windows，请使用 deploy_windows.py {ssh_target}")

    uname = _sh("uname -s 2>/dev/null").strip()
    if "Darwin" not in uname: die(f"无法确认 macOS: {uname}")
    ok("macOS 确认")

    _sh("command -v python3 >/dev/null || echo NO_PYTHON")
    ok("Python 3 已确认")

    if not _sh_ok("command -v brew"):
        info("安装 Homebrew ...")
        _sh('/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"')
    ok("Homebrew 已就绪")

    metal = _sh("system_profiler SPDisplaysDataType 2>/dev/null | grep -q Metal && echo yes || echo no").strip()
    if metal == "yes": ok("Metal GPU 已确认")
    else: warn("无 Metal GPU，whisper-cli 使用 CPU 模式")

    print()


def main():
    global ssh_target
    if len(sys.argv) < 2:
        print(f"用法: python3 {Path(__file__).name} [user@]host"); return 1
    ssh_target = sys.argv[1]

    print(f"Subber — 部署到 macOS: {ssh_target}")
    print()

    print("[0/6] 环境检查")
    _sh("echo OK"); info("SSH 连接成功")
    preflight()

    root = _sh("echo ${HOME}/ai").strip()
    _sh(f"mkdir -p {root}/models {root}/whisper {root}/llama {root}/demucs/.venv")
    info(f"安装根: {root}")

    print("\n[1/6] whisper.cpp + 模型")
    if not _sh_ok("command -v whisper-cli"):
        info("brew install whisper-cpp ...")
        _sh("brew install whisper-cpp")
    ok("whisper-cli 已就绪")

    for repo, fname in [("ggerganov/whisper.cpp", WHISPER_MODEL_FILE), ("ggml-org/whisper-vad", VAD_MODEL_FILE)]:
        if not _sh_ok(f"test -f {root}/models/{fname}"):
            info(f"下载 {fname} ...")
            _sh(f"hf download {repo} {fname} --local-dir {root}/models --quiet")
        ok(f"模型: {fname}")

    print("\n[2/6] llama.cpp + 翻译模型")
    if not _sh_ok("command -v llama-server"):
        info("brew install llama.cpp ...")
        _sh("brew install llama.cpp")
    ok("llama-server 已就绪")

    if not _sh_ok(f"test -f {root}/models/{TRANSLATE_MODEL_FILE}"):
        info(f"下载 {TRANSLATE_MODEL_FILE} (~10 GB) ...")
        _sh(f"hf download {TRANSLATE_MODEL_REPO} {TRANSLATE_MODEL_FILE} --local-dir {root}/models --quiet")
    ok(f"翻译模型: {TRANSLATE_MODEL_FILE}")

    print("\n[3/6] Demucs")
    venv_py = f"{root}/demucs/.venv/bin/python3"
    if not _sh_ok(f"test -x {venv_py}"):
        _sh(f"python3 -m venv {root}/demucs/.venv")
        _sh(f"{venv_py} -m pip install demucs soundfile fastapi uvicorn -q")
    else:
        _sh(f"{venv_py} -m pip install fastapi uvicorn -q")
    ok(f"Demucs: {venv_py}")

    print("\n[4/6] 服务脚本 + launchd")
    whisper_dir = f"{root}/whisper"
    for fname in ["whisper_remote_service.py", "transcribe_srt_chunked.py"]:
        src = PROJECT_DIR / fname
        if src.exists(): _scp(src, f"{whisper_dir}/{fname}")

    _sh(f"cat > {whisper_dir}/start_whisper_service.sh << 'EOF'\n#!/bin/bash\nset -euo pipefail\npgrep -f whisper_remote_service.py >/dev/null 2>&1 && exit 0\ncd {whisper_dir}\nexport PYTHONIOENCODING=utf-8\nnohup {venv_py} {whisper_dir}/whisper_remote_service.py >> {whisper_dir}/whisper_service.log 2>&1 &\necho started\nEOF\nchmod +x {whisper_dir}/start_whisper_service.sh")

    ll_dir = f"{root}/llama"
    server = _sh("command -v llama-server").strip()
    model = f"{root}/models/{TRANSLATE_MODEL_FILE}"
    _sh(f"cat > {ll_dir}/start_translate.sh << 'EOF'\n#!/bin/bash\nset -euo pipefail\npgrep -f 'llama-server.*8081' >/dev/null 2>&1 && exit 0\nnohup {server} -m {model} --host 0.0.0.0 --port 8081 --alias {TRANSLATE_MODEL_ALIAS} --ctx-size 32768 --n-gpu-layers 99 --log-disable >> {ll_dir}/translate_server.log 2>&1 &\necho started\nEOF\nchmod +x {ll_dir}/start_translate.sh")
    _sh(f"cat > {ll_dir}/stop_translate.sh << 'EOF'\n#!/bin/bash\npkill -f 'llama-server.*8081' || true\nEOF\nchmod +x {ll_dir}/stop_translate.sh")

    for label, script in [("com.subber.whisper", f"{whisper_dir}/start_whisper_service.sh"),
                           ("com.subber.translate", f"{ll_dir}/start_translate.sh")]:
        plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
    <key>Label</key><string>{label}</string>
    <key>ProgramArguments</key><array><string>/bin/bash</string><string>{script}</string></array>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><true/>
</dict></plist>"""
        _sh(f"mkdir -p ~/Library/LaunchAgents && cat > ~/Library/LaunchAgents/{label}.plist << 'EOF'\n{plist}\nEOF")
        _sh(f"launchctl load -w ~/Library/LaunchAgents/{label}.plist")
    ok("launchd 已注册")

    print("\n[5/6] 更新 config.yaml")
    host = ssh_target.split("@")[-1]
    CONFIG_PATH.write_text(f"""# Subber configuration — auto-populated by deploy_macos.py.
whisper:
  remote:
    host: "{host}"
    port: 8082
    prefer: true
    require: true
    remote_root: "{whisper_dir}"
  model:
    file: "{WHISPER_MODEL_FILE}"
  vad:
    file: "{VAD_MODEL_FILE}"
  language: "ja"
  extra_args: "-bo 8 -bs 8 -sow -ml 42 -sns"
  quality:
    profile: "auto"
    threshold: auto
    min_silence_ms: auto
    speech_pad_ms: auto
    duplicate_window_ms: auto
    max_subtitle_seconds: 7
demucs:
  enable: true; model: "htdemucs_ft"; shifts: 1; overlap: 0.25
audio:
  filter: ""
  upload_format: "auto"
translate:
  api:
    base_url: "http://{host}:8081/v1"
    model: "{TRANSLATE_MODEL_ALIAS}"
    api_key: "test"
    stream: true
    ctx: 32768
  remote:
    host: "{host}"
    port: 8081
    prefer: true
    require: false
  model:
    file: "{TRANSLATE_MODEL_FILE}"
    alias: "{TRANSLATE_MODEL_ALIAS}"
  server:
    host: "127.0.0.1"; port: 8081; ctx: 32768; gpu_layers: "auto"; log: "./translate_server.log"
  batch:
    full_text_first: false; sentence_split: true; target_tokens: 8000; input_token_budget: 22528; context_reserve_tokens: 2048; max_batch_size: 80; retry_batch_size: 24
    max_tokens: "auto"; max_output_tokens: 24576; min_output_tokens: 1024; stream: true
  dialogue:
    gap_seconds: 2.0; hard_gap_seconds: 6.0; prev_context_lines: 12; next_context_lines: 6
  generation:
    temperature: 0.3; top_p: 0.8; top_k: 20; repeat_penalty: 1.05
remote_paths:
  whisper_root: "{whisper_dir}"; models_dir: "{root}/models"
  demucs_python: "{venv_py}"; demucs_jobs: "{root}/demucs/jobs"
  translate_start_script: "{ll_dir}/start_translate.sh"; translate_stop_script: "{ll_dir}/stop_translate.sh"
""", encoding="utf-8")
    ok(f"config.yaml 已更新")

    print("\n[6/6] 启动服务")
    _sh(f"bash {whisper_dir}/start_whisper_service.sh; bash {ll_dir}/start_translate.sh")
    ok("服务已启动")

    print(f"\n--- 部署完成 ---")
    print(f"Whisper:  http://{host}:8082")
    print(f"Translate: http://{host}:8081")


if __name__ == "__main__":
    raise SystemExit(main())
