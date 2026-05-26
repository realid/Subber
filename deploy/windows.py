#!/usr/bin/env python3
"""Deploy Subber services to a remote Windows machine via SSH.

Usage:
    python3 deploy_windows.py [--proxy PROXY] [user@]host

Run this on your LOCAL machine. The script will SSH to the Windows target,
auto-detect the environment, install everything, and update config.yaml.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

# ── constants ───────────────────────────────────────────────────────

DEMUCS_MODEL_NAME = "htdemucs_ft"

PROJECT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_DIR / "config.yaml"
PROXY = ""

# ── helpers ─────────────────────────────────────────────────────────

def _b64(code: str) -> str:
    return subprocess.check_output(
        [sys.executable, "-c",
         "import sys,base64; sys.stdout.write(base64.b64encode(sys.stdin.buffer.read()).decode())"],
        input=code.encode("utf-16-le"),
    ).decode()

def _ssh(ssh_target: str, command: str, **kw) -> subprocess.CompletedProcess:
    kw.setdefault("check", True); kw.setdefault("capture_output", True)
    kw.setdefault("encoding", "utf-8"); kw.setdefault("errors", "replace")
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh_target, command], **kw)

def _ps_runcode(ssh_target: str, code: str) -> str:
    return _ssh(ssh_target, f"powershell -NoProfile -EncodedCommand {_b64(code)}").stdout

def _ps_stream(ssh_target: str, code: str) -> int:
    proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh_target,
         f"powershell -NoProfile -EncodedCommand {_b64(code)}"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for line in proc.stdout:
        sys.stdout.write(line); sys.stdout.flush()
    return proc.wait()

def _scp(local: Path, ssh_target: str, remote_path: str) -> None:
    subprocess.run(["scp", str(local), f"{ssh_target}:{remote_path}"], check=True, capture_output=True, text=True)

def _proxy_env() -> str:
    return f"$env:HTTPS_PROXY='{PROXY}'; $env:HTTP_PROXY='{PROXY}'; $env:NO_PROXY='localhost,127.0.0.1'; " if PROXY else ""

def _iwr_proxy() -> str:
    return f" -Proxy '{PROXY}'" if PROXY else ""

def _check_exists(ssh_target: str, path: str) -> bool:
    return "True" in _ps_runcode(ssh_target, f"Test-Path '{path}'")

def info(msg): print(f"  {msg}", flush=True)
def ok(msg): print(f"  [OK] {msg}", flush=True)
def warn(msg): print(f"  [WARN] {msg}", flush=True)
def die(msg): print(f"  [FAIL] {msg}", flush=True); sys.exit(1)

# ── preflight ───────────────────────────────────────────────────────

def preflight(ssh_target: str) -> None:
    # OS
    def _ssh_maybe(cmd):
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh_target, cmd], capture_output=True, text=True)
        return r.stdout.strip()
    os_raw = _ssh_maybe("cmd /c ver") or _ssh_maybe("uname -s")
    info(f"OS: {os_raw}")
    if "Windows" in os_raw or "Microsoft" in os_raw:
        ok("Windows 确认")
    elif "Darwin" in os_raw:
        die("目标不是 Windows，请使用 deploy_macos.py")
    else:
        warn(f"OS 未识别: {os_raw}")

    # GPU
    gpu = _ps_runcode(ssh_target, r"""$n = Get-Command nvidia-smi -ErrorAction SilentlyContinue
$g = Get-CimInstance Win32_VideoController | Where-Object {$_.Name -like '*NVIDIA*' -or $_.Name -like '*RTX*'} | Select -First 1
if ($n) { try { $i = & nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>$null; Write-Output "CUDA:$i" } catch { Write-Output "CUDA:present" } }
elseif ($g) { Write-Output "NVIDIA:$($g.Name)" } else { Write-Output 'NONE' }""").strip()
    if gpu.startswith("CUDA:"): ok(f"GPU: {gpu[5:]}")
    elif gpu.startswith("NVIDIA:"): warn("NVIDIA GPU 检测到但无 nvidia-smi，GPU 加速可能不可用")
    else: warn("无 NVIDIA GPU，将使用 CPU 模式")

    # Disk
    disk = _ps_runcode(ssh_target, "$b='C';$bf=0;Get-PSDrive -PSProvider FileSystem|Where-Object{$_.Used -gt 0 -and $_.Name -match '^[A-Z]$'}|ForEach-Object{if($_.Free -gt $bf){$bf=$_.Free;$b=$_.Name}};Write-Output \"$b $([math]::Round($bf/1GB,1))\"")
    parts = disk.strip().split(); free_gb = float(parts[1]) if len(parts) > 1 else 0
    info(f"磁盘: {parts[0]}: ({free_gb:.0f} GB)")
    if free_gb < 30: warn(f"磁盘空间不足，需约 15 GB")

    # Python
    py = _ps_runcode(ssh_target, "$p=Get-Command python -ErrorAction SilentlyContinue;if($p){Write-Output $p.Source}").strip()
    if not py: die("未找到 Python 3.11+")
    ok(f"Python: {py}")

    # hf
    hf = _ps_runcode(ssh_target, "$p=Get-Command hf -ErrorAction SilentlyContinue;if($p){Write-Output $p.Source}else{Write-Output ''}").strip()
    if hf: ok(f"huggingface-cli: {hf}")
    else:
        info("安装 huggingface-cli ...")
        _ps_runcode(ssh_target, "python -m pip install huggingface-hub[cli] -q; Write-Output 'OK'")
        ok("huggingface-cli 已安装")

    # Network
    net = _ps_runcode(ssh_target, f"{_proxy_env()}$ok=$false;try{{$r=Invoke-WebRequest -Uri 'https://huggingface.co' -TimeoutSec 5 -UseBasicParsing{_iwr_proxy()};$ok=($r.StatusCode -eq 200)}}catch{{}};if($ok){{Write-Output 'OK'}}else{{Write-Output 'BLOCKED'}}").strip()
    if net == "OK": ok("网络: 可访问 huggingface.co")
    else:
        if PROXY: warn(f"代理 {PROXY} 无法访问外网")
        else: warn("无外网访问，模型下载将失败。请指定 --proxy 或手动下载模型。")

    print()

# ── install steps ───────────────────────────────────────────────────

def detect_root(ssh_target: str) -> str:
    disk = _ps_runcode(ssh_target, "$b='C';$bf=0;Get-PSDrive -PSProvider FileSystem|Where-Object{$_.Used -gt 0 -and $_.Name -match '^[A-Z]$'}|ForEach-Object{if($_.Free -gt $bf){$bf=$_.Free;$b=$_.Name}};Write-Output $b").strip()
    return f"{disk}:/ai"

def ensure_whisper(ssh_target: str, root: str) -> str:
    """Whisper is now served via faster-whisper (Python lib) in the Demucs venv.
    The model is downloaded by ensure_llama as part of translate model setup."""
    model_dir = f"{root}/models/faster-whisper-large-v3"
    if not _check_exists(ssh_target, f"{model_dir}/model.bin"):
        info("下载 faster-whisper 模型 (~3 GB) ...")
        if _ps_stream(ssh_target, f"{_proxy_env()}$env:HF_ENDPOINT='https://hf-mirror.com'; $env:PYTHONIOENCODING='utf-8';hf download Systran/faster-whisper-large-v3 --local-dir {model_dir}") != 0:
            die("faster-whisper 模型下载失败")
    ok(f"faster-whisper 模型: {model_dir}")
    return model_dir

def ensure_demucs(ssh_target: str, root: str) -> str:
    venv_python = f"{root}/demucs/.venv/Scripts/python.exe"
    model_ok = _check_exists(ssh_target, f"{root}/demucs/.cache/torch/hub/checkpoints/{DEMUCS_MODEL_NAME}.pt")
    # Actually check torch cache
    model_ok = "True" in _ps_runcode(ssh_target, f"(Test-Path \"$env:USERPROFILE/.cache/torch/hub/checkpoints/*{DEMUCS_MODEL_NAME}*\")").strip()

    if _check_exists(ssh_target, venv_python) and model_ok:
        ok(f"Demucs: {venv_python}")
        return venv_python

    if not _check_exists(ssh_target, venv_python):
        info("创建 Demucs 虚拟环境 ...")
        if _ps_stream(ssh_target, f"""New-Item -ItemType Directory -Force -Path '{root}/demucs' | Out-Null
python -m venv '{root}/demucs/.venv'
& '{venv_python}' -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121 -q
& '{venv_python}' -m pip install demucs soundfile fastapi uvicorn faster-whisper -q
Write-Output 'OK'""") != 0:
            die("Demucs 安装失败")
    else:
        _ps_runcode(ssh_target, f"& '{venv_python}' -m pip install fastapi uvicorn faster-whisper -q")

    if not model_ok:
        info(f"下载 Demucs 模型 {DEMUCS_MODEL_NAME} (~80 MB) ...")
        if _ps_stream(ssh_target, f"{_proxy_env()}$env:PYTHONIOENCODING='utf-8'; & '{venv_python}' -c \"from demucs import pretrained; pretrained.get_model('{DEMUCS_MODEL_NAME}'); print('OK')\"") != 0:
            die("Demucs 模型下载失败")

    ok(f"Demucs: {venv_python}")
    return venv_python

def deploy_scripts(ssh_target: str, root: str, venv_python: str) -> None:
    """SCP service files to remote."""
    whisper_dir = f"{root}/whisper"
    server_dir = f"{whisper_dir}/server"
    _ps_runcode(ssh_target, f"New-Item -ItemType Directory -Force -Path '{server_dir}' | Out-Null")

    for mod in ["__init__.py", "main.py", "jobs.py", "audio.py", "engines.py"]:
        src = PROJECT_DIR / "server" / mod
        if src.exists():
            _scp(src, ssh_target, f"{server_dir}/{mod}")

    for script in ["transcribe_srt_chunked.py"]:
        src = PROJECT_DIR / "tools" / script
        if src.exists():
            _scp(src, ssh_target, f"{whisper_dir}/{script}")

    ok("server/ + tools → 远端")


def ensure_nssm(ssh_target: str) -> str:
    """Install NSSM via winget if not present."""
    found = _ps_runcode(ssh_target, "$p=Get-Command nssm -ErrorAction SilentlyContinue;if($p){Write-Output $p.Source}").strip()
    if found:
        ok(f"nssm: {found}")
        return "nssm"
    info("安装 NSSM (winget) ...")
    _ps_stream(ssh_target, "winget install --id NSSM.NSSM --accept-package-agreements --accept-source-agreements")
    ok("nssm 已安装")
    return "nssm"


def install_services(ssh_target: str, root: str, venv_python: str) -> None:
    """Install Whisper Windows service via NSSM (auto-start, auto-restart on crash)."""
    whisper_dir = f"{root}/whisper"

    # Remove old scheduled tasks if they exist
    _ps_runcode(ssh_target, "Get-ScheduledTask -TaskName 'KotobaWhisper','KotobaTranslate' -ErrorAction SilentlyContinue | Unregister-ScheduledTask -Confirm:`$false")

    services = [
        ("KotobaWhisper", venv_python, "-m server.main", whisper_dir, f"{whisper_dir}/whisper_service.log"),
    ]
    for svc_name, exe, args, work_dir, log_path in services:
        cmd = (f"nssm install {svc_name} '{exe}' {args}; "
               f"nssm set {svc_name} AppDirectory '{work_dir}'; "
               f"nssm set {svc_name} AppStdout '{log_path}'; "
               f"nssm set {svc_name} AppStderr '{log_path}'; "
               f"nssm set {svc_name} AppRotateFiles 1; "
               f"nssm set {svc_name} AppRotateBytes 10485760; "
               f"nssm set {svc_name} Start SERVICE_AUTO_START; "
               f"Write-Output 'OK'")
        result = _ps_runcode(ssh_target, cmd).strip()
        if "OK" in result:
            ok(f"服务: {svc_name}")
        else:
            _ps_runcode(ssh_target,
                        f"nssm set {svc_name} Application '{exe}'; "
                        f"nssm set {svc_name} AppParameters '{args}'; "
                        f"nssm set {svc_name} AppDirectory '{work_dir}'; "
                        f"Write-Output 'OK'")
            ok(f"服务已更新: {svc_name}")

def update_config(host: str, root: str) -> None:
    whisper_root = f"{root}/whisper"
    models_dir = f"{root}/models"
    demucs_python = f"{root}/demucs/.venv/Scripts/python.exe"
    CONFIG_PATH.write_text(f"""# Subber configuration — auto-populated by deploy_windows.py.
# Every value can be overridden by an environment variable (env var wins over YAML).

whisper:
  remote:
    host: "{host}"
    port: 8082
    user: "{ssh_target.split('@')[-1]}"
    tunnel_port: 18082
    prefer: true
    require: true
    remote_root: "{whisper_root}"
  model:
    repo: "Systran/faster-whisper-large-v3"
    name: "large-v3"
    language: "ja"
  quality:
    profile: "auto"
    threshold: auto
    min_silence_ms: auto
    speech_pad_ms: auto
    duplicate_window_ms: auto
    max_subtitle_seconds: 7

demucs:
  enable: true
  model: "{DEMUCS_MODEL_NAME}"
  shifts: 1
  overlap: 0.25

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
    user: "{ssh_target.split('@')[-1]}"
    tunnel_port: 18081
    prefer: true
    require: false
    wait_seconds: 90
    stop_on_exit: false
  model:
    repo: "{TRANSLATE_MODEL_REPO}"
    file: "{TRANSLATE_MODEL_FILE}"
    alias: "{TRANSLATE_MODEL_ALIAS}"
  server:
    auto_start: true
    host: "127.0.0.1"
    port: 8081
    ctx: 32768
    gpu_layers: "auto"
    wait_seconds: 180
    log: "./translate_server.log"
  batch:
    full_text_first: false
    sentence_split: true
    target_tokens: 8000
    input_token_budget: 22528
    context_reserve_tokens: 2048
    max_batch_size: 80
    retry_batch_size: 24
    max_tokens: "auto"
    max_output_tokens: 24576
    min_output_tokens: 1024
    stream: true
    prompt_overhead_tokens: 360
    partial_retry_ratio: 0.10
    partial_retry_min_missing: 8
  dialogue:
    gap_seconds: 2.0
    hard_gap_seconds: 6.0
    prev_context_lines: 12
    next_context_lines: 6
  generation:
    temperature: 0.3
    top_p: 0.8
    top_k: 20
    repeat_penalty: 1.05

remote_paths:
  whisper_root: "{whisper_root}"
  models_dir: "{models_dir}"
  demucs_python: "{demucs_python}"
  demucs_jobs: "{root}/demucs/jobs"
""", encoding="utf-8")
    ok(f"config.yaml 已更新: {CONFIG_PATH}")

# ── main ─────────────────────────────────────────────────────────────

def main():
    global PROXY, ssh_target
    parser = argparse.ArgumentParser(description="Subber — 部署到远程 Windows")
    parser.add_argument("target", help="SSH 目标 [user@]host")
    parser.add_argument("--proxy", default="", help="代理地址，如 http://proxy:8080")
    args = parser.parse_args()
    PROXY = args.proxy
    ssh_target = args.target

    print(f"Subber — 部署到 Windows: {ssh_target}")
    if PROXY: print(f"代理: {PROXY}")
    print()

    # Preflight
    print("[0/8] 环境检查")
    try:
        _ssh(ssh_target, "echo OK")
        info("SSH 连接成功")
    except Exception as e:
        die(f"SSH 连接失败: {e}")
    preflight(ssh_target)

    # 1. Disk
    print("[1/8] 选择安装磁盘")
    root = detect_root(ssh_target)

    # 2. Whisper
    print("\n[2/7] 安装 faster-whisper 模型")
    ensure_whisper(ssh_target, root)

    # 3. Demucs
    print("\n[3/7] 安装 Demucs 人声分离")
    venv_python = ensure_demucs(ssh_target, root)

    # 4. SCP + NSSM
    print("\n[4/7] 部署服务代码 + NSSM")
    deploy_scripts(ssh_target, root, venv_python)
    ensure_nssm(ssh_target)

    # 5. Services
    print("\n[5/7] 安装 Windows 服务")
    install_services(ssh_target, root, venv_python)

    # 6. Config
    print("\n[6/7] 更新 config.yaml")
    update_config(ssh_target.split("@")[-1], root)

    # 7. Firewall + Start
    print("\n[7/7] 防火墙 + 启动服务")
    for port, name in [(8082, "Subber Whisper 8082")]:
        result = _ps_runcode(ssh_target, f"""$rule = Get-NetFirewallRule -DisplayName '{name}' -ErrorAction SilentlyContinue
if ($rule) {{ Write-Output 'exists' }} else {{
    New-NetFirewallRule -DisplayName '{name}' -Direction Inbound -Protocol TCP -LocalPort {port} -Action Allow | Out-Null
    Write-Output 'created'
}}""").strip()
        if "exists" in result: ok(f"防火墙: {name}")
        else: ok(f"防火墙已创建: {name}")

    _ps_runcode(ssh_target, "nssm start KotobaWhisper 2>$null; Write-Output 'OK'")
    ok("服务已启动")

    host = ssh_target.split("@")[-1]
    print(f"\n--- 部署完成 ---")
    print(f"Whisper:  http://{host}:8082")
    print(f"Config:  {CONFIG_PATH}")
    print(f"\n远端管理: ssh {ssh_target}")
    print(f"  启动: nssm start KotobaWhisper")
    print(f"  停止: nssm stop KotobaWhisper")
    print(f"  状态: nssm status KotobaWhisper")
    print(f"  停止: nssm stop KotobaWhisper")
    print(f"  状态: nssm status KotobaWhisper")
    return 0

ssh_target = ""
if __name__ == "__main__":
    raise SystemExit(main())
