from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

try:
    from rich.console import Console
except ImportError:
    Console = None

from .config import Config, config, load_config

# ── helpers ────────────────────────────────────────────────────────

_console = Console() if Console is not None and sys.stderr.isatty() else None
_script_dir = Path(__file__).resolve().parent.parent
_step_index = 0
_step_times: list[tuple[str, float]] = []
_child_pids: list[int] = []
_interrupted = False

VERSION = "0.1.0"


def _print(markup: str, *, style: str | None = None) -> None:
    if _console is not None:
        _console.print(markup, style=style)
    else:
        print(markup, flush=True)


def _banner() -> None:
    _print(f"[bold]Subber[/bold] [dim]{VERSION}[/dim]")
    _print("[dim]多语种视频听译 → 中文字幕[/dim]")
    print()


def _step(msg: str) -> None:
    global _step_index
    _step_index += 1
    print()
    _print(f"[bold blue][{_step_index}] {msg}[/bold blue]")


def _step_done(elapsed: float | None = None) -> None:
    if elapsed is not None:
        m, s = divmod(int(elapsed), 60)
        if m:
            _print(f"[dim]  ↳ {m}分{s}秒[/dim]")
        else:
            _print(f"[dim]  ↳ {s}秒[/dim]")


def _info(msg: str) -> None:
    _print(f"[dim]{msg}[/dim]")


def _ok(msg: str) -> None:
    _print(f"[green]✓ {msg}[/green]")


def _warn(msg: str) -> None:
    _print(f"[yellow]⚠ {msg}[/yellow]")


def _fail(msg: str) -> None:
    _print(f"[red]✗ {msg}[/red]")


def _format_duration(seconds: float) -> str:
    total = int(seconds)
    h, r = divmod(total, 3600)
    m, s = divmod(r, 60)
    if h:
        return f"{h}时{m}分{s}秒"
    if m:
        return f"{m}分{s}秒"
    return f"{s}秒"


def _check_cmd(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def _require_cmd(cmd: str) -> None:
    if not _check_cmd(cmd):
        _fail(f"找不到命令: {cmd}")
        sys.exit(1)


def _find_python() -> str:
    venv_python = _script_dir / ".venv" / "bin" / "python"
    if venv_python.is_file() and os.access(venv_python, os.X_OK):
        return str(venv_python)
    py = shutil.which("python3")
    if py:
        return py
    _fail("找不到 Python 解释器")
    sys.exit(1)


_PYTHON_BIN = _find_python()


def _run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(args, check=True, **kwargs)  # type: ignore[call-overload]
    except subprocess.CalledProcessError as e:
        _fail(f"命令失败: {' '.join(args)} (exit {e.returncode})")
        raise


def _run_child(args: list[str], **kwargs: object) -> subprocess.Popen:
    kwargs.setdefault("stdout", sys.stderr)
    kwargs.setdefault("stderr", subprocess.STDOUT)
    proc = subprocess.Popen(args, **kwargs)  # type: ignore[call-overload]
    _child_pids.append(proc.pid)
    return proc


def _ssh_target(host: str, user: str) -> str:
    return f"{user}@{host}"


def _ssh(host: str, user: str, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
           _ssh_target(host, user), *args]
    return subprocess.run(cmd, check=check, stdout=sys.stderr, stderr=subprocess.STDOUT)


def _ssh_background(host: str, user: str, *args: str) -> subprocess.Popen:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
           "-o", "ExitOnForwardFailure=yes", "-N",
           _ssh_target(host, user), *args]
    return _run_child(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _scp(local: str, remote_target: str) -> None:
    _run(["scp", local, remote_target])


def _http_get(url: str) -> httpx.Response:
    client = httpx.Client(trust_env=False, timeout=httpx.Timeout(5))
    try:
        return client.get(url)
    finally:
        client.close()


# ── input detection ────────────────────────────────────────────────

VIDEO_EXTS = {"mp4", "m4v", "mov", "mkv", "avi", "webm", "ts", "m2ts"}
AUDIO_EXTS = {"wav", "mp3", "m4a", "aac", "flac", "ogg", "opus", "wma"}


def _detect_input(path: str) -> str | None:
    ext = Path(path).suffix.lstrip(".").lower()
    if ext in VIDEO_EXTS:
        return "video"
    if ext in AUDIO_EXTS:
        return "audio"
    if ext == "srt":
        return "srt"
    return None


# ── audio extraction ───────────────────────────────────────────────

def _extract_audio(input_path: str, wav_path: str, cfg: Config) -> None:
    lower = Path(input_path).suffix.lower()
    if lower == ".wav":
        _step("准备 WAV 音频")
        _ok(f"直接使用输入 WAV: {input_path}")
        return

    demucs_enabled = cfg.demucs.enable and cfg.whisper.remote.prefer
    if demucs_enabled:
        _step("提取高质量 WAV")
        _info(f"输出: {wav_path}")
        _info("格式: 48k stereo PCM，供远程 Demucs 人声分离")
        ffmpeg_args: list[str] = []
        if cfg.audio.filter:
            ffmpeg_args += ["-af", cfg.audio.filter]
        _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-stats", "-y", "-nostdin",
              "-i", input_path, "-vn", *ffmpeg_args,
              "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", wav_path])
        _ok("高质量音频提取完成")
    else:
        _step("提取 16k mono WAV")
        _info(f"输出: {wav_path}")
        ffmpeg_args = []
        if cfg.audio.filter:
            ffmpeg_args += ["-af", cfg.audio.filter]
        _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-stats", "-y", "-nostdin",
              "-i", input_path, "-vn", *ffmpeg_args,
              "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", wav_path])
        _ok("音频提取完成")


# ── whisper service ────────────────────────────────────────────────

def _whisper_service_ready(url: str) -> bool:
    try:
        resp = _http_get(f"{url.rstrip('/')}/health")
        return resp.status_code == 200
    except Exception:
        return False


def _start_whisper_tunnel(cfg: Config) -> str:
    tunnel_url = f"http://127.0.0.1:{cfg.whisper.remote.tunnel_port}"
    if _whisper_service_ready(tunnel_url):
        return tunnel_url
    wc = cfg.whisper.remote
    _info(f"建立远程听译服务 SSH 隧道: {wc.user}@{wc.host}")
    proc = _ssh_background(
        wc.host, wc.user,
        "-L", f"127.0.0.1:{wc.tunnel_port}:127.0.0.1:{wc.port}",
    )
    time.sleep(1)
    return tunnel_url


def _deploy_whisper_service(cfg: Config) -> str:
    wc = cfg.whisper.remote
    rp = cfg.remote_paths
    base_url = f"http://{wc.host}:{wc.port}"

    if _whisper_service_ready(base_url):
        _ok(f"远程听译服务已就绪: {base_url}")
        return base_url

    local_service = _script_dir / "whisper_remote_service.py"
    local_start = _script_dir / "start_whisper_service.ps1"
    local_transcribe = _script_dir / "transcribe_srt_chunked.py"
    if not local_service.is_file() or not local_start.is_file() or not local_transcribe.is_file():
        _fail("找不到远程听译服务或听译脚本。")
        sys.exit(1)

    target = _ssh_target(wc.host, wc.user)
    _info(f"部署并启动远程听译服务: {target}")
    remote_root = rp.whisper_root
    _scp(str(local_service), f"{target}:{remote_root}/whisper_remote_service.py")
    _scp(str(local_transcribe), f"{target}:{remote_root}/transcribe_srt_chunked.py")
    _scp(str(local_start), f"{target}:{remote_root}/start_whisper_service.ps1")

    _ssh(wc.host, wc.user,
         f"powershell -NoProfile -ExecutionPolicy Bypass -File '{remote_root}/start_whisper_service.ps1'")

    for _ in range(20):
        if _whisper_service_ready(base_url):
            _ok(f"远程听译服务已就绪: {base_url}")
            return base_url
        time.sleep(1)

    _warn("远程听译服务直连不可用，尝试 SSH 隧道。")
    tunnel_url = _start_whisper_tunnel(cfg)
    for _ in range(5):
        if _whisper_service_ready(tunnel_url):
            _ok(f"远程听译服务隧道已就绪: {tunnel_url}")
            return tunnel_url
        time.sleep(1)

    _fail(f"远程听译服务未能连接: {base_url}")
    sys.exit(1)


def _run_remote_whisper(wav_path: str, ja_srt_path: str, cfg: Config) -> None:
    api_url = _deploy_whisper_service(cfg)
    _info(f"调用远程听译服务: {api_url}")

    client_script = _script_dir / "subber" / "remote_whisper_client.py"
    wq = cfg.whisper.quality
    dc = cfg.demucs
    args: list[str] = [
        _PYTHON_BIN, str(client_script), api_url, wav_path, ja_srt_path,
        "--model", cfg.whisper.model.file,
        "--vad-model", cfg.whisper.vad.file,
        "--language", cfg.whisper.language,
        "--vad-threshold", str(wq.threshold),
        "--vad-min-silence-ms", str(wq.min_silence_ms),
        "--vad-speech-pad-ms", str(wq.speech_pad_ms),
        "--duplicate-window-ms", str(wq.duplicate_window_ms),
        "--max-subtitle-seconds", str(wq.max_subtitle_seconds),
        "--demucs-enable", "1" if dc.enable else "0",
        "--demucs-model", dc.model,
        "--demucs-shifts", str(dc.shifts),
        "--demucs-overlap", str(dc.overlap),
        "--whisper-extra-args", cfg.whisper.extra_args,
    ]
    _run(args)


def _run_local_whisper(wav_path: str, ja_srt_path: str, cfg: Config) -> None:
    _step("定位听译模型")
    _info(f"Whisper: {cfg.whisper.model.repo} / {cfg.whisper.model.file}")
    whisper_model = subprocess.check_output(
        ["hf", "download", cfg.whisper.model.repo, cfg.whisper.model.file, "--quiet"],
        text=True,
    ).strip()
    _info(f"VAD: {cfg.whisper.vad.repo} / {cfg.whisper.vad.file}")
    vad_model = subprocess.check_output(
        ["hf", "download", cfg.whisper.vad.repo, cfg.whisper.vad.file, "--quiet"],
        text=True,
    ).strip()
    _ok(f"Whisper 模型: {whisper_model}")
    _ok(f"VAD 模型:     {vad_model}")

    _step("识别字幕")
    transcribe_script = _script_dir / "transcribe_srt_chunked.py"
    if not transcribe_script.is_file():
        _fail(f"找不到整段听译脚本: {transcribe_script}")
        sys.exit(1)

    wq = cfg.whisper.quality
    args = [
        _PYTHON_BIN, str(transcribe_script), wav_path, ja_srt_path,
        "--model", whisper_model,
        "--vad-model", vad_model,
        "--language", cfg.whisper.language,
        "--vad-threshold", str(wq.threshold),
        "--vad-min-silence-ms", str(wq.min_silence_ms),
        "--vad-speech-pad-ms", str(wq.speech_pad_ms),
        "--duplicate-window-ms", str(wq.duplicate_window_ms),
        "--max-subtitle-seconds", str(wq.max_subtitle_seconds),
    ]
    if cfg.whisper.no_gpu:
        args.append("--no-gpu")
    if cfg.whisper.extra_args:
        args += ["--whisper-extra-args", cfg.whisper.extra_args]
    _run(args)


# ── translate service ──────────────────────────────────────────────

def _translate_api_ready(url: str) -> bool:
    try:
        resp = _http_get(f"{url.rstrip('/')}/models")
        return resp.status_code == 200
    except Exception:
        return False


def _translate_api_ready_with_retries(url: str, attempts: int = 3, delay: float = 1.0) -> bool:
    for _ in range(attempts):
        if _translate_api_ready(url):
            return True
        time.sleep(delay)
    return False


def _start_remote_translate(cfg: Config) -> str | None:
    tc = cfg.translate.remote
    rp = cfg.remote_paths
    remote_url = f"http://{tc.host}:{tc.port}/v1"

    if _translate_api_ready_with_retries(remote_url, 3, 1):
        _ok(f"远程翻译模型服务已就绪: {remote_url}")
        return remote_url

    _info(f"远程翻译服务不可用，尝试启动: {tc.user}@{tc.host}")
    result = _ssh(
        tc.host, tc.user,
        f"powershell -NoProfile -ExecutionPolicy Bypass -File '{rp.translate_start_script}'",
        check=False,
    )
    if result.returncode != 0:
        _warn("无法通过 SSH 启动远程翻译服务，将回退本地。")
        return None

    for _ in range(tc.wait_seconds):
        if _translate_api_ready(remote_url):
            _ok(f"远程翻译模型服务已就绪: {remote_url}")
            return remote_url
        time.sleep(1)

    _warn("等待远程翻译服务超时，将回退本地。")
    return None


def _start_local_translate_server(cfg: Config) -> str:
    tc = cfg.translate
    local_url = f"http://{tc.server.host}:{tc.server.port}/v1"

    if _translate_api_ready(local_url):
        _ok(f"翻译模型服务已就绪: {local_url}")
        return local_url

    if not _check_cmd("curl"):
        _fail("找不到命令: curl，无法检测翻译服务状态。")
        sys.exit(1)

    _info("启动翻译模型服务...")
    log_path = Path(tc.server.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    custom_cmd = os.getenv("TRANSLATE_SERVER_CMD")
    if custom_cmd:
        log_fh = log_path.open("w")
        proc = subprocess.Popen(
            ["bash", "-lc", custom_cmd],
            stdout=log_fh, stderr=subprocess.STDOUT,
        )
        server_pid = proc.pid
        _child_pids.append(server_pid)
    else:
        _require_cmd("hf")
        _require_cmd("llama-server")
        model_path = os.getenv("TRANSLATE_MODEL_PATH")
        if not model_path:
            model_path = subprocess.check_output(
                ["hf", "download", tc.model.repo, tc.model.file, "--quiet"],
                text=True,
            ).strip()

        log_fh = log_path.open("w")
        proc = subprocess.Popen(
            ["llama-server",
             "-m", model_path,
             "--host", tc.server.host,
             "--port", str(tc.server.port),
             "--alias", tc.model.alias,
             "--ctx-size", str(tc.server.ctx),
             "--n-gpu-layers", str(tc.server.gpu_layers),
             "--log-disable"],
            stdout=log_fh, stderr=subprocess.STDOUT,
        )
        server_pid = proc.pid
        _child_pids.append(server_pid)

    _info(f"翻译模型服务 PID: {server_pid}")
    _info(f"翻译模型日志: {tc.server.log}")

    for _ in range(tc.server.wait_seconds):
        if _translate_api_ready(local_url):
            _ok(f"翻译模型服务已就绪: {local_url}")
            return local_url
        if proc.poll() is not None:
            _fail("翻译模型服务启动失败，日志如下:")
            tail = _script_dir / tc.server.log
            if tail.exists():
                lines = tail.read_text(encoding="utf-8", errors="replace").splitlines()
                for line in lines[-80:]:
                    print(line, file=sys.stderr)
            sys.exit(1)
        time.sleep(1)

    _fail("等待翻译模型服务超时，日志如下:")
    if log_path.exists():
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines[-80:]:
            print(line, file=sys.stderr)
    sys.exit(1)


def _ensure_translate_service(cfg: Config) -> str:
    tc = cfg.translate
    if not tc.server.auto_start:
        remote_url = f"http://{tc.remote.host}:{tc.remote.port}/v1"
        local_url = f"http://{tc.server.host}:{tc.server.port}/v1"
        if tc.remote.prefer and _translate_api_ready_with_retries(remote_url, 3, 1):
            _ok(f"远程翻译模型服务已就绪: {remote_url}")
            return remote_url
        if _translate_api_ready(local_url):
            _ok(f"翻译模型服务已就绪: {local_url}")
            return local_url
        return local_url

    remote_result = None
    if tc.remote.prefer:
        remote_result = _start_remote_translate(cfg)
        if remote_result:
            return remote_result

    if tc.remote.require:
        _fail("已要求使用远程翻译服务，但远程不可用，停止而不回退本地。")
        sys.exit(1)

    return _start_local_translate_server(cfg)


# ── cleanup ────────────────────────────────────────────────────────

def _cleanup() -> None:
    for pid in _child_pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    for pid in _child_pids:
        try:
            os.waitpid(pid, 0)
        except OSError:
            pass
    _child_pids.clear()


def _on_signal(signum: int, _frame: object) -> None:
    global _interrupted
    _interrupted = True
    print()
    _warn("收到中断信号，正在清理...")
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    _cleanup()
    sys.exit(130)


# ── translate env ──────────────────────────────────────────────────

def _export_translate_env(cfg: Config) -> None:
    tb = cfg.translate.batch
    td = cfg.translate.dialogue
    tg = cfg.translate.generation
    for k, v in [
        ("TRANSLATE_FULL_TEXT_FIRST", "1" if tb.full_text_first else "0"),
        ("TRANSLATE_TARGET_TOKENS", str(tb.target_tokens)),
        ("TRANSLATE_INPUT_TOKEN_BUDGET", str(tb.input_token_budget)),
        ("TRANSLATE_CONTEXT_RESERVE_TOKENS", str(tb.context_reserve_tokens)),
        ("TRANSLATE_MAX_BATCH_SIZE", str(tb.max_batch_size)),
        ("TRANSLATE_MAX_TOKENS", str(tb.max_tokens)),
        ("TRANSLATE_MAX_OUTPUT_TOKENS", str(tb.max_output_tokens)),
        ("TRANSLATE_MIN_OUTPUT_TOKENS", str(tb.min_output_tokens)),
        ("TRANSLATE_STREAM", "1" if tb.stream else "0"),
        ("TRANSLATE_PROMPT_OVERHEAD_TOKENS", str(tb.prompt_overhead_tokens)),
        ("TRANSLATE_PARTIAL_RETRY_RATIO", str(tb.partial_retry_ratio)),
        ("TRANSLATE_PARTIAL_RETRY_MIN_MISSING", str(tb.partial_retry_min_missing)),
        ("TRANSLATE_DIALOGUE_GAP_SECONDS", str(td.gap_seconds)),
        ("TRANSLATE_HARD_GAP_SECONDS", str(td.hard_gap_seconds)),
        ("TRANSLATE_PREV_CONTEXT_LINES", str(td.prev_context_lines)),
        ("TRANSLATE_NEXT_CONTEXT_LINES", str(td.next_context_lines)),
        ("TRANSLATE_TEMPERATURE", str(tg.temperature)),
        ("TRANSLATE_TOP_P", str(tg.top_p)),
        ("TRANSLATE_TOP_K", str(tg.top_k)),
        ("TRANSLATE_REPEAT_PENALTY", str(tg.repeat_penalty)),
        ("TRANSLATE_SERVER_CTX", str(cfg.translate.server.ctx)),
    ]:
        os.environ.setdefault(k, v)


def _remote_action(action: str) -> int:
    cfg = config
    tc = cfg.translate.remote
    rp = cfg.remote_paths
    remote_url = f"http://{tc.host}:{tc.port}/v1"

    if action == "status":
        if _translate_api_ready_with_retries(remote_url, 3, 1):
            _ok(f"远程翻译模型服务可用: {remote_url}")
            return 0
        _fail(f"远程翻译模型服务不可用: {remote_url}")
        return 1

    if action == "start":
        result = _start_remote_translate(cfg)
        return 0 if result else 1

    if action == "stop":
        _info(f"停止远程翻译模型服务: {tc.user}@{tc.host}")
        result = _ssh(
            tc.host, tc.user,
            f"powershell -NoProfile -ExecutionPolicy Bypass -File '{rp.translate_stop_script}'",
            check=False,
        )
        if result.returncode != 0:
            _warn("远程翻译服务停止命令执行失败。")
            return 1
        return 0

    return 0


# ── main ───────────────────────────────────────────────────────────

def main() -> int:
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    action = os.getenv("TRANSLATE_REMOTE_ACTION", "")
    if action in ("start", "stop", "status"):
        return _remote_action(action)

    parser = argparse.ArgumentParser(description="Subber — 多语种视频听译 -> 中文字幕")
    parser.add_argument("input", nargs="?", help="Input video/audio/srt file")
    parser.add_argument("prefix", nargs="?", help="Output prefix")
    args = parser.parse_args()

    if not args.input and not action:
        parser.print_help()
        return 1

    cfg = config
    input_path = args.input

    p = Path(input_path)
    if args.prefix:
        prefix = args.prefix
    else:
        stem = p.name
        if stem.endswith(".ja.srt"):
            prefix = str(p.with_suffix("").with_suffix(""))
        else:
            prefix = str(p.with_suffix(""))

    kind = _detect_input(input_path)
    do_transcribe = True
    do_translate = os.getenv("DO_TRANSLATE", "1") != "0"

    if kind == "srt":
        do_transcribe = False
    elif kind is None:
        _fail(f"不支持的输入类型: {input_path}")
        _fail("支持: 视频 mp4/mov/mkv/avi/webm/ts，音频 wav/mp3/m4a/aac/flac/ogg/opus/wma，字幕 srt。")
        return 1

    if not p.exists() and not (kind == "srt"):
        _fail(f"输入文件不存在: {input_path}")
        return 1

    if do_transcribe:
        _require_cmd("ffmpeg")
        if cfg.whisper.remote.prefer:
            _require_cmd("ssh")
            _require_cmd("scp")
        if not cfg.whisper.remote.prefer or not cfg.whisper.remote.require:
            _require_cmd("hf")
            _require_cmd("whisper-cli")

    wav_path = f"{prefix}.wav"
    ja_srt = input_path if kind == "srt" else f"{prefix}.ja.srt"
    zh_srt = f"{prefix}.zh.srt"

    _banner()

    mode = "听译+翻译" if (do_transcribe and do_translate) else ("只听译" if do_transcribe else "只翻译")
    demucs_info = f" + Demucs" if (do_transcribe and cfg.demucs.enable and cfg.whisper.remote.prefer) else ""
    _info(f"输入: {Path(input_path).name}  [{kind}, {mode}{demucs_info}]")
    target_svc = f"{cfg.whisper.remote.host}" if cfg.whisper.remote.prefer else "本地"
    _info(f"听译: {target_svc}:{cfg.whisper.remote.port}  |  翻译: {cfg.translate.remote.host}:{cfg.translate.remote.port}  |  模型: {cfg.whisper.model.file}")

    Path(prefix).parent.mkdir(parents=True, exist_ok=True)

    t_total_start = time.monotonic()
    if do_transcribe:
        if p.suffix.lower() == ".wav":
            wav_path = input_path
        else:
            _extract_audio(input_path, wav_path, cfg)

        _step("识别字幕")
        t0 = time.monotonic()
        if cfg.whisper.remote.prefer:
            try:
                _run_remote_whisper(wav_path, ja_srt, cfg)
            except SystemExit:
                raise
            except subprocess.CalledProcessError as e:
                msg = e.stderr.strip() if e.stderr else str(e)
                if len(msg) > 200:
                    msg = msg[:200] + "..."
                if cfg.whisper.remote.require:
                    _fail(f"远程听译失败: {msg}")
                    return 1
                _warn(f"远程听译失败，回退本地: {msg}")
                _run_local_whisper(wav_path, ja_srt, cfg)
        else:
            _run_local_whisper(wav_path, ja_srt, cfg)
        _step_done(time.monotonic() - t0)

    if do_translate:
        if not Path(ja_srt).exists():
            _fail(f"找不到字幕文件: {ja_srt}")
            return 1

        translate_script = _script_dir / "translate_srt_ja_to_zh.py"
        if not translate_script.is_file():
            _fail(f"找不到翻译脚本: {translate_script}")
            return 1

        _step("准备翻译服务")
        base_url = _ensure_translate_service(cfg)
        os.environ["OPENAI_BASE_URL"] = base_url
        os.environ.setdefault("OPENAI_API_KEY", "test")
        os.environ.setdefault("OPENAI_MODEL", cfg.translate.model.alias)
        _export_translate_env(cfg)

        _step("翻译中文字幕")
        t0 = time.monotonic()
        _run([_PYTHON_BIN, str(translate_script), ja_srt, zh_srt],
             env={**os.environ, "NO_PROXY": f"localhost,127.0.0.1,{cfg.translate.remote.host}"})
        _step_done(time.monotonic() - t0)

    total_elapsed = time.monotonic() - t_total_start
    print()
    _ok(f"完成 · 总耗时 {_format_duration(total_elapsed)}")
    if do_transcribe and Path(ja_srt).exists():
        content = Path(ja_srt).read_text(encoding="utf-8-sig")
        count = len([l for l in content.splitlines() if "-->" in l])
        print(f"  字幕:  {Path(ja_srt).name} ({count} 条)")
    if do_translate and Path(zh_srt).exists():
        print(f"  翻译:  {Path(zh_srt).name}")

    _cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
