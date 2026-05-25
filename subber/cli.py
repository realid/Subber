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
    from rich.panel import Panel
    from rich.table import Table
    from rich.rule import Rule
    from rich.box import ROUNDED
except ImportError:
    Console = None
    Panel = None
    Table = None
    Rule = None
    ROUNDED = None

from .config import Config, config, load_config, resolve_whisper_quality
from .ui import ui_width

# ── helpers ────────────────────────────────────────────────────────

_console = Console(width=ui_width()) if Console is not None and sys.stderr.isatty() else None
_script_dir = Path(__file__).resolve().parent.parent
_step_index = 0

VERSION = "0.1.0"


def _print(markup: str, *, style: str | None = None) -> None:
    if _console is not None:
        _console.print(markup, style=style)
    else:
        # Strip Rich/ANSI markup for plain terminal
        import re
        plain = re.sub(r"\[/?\w+\s*\]", "", markup)
        plain = re.sub(r"\[/?\w+\]", "", plain)
        plain = re.sub(r"\[dim\]|\[/dim\]|\[bold\]|\[/bold\]|\[green\]|\[/green\]|\[red\]|\[/red\]|\[yellow\]|\[/yellow\]|\[blue\]|\[/blue\]|\[bold blue\]|\[/bold blue\]", "", plain)
        print(plain, flush=True)


def _banner() -> None:
    if _console is not None and Panel is not None:
        title = f"[bold]Subber[/bold] [dim]{VERSION}[/dim]"
        subtitle = "[dim]多语种视频听译 → 中文字幕[/dim]"
        _console.print(Panel(f"{title}\n{subtitle}", box=ROUNDED))
    else:
        _print(f"[bold]Subber[/bold] [dim]{VERSION}[/dim]")
        _print("[dim]多语种视频听译 → 中文字幕[/dim]")
    print()


def _step(msg: str, *, number: int | None = None) -> None:
    global _step_index
    if number is None:
        _step_index += 1
        number = _step_index
    else:
        _step_index = max(_step_index, number)
    if _console is not None and Rule is not None:
        _console.print(Rule(f"[bold blue]{number}. {msg}[/bold blue]"))
    else:
        print()
        _print(f"[bold blue][{number}] {msg}[/bold blue]")


def _step_done(elapsed: float | None = None) -> None:
    if elapsed is not None:
        m, s = divmod(int(elapsed), 60)
        if m:
            _print(f"[dim]  ↳ {m}分{s}秒[/dim]")
        else:
            _print(f"[dim]  ↳ {s}秒[/dim]")


def _summary_table(rows: list[tuple[str, str]]) -> None:
    if _console is not None and Table is not None:
        table = Table(box=None, show_header=False, padding=(0, 2, 0, 0))
        table.add_column(style="dim", justify="right")
        table.add_column(style="")
        for key, val in rows:
            table.add_row(key, val)
        _console.print(table)
    else:
        for key, val in rows:
            print(f"  {key}: {val}")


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


def _apply_demucs_mode(cfg: Config, mode: str | None) -> None:
    selected = (mode or cfg.demucs.mode).strip().lower()
    if selected not in {"off", "fast", "best", "custom"}:
        _fail(f"不支持的 Demucs 模式: {selected}")
        sys.exit(1)
    cfg.demucs.mode = selected
    cfg.demucs.enable = selected != "off"
    if selected in {"fast", "best"}:
        preset = cfg.demucs.presets[selected]
        cfg.demucs.model = preset.model
        cfg.demucs.shifts = preset.shifts
        cfg.demucs.overlap = preset.overlap


def _demucs_label(cfg: Config) -> str:
    if not cfg.demucs.enable:
        return "off"
    return f"{cfg.demucs.mode} ({cfg.demucs.model}, shifts={cfg.demucs.shifts}, overlap={cfg.demucs.overlap})"


def _vad_label(cfg: Config) -> str:
    q = cfg.whisper.quality
    profile = q.profile
    resolved = q.resolved_profile
    profile_text = f"{profile} -> {resolved}" if profile == "auto" else resolved
    return (
        f"profile {profile_text}, threshold={q.threshold}, "
        f"min_silence={q.min_silence_ms}ms, pad={q.speech_pad_ms}ms, "
        f"dedupe={q.duplicate_window_ms}ms, max_subtitle={q.max_subtitle_seconds}s"
    )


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


_PYTHON_BIN: str | None = None


def _python_bin() -> str:
    global _PYTHON_BIN
    if _PYTHON_BIN is None:
        _PYTHON_BIN = _find_python()
    return _PYTHON_BIN


def _run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(args, check=True, **kwargs)  # type: ignore[call-overload]
    except subprocess.CalledProcessError as e:
        msg = (e.stderr or "").strip()
        if not msg:
            msg = f"exit {e.returncode}"
        if len(msg) > 300:
            msg = msg[:300] + "..."
        _fail(msg)
        sys.exit(e.returncode)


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


def _is_vocals_wav(path: Path) -> bool:
    return path.name.lower().endswith(".vocals.wav")


def _default_prefix(path: Path) -> str:
    name = path.name
    lower = name.lower()
    if lower.endswith(".ja.srt"):
        return str(path.with_suffix("").with_suffix(""))
    if lower.endswith(".vocals.wav"):
        return str(path.with_name(name[:-len(".vocals.wav")]))
    return str(path.with_suffix(""))


def _vocals_output_path(ja_srt_path: str) -> Path:
    ja_srt = Path(ja_srt_path)
    if ja_srt.name.endswith(".ja.srt"):
        return ja_srt.with_name(f"{ja_srt.name[:-7]}.vocals.wav")
    return ja_srt.with_suffix(".vocals.wav")


def _srt_has_captions(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    return "-->" in text


# ── audio extraction ───────────────────────────────────────────────

def _upload_format(cfg: Config) -> str:
    value = str(cfg.audio.upload_format or "auto").strip().lower()
    if value == "auto":
        return "flac" if (cfg.demucs.enable and cfg.whisper.remote.prefer) else "wav"
    if value in {"flac", "wav"}:
        return value
    return "wav"


def _prepare_audio(input_path: str, prefix: str, cfg: Config) -> str:
    lower = Path(input_path).suffix.lower()
    upload_format = _upload_format(cfg)
    demucs_enabled = cfg.demucs.enable and cfg.whisper.remote.prefer

    if lower == ".wav" and not demucs_enabled:
        _ok(f"直接使用输入 WAV: {input_path}")
        return input_path

    if demucs_enabled:
        if upload_format == "flac":
            upload_path = f"{prefix}.flac"
            _info(f"本地提取: 48k stereo FLAC -> {Path(upload_path).name}")
            ffmpeg_args: list[str] = []
            if cfg.audio.filter:
                ffmpeg_args += ["-af", cfg.audio.filter]
            _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-stats", "-y", "-nostdin",
                  "-i", input_path, "-vn", *ffmpeg_args,
                  "-ar", "48000", "-ac", "2", "-c:a", "flac", upload_path])
            _ok("高质量音频提取完成")
            return upload_path
        upload_path = f"{prefix}.wav"
        _info(f"本地提取: 48k stereo WAV -> {Path(upload_path).name}")
        ffmpeg_args: list[str] = []
        if cfg.audio.filter:
            ffmpeg_args += ["-af", cfg.audio.filter]
        _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-stats", "-y", "-nostdin",
              "-i", input_path, "-vn", *ffmpeg_args,
              "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", upload_path])
        _ok("高质量音频提取完成")
        return upload_path

    upload_path = f"{prefix}.wav"
    _info(f"本地提取: 16k mono WAV -> {Path(upload_path).name}")
    ffmpeg_args = []
    if cfg.audio.filter:
        ffmpeg_args += ["-af", cfg.audio.filter]
    _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-stats", "-y", "-nostdin",
          "-i", input_path, "-vn", *ffmpeg_args,
          "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", upload_path])
    _ok("音频提取完成")
    return upload_path


# ── service health ─────────────────────────────────────────────────

def _whisper_ready(cfg: Config) -> str | None:
    """Check if remote Whisper service is reachable. Returns API URL or None."""
    url = f"http://{cfg.whisper.remote.host}:{cfg.whisper.remote.port}"
    wait_seconds = float(os.getenv("WHISPER_HEALTH_WAIT_SECONDS", "30"))
    deadline = time.monotonic() + wait_seconds
    warned = False
    while True:
        try:
            resp = _http_get(f"{url}/health")
            if resp.status_code == 200:
                return url
        except Exception:
            pass
        if time.monotonic() >= deadline:
            return None
        if not warned:
            _warn(f"听译服务暂时无响应，继续直连重试: {url}")
            warned = True
        time.sleep(2)


def _translate_ready(cfg: Config) -> str | None:
    """Check if remote translate API is reachable. Returns API URL or None."""
    url = f"http://{cfg.translate.remote.host}:{cfg.translate.remote.port}/v1"
    try:
        resp = _http_get(f"{url}/models")
        if resp.status_code == 200:
            return url
    except Exception:
        pass
    return None


# ── whisper ────────────────────────────────────────────────────────

def _run_remote_whisper(
    wav_path: str,
    ja_srt_path: str,
    cfg: Config,
    api_url: str,
    *,
    job_mode: str = "transcribe",
) -> None:
    client_script = _script_dir / "subber" / "remote_whisper_client.py"
    wq = cfg.whisper.quality
    sg = cfg.whisper.segmentation
    dc = cfg.demucs
    audio_output = _vocals_output_path(ja_srt_path)
    args: list[str] = [
        _python_bin(), str(client_script), api_url,
        wav_path, ja_srt_path,
        "--model", cfg.whisper.model.file,
        "--vad-model", cfg.whisper.vad.file,
        "--language", cfg.whisper.language,
        "--vad-threshold", str(wq.threshold),
        "--vad-min-silence-ms", str(wq.min_silence_ms),
        "--vad-speech-pad-ms", str(wq.speech_pad_ms),
        "--duplicate-window-ms", str(wq.duplicate_window_ms),
        "--max-subtitle-seconds", str(wq.max_subtitle_seconds),
        "--segment-enable", "1" if sg.enable else "0",
        "--segment-seconds", str(sg.segment_seconds),
        "--segment-search-window-seconds", str(sg.search_window_seconds),
        "--segment-min-silence-ms", str(sg.min_silence_ms),
        "--segment-silence-threshold-db", str(sg.silence_threshold_db),
        "--segment-overlap-seconds", str(sg.overlap_seconds),
        "--demucs-enable", "1" if dc.enable else "0",
        "--demucs-model", dc.model,
        "--demucs-shifts", str(dc.shifts),
        "--demucs-overlap", str(dc.overlap),
        "--download-audio", "1" if dc.enable else "0",
        "--audio-output", str(audio_output),
        "--job-mode", job_mode,
        "--ui-demucs-step", "2",
        "--ui-whisper-step", "3",
        "--whisper-extra-args", cfg.whisper.extra_args,
    ]
    _run(args)


def _run_local_whisper(wav_path: str, ja_srt_path: str, cfg: Config) -> None:
    _info("定位听译模型")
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

    _info("本地 Whisper 听译")
    transcribe_script = _script_dir / "transcribe_srt_chunked.py"
    if not transcribe_script.is_file():
        _fail(f"找不到听译脚本: {transcribe_script}")
        sys.exit(1)

    wq = cfg.whisper.quality
    sg = cfg.whisper.segmentation
    args = [
        _python_bin(), str(transcribe_script), wav_path, ja_srt_path,
        "--model", whisper_model,
        "--vad-model", vad_model,
        "--language", cfg.whisper.language,
        "--vad-threshold", str(wq.threshold),
        "--vad-min-silence-ms", str(wq.min_silence_ms),
        "--vad-speech-pad-ms", str(wq.speech_pad_ms),
        "--duplicate-window-ms", str(wq.duplicate_window_ms),
        "--max-subtitle-seconds", str(wq.max_subtitle_seconds),
        "--segment-enable", "1" if sg.enable else "0",
        "--segment-seconds", str(sg.segment_seconds),
        "--segment-search-window-seconds", str(sg.search_window_seconds),
        "--segment-min-silence-ms", str(sg.min_silence_ms),
        "--segment-silence-threshold-db", str(sg.silence_threshold_db),
        "--segment-overlap-seconds", str(sg.overlap_seconds),
    ]
    if cfg.whisper.no_gpu:
        args.append("--no-gpu")
    if cfg.whisper.extra_args:
        args += ["--whisper-extra-args", cfg.whisper.extra_args]
    _run(args)


# ── translate ──────────────────────────────────────────────────────

def _ensure_translate_api(cfg: Config) -> str:
    """Find a working translate API. Returns its base URL."""
    host = cfg.translate.remote.host
    port = cfg.translate.remote.port

    remote_url = f"http://{host}:{port}/v1"
    if _translate_ready(cfg):
        _ok(f"翻译服务已就绪: {remote_url}")
        return remote_url

    _fail(
        f"翻译服务不可达: {remote_url}\n"
        f"  请先在 {host} 上运行部署脚本:\n"
        f"    python3 deploy_windows.py {host}\n"
        f"  或设置 TRANSLATE_REQUIRE_REMOTE=0 使用本地翻译"
    )
    sys.exit(1)


def _translate(ja_srt: str, zh_srt: str, base_url: str, cfg: Config) -> None:
    translate_script = _script_dir / "translate_srt_ja_to_zh.py"
    if not translate_script.is_file():
        _fail(f"找不到翻译脚本: {translate_script}")
        sys.exit(1)

    env = os.environ.copy()
    env["OPENAI_BASE_URL"] = base_url
    env.setdefault("OPENAI_API_KEY", "test")
    env.setdefault("OPENAI_MODEL", cfg.translate.model.alias)

    # Export translate config as env vars
    tb = cfg.translate.batch
    td = cfg.translate.dialogue
    tg = cfg.translate.generation
    for k, v in [
        ("TRANSLATE_FULL_TEXT_FIRST", "1" if tb.full_text_first else "0"),
        ("TRANSLATE_SENTENCE_SPLIT", "1" if tb.sentence_split else "0"),
        ("TRANSLATE_TARGET_TOKENS", str(tb.target_tokens)),
        ("TRANSLATE_INPUT_TOKEN_BUDGET", str(tb.input_token_budget)),
        ("TRANSLATE_CONTEXT_RESERVE_TOKENS", str(tb.context_reserve_tokens)),
        ("TRANSLATE_MAX_BATCH_SIZE", str(tb.max_batch_size)),
        ("TRANSLATE_RETRY_BATCH_SIZE", str(tb.retry_batch_size)),
        ("TRANSLATE_MAX_TOKENS", str(tb.max_tokens)),
        ("TRANSLATE_MAX_OUTPUT_TOKENS", str(tb.max_output_tokens)),
        ("TRANSLATE_MIN_OUTPUT_TOKENS", str(tb.min_output_tokens)),
        ("TRANSLATE_STREAM", "1" if tb.stream else "0"),
        ("TRANSLATE_SERVER_CTX", str(cfg.translate.server.ctx)),
        ("TRANSLATE_DIALOGUE_GAP_SECONDS", str(td.gap_seconds)),
        ("TRANSLATE_HARD_GAP_SECONDS", str(td.hard_gap_seconds)),
        ("TRANSLATE_PREV_CONTEXT_LINES", str(td.prev_context_lines)),
        ("TRANSLATE_NEXT_CONTEXT_LINES", str(td.next_context_lines)),
        ("TRANSLATE_TEMPERATURE", str(tg.temperature)),
        ("TRANSLATE_TOP_P", str(tg.top_p)),
        ("TRANSLATE_TOP_K", str(tg.top_k)),
        ("TRANSLATE_REPEAT_PENALTY", str(tg.repeat_penalty)),
    ]:
        env.setdefault(k, v)
    env["NO_PROXY"] = f"localhost,127.0.0.1,{cfg.translate.remote.host}"

    _run([_python_bin(), str(translate_script), ja_srt, zh_srt], env=env)


# ── main ───────────────────────────────────────────────────────────

def main() -> int:
    signal.signal(signal.SIGINT, lambda *_: sys.exit(130))

    parser = argparse.ArgumentParser(description="Subber — 多语种视频听译 -> 中文字幕")
    parser.add_argument("input", nargs="?", help="Input video/audio/srt file")
    parser.add_argument("prefix", nargs="?", help="Output prefix")
    parser.add_argument(
        "--demucs",
        choices=["off", "fast", "best", "custom"],
        default=None,
        help="Voice separation mode: off, fast, best, or custom config.",
    )
    parser.add_argument(
        "--stage",
        choices=["auto", "demucs", "transcribe", "translate"],
        default="auto",
        help="Run only one pipeline stage: demucs, transcribe, translate, or auto.",
    )
    args = parser.parse_args()

    if not args.input:
        parser.print_help()
        return 1

    cfg = config
    _apply_demucs_mode(cfg, args.demucs)
    resolve_whisper_quality(cfg)
    input_path = args.input

    p = Path(input_path)
    if args.prefix:
        prefix = args.prefix
    else:
        prefix = _default_prefix(p)

    kind = _detect_input(input_path)
    do_transcribe = kind != "srt"
    do_translate = os.getenv("DO_TRANSLATE", "1") != "0"
    do_demucs_only = args.stage == "demucs"
    if args.stage == "transcribe":
        do_transcribe = True
        do_translate = False
        cfg.demucs.mode = "off"
        cfg.demucs.enable = False
        resolve_whisper_quality(cfg)
    elif args.stage == "translate":
        do_transcribe = False
        do_translate = True
    elif args.stage == "demucs":
        do_transcribe = True
        do_translate = False
        if cfg.demucs.enable is False:
            _fail("--stage demucs 需要启用 Demucs；请不要同时使用 --demucs off。")
            return 1
    vocals_input = kind == "audio" and _is_vocals_wav(p)

    if kind == "srt":
        if args.stage in {"demucs", "transcribe"}:
            _fail(f"{kind} 输入不支持 --stage {args.stage}")
            return 1
        do_transcribe = False
    elif kind is None:
        _fail(f"不支持的输入类型: {input_path}")
        _fail("支持: 视频 mp4/mov/mkv/avi/webm/ts，音频 wav/mp3/m4a/aac/flac/ogg/opus/wma，字幕 srt。")
        return 1

    if args.stage == "translate" and kind != "srt":
        ja_candidate = Path(input_path)
        if ja_candidate.suffix.lower() != ".srt":
            _fail("--stage translate 需要输入 .srt 或 .ja.srt 文件。")
            return 1

    if not p.exists():
        _fail(f"输入文件不存在: {input_path}")
        return 1

    if vocals_input:
        if do_demucs_only:
            _fail(".vocals.wav 已经是人声文件，不需要 --stage demucs。")
            return 1
        cfg.demucs.mode = "off"
        cfg.demucs.enable = False
        if str(cfg.whisper.quality.profile).strip().lower() == "auto":
            cfg.whisper.quality.profile = "demucs"
        resolve_whisper_quality(cfg)

    if do_transcribe:
        _require_cmd("ffmpeg")

    audio_path = f"{prefix}.wav"
    ja_srt = input_path if kind == "srt" else f"{prefix}.ja.srt"
    zh_srt = f"{prefix}.zh.srt"

    _banner()

    if do_demucs_only:
        mode = "只做人声分离"
    else:
        mode = "听译+翻译" if (do_transcribe and do_translate) else ("只听译" if do_transcribe else "只翻译")
    demucs_info = f", Demucs {cfg.demucs.mode}" if (do_transcribe and cfg.demucs.enable) else ", Demucs off"
    _info(f"输入: {Path(input_path).name}  [{kind}, {mode}{demucs_info}]")
    _info(f"听译: {cfg.whisper.remote.host}:{cfg.whisper.remote.port}  |  "
          f"翻译: {cfg.translate.remote.host}:{cfg.translate.remote.port}  |  "
          f"模型: {cfg.whisper.model.file}")
    if do_transcribe:
        _info(f"人声分离: {_demucs_label(cfg)}")
        if vocals_input:
            _info("人声输入: 已检测到 .vocals.wav，跳过音频提取和 Demucs")
        _info(f"VAD: {_vad_label(cfg)}")
        sg = cfg.whisper.segmentation
        seg_text = (
            f"on, {sg.segment_seconds}s, overlap={sg.overlap_seconds}s"
            if sg.enable else "off"
        )
        _info(f"分段: {seg_text}")

    Path(prefix).parent.mkdir(parents=True, exist_ok=True)

    t_total_start = time.monotonic()

    # ── transcribe ──
    if do_transcribe:
        _step("音频预处理与上传", number=1)
        t0 = time.monotonic()
        remote_ran = False
        if p.suffix.lower() == ".wav" and (not cfg.demucs.enable or vocals_input):
            audio_path = input_path
            _ok(f"直接使用输入 WAV: {input_path}")
        else:
            audio_path = _prepare_audio(input_path, prefix, cfg)

        if cfg.whisper.remote.prefer:
            url = _whisper_ready(cfg)
            if url:
                _ok(f"听译服务已就绪: {url}")
                _run_remote_whisper(
                    audio_path,
                    ja_srt,
                    cfg,
                    url,
                    job_mode="demucs" if do_demucs_only else "transcribe",
                )
                remote_ran = True
            elif cfg.whisper.remote.require:
                _fail(
                    f"听译服务不可达: http://{cfg.whisper.remote.host}:{cfg.whisper.remote.port}\n"
                    f"  请先在远程运行部署脚本: python3 deploy_windows.py {cfg.whisper.remote.host}"
                )
                return 1
            else:
                _warn("远程听译不可达，回退本地。")
                _step_done(time.monotonic() - t0)
                _step("听译", number=3)
                t0 = time.monotonic()
                _run_local_whisper(audio_path, ja_srt, cfg)
        else:
            if do_demucs_only:
                _fail("--stage demucs 需要远程听译服务。")
                return 1
            _step_done(time.monotonic() - t0)
            _step("听译", number=3)
            t0 = time.monotonic()
            _run_local_whisper(audio_path, ja_srt, cfg)

        if not remote_ran:
            _step_done(time.monotonic() - t0)

    # ── translate ──
    if do_translate:
        if not Path(ja_srt).exists():
            _fail(f"找不到字幕文件: {ja_srt}")
            return 1
        if not _srt_has_captions(Path(ja_srt)):
            _fail(f"日文字幕为空或没有有效时间轴: {ja_srt}")
            _fail("请先重新听译；当前字幕不能进入翻译。")
            return 1

        _step("翻译中文字幕", number=4)
        t0 = time.monotonic()
        base_url = _ensure_translate_api(cfg)
        _translate(ja_srt, zh_srt, base_url, cfg)
        _step_done(time.monotonic() - t0)

    # ── done ──
    total_elapsed = time.monotonic() - t_total_start
    print()
    _ok(f"完成 · 总耗时 {_format_duration(total_elapsed)}")

    rows = []
    vocals_path = _vocals_output_path(ja_srt)
    if do_demucs_only and vocals_path.exists():
        rows.append(("人声分离", vocals_path.name))
    if do_transcribe and not do_demucs_only and Path(ja_srt).exists():
        content = Path(ja_srt).read_text(encoding="utf-8-sig")
        count = len([l for l in content.splitlines() if "-->" in l])
        rows.append((f"听译 ({count}条)", Path(ja_srt).name))
    if do_translate and Path(zh_srt).exists():
        rows.append(("翻译", Path(zh_srt).name))
    if rows:
        _summary_table(rows)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
