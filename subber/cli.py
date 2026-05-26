from __future__ import annotations

import argparse
import copy
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .audio import (
    default_prefix,
    detect_input,
    is_vocals_wav,
    prepare_audio,
    srt_has_captions,
    vocals_output_path,
)
from .config import Config, config, resolve_whisper_quality
from .ui import TerminalUI, format_duration

# ── helpers ────────────────────────────────────────────────────────

_script_dir = Path(__file__).resolve().parent.parent

VERSION = "0.1.0"
_ui = TerminalUI(version=VERSION)
_info = _ui.info
_ok = _ui.ok
_warn = _ui.warn
_fail = _ui.fail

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


def _parse_on_off(value: str) -> bool | None:
    normalized = value.strip().lower()
    if normalized == "on":
        return True
    if normalized == "off":
        return False
    return None


def _apply_cli_overrides(cfg: Config, args: argparse.Namespace) -> None:
    _apply_demucs_mode(cfg, getattr(args, "demucs", None))
    if getattr(args, "audio_upload", None):
        cfg.audio.upload_format = args.audio_upload
    if getattr(args, "whisper_api", None):
        parsed = urlparse(args.whisper_api)
        if not parsed.hostname or not parsed.port:
            _fail("--whisper-api 需要完整 URL，例如 http://192.168.1.6:8082")
            sys.exit(2)
        cfg.whisper.remote.host = parsed.hostname
        cfg.whisper.remote.port = parsed.port
        cfg.whisper.remote.prefer = True
        cfg.whisper.remote.require = True
    if getattr(args, "translate_api", None):
        cfg.translate.api.base_url = args.translate_api.rstrip("/")
    if getattr(args, "translate_model", None):
        cfg.translate.api.model = args.translate_model
    if getattr(args, "translate_api_key_env", None):
        env_name = args.translate_api_key_env
        api_key = os.getenv(env_name)
        if not api_key:
            _fail(f"环境变量未设置或为空: {env_name}")
            sys.exit(2)
        cfg.translate.api.api_key = api_key
    if getattr(args, "translate_stream", None):
        stream = _parse_on_off(args.translate_stream)
        if stream is None:
            _fail("--translate-stream 只能是 on 或 off")
            sys.exit(2)
        cfg.translate.api.stream = stream
    if getattr(args, "translate_ctx", None):
        cfg.translate.api.ctx = args.translate_ctx
    resolve_whisper_quality(cfg)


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


def _translate_api_base_url(cfg: Config) -> str:
    return cfg.translate.api.base_url.rstrip("/")


def _translate_api_host(cfg: Config) -> str:
    parsed = urlparse(_translate_api_base_url(cfg))
    return parsed.hostname or cfg.translate.remote.host


def _translate_ready(cfg: Config) -> str | None:
    """Check if remote translate API is reachable. Returns API URL or None."""
    url = _translate_api_base_url(cfg)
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
    audio_output = vocals_output_path(ja_srt_path)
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
    transcribe_script = _script_dir / "tools" / "transcribe_srt_chunked.py"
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
    api_url = _translate_api_base_url(cfg)
    host = _translate_api_host(cfg)

    if _translate_ready(cfg):
        _ok(f"翻译服务已就绪: {api_url}")
        return api_url

    _fail(
        f"翻译服务不可达: {api_url}\n"
        f"  请先在 {host} 上运行部署脚本:\n"
        f"    python3 deploy_windows.py {host}\n"
        f"  或设置 TRANSLATE_REQUIRE_REMOTE=0 使用本地翻译"
    )
    sys.exit(1)


def _translate(ja_srt: str, zh_srt: str, base_url: str, cfg: Config) -> None:
    translate_script = _script_dir / "tools" / "translate_srt_ja_to_zh.py"
    if not translate_script.is_file():
        _fail(f"找不到翻译脚本: {translate_script}")
        sys.exit(1)

    env = os.environ.copy()
    env["OPENAI_BASE_URL"] = base_url
    env.setdefault("OPENAI_API_KEY", cfg.translate.api.api_key)
    env.setdefault("OPENAI_MODEL", cfg.translate.api.model)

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
        ("TRANSLATE_STREAM", "1" if cfg.translate.api.stream else "0"),
        ("TRANSLATE_SERVER_CTX", str(cfg.translate.api.ctx)),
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
    env["NO_PROXY"] = f"localhost,127.0.0.1,{_translate_api_host(cfg)}"

    _run([_python_bin(), str(translate_script), ja_srt, zh_srt], env=env)


# ── main ───────────────────────────────────────────────────────────

def _resolve_prefix(input_path: str, args: argparse.Namespace) -> str:
    if args.output_prefix:
        return args.output_prefix
    prefix = default_prefix(Path(input_path))
    if args.output_dir:
        return str(Path(args.output_dir) / Path(prefix).name)
    return prefix


def _task_plan(task: str, kind: str | None) -> tuple[bool, bool, bool] | None:
    if kind is None:
        return None
    if task == "run":
        return kind != "srt", True, False
    if task == "demucs":
        return True, False, True
    if task == "transcribe":
        return True, False, False
    if task == "translate":
        return False, True, False
    return None


def _validate_task_input(task: str, kind: str | None, path: Path) -> str | None:
    if kind is None:
        return "不支持的输入类型"
    if task in {"demucs", "transcribe"} and kind == "srt":
        return f"{task} 不支持 SRT 输入"
    if task == "translate" and kind != "srt":
        return "translate 只支持 .srt 或 .ja.srt 输入"
    if task == "demucs" and kind == "audio" and is_vocals_wav(path):
        return ".vocals.wav 已经是人声文件，不需要 demucs"
    return None


def _print_dry_run(
    task: str,
    input_path: str,
    prefix: str,
    kind: str,
    cfg: Config,
    *,
    do_transcribe: bool,
    do_translate: bool,
    do_demucs_only: bool,
) -> None:
    ja_srt = input_path if kind == "srt" else f"{prefix}.ja.srt"
    zh_srt = f"{prefix}.zh.srt"
    rows = [
        ("任务", task),
        ("输入", input_path),
        ("类型", kind),
    ]
    if do_transcribe:
        rows.append(("听译服务", f"http://{cfg.whisper.remote.host}:{cfg.whisper.remote.port}"))
        rows.append(("Demucs", _demucs_label(cfg) if cfg.demucs.enable else "off"))
        rows.append(("上传格式", cfg.audio.upload_format))
        rows.append(("日文字幕", ja_srt))
    if do_demucs_only:
        rows.append(("人声音频", str(vocals_output_path(ja_srt))))
    if do_translate:
        rows.append(("翻译服务", f"{_translate_api_base_url(cfg)} ({cfg.translate.api.model})"))
        rows.append(("中文字幕", zh_srt))
    _ui.summary_table(rows)


def run_one(task: str, input_path: str, prefix: str, cfg: Config, *, dry_run: bool = False) -> int:
    p = Path(input_path)
    kind = detect_input(input_path)
    validation_error = _validate_task_input(task, kind, p)
    if validation_error:
        _fail(f"{input_path}: {validation_error}")
        _fail("支持: 视频 mp4/mov/mkv/avi/webm/ts，音频 wav/mp3/m4a/aac/flac/ogg/opus/wma，字幕 srt。")
        return 1
    assert kind is not None
    if not p.exists():
        _fail(f"输入文件不存在: {input_path}")
        return 1

    plan = _task_plan(task, kind)
    if plan is None:
        _fail(f"不支持的任务: {task}")
        return 1
    do_transcribe, do_translate, do_demucs_only = plan
    if task == "run" and kind == "srt":
        do_transcribe = False
        do_translate = True

    vocals_input = kind == "audio" and is_vocals_wav(p)
    if vocals_input:
        cfg.demucs.mode = "off"
        cfg.demucs.enable = False
        if str(cfg.whisper.quality.profile).strip().lower() == "auto":
            cfg.whisper.quality.profile = "demucs"
    if do_demucs_only and not cfg.demucs.enable:
        _fail("demucs 任务需要启用 Demucs；请不要同时使用 --demucs off。")
        return 1
    resolve_whisper_quality(cfg)

    if do_transcribe:
        _require_cmd("ffmpeg")

    audio_path = f"{prefix}.wav"
    ja_srt = input_path if kind == "srt" else f"{prefix}.ja.srt"
    zh_srt = f"{prefix}.zh.srt"

    if dry_run:
        _print_dry_run(
            task,
            input_path,
            prefix,
            kind,
            cfg,
            do_transcribe=do_transcribe,
            do_translate=do_translate,
            do_demucs_only=do_demucs_only,
        )
        return 0

    if do_demucs_only:
        mode = "只做人声分离"
    else:
        mode = "听译+翻译" if (do_transcribe and do_translate) else ("只听译" if do_transcribe else "只翻译")
    demucs_info = f", Demucs {cfg.demucs.mode}" if (do_transcribe and cfg.demucs.enable) else ", Demucs off"
    _info(f"输入: {Path(input_path).name}  [{kind}, {mode}{demucs_info}]")
    _info(f"听译: {cfg.whisper.remote.host}:{cfg.whisper.remote.port}  |  "
          f"翻译: {_translate_api_base_url(cfg)} ({cfg.translate.api.model})  |  "
          f"模型: {cfg.whisper.model.file}")
    if do_transcribe:
        _info(f"人声分离: {_demucs_label(cfg)}")
        if vocals_input:
            _info("人声输入: 已检测到 .vocals.wav，跳过音频提取和 Demucs")
        _info(f"VAD: {_vad_label(cfg)}")
        sg = cfg.whisper.segmentation
        seg_text = f"on, {sg.segment_seconds}s, overlap={sg.overlap_seconds}s" if sg.enable else "off"
        _info(f"分段: {seg_text}")

    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    t_total_start = time.monotonic()

    if do_transcribe:
        _ui.step("音频预处理与上传", number=1)
        t0 = time.monotonic()
        remote_ran = False
        if p.suffix.lower() == ".wav" and (not cfg.demucs.enable or vocals_input):
            audio_path = input_path
            _ok(f"直接使用输入 WAV: {input_path}")
        else:
            audio_path = prepare_audio(input_path, prefix, cfg, run=_run, info=_info, ok=_ok)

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
                _ui.step_done(time.monotonic() - t0)
                _ui.step("听译", number=3)
                t0 = time.monotonic()
                _run_local_whisper(audio_path, ja_srt, cfg)
        else:
            if do_demucs_only:
                _fail("demucs 任务需要远程听译服务。")
                return 1
            _ui.step_done(time.monotonic() - t0)
            _ui.step("听译", number=3)
            t0 = time.monotonic()
            _run_local_whisper(audio_path, ja_srt, cfg)

        if not remote_ran:
            _ui.step_done(time.monotonic() - t0)

    if do_translate:
        if not Path(ja_srt).exists():
            _fail(f"找不到字幕文件: {ja_srt}")
            return 1
        if not srt_has_captions(Path(ja_srt)):
            _fail(f"日文字幕为空或没有有效时间轴: {ja_srt}")
            _fail("请先重新听译；当前字幕不能进入翻译。")
            return 1

        _ui.step("翻译中文字幕", number=4)
        t0 = time.monotonic()
        base_url = _ensure_translate_api(cfg)
        _translate(ja_srt, zh_srt, base_url, cfg)
        _ui.step_done(time.monotonic() - t0)

    total_elapsed = time.monotonic() - t_total_start
    print()
    _ok(f"完成 · 总耗时 {format_duration(total_elapsed)}")

    rows = []
    vocals_path = vocals_output_path(ja_srt)
    if do_demucs_only and vocals_path.exists():
        rows.append(("人声分离", vocals_path.name))
    if do_transcribe and not do_demucs_only and Path(ja_srt).exists():
        content = Path(ja_srt).read_text(encoding="utf-8-sig")
        count = len([l for l in content.splitlines() if "-->" in l])
        rows.append((f"听译 ({count}条)", Path(ja_srt).name))
    if do_translate and Path(zh_srt).exists():
        rows.append(("翻译", Path(zh_srt).name))
    if rows:
        _ui.summary_table(rows)

    return 0


def _add_common_options(parser: argparse.ArgumentParser, *, include_translate: bool = True) -> None:
    parser.add_argument("inputs", nargs="+", help="Input video/audio/srt files")
    parser.add_argument("--output-dir", help="Output directory")
    parser.add_argument("--output-prefix", help="Output prefix, only allowed with one input")
    parser.add_argument("--fail-fast", action="store_true", help="Stop on first failed input")
    parser.add_argument("--dry-run", action="store_true", help="Print execution plan without running")
    parser.add_argument("--whisper-api", help="Remote Whisper service URL, e.g. http://192.168.1.6:8082")
    parser.add_argument("--audio-upload", choices=["auto", "wav", "flac"], help="Audio upload format")
    if include_translate:
        parser.add_argument("--translate-api", help="OpenAI-compatible /v1 base URL")
        parser.add_argument("--translate-model", help="OpenAI-compatible model name")
        parser.add_argument("--translate-api-key-env", help="Environment variable containing API key")
        parser.add_argument("--translate-stream", choices=["on", "off"], help="Enable translation stream")
        parser.add_argument("--translate-ctx", type=int, help="Translation provider context size")


def _add_demucs_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--demucs",
        choices=["off", "fast", "best", "custom"],
        default=None,
        help="Voice separation mode: off, fast, best, or custom config.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Subber — 多语种视频听译 -> 中文字幕")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run full pipeline")
    _add_common_options(run_parser)
    _add_demucs_option(run_parser)

    demucs_parser = subparsers.add_parser("demucs", help="Separate vocals only")
    _add_common_options(demucs_parser, include_translate=False)
    _add_demucs_option(demucs_parser)

    transcribe_parser = subparsers.add_parser("transcribe", help="Generate source-language SRT")
    _add_common_options(transcribe_parser, include_translate=False)
    _add_demucs_option(transcribe_parser)

    translate_parser = subparsers.add_parser("translate", help="Translate existing SRT")
    _add_common_options(translate_parser)

    return parser


def main() -> int:
    signal.signal(signal.SIGINT, lambda *_: sys.exit(130))
    parser = build_parser()
    args = parser.parse_args()

    if args.output_prefix and len(args.inputs) != 1:
        parser.error("--output-prefix 只允许在单文件输入时使用")
    if args.output_prefix and args.output_dir:
        parser.error("--output-prefix 不能和 --output-dir 同时使用")

    _ui.banner()
    if len(args.inputs) > 1:
        _info(f"队列: {len(args.inputs)} 个文件")
        _info(f"任务: {args.command}")
        if args.output_dir:
            _info(f"输出目录: {args.output_dir}")

    failures: list[tuple[str, int]] = []
    for index, input_path in enumerate(args.inputs, start=1):
        if len(args.inputs) > 1:
            _ui.step(f"队列 {index}/{len(args.inputs)} · {Path(input_path).name}")
        cfg = copy.deepcopy(config)
        _apply_cli_overrides(cfg, args)
        prefix = _resolve_prefix(input_path, args)
        code = run_one(args.command, input_path, prefix, cfg, dry_run=args.dry_run)
        if code != 0:
            failures.append((input_path, code))
            if args.fail_fast:
                break

    if failures:
        print()
        _fail(f"失败: {len(failures)} / {len(args.inputs)}")
        for input_path, code in failures:
            _fail(f"{input_path}: exit {code}")
        return failures[0][1] or 1
    if len(args.inputs) > 1:
        print()
        _ok(f"队列完成: {len(args.inputs)} / {len(args.inputs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
