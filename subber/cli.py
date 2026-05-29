from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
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
from . import queue_store
from .daemon import (
    DaemonAlreadyRunning,
    acquire_daemon_lock,
    clear_daemon_state,
    daemon_log_path,
    daemon_status,
    release_daemon_lock,
    spawn_daemon,
    update_heartbeat,
    write_daemon_state,
)
from .ui import TerminalUI, format_duration
from .workflow import WorkflowCallback, WorkflowEvent, WorkflowTask, emit as emit_workflow, run_task as run_workflow_task

# ── helpers ────────────────────────────────────────────────────────

_script_dir = Path(__file__).resolve().parent.parent

VERSION = "0.1.0"
_ui = TerminalUI(version=VERSION)
_info = _ui.info
_ok = _ui.ok
_warn = _ui.warn
_fail = _ui.fail


class _QueueTaskCancelled(RuntimeError):
    pass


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
    if getattr(args, "whisper_api", None):
        parsed = urlparse(args.whisper_api)
        if not parsed.hostname or not parsed.port:
            _fail("--whisper-api 需要完整 URL，例如 http://192.168.1.6:8082")
            sys.exit(2)
        cfg.services.audio.host = parsed.hostname
        cfg.services.audio.port = parsed.port
        cfg.services.audio.prefer = True
        cfg.services.audio.require = True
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
    url = f"http://{cfg.services.audio.host}:{cfg.services.audio.port}"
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
    on_event: WorkflowCallback | None = None,
) -> None:
    client_script = _script_dir / "subber" / "remote_whisper_client.py"
    wq = cfg.whisper.quality
    sg = cfg.whisper.segmentation
    dc = cfg.demucs
    audio_output = vocals_output_path(ja_srt_path)
    args: list[str] = [
        _python_bin(), str(client_script), api_url,
        wav_path, ja_srt_path,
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
    ]
    if on_event is None:
        _run(args)
        return

    args.append("--json-events")
    process = subprocess.Popen(
        args,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        text = line.rstrip("\n")
        try:
            event = json.loads(text)
        except json.JSONDecodeError:
            print(text, flush=True)
            continue
        if not isinstance(event, dict) or event.get("type") != "workflow_event":
            print(text, flush=True)
            continue
        raw_progress = event.get("progress")
        try:
            progress = None if raw_progress is None else int(raw_progress)
        except (TypeError, ValueError):
            progress = None
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        emit_workflow(
            on_event,
            str(event.get("stage") or "remote_audio"),
            str(event.get("message") or ""),
            progress,
            event=str(event.get("event") or "remote_state"),
            **payload,
        )
    returncode = process.wait()
    if returncode != 0:
        _fail(f"exit {returncode}")
        sys.exit(returncode)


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


def _queue_options_snapshot(args: argparse.Namespace) -> dict[str, object]:
    keys = [
        "task", "output_dir", "output_prefix", "fail_fast", "dry_run", "whisper_api",
        "demucs", "translate_api", "translate_model", "translate_api_key_env",
        "translate_stream", "translate_ctx",
    ]
    return {key: getattr(args, key) for key in keys if hasattr(args, key)}


def _queue_add(args: argparse.Namespace) -> int:
    if args.output_prefix and len(args.inputs) != 1:
        _fail("--output-prefix 只允许在单文件输入时使用")
        return 2
    if args.output_prefix and args.output_dir:
        _fail("--output-prefix 不能和 --output-dir 同时使用")
        return 2
    run_id = queue_store.create_run(args.task, _queue_options_snapshot(args))
    for input_path in args.inputs:
        prefix = _resolve_prefix(input_path, args)
        queue_store.add_task(run_id, args.task, input_path, prefix, _queue_options_snapshot(args))
    _ok(f"已添加 {len(args.inputs)} 个任务")
    print(f"run: {run_id}")
    return 0


def _queue_list(_args: argparse.Namespace) -> int:
    tasks = queue_store.list_tasks()
    if not tasks:
        _info("队列为空")
        return 0
    rows = [("ID", "State      Stage         Progress  Input")]
    for task in tasks:
        stage = task.get("stage") or "-"
        progress = "-" if task.get("progress") is None else f"{task['progress']}%"
        rows.append((
            str(task["id"]),
            f"{str(task['status']):<10} {str(stage):<13} {progress:<8} {task['input_path']}",
        ))
    _ui.summary_table(rows)
    return 0


def _queue_status(_args: argparse.Namespace) -> int:
    tasks = queue_store.list_tasks()
    counts: dict[str, int] = {}
    for task in tasks:
        status = str(task["status"])
        counts[status] = counts.get(status, 0) + 1
    for key in ("pending", "running", "completed", "failed", "cancelled", "skipped", "interrupted"):
        print(f"{key}: {counts.get(key, 0)}")
    paused = queue_store.get_control("paused", "false")
    stop_after_current = queue_store.get_control("stop_after_current", "false")
    print(f"paused: {paused}")
    print(f"stop_after_current: {stop_after_current}")
    return 0


def _task_progress(task: dict[str, object]) -> str:
    return "-" if task.get("progress") is None else f"{task['progress']}%"


def _queue_counts(tasks: list[dict[str, object]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for task in tasks:
        status = str(task["status"])
        counts[status] = counts.get(status, 0) + 1
    return counts


def _queue_last_events(tasks: list[dict[str, object]], limit: int) -> dict[int, list[dict[str, object]]]:
    if limit <= 0:
        return {}
    result: dict[int, list[dict[str, object]]] = {}
    for task in tasks:
        task_id = int(task["id"])
        result[task_id] = queue_store.list_recent_events(task_id=task_id, limit=limit)
    return result


def _queue_snapshot(*, all_tasks: bool = False, event_limit: int = 3) -> dict[str, object]:
    tasks = queue_store.list_tasks()
    counts = _queue_counts(tasks)
    visible_tasks = tasks if all_tasks else [
        task for task in tasks
        if str(task["status"]) in {"pending", "running", "failed", "cancelled", "interrupted"}
    ]
    if not all_tasks:
        completed = [task for task in tasks if str(task["status"]) == "completed"]
        visible_tasks.extend(completed[-5:])
    running_tasks = [task for task in tasks if str(task["status"]) == "running"]
    events = _queue_last_events(running_tasks, event_limit)
    controls = {
        "paused": queue_store.get_control("paused", "false"),
        "stop_after_current": queue_store.get_control("stop_after_current", "false"),
        "cancel_current": queue_store.get_control("cancel_current", "false"),
        "daemon_stop": queue_store.get_control("daemon_stop", "false"),
    }
    return {
        "now": time.time(),
        "summary": counts,
        "controls": controls,
        "tasks": visible_tasks,
        "running": running_tasks,
        "events": events,
        "total": len(tasks),
    }


def _print_watch_task(task: dict[str, object]) -> None:
    task_id = int(task["id"])
    status = str(task["status"])
    stage = str(task.get("stage") or "-")
    progress = _task_progress(task)
    name = Path(str(task["input_path"])).name
    print(f"#{task_id:<4} {status:<10} {stage:<13} {progress:<8} {name}")


def _print_watch_snapshot(snapshot: dict[str, object], *, event_limit: int) -> None:
    counts = snapshot["summary"]
    assert isinstance(counts, dict)
    controls = snapshot["controls"]
    assert isinstance(controls, dict)
    now = _format_event_time(snapshot["now"])
    print(f"Subber Queue  {now}")
    print()
    print(
        "Summary  "
        f"pending={counts.get('pending', 0)}  "
        f"running={counts.get('running', 0)}  "
        f"completed={counts.get('completed', 0)}  "
        f"failed={counts.get('failed', 0)}  "
        f"cancelled={counts.get('cancelled', 0)}  "
        f"paused={controls.get('paused')}"
    )
    if controls.get("stop_after_current") == "true" or controls.get("cancel_current") == "true":
        print(
            "Control  "
            f"stop_after_current={controls.get('stop_after_current')}  "
            f"cancel_current={controls.get('cancel_current')}"
        )
    print()
    running = snapshot["running"]
    assert isinstance(running, list)
    if running:
        print("Current")
        events = snapshot["events"]
        assert isinstance(events, dict)
        for task in running:
            assert isinstance(task, dict)
            _print_watch_task(task)
            for event in events.get(int(task["id"]), [])[-event_limit:]:
                payload = _event_payload(event)
                detail = _event_detail(payload)
                line = f"      last {str(event.get('event') or '-')}  {str(event.get('message') or '')}".rstrip()
                if detail:
                    line = f"{line}  {detail}"
                print(line)
        print()
    tasks = snapshot["tasks"]
    assert isinstance(tasks, list)
    print("Queue")
    if not tasks:
        print("  空")
    for task in tasks:
        assert isinstance(task, dict)
        _print_watch_task(task)


def _json_ready(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    return value


def _queue_watch(args: argparse.Namespace) -> int:
    while True:
        snapshot = _queue_snapshot(all_tasks=args.all, event_limit=args.events)
        if args.json:
            print(json.dumps(_json_ready(snapshot), ensure_ascii=False, sort_keys=True))
            return 0
        if not args.once and not args.no_clear:
            print("\033[2J\033[H", end="")
        _print_watch_snapshot(snapshot, event_limit=args.events)
        if args.once:
            return 0
        time.sleep(args.interval)


def _format_event_time(value: object) -> str:
    try:
        return time.strftime("%H:%M:%S", time.localtime(float(value)))
    except (TypeError, ValueError, OverflowError):
        return "--:--:--"


def _event_payload(event: dict[str, object]) -> dict[str, object]:
    payload_json = str(event.get("payload_json") or "{}")
    try:
        payload = json.loads(payload_json)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _event_stage(event: dict[str, object], payload: dict[str, object]) -> str:
    stage = payload.get("stage") or event.get("event") or "-"
    return str(stage)


def _event_detail(payload: dict[str, object]) -> str:
    detail_keys = [
        "progress", "input", "output", "api", "remote_job_id", "status",
        "queue_position", "queue_size",
    ]
    parts: list[str] = []
    for key in detail_keys:
        value = payload.get(key)
        if value is not None:
            parts.append(f"{key}={value}")
    return " ".join(parts)


def _queue_print_events(
    events: list[dict[str, object]],
    *,
    verbose: bool = False,
    jsonl: bool = False,
) -> int | None:
    last_id: int | None = None
    for event in events:
        event_id = int(event["id"])
        last_id = event_id
        payload = _event_payload(event)
        if jsonl:
            row = {
                "id": event_id,
                "time": float(event.get("created_at") or 0),
                "task_id": event.get("task_id"),
                "level": event.get("level"),
                "event": event.get("event"),
                "stage": _event_stage(event, payload),
                "message": event.get("message") or "",
                "payload": payload,
            }
            print(json.dumps(row, ensure_ascii=False, sort_keys=True))
            continue
        task = f"#{event.get('task_id')}" if event.get("task_id") is not None else "-"
        level = str(event.get("level") or "info").upper()
        name = str(event.get("event") or "-")
        message = str(event.get("message") or "")
        ts = _format_event_time(event.get("created_at"))
        stage = _event_stage(event, payload)
        detail = _event_detail(payload)
        line = f"{ts} {task:<5} {stage:<13} {level:<7} {name:<16} {message}".rstrip()
        if detail:
            line = f"{line}  {detail}"
        print(line)
        if verbose and payload:
            print(f"      payload={json.dumps(payload, ensure_ascii=False, sort_keys=True)}")
    return last_id


def _queue_logs(args: argparse.Namespace) -> int:
    if args.task_id is not None and queue_store.get_task(args.task_id) is None:
        _fail(f"队列任务不存在: {args.task_id}")
        return 2
    last_id: int | None = None
    while True:
        if last_id is None:
            events = queue_store.list_recent_events(task_id=args.task_id, limit=args.limit)
        else:
            events = queue_store.list_events(task_id=args.task_id, after_id=last_id)
        if events:
            last_id = _queue_print_events(events, verbose=args.verbose, jsonl=args.jsonl)
        elif not args.follow:
            _info("没有队列日志")
        if not args.follow:
            return 0
        time.sleep(args.interval)


def _queue_pause(_args: argparse.Namespace) -> int:
    queue_store.set_control("paused", "true")
    _ok("队列已暂停")
    return 0


def _queue_resume(_args: argparse.Namespace) -> int:
    queue_store.set_control("paused", "false")
    _ok("队列已恢复")
    return 0


def _queue_stop_after_current(_args: argparse.Namespace) -> int:
    queue_store.set_control("stop_after_current", "true")
    _ok("已设置当前任务结束后停止")
    return 0


def _queue_cancel_current(_args: argparse.Namespace) -> int:
    queue_store.set_control("cancel_current", "true")
    _ok("已请求取消当前任务")
    return 0


def _queue_task_or_error(task_id: int) -> dict[str, object] | None:
    task = queue_store.get_task(task_id)
    if task is None:
        _fail(f"队列任务不存在: {task_id}")
        return None
    return task


def _queue_retry(args: argparse.Namespace) -> int:
    retryable = {"failed", "interrupted", "cancelled"}
    if args.failed:
        tasks = [
            task for task in queue_store.list_tasks()
            if str(task["status"]) in {"failed", "interrupted"}
        ]
    else:
        task = _queue_task_or_error(args.task_id)
        if task is None:
            return 2
        tasks = [task]
    if not tasks:
        _info("没有可重试任务")
        return 0

    changed = 0
    for task in tasks:
        status = str(task["status"])
        task_id = int(task["id"])
        if status not in retryable:
            _fail(f"任务 {task_id} 当前状态不可重试: {status}")
            return 2
        retry_status = "translate_pending" if (
            str(task["task_type"]) == "run" and str(task.get("stage") or "") == "translate"
        ) else "pending"
        queue_store.update_task(
            task_id,
            status=retry_status,
            stage="translate" if retry_status == "translate_pending" else None,
            progress=None,
            error=None,
            remote_job_id=None,
            started_at=None if retry_status == "pending" else task.get("started_at"),
            finished_at=None,
        )
        queue_store.append_event(
            run_id=str(task["run_id"]),
            task_id=task_id,
            level="info",
            event="retry",
            message=f"task reset to {retry_status}",
        )
        changed += 1
    _ok(f"已重试 {changed} 个任务")
    return 0


def _queue_skip(args: argparse.Namespace) -> int:
    task = _queue_task_or_error(args.task_id)
    if task is None:
        return 2
    status = str(task["status"])
    if status != "pending":
        _fail(f"只能跳过 pending 任务；任务 {args.task_id} 当前状态: {status}")
        return 2
    queue_store.update_task(
        args.task_id,
        status="skipped",
        stage=None,
        progress=None,
        error=None,
        finished_at=time.time(),
    )
    queue_store.append_event(
        run_id=str(task["run_id"]),
        task_id=args.task_id,
        level="info",
        event="skip",
        message="task skipped",
    )
    _ok(f"已跳过任务 {args.task_id}")
    return 0


def _queue_remove(args: argparse.Namespace) -> int:
    task = _queue_task_or_error(args.task_id)
    if task is None:
        return 2
    status = str(task["status"])
    removable = {"completed", "failed", "cancelled", "skipped", "interrupted"}
    if status not in removable:
        _fail(f"任务 {args.task_id} 当前状态不可删除: {status}")
        return 2
    queue_store.delete_task(args.task_id)
    _ok(f"已删除任务 {args.task_id}")
    return 0


def _queue_clear(args: argparse.Namespace) -> int:
    statuses: set[str] = set()
    if args.completed:
        statuses.add("completed")
    if not statuses:
        _fail("queue clear 需要指定清理范围，例如 --completed")
        return 2
    count = queue_store.delete_tasks_by_status(statuses)
    _ok(f"已清理 {count} 个任务")
    return 0


def _queue_task_args(task: dict[str, object]) -> argparse.Namespace:
    options = json.loads(str(task.get("options_json") or "{}"))
    defaults = {
        "demucs": options.get("demucs"),
        "whisper_api": options.get("whisper_api"),
        "translate_api": options.get("translate_api"),
        "translate_model": options.get("translate_model"),
        "translate_api_key_env": options.get("translate_api_key_env"),
        "translate_stream": options.get("translate_stream"),
        "translate_ctx": options.get("translate_ctx"),
    }
    return argparse.Namespace(**defaults)


def _queue_mark_interrupted() -> None:
    for task in queue_store.list_tasks(status="running"):
        task_id = int(task["id"])
        queue_store.update_task(
            task_id,
            status="interrupted",
            stage=None,
            progress=None,
            error="runner interrupted",
            finished_at=time.time(),
        )
        queue_store.append_event(
            run_id=str(task["run_id"]),
            task_id=task_id,
            level="warning",
            event="interrupted",
            message="runner started with stale running task",
        )


def _queue_task_needs_audio(task: dict[str, object]) -> bool:
    task_type = str(task["task_type"])
    kind = detect_input(str(task["input_path"]))
    if task_type in {"demucs", "transcribe"}:
        return True
    return task_type == "run" and kind != "srt"


def _queue_task_needs_translate(task: dict[str, object]) -> bool:
    task_type = str(task["task_type"])
    kind = detect_input(str(task["input_path"]))
    return task_type == "translate" or (task_type == "run" and kind == "srt")


def _queue_next_audio_task() -> dict[str, object] | None:
    for task in queue_store.list_tasks(status="pending"):
        if _queue_task_needs_audio(task):
            return task
    return None


def _queue_next_translate_task() -> dict[str, object] | None:
    translate_pending = queue_store.list_tasks(status="translate_pending")
    if translate_pending:
        return translate_pending[0]
    for task in queue_store.list_tasks(status="pending"):
        if _queue_task_needs_translate(task):
            return task
    return None


def _queue_has_work() -> bool:
    return bool(queue_store.list_tasks(status="pending") or queue_store.list_tasks(status="translate_pending"))


def _queue_stage_input(task: dict[str, object], stage_kind: str) -> str:
    if stage_kind == "translate" and str(task["status"]) == "translate_pending":
        return f"{task['output_prefix']}.ja.srt"
    return str(task["input_path"])


def _queue_stage_task_type(task: dict[str, object], stage_kind: str) -> str:
    if stage_kind == "audio" and str(task["task_type"]) == "run":
        return "transcribe"
    if stage_kind == "translate":
        return "translate"
    return str(task["task_type"])


def _queue_claim_task(task: dict[str, object], stage_kind: str) -> None:
    task_id = int(task["id"])
    input_path = _queue_stage_input(task, stage_kind)
    stage = "translate" if stage_kind == "translate" else "prepare_audio"
    event = "translate_start" if stage_kind == "translate" else "task_start"
    message = input_path if stage_kind == "audio" else f"translate {input_path}"
    _info(f"执行队列任务 {task_id} [{stage_kind}]: {input_path}")
    fields: dict[str, object] = {
        "status": "running",
        "stage": stage,
        "progress": None,
        "error": None,
    }
    if task.get("started_at") is None:
        fields["started_at"] = time.time()
    queue_store.update_task(task_id, **fields)
    queue_store.append_event(
        run_id=str(task["run_id"]),
        task_id=task_id,
        level="info",
        event=event,
        message=message,
        payload={"queue_stage": stage_kind},
    )


def _queue_execute_stage(task: dict[str, object], stage_kind: str, args: argparse.Namespace) -> tuple[int, int]:
    task_id = int(task["id"])
    input_path = _queue_stage_input(task, stage_kind)
    output_prefix = str(task["output_prefix"])
    cfg = copy.deepcopy(config)
    _apply_cli_overrides(cfg, _queue_task_args(task))

    def on_event(event: WorkflowEvent) -> None:
        if queue_store.get_control("cancel_current", "false") == "true":
            queue_store.append_event(
                run_id=str(task["run_id"]),
                task_id=task_id,
                level="warning",
                event="cancel_requested",
                message=f"cancel at stage {event.stage}",
                payload=event.payload,
            )
            raise _QueueTaskCancelled(f"cancelled at stage {event.stage}")
        queue_store.update_task(task_id, stage=event.stage, progress=event.progress)
        payload = dict(event.payload)
        payload.setdefault("queue_stage", stage_kind)
        queue_store.append_event(
            run_id=str(task["run_id"]),
            task_id=task_id,
            level="info",
            event=event.stage,
            message=event.message,
            payload=payload,
        )

    workflow_task = WorkflowTask(
        task_type=_queue_stage_task_type(task, stage_kind),
        input_path=input_path,
        output_prefix=output_prefix,
        dry_run=args.dry_run,
    )
    try:
        if args.dry_run and stage_kind == "translate" and not Path(input_path).exists():
            on_event(WorkflowEvent("translate", "计划翻译", 0, {"input": input_path, "output": f"{output_prefix}.zh.srt"}))
            on_event(WorkflowEvent("done", "dry-run 完成", 100, {}))
            code = 0
            error = ""
            cancelled = False
        else:
            code = run_workflow_task(workflow_task, cfg, runner=run_one, on_event=on_event)
    except _QueueTaskCancelled as exc:
        code = 130
        error = str(exc)
        cancelled = True
    except SystemExit as exc:
        try:
            code = int(exc.code)
        except (TypeError, ValueError):
            code = 3
        error = f"exit {code}"
        cancelled = False
    except Exception as exc:
        code = 3
        error = str(exc) or type(exc).__name__
        cancelled = False
    else:
        error = ""
        cancelled = False

    if cancelled:
        queue_store.set_control("cancel_current", "false")
        queue_store.update_task(
            task_id,
            status="cancelled",
            stage=None,
            progress=None,
            error=error,
            finished_at=time.time(),
        )
        queue_store.append_event(
            run_id=str(task["run_id"]),
            task_id=task_id,
            level="warning",
            event="task_cancelled",
            message=error,
            payload={"queue_stage": stage_kind},
        )
    elif code == 0 and stage_kind == "audio" and str(task["task_type"]) == "run":
        queue_store.update_task(
            task_id,
            status="translate_pending",
            stage="translate",
            progress=0,
            error=None,
        )
        queue_store.append_event(
            run_id=str(task["run_id"]),
            task_id=task_id,
            level="info",
            event="translate_pending",
            message=f"{output_prefix}.ja.srt",
            payload={"queue_stage": "translate"},
        )
    elif code == 0:
        queue_store.update_task(
            task_id,
            status="completed",
            stage="done",
            progress=100,
            error=None,
            finished_at=time.time(),
        )
        queue_store.append_event(
            run_id=str(task["run_id"]),
            task_id=task_id,
            level="info",
            event="task_complete",
            message=input_path,
            payload={"queue_stage": stage_kind},
        )
    else:
        queue_store.update_task(
            task_id,
            status="failed",
            stage="translate" if stage_kind == "translate" else None,
            progress=None,
            error=error or f"exit {code}",
            finished_at=time.time(),
        )
        queue_store.append_event(
            run_id=str(task["run_id"]),
            task_id=task_id,
            level="error",
            event="task_failed",
            message=error or f"exit {code}",
            payload={"queue_stage": stage_kind},
        )
    return task_id, 0 if cancelled else code


def _queue_run(args: argparse.Namespace) -> int:
    _queue_mark_interrupted()
    if queue_store.get_control("paused", "false") == "true":
        _info("队列已暂停，未消费任务")
        return 0

    failures = 0
    processed = 0
    stop_requested = False
    futures: dict[concurrent.futures.Future[tuple[int, int]], str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        while True:
            if queue_store.get_control("paused", "false") == "true":
                _info("队列已暂停")
                stop_requested = True
            if queue_store.get_control("daemon_stop", "false") == "true":
                stop_requested = True

            active_stages = set(futures.values())
            if not stop_requested and "audio" not in active_stages:
                task = _queue_next_audio_task()
                if task is not None:
                    _queue_claim_task(task, "audio")
                    futures[executor.submit(_queue_execute_stage, task, "audio", args)] = "audio"
                    processed += 1
            active_stages = set(futures.values())
            if not stop_requested and "translate" not in active_stages:
                task = _queue_next_translate_task()
                if task is not None:
                    _queue_claim_task(task, "translate")
                    futures[executor.submit(_queue_execute_stage, task, "translate", args)] = "translate"
                    processed += 1

            if not futures:
                if not _queue_has_work():
                    if processed == 0:
                        _info("没有待处理任务")
                    break
                if stop_requested:
                    break
                time.sleep(0.2)
                continue

            done, _pending = concurrent.futures.wait(
                futures,
                timeout=0.2,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in done:
                futures.pop(future)
                try:
                    _task_id, code = future.result()
                except Exception as exc:
                    code = 3
                    _warn(f"队列 worker 异常: {exc}")
                if code != 0:
                    failures += 1
                    if args.fail_fast:
                        stop_requested = True
                if queue_store.get_control("stop_after_current", "false") == "true":
                    queue_store.set_control("stop_after_current", "false")
                    _info("当前阶段结束，队列停止")
                    stop_requested = True
                if queue_store.get_control("cancel_current", "false") == "true":
                    queue_store.set_control("cancel_current", "false")

            if stop_requested and not futures:
                break

    return 3 if failures else 0


def _queue_has_pending() -> bool:
    return _queue_has_work()


def _daemon_loop(args: argparse.Namespace) -> int:
    try:
        acquire_daemon_lock()
    except DaemonAlreadyRunning as exc:
        _fail(str(exc))
        return 3

    queue_store.set_control("daemon_stop", "false")
    started_at = time.time()
    write_daemon_state(started_at=started_at)
    _info("daemon 已启动")
    try:
        while True:
            update_heartbeat()
            if queue_store.get_control("daemon_stop", "false") == "true":
                _info("收到 daemon stop 请求")
                break
            if _queue_has_pending():
                run_args = argparse.Namespace(dry_run=args.dry_run, fail_fast=False)
                code = _queue_run(run_args)
                if code != 0:
                    _warn(f"队列本轮执行返回 exit {code}")
            elif args.once:
                break
            time.sleep(args.interval)
    finally:
        queue_store.set_control("daemon_stop", "false")
        release_daemon_lock()
        clear_daemon_state()
    return 0


def _run_queue_command(args: argparse.Namespace) -> int:
    if args.queue_command == "add":
        return _queue_add(args)
    if args.queue_command == "list":
        return _queue_list(args)
    if args.queue_command == "status":
        return _queue_status(args)
    if args.queue_command == "watch":
        return _queue_watch(args)
    if args.queue_command == "logs":
        return _queue_logs(args)
    if args.queue_command == "pause":
        return _queue_pause(args)
    if args.queue_command == "resume":
        return _queue_resume(args)
    if args.queue_command == "stop-after-current":
        return _queue_stop_after_current(args)
    if args.queue_command == "cancel-current":
        return _queue_cancel_current(args)
    if args.queue_command == "retry":
        return _queue_retry(args)
    if args.queue_command == "skip":
        return _queue_skip(args)
    if args.queue_command == "remove":
        return _queue_remove(args)
    if args.queue_command == "clear":
        return _queue_clear(args)
    if args.queue_command == "run":
        return _queue_run(args)
    _fail(f"不支持的 queue 命令: {args.queue_command}")
    return 2


def _daemon_status(_args: argparse.Namespace) -> int:
    state = daemon_status()
    status = str(state.get("status") or "stopped")
    print(f"status: {status}")
    for key in ("pid", "started_at", "heartbeat_at", "queue_db", "state_file", "lock_file"):
        if key in state and state[key] is not None:
            print(f"{key}: {state[key]}")
    print(f"log_file: {daemon_log_path()}")
    return 0


def _daemon_start(_args: argparse.Namespace) -> int:
    state = daemon_status()
    if state.get("status") == "running":
        _fail(f"daemon 已在运行: pid {state.get('pid')}")
        return 3
    queue_store.set_control("daemon_stop", "false")
    process = spawn_daemon(dry_run=_args.dry_run, interval=_args.interval)
    _ok(f"daemon 已启动: pid {process.pid}")
    _info(f"日志: {daemon_log_path()}")
    return 0


def _daemon_stop(_args: argparse.Namespace) -> int:
    state = daemon_status()
    if state.get("status") == "running":
        queue_store.set_control("daemon_stop", "true")
        _ok(f"已请求 daemon 停止: pid {state.get('pid')}")
        return 0
    _info("daemon 未运行")
    return 0


def _run_daemon_command(args: argparse.Namespace) -> int:
    if args.daemon_command == "status":
        return _daemon_status(args)
    if args.daemon_command == "start":
        return _daemon_start(args)
    if args.daemon_command == "stop":
        return _daemon_stop(args)
    if args.daemon_command == "run":
        return _daemon_loop(args)
    _fail(f"不支持的 daemon 命令: {args.daemon_command}")
    return 2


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
        rows.append(("听译服务", f"http://{cfg.services.audio.host}:{cfg.services.audio.port}"))
        rows.append(("Demucs", _demucs_label(cfg) if cfg.demucs.enable else "off"))
        rows.append(("音频上传", "source"))
        rows.append(("日文字幕", ja_srt))
    if do_demucs_only:
        rows.append(("人声音频", str(vocals_output_path(ja_srt))))
    if do_translate:
        rows.append(("翻译服务", f"{_translate_api_base_url(cfg)} ({cfg.translate.api.model})"))
        rows.append(("中文字幕", zh_srt))
    _ui.summary_table(rows)


def run_one(
    task: str,
    input_path: str,
    prefix: str,
    cfg: Config,
    *,
    dry_run: bool = False,
    on_event: WorkflowCallback | None = None,
) -> int:
    _ui.step_index = 0
    p = Path(input_path)
    kind = detect_input(input_path)
    validation_error = _validate_task_input(task, kind, p)
    if validation_error:
        _fail(f"{input_path}: {validation_error}")
        _fail("支持: 视频 mp4/mov/mkv/avi/webm/ts，音频 wav/mp3/m4a/aac/flac/ogg/opus/wma/mka，字幕 srt。")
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

    if do_transcribe and kind == "video":
        _require_cmd("ffmpeg")

    audio_path = f"{prefix}.wav"
    ja_srt = input_path if kind == "srt" else f"{prefix}.ja.srt"
    zh_srt = f"{prefix}.zh.srt"

    if dry_run:
        if do_transcribe:
            emit_workflow(on_event, "prepare_audio", "计划准备音频", 0, input=input_path)
            emit_workflow(on_event, "remote_audio", "计划远端音频处理", 0, input=audio_path)
            if not do_demucs_only:
                emit_workflow(on_event, "transcribe", "计划听译", 0, output=ja_srt)
        if do_translate:
            emit_workflow(on_event, "translate", "计划翻译", 0, input=ja_srt, output=zh_srt)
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
        emit_workflow(on_event, "done", "dry-run 完成", 100)
        return 0

    if do_demucs_only:
        mode = "只做人声分离"
    else:
        mode = "听译+翻译" if (do_transcribe and do_translate) else ("只听译" if do_transcribe else "只翻译")
    demucs_info = f", Demucs {cfg.demucs.mode}" if (do_transcribe and cfg.demucs.enable) else ", Demucs off"
    _info(f"输入: {Path(input_path).name}  [{kind}, {mode}{demucs_info}]")
    _info(f"听译: {cfg.services.audio.host}:{cfg.services.audio.port}  |  "
          f"翻译: {_translate_api_base_url(cfg)} ({cfg.translate.api.model})")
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
        _ui.step("准备音频")
        t0 = time.monotonic()
        remote_ran = False
        emit_workflow(on_event, "prepare_audio", "准备音频", 0, input=input_path)
        audio_path = prepare_audio(input_path, prefix, cfg, run=_run, info=_info, ok=_ok)
        emit_workflow(on_event, "prepare_audio", "音频准备完成", 100, output=audio_path)
        _ui.step_done(time.monotonic() - t0)

        if cfg.services.audio.prefer:
            url = _whisper_ready(cfg)
            if url:
                emit_workflow(on_event, "remote_audio", "提交远端音频处理", None, api=url, input=audio_path)
                _run_remote_whisper(
                    audio_path,
                    ja_srt,
                    cfg,
                    url,
                    job_mode="demucs" if do_demucs_only else "transcribe",
                    on_event=on_event,
                )
                if not do_demucs_only:
                    emit_workflow(on_event, "transcribe", "远端听译完成", 100, output=ja_srt)
                remote_ran = True
            elif cfg.services.audio.require:
                _fail(
                    f"听译服务不可达: http://{cfg.services.audio.host}:{cfg.services.audio.port}\n"
                    f"  请先在远程运行部署脚本: python3 deploy_windows.py {cfg.services.audio.host}"
                )
                return 1
            else:
                _warn("远程听译不可达，回退本地。")
                _ui.step("生成字幕", )
                t0 = time.monotonic()
                emit_workflow(on_event, "transcribe", "本地听译", 0, input=audio_path, output=ja_srt)
                _run_local_whisper(audio_path, ja_srt, cfg)
                emit_workflow(on_event, "transcribe", "本地听译完成", 100, output=ja_srt)
        else:
            if do_demucs_only:
                _fail("demucs 任务需要远程听译服务。")
                return 1
            _ui.step("生成字幕", )
            t0 = time.monotonic()
            emit_workflow(on_event, "transcribe", "本地听译", 0, input=audio_path, output=ja_srt)
            _run_local_whisper(audio_path, ja_srt, cfg)
            emit_workflow(on_event, "transcribe", "本地听译完成", 100, output=ja_srt)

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

        translate_step = 4 if do_transcribe and remote_ran else None
        _ui.step("翻译字幕", number=translate_step)
        t0 = time.monotonic()
        emit_workflow(on_event, "translate", "准备翻译服务", 0, input=ja_srt, output=zh_srt)
        base_url = _ensure_translate_api(cfg)
        emit_workflow(on_event, "translate", "翻译字幕", None, api=base_url, input=ja_srt, output=zh_srt)
        _translate(ja_srt, zh_srt, base_url, cfg)
        emit_workflow(on_event, "translate", "翻译完成", 100, output=zh_srt)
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

    emit_workflow(on_event, "done", "任务完成", 100)
    return 0


def _add_common_options(parser: argparse.ArgumentParser, *, include_translate: bool = True) -> None:
    parser.add_argument("inputs", nargs="+", help="Input video/audio/srt files")
    parser.add_argument("--output-dir", help="Output directory")
    parser.add_argument("--output-prefix", help="Output prefix, only allowed with one input")
    parser.add_argument("--fail-fast", action="store_true", help="Stop on first failed input")
    parser.add_argument("--dry-run", action="store_true", help="Print execution plan without running")
    parser.add_argument("--whisper-api", help="Remote Whisper service URL, e.g. http://192.168.1.6:8082")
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

    queue_parser = subparsers.add_parser("queue", help="Manage local persistent queue")
    queue_subparsers = queue_parser.add_subparsers(dest="queue_command", required=True)

    queue_add = queue_subparsers.add_parser("add", help="Add tasks to local queue")
    queue_add.add_argument("inputs", nargs="+", help="Input video/audio/srt files")
    queue_add.add_argument("--task", choices=["run", "demucs", "transcribe", "translate"], required=True)
    queue_add.add_argument("--output-dir", help="Output directory")
    queue_add.add_argument("--output-prefix", help="Output prefix, only allowed with one input")
    queue_add.add_argument("--fail-fast", action="store_true", help="Stop on first failed input")
    queue_add.add_argument("--dry-run", action="store_true", help="Print execution plan without running")
    queue_add.add_argument("--whisper-api", help="Remote Whisper service URL")
    _add_demucs_option(queue_add)
    queue_add.add_argument("--translate-api", help="OpenAI-compatible /v1 base URL")
    queue_add.add_argument("--translate-model", help="OpenAI-compatible model name")
    queue_add.add_argument("--translate-api-key-env", help="Environment variable containing API key")
    queue_add.add_argument("--translate-stream", choices=["on", "off"], help="Enable translation stream")
    queue_add.add_argument("--translate-ctx", type=int, help="Translation provider context size")

    queue_subparsers.add_parser("list", help="List local queued tasks")
    queue_subparsers.add_parser("status", help="Show local queue status")
    queue_watch = queue_subparsers.add_parser("watch", help="Watch local queue status")
    queue_watch.add_argument("--once", action="store_true", help="Print one snapshot and exit")
    queue_watch.add_argument("--interval", type=float, default=2.0, help="Refresh interval in seconds")
    queue_watch.add_argument("--events", type=int, default=3, help="Recent events per running task")
    queue_watch.add_argument("--all", action="store_true", help="Show all tasks")
    queue_watch.add_argument("--no-clear", action="store_true", help="Do not clear terminal between refreshes")
    queue_watch.add_argument("--json", action="store_true", help="Print one snapshot as JSON")
    queue_logs = queue_subparsers.add_parser("logs", help="Show queue event logs")
    queue_logs.add_argument("--task", dest="task_id", type=int, help="Only show logs for one task")
    queue_logs.add_argument("--limit", type=int, default=50, help="Number of recent events to show")
    queue_logs.add_argument("--follow", "-f", action="store_true", help="Follow new events")
    queue_logs.add_argument("--interval", type=float, default=1.0, help="Follow refresh interval in seconds")
    queue_logs.add_argument("--verbose", action="store_true", help="Print event payload summary")
    queue_logs.add_argument("--jsonl", action="store_true", help="Print events as JSON Lines")
    queue_subparsers.add_parser("pause", help="Pause local queue after current task")
    queue_subparsers.add_parser("resume", help="Resume local queue")
    queue_subparsers.add_parser("stop-after-current", help="Stop queue runner after current task")
    queue_subparsers.add_parser("cancel-current", help="Request cancelling current running task")
    queue_retry = queue_subparsers.add_parser("retry", help="Retry failed queue tasks")
    queue_retry_target = queue_retry.add_mutually_exclusive_group(required=True)
    queue_retry_target.add_argument("task_id", nargs="?", type=int, help="Task id to retry")
    queue_retry_target.add_argument("--failed", action="store_true", help="Retry all failed/interrupted tasks")
    queue_skip = queue_subparsers.add_parser("skip", help="Skip a pending queue task")
    queue_skip.add_argument("task_id", type=int, help="Task id to skip")
    queue_remove = queue_subparsers.add_parser("remove", help="Remove a finished queue task")
    queue_remove.add_argument("task_id", type=int, help="Task id to remove")
    queue_clear = queue_subparsers.add_parser("clear", help="Clear finished queue tasks")
    queue_clear.add_argument("--completed", action="store_true", help="Clear completed tasks")
    queue_run = queue_subparsers.add_parser("run", help="Run pending tasks in foreground")
    queue_run.add_argument("--dry-run", action="store_true", help="Do not call remote services")
    queue_run.add_argument("--fail-fast", action="store_true", help="Stop on first failed task")

    daemon_parser = subparsers.add_parser("daemon", help="Manage local queue daemon")
    daemon_subparsers = daemon_parser.add_subparsers(dest="daemon_command", required=True)
    daemon_start = daemon_subparsers.add_parser("start", help="Start local queue daemon")
    daemon_start.add_argument("--dry-run", action="store_true", help="Run daemon tasks without remote services")
    daemon_start.add_argument("--interval", type=float, default=2.0, help="Polling interval in seconds")
    daemon_subparsers.add_parser("stop", help="Stop local queue daemon")
    daemon_subparsers.add_parser("status", help="Show local queue daemon status")
    daemon_run = daemon_subparsers.add_parser("run", help="Run local queue daemon in foreground")
    daemon_run.add_argument("--dry-run", action="store_true", help="Run daemon tasks without remote services")
    daemon_run.add_argument("--once", action="store_true", help="Exit after one idle polling round")
    daemon_run.add_argument("--interval", type=float, default=2.0, help="Polling interval in seconds")

    return parser


def main() -> int:
    signal.signal(signal.SIGINT, lambda *_: sys.exit(130))
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "queue":
        return _run_queue_command(args)
    if args.command == "daemon":
        return _run_daemon_command(args)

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
        workflow_task = WorkflowTask(
            task_type=args.command,
            input_path=input_path,
            output_prefix=prefix,
            dry_run=args.dry_run,
        )
        code = run_workflow_task(workflow_task, cfg, runner=run_one)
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
