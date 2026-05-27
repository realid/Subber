from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import shutil
import sys
import time
from pathlib import Path

import httpx

try:
    from rich.console import Console
    from rich.progress import (
        BarColumn,
        DownloadColumn,
        Progress,
        SpinnerColumn,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
        TransferSpeedColumn,
    )
except ImportError:
    Console = None
    Progress = None


class RemoteJobError(RuntimeError):
    pass


class SseDisconnected(RuntimeError):
    def __init__(self, message: str, had_state: bool) -> None:
        super().__init__(message)
        self.had_state = had_state


def ui_width(default: int = 110) -> int:
    max_width = default
    raw = os.getenv("SUBBER_UI_MAX_WIDTH")
    if raw:
        try:
            max_width = max(40, int(raw))
        except ValueError:
            max_width = default
    columns = shutil.get_terminal_size((max_width, 24)).columns
    return max(40, min(columns, max_width))


def stage_description(stage: str) -> str:
    if stage.startswith("separating_"):
        try:
            n = int(stage.split("_")[1]) + 1
            return f"人声分离 (模型 {n}/4)"
        except ValueError:
            return "人声分离"
    return {
        "queued": "",
        "separating": "人声分离 (模型 1/4)",
        "normalizing": "音频解码",
        "loading": "加载模型",
        "vad": "VAD 检测",
        "transcribing": "听译",
        "completed": "完成",
    }.get(stage, "处理中")


def format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_clock(seconds: object) -> str:
    try:
        total = max(0, int(float(seconds)))
    except (TypeError, ValueError):
        return "--:--"
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def segment_description(state: dict[str, object], fallback: str) -> str:
    try:
        index = int(state.get("segment_index") or 0)
        total = int(state.get("segment_total") or 0)
    except (TypeError, ValueError):
        return fallback
    if total <= 1 or index <= 0:
        return fallback
    start = format_clock(state.get("segment_start_seconds"))
    end = format_clock(state.get("segment_end_seconds"))
    return f"{fallback} {index}/{total} {start}-{end}"


def queue_description(state: dict[str, object]) -> str:
    try:
        position = int(state.get("queue_position") or 0)
        size = int(state.get("queue_size") or 0)
    except (TypeError, ValueError):
        return "排队中"
    if position > 0 and size > 0:
        return f"排队中 {position}/{size}"
    return "排队中"


def is_retryable_http_error(exc: Exception) -> bool:
    if isinstance(exc, httpx.RequestError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {502, 503, 504}
    return False


def retry_limit_reached(outage: float, limit: float) -> bool:
    return limit > 0 and outage >= limit


def srt_has_captions(data: bytes) -> bool:
    if not data:
        return False
    text = data.decode("utf-8-sig", errors="replace")
    return "-->" in text


def demucs_model_total(model: str) -> int:
    return 4 if model.strip().lower() == "htdemucs_ft" else 1


def demucs_stage_index(stage: str) -> int | None:
    if stage == "separating":
        return 0
    if not stage.startswith("separating_"):
        return None
    try:
        return max(0, int(stage.split("_", 1)[1]))
    except ValueError:
        return 0


def workflow_stage_for_state(endpoint: str, state: dict[str, object]) -> str:
    stage = str(state.get("stage") or state.get("state") or "")
    status = str(state.get("state") or "")
    if stage == "transcribing" or (status == "completed" and endpoint in {"transcribe", "pipeline"}):
        return "transcribe"
    return "remote_audio"


def workflow_progress_event(
    endpoint: str,
    job_id: str,
    state: dict[str, object],
    *,
    event: str = "remote_state",
) -> dict[str, object]:
    stage = str(state.get("stage") or state.get("state") or "")
    raw_percent = state.get("percent")
    try:
        progress = None if raw_percent is None else int(raw_percent)
    except (TypeError, ValueError):
        progress = None
    message = stage_description(stage)
    if stage == "queued":
        message = queue_description(state)
    if stage == "transcribing":
        message = segment_description(state, message)
    payload: dict[str, object] = {
        "remote_job_id": job_id,
        "remote_state": state.get("state"),
        "remote_stage": stage,
    }
    for key in (
        "queue_position", "queue_size", "segment_index", "segment_total",
        "segment_start_seconds", "segment_end_seconds",
    ):
        if state.get(key) is not None:
            payload[key] = state[key]
    return {
        "type": "workflow_event",
        "stage": workflow_stage_for_state(endpoint, state),
        "event": event,
        "message": message,
        "progress": progress,
        "payload": payload,
    }


def upload_progress_event(uploaded: int, total: int) -> dict[str, object]:
    percent = int(max(0, min(100, uploaded * 100 / max(1, total))))
    return {
        "type": "workflow_event",
        "stage": "remote_audio",
        "event": "upload",
        "message": "上传音频",
        "progress": percent,
        "payload": {
            "uploaded_bytes": uploaded,
            "total_bytes": total,
        },
    }


def print_json_event(event: dict[str, object]) -> None:
    print(json.dumps(event, ensure_ascii=False, sort_keys=True), flush=True)


def terminal_bar(percent: int, width: int) -> str:
    pct = max(0, min(100, percent))
    filled = round(width * pct / 100)
    return "━" * filled + "╺" + "━" * max(0, width - filled - 1) if pct < 100 else "━" * width


def make_progress(console: Console) -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("•"),
        TimeElapsedColumn(),
        TextColumn("elapsed"),
        console=console,
        transient=True,
    )


def make_upload_progress(console: Console) -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TextColumn("•"),
        TimeElapsedColumn(),
        console=console,
        transient=False,
    )


def _display_width(s: str) -> int:
    w = 0
    for ch in s:
        w += 2 if '一' <= ch <= '鿿' or '　' <= ch <= '〿' or '＀' <= ch <= '￯' else 1
    return w


def print_section(title: str, number: int) -> None:
    prefix = f"{number}. " if number > 0 else ""
    print(f"\n{prefix}{title}", file=sys.stderr, flush=True)


def default_audio_output(output_srt: Path) -> Path:
    name = output_srt.name
    if name.endswith(".ja.srt"):
        return output_srt.with_name(f"{name[:-7]}.vocals.wav")
    return output_srt.with_suffix(".vocals.wav")


def select_endpoint(job_mode: str, demucs_enable: str) -> str:
    if job_mode == "demucs":
        return "demucs"
    if demucs_enable.strip().lower() not in {"0", "false", "no", "off"}:
        return "pipeline"
    return "transcribe"


def build_idempotency_key(audio_sha256: str, endpoint: str, params: dict[str, object]) -> str:
    params_payload = json.dumps(params, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    key_payload = f"subber:{endpoint}:{audio_sha256}:{params_payload}".encode("utf-8")
    return hashlib.sha256(key_payload).hexdigest()


def format_bytes(value: float) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(value)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f}{unit}" if unit != "B" else f"{int(size)}B"
        size /= 1024
    return f"{size:.1f}TB"


class TerminalProgress:
    def __init__(self, label: str, *, total: int | None = None, bytes_mode: bool = False) -> None:
        self.label = label
        self.total = total
        self.bytes_mode = bytes_mode
        self.completed = 0
        self.started = time.monotonic()
        self.last_bucket: int | None = None
        self.rendered = False

    def update(
        self,
        completed: int | None = None,
        *,
        total: int | None = None,
        label: str | None = None,
        done: bool = False,
        force: bool = False,
    ) -> None:
        if completed is not None:
            self.completed = max(0, completed)
        if total is not None:
            self.total = total
        if label is not None:
            self.label = label
        elapsed = time.monotonic() - self.started
        line = self._line(elapsed, done=done)
        bucket = self._bucket(done)
        if sys.stderr.isatty():
            sys.stderr.write("\r" + line + "\033[K")
            if done:
                sys.stderr.write("\n")
            sys.stderr.flush()
            self.rendered = True
            return
        if force or done or bucket != self.last_bucket:
            print(line, flush=True)
            self.last_bucket = bucket

    def finish(self, *, done: bool = True) -> None:
        if not self.rendered and self.completed == 0 and self.total is None:
            return
        if done and self.total is not None:
            self.completed = self.total
        self.update(done=done, force=True)

    def _bucket(self, done: bool) -> int:
        if done:
            return 100
        if not self.total:
            return int(time.monotonic() - self.started) // 10
        return int(max(0, min(100, self.completed * 100 / self.total))) // 10

    def _line(self, elapsed: float, *, done: bool) -> str:
        elapsed_text = format_duration(elapsed)
        suffix = " done" if done else ""
        if self.total:
            pct = int(max(0, min(100, self.completed * 100 / self.total)))
            label_width = _display_width(self.label)
            bar_width = max(10, min(24, ui_width() - label_width - 34))
            if self.bytes_mode:
                rate = self.completed / max(0.001, elapsed)
                detail = f"{format_bytes(self.completed)}/{format_bytes(self.total)} {format_bytes(rate)}/s"
            else:
                detail = f"{self.completed}/{self.total}"
            return f"{self.label} {terminal_bar(pct, bar_width)} {pct:>3}%  {detail}  {elapsed_text}{suffix}"
        return f"{self.label} ...  {elapsed_text}{suffix}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    parser.add_argument("input_audio", type=Path)
    parser.add_argument("output_srt", type=Path)
    parser.add_argument("--language", default=os.getenv("WHISPER_LANG", "ja"))
    parser.add_argument("--vad-threshold", default=os.getenv("VAD_THRESHOLD", "0.25"))
    parser.add_argument("--vad-min-silence-ms", default=os.getenv("VAD_MIN_SILENCE_MS", "300"))
    parser.add_argument("--vad-speech-pad-ms", default=os.getenv("VAD_SPEECH_PAD_MS", "600"))
    parser.add_argument("--duplicate-window-ms", default=os.getenv("DUPLICATE_WINDOW_MS", "1500"))
    parser.add_argument("--max-subtitle-seconds", default=os.getenv("MAX_SUBTITLE_SECONDS", "7"))
    parser.add_argument("--segment-enable", default=os.getenv("WHISPER_SEGMENT_ENABLE", "0"))
    parser.add_argument("--segment-seconds", default=os.getenv("WHISPER_SEGMENT_SECONDS", "1800"))
    parser.add_argument("--segment-search-window-seconds", default=os.getenv("WHISPER_SEGMENT_SEARCH_WINDOW_SECONDS", "60"))
    parser.add_argument("--segment-min-silence-ms", default=os.getenv("WHISPER_SEGMENT_MIN_SILENCE_MS", "700"))
    parser.add_argument("--segment-silence-threshold-db", default=os.getenv("WHISPER_SEGMENT_SILENCE_THRESHOLD_DB", "-40"))
    parser.add_argument("--segment-overlap-seconds", default=os.getenv("WHISPER_SEGMENT_OVERLAP_SECONDS", "20"))
    parser.add_argument("--demucs-enable", default=os.getenv("DEMUCS_ENABLE", "1"))
    parser.add_argument("--demucs-model", default=os.getenv("DEMUCS_MODEL", "htdemucs_ft"))
    parser.add_argument("--demucs-shifts", default=os.getenv("DEMUCS_SHIFTS", "1"))
    parser.add_argument("--demucs-overlap", default=os.getenv("DEMUCS_OVERLAP", "0.25"))
    parser.add_argument("--download-audio", default=os.getenv("WHISPER_DOWNLOAD_AUDIO", "auto"))
    parser.add_argument("--audio-output", type=Path)
    parser.add_argument("--job-mode", choices=["transcribe", "demucs"], default="transcribe")
    parser.add_argument("--ui-demucs-step", type=int, default=2)
    parser.add_argument("--ui-whisper-step", type=int, default=3)
    parser.add_argument("--json-events", action="store_true")
    args = parser.parse_args()

    endpoint = select_endpoint(args.job_mode, args.demucs_enable)

    params = {
        "language": args.language,
        "vad_threshold": args.vad_threshold,
        "vad_min_silence_ms": args.vad_min_silence_ms,
        "vad_speech_pad_ms": args.vad_speech_pad_ms,
        "duplicate_window_ms": args.duplicate_window_ms,
        "max_subtitle_seconds": args.max_subtitle_seconds,
        "segment_enable": args.segment_enable,
        "segment_seconds": args.segment_seconds,
        "segment_search_window_seconds": args.segment_search_window_seconds,
        "segment_min_silence_ms": args.segment_min_silence_ms,
        "segment_silence_threshold_db": args.segment_silence_threshold_db,
        "segment_overlap_seconds": args.segment_overlap_seconds,
        "demucs_model": args.demucs_model,
        "demucs_shifts": args.demucs_shifts,
        "demucs_overlap": args.demucs_overlap,
        "input_ext": args.input_audio.suffix.lstrip(".").lower() or "wav",
    }
    # 音频和参数共同组成幂等 key，避免同一音频换参数后复用旧结果。
    audio_hash = hashlib.sha256()
    with open(args.input_audio, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            audio_hash.update(chunk)
    params["key"] = build_idempotency_key(audio_hash.hexdigest(), endpoint, params)

    url = args.base_url.rstrip("/")
    client = httpx.Client(trust_env=False, timeout=httpx.Timeout(30, read=None, write=120, pool=30))
    job_id = ""
    last_plain_progress: tuple[str, int | None] | None = None
    last_plain_heartbeat = 0.0
    heartbeat_seconds = float(os.getenv("REMOTE_HEARTBEAT_SECONDS", "10"))
    connect_retry_seconds = float(os.getenv("REMOTE_CONNECT_RETRY_SECONDS", "120"))
    status_retry_seconds = float(os.getenv("REMOTE_STATUS_RETRY_SECONDS", "0"))
    poll_seconds = float(os.getenv("REMOTE_POLL_SECONDS", "5"))
    sse_retry_seconds = float(os.getenv("REMOTE_SSE_RETRY_SECONDS", "60"))
    sse_reconnect_seconds = [
        float(value)
        for value in os.getenv("REMOTE_SSE_RECONNECT_SECONDS", "1,2,5,10").split(",")
        if value.strip()
    ]
    if not sse_reconnect_seconds:
        sse_reconnect_seconds = [1.0, 2.0, 5.0, 10.0]
    use_rich = (
        Console is not None
        and Progress is not None
        and sys.stderr.isatty()
        and os.getenv("NO_PROGRESS", "0") != "1"
    )
    console = Console(stderr=True, width=ui_width()) if use_rich else None
    download_audio = str(args.download_audio).strip().lower()
    should_download_audio = (
        download_audio in {"1", "true", "yes", "on"}
        or (download_audio == "auto" and endpoint in ("demucs", "pipeline"))
    )
    audio_output = args.audio_output or default_audio_output(args.output_srt)

    def stop_handler(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop_handler)

    def delete_job() -> None:
        if not job_id:
            return
        try:
            client.delete(f"{url}/{endpoint}/{job_id}")
        except httpx.HTTPError:
            pass

    try:
        total_bytes = args.input_audio.stat().st_size
        print_section("远端处理", args.ui_demucs_step)
        print(f"服务: {url}", flush=True)
        upload_progress = make_upload_progress(console) if console is not None else None
        upload_task = None
        terminal_upload = None if upload_progress is not None else TerminalProgress("上传音频", total=total_bytes, bytes_mode=True)
        last_upload_event_bucket: int | None = None

        def upload_body():
            nonlocal last_upload_event_bucket
            uploaded = 0
            with args.input_audio.open("rb") as source:
                while True:
                    data = source.read(1024 * 1024)
                    if not data:
                        break
                    yield data
                    uploaded += len(data)
                    if upload_progress is not None and upload_task is not None:
                        upload_progress.update(upload_task, completed=uploaded)
                    elif terminal_upload is not None:
                        terminal_upload.update(uploaded)
                    if args.json_events:
                        bucket = int(max(0, min(100, uploaded * 100 / max(1, total_bytes)))) // 5
                        if bucket != last_upload_event_bucket:
                            print_json_event(upload_progress_event(uploaded, total_bytes))
                            last_upload_event_bucket = bucket

        if upload_progress is not None:
            upload_progress.start()
            upload_task = upload_progress.add_task("上传音频", total=total_bytes)
        first_upload_failure: float | None = None
        last_upload_warning = 0.0
        try:
            while True:
                if upload_progress is not None and upload_task is not None:
                    upload_progress.update(upload_task, completed=0)
                elif terminal_upload is not None:
                    terminal_upload.completed = 0
                try:
                    response = client.post(
                        f"{url}/{endpoint}",
                        params=params,
                        headers={"Content-Length": str(total_bytes), "Content-Type": "application/octet-stream"},
                        content=upload_body(),
                    )
                    break
                except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                    now = time.monotonic()
                    if first_upload_failure is None:
                        first_upload_failure = now
                    outage = now - first_upload_failure
                    if retry_limit_reached(outage, connect_retry_seconds):
                        raise RuntimeError(
                            f"远程听译服务连续 {format_duration(outage)} 无法连接: {exc}"
                        ) from exc
                    if outage >= 30 and now - last_upload_warning >= heartbeat_seconds:
                        print("上传音频: 等待服务响应，继续重试", flush=True)
                        last_upload_warning = now
                    time.sleep(1)
        finally:
            if upload_progress is not None:
                upload_progress.stop()
            elif terminal_upload is not None:
                terminal_upload.finish(done=True)
        response.raise_for_status()
        resp_json = response.json()
        job_id = resp_json["id"]
        job_state = resp_json.get("state", "queued")
        if args.json_events:
            print_json_event(workflow_progress_event(endpoint, job_id, resp_json, event="job_created"))

        # Idempotent hit: job already completed, skip to result download
        if job_state == "completed":
            print(f"任务已完成 (复用): {job_id}", flush=True)
            if endpoint in ("transcribe", "pipeline"):
                result = client.get(f"{url}/{endpoint}/{job_id}/result")
                result.raise_for_status()
                if not srt_has_captions(result.content):
                    raise RuntimeError("远程返回空字幕或无有效时间轴")
                tmp_output = args.output_srt.with_name(f"{args.output_srt.name}.tmp")
                tmp_output.write_bytes(result.content)
                tmp_output.replace(args.output_srt)
                print(f"远程听译完成: {args.output_srt}", flush=True)
            if endpoint in ("demucs", "pipeline") and should_download_audio:
                audio_tmp = audio_output.with_name(f"{audio_output.name}.tmp")
                audio_resp = client.get(f"{url}/{endpoint}/{job_id}/audio")
                if audio_resp.status_code != 404:
                    audio_resp.raise_for_status()
                    audio_tmp.write_bytes(audio_resp.content)
                    audio_tmp.replace(audio_output)
                    print(f"人声音频: {audio_output}", flush=True)
            client.delete(f"{url}/{endpoint}/{job_id}").raise_for_status()
            return 0

        run_started = time.monotonic()
        first_status_failure: float | None = None
        last_status_warning = 0.0
        demucs_total = demucs_model_total(args.demucs_model) if args.demucs_enable != "0" else 0
        stage_progress: TerminalProgress | None = None
        stage_progress_key = ""
        demucs_section_printed = False
        whisper_section_printed = False

        def finish_stage_progress(done: bool = True) -> None:
            nonlocal stage_progress, stage_progress_key
            if stage_progress is not None:
                stage_progress.finish(done=done)
                stage_progress = None
                stage_progress_key = ""

        def show_wait_status(key: str, label: str) -> None:
            nonlocal stage_progress, stage_progress_key
            if stage_progress is None or stage_progress_key != key:
                finish_stage_progress(done=False)
                stage_progress_key = key
                stage_progress = TerminalProgress(label)
            stage_progress.update(label=label, force=True)

        def refresh_active_progress() -> None:
            if stage_progress is not None and stage_progress.total is None:
                stage_progress.update(force=True)

        def show_demucs(stage: str, percent: int | None) -> None:
            nonlocal demucs_section_printed, stage_progress, stage_progress_key
            index = demucs_stage_index(stage)
            if index is None:
                return
            pct = max(0, min(100, int(percent or 0)))
            if not demucs_section_printed:
                demucs_section_printed = True
            description = "人声分离"
            if stage_progress is None or stage_progress_key != "demucs":
                finish_stage_progress(done=True)
                stage_progress_key = "demucs"
                stage_progress = TerminalProgress(description, total=100)
            stage_progress.update(pct, total=100, label=description)

        def show_state(state: dict[str, object]) -> str:
            nonlocal last_plain_progress, last_plain_heartbeat, stage_progress, stage_progress_key, whisper_section_printed
            status = str(state["state"])
            stage = str(state.get("stage") or status)
            raw_percent = state.get("percent")
            percent = int(raw_percent) if raw_percent is not None else None
            if args.json_events:
                print_json_event(workflow_progress_event(endpoint, job_id, state))
            demucs_index = demucs_stage_index(stage)
            if stage in {"queued"}:
                description = queue_description(state)
                if stage_progress is None or stage_progress_key != stage:
                    finish_stage_progress(done=True)
                    stage_progress_key = stage
                    stage_progress = TerminalProgress(description)
                stage_progress.update(label=description)
                return status
            if demucs_index is not None:
                show_demucs(stage, percent)
                return status
            if stage == "normalizing" and demucs_total > 0 and not demucs_section_printed:
                description = "远端音频准备"
            else:
                description = stage_description(stage)
            if stage == "transcribing":
                description = segment_description(state, description)
            if stage in {"transcribing"} and not whisper_section_printed:
                finish_stage_progress(done=True)
                print_section("生成字幕", args.ui_whisper_step)
                whisper_section_printed = True
            if stage_progress is None or stage_progress_key != stage:
                finish_stage_progress(done=True)
                stage_progress_key = stage
                stage_progress = TerminalProgress(description, total=100 if percent is not None else None)
            if percent is None:
                stage_progress.update(label=description)
            else:
                stage_progress.update(percent, total=100, label=description)
            if status == "completed":
                finish_stage_progress(done=True)
            return status

        def poll_status() -> None:
            nonlocal first_status_failure, last_status_warning
            while True:
                try:
                    state_response = client.get(f"{url}/{endpoint}/{job_id}")
                    state_response.raise_for_status()
                    first_status_failure = None
                except (httpx.RequestError, httpx.HTTPStatusError) as exc:
                    if not is_retryable_http_error(exc):
                        raise
                    now = time.monotonic()
                    if first_status_failure is None:
                        first_status_failure = now
                    outage = now - first_status_failure
                    if retry_limit_reached(outage, status_retry_seconds):
                        raise RuntimeError(
                            f"远程听译服务连续 {format_duration(outage)} 无响应: {exc}"
                        ) from exc
                    if now - last_status_warning >= heartbeat_seconds:
                        elapsed = format_duration(now - run_started)
                        show_wait_status("status_retry", f"状态查询重试 · 已运行 {elapsed}")
                        last_status_warning = now
                    time.sleep(1)
                    continue
                state = state_response.json()
                status = show_state(state)
                if status == "completed":
                    return
                if status in {"failed", "cancelled"}:
                    logs = "\n".join(state.get("logs") or [])
                    raise RemoteJobError(str(state.get("error") or logs or status))
                time.sleep(poll_seconds)

        def stream_status_once() -> None:
            had_state = False
            try:
                with client.stream("GET", f"{url}/{endpoint}/{job_id}/events") as response:
                    response.raise_for_status()
                    if "text/event-stream" not in response.headers.get("content-type", ""):
                        raise RuntimeError("远程服务不支持 SSE 进度流")
                    data_lines: list[str] = []
                    for line in response.iter_lines():
                        if line.startswith(":"):
                            refresh_active_progress()
                            continue
                        if line.startswith("data:"):
                            data_lines.append(line[5:].lstrip())
                            continue
                        if line:
                            continue
                        if not data_lines:
                            continue
                        state = json.loads("\n".join(data_lines))
                        data_lines.clear()
                        had_state = True
                        status = show_state(state)
                        if status == "completed":
                            return
                        if status in {"failed", "cancelled"}:
                            logs = "\n".join(state.get("logs") or [])
                            raise RemoteJobError(str(state.get("error") or logs or status))
            except RemoteJobError:
                raise
            except Exception as exc:
                raise SseDisconnected(str(exc) or type(exc).__name__, had_state) from exc
            raise SseDisconnected("SSE 进度流已断开", had_state)

        def stream_status() -> None:
            first_failure: float | None = None
            attempts = 0
            while True:
                try:
                    stream_status_once()
                    return
                except RemoteJobError:
                    raise
                except SseDisconnected as exc:
                    now = time.monotonic()
                    if exc.had_state:
                        first_failure = None
                        attempts = 0
                    if first_failure is None:
                        first_failure = now
                    outage = now - first_failure
                    if retry_limit_reached(outage, sse_retry_seconds):
                        raise RuntimeError(
                            f"SSE 进度流连续 {format_duration(outage)} 无法恢复: {exc}"
                        ) from exc
                    delay = sse_reconnect_seconds[min(attempts, len(sse_reconnect_seconds) - 1)]
                    attempts += 1
                    elapsed = format_duration(time.monotonic() - run_started)
                    show_wait_status("sse_retry", f"进度流重连 · {delay:.0f}s 后重试 · 已运行 {elapsed}")
                    time.sleep(delay)

        try:
            try:
                stream_status()
            except RemoteJobError:
                raise
            except (httpx.RequestError, httpx.HTTPStatusError, RuntimeError) as exc:
                if str(exc).strip():
                    show_wait_status("poll_fallback", f"SSE 不可用，改用 {poll_seconds:.0f}s 状态查询")
                poll_status()
        finally:
            finish_stage_progress(done=True)

        if endpoint in ("transcribe", "pipeline"):
            first_result_failure: float | None = None
            last_result_warning = 0.0
            while True:
                try:
                    result = client.get(f"{url}/{endpoint}/{job_id}/result")
                    result.raise_for_status()
                    break
                except (httpx.RequestError, httpx.HTTPStatusError) as exc:
                    if not is_retryable_http_error(exc):
                        raise
                    now = time.monotonic()
                    if first_result_failure is None:
                        first_result_failure = now
                    outage = now - first_result_failure
                    if retry_limit_reached(outage, status_retry_seconds):
                        raise RuntimeError(
                            f"远程结果连续 {format_duration(outage)} 无响应: {exc}"
                        ) from exc
                    if now - last_result_warning >= heartbeat_seconds:
                        elapsed = format_duration(now - run_started)
                        print(f"远程结果: 下载暂时无响应 • 已运行 {elapsed} • 继续重试", flush=True)
                        last_result_warning = now
                    time.sleep(1)
            if not srt_has_captions(result.content):
                raise RuntimeError("远程返回空字幕或无有效时间轴，听译失败")
            tmp_output = args.output_srt.with_name(f"{args.output_srt.name}.tmp")
            tmp_output.write_bytes(result.content)
            tmp_output.replace(args.output_srt)
        if should_download_audio:
            audio_tmp = audio_output.with_name(f"{audio_output.name}.tmp")
            audio_progress = None
            audio_task = None
            terminal_audio: TerminalProgress | None = None
            try:
                with client.stream("GET", f"{url}/{endpoint}/{job_id}/audio") as audio_response:
                    if audio_response.status_code == 404:
                        print("警告: 远端没有可下载的人声音频，已跳过。", flush=True)
                        raise FileNotFoundError("remote separated audio not found")
                    audio_response.raise_for_status()
                    total = int(audio_response.headers.get("Content-Length") or "0")
                    if console is not None:
                        audio_progress = make_upload_progress(console)
                        audio_progress.start()
                        audio_task = audio_progress.add_task("下载人声 WAV", total=total or None)
                    else:
                        terminal_audio = TerminalProgress(
                            "下载人声 WAV",
                            total=total or None,
                            bytes_mode=True,
                        )
                    downloaded = 0
                    with audio_tmp.open("wb") as target:
                        for chunk in audio_response.iter_bytes(1024 * 1024):
                            if not chunk:
                                continue
                            target.write(chunk)
                            downloaded += len(chunk)
                            if audio_progress is not None and audio_task is not None:
                                audio_progress.update(audio_task, completed=downloaded)
                            elif terminal_audio is not None:
                                terminal_audio.update(downloaded)
                if audio_progress is not None:
                    audio_progress.stop()
                elif terminal_audio is not None:
                    terminal_audio.finish(done=True)
                audio_tmp.replace(audio_output)
                print(f"人声音频: {audio_output}", flush=True)
            except FileNotFoundError:
                audio_tmp.unlink(missing_ok=True)
                if endpoint == "demucs":
                    raise RuntimeError("远端没有返回人声音频，Demucs 阶段失败")
            except Exception:
                if audio_progress is not None:
                    audio_progress.stop()
                elif terminal_audio is not None:
                    terminal_audio.finish(done=False)
                audio_tmp.unlink(missing_ok=True)
                raise
        client.delete(f"{url}/{endpoint}/{job_id}").raise_for_status()
        job_id = ""
        if endpoint == "demucs":
            print("远程人声分离完成", flush=True)
        else:
            print(f"远程听译完成: {args.output_srt}", flush=True)
        return 0
    except KeyboardInterrupt:
        if job_id:
            delete_job()
        print("\n已取消", file=sys.stderr)
        return 130
    except Exception as exc:
        msg = str(exc).strip()
        if not msg:
            msg = type(exc).__name__
        print(f"远程听译失败: {msg}", file=sys.stderr)
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
