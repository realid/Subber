from __future__ import annotations

import argparse
import os
import signal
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
        transient=False,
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


def stage_description(stage: str) -> str:
    if stage.startswith("separating_"):
        try:
            n = int(stage.split("_")[1]) + 1
            return f"人声分离 (模型 {n}/4)"
        except ValueError:
            return "人声分离"
    return {
        "queued": "排队中",
        "separating": "人声分离 (模型 1/4)",
        "normalizing": "人声转 16k mono",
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


def is_retryable_http_error(exc: Exception) -> bool:
    if isinstance(exc, httpx.RequestError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {502, 503, 504}
    return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    parser.add_argument("input_wav", type=Path)
    parser.add_argument("output_srt", type=Path)
    parser.add_argument("--model", default=os.getenv("WHISPER_MODEL_FILE", "ggml-large-v3.bin"))
    parser.add_argument("--vad-model", default=os.getenv("VAD_MODEL_FILE", "ggml-silero-v6.2.0.bin"))
    parser.add_argument("--language", default=os.getenv("WHISPER_LANG", "ja"))
    parser.add_argument("--vad-threshold", default=os.getenv("VAD_THRESHOLD", "0.25"))
    parser.add_argument("--vad-min-silence-ms", default=os.getenv("VAD_MIN_SILENCE_MS", "300"))
    parser.add_argument("--vad-speech-pad-ms", default=os.getenv("VAD_SPEECH_PAD_MS", "600"))
    parser.add_argument("--duplicate-window-ms", default=os.getenv("DUPLICATE_WINDOW_MS", "1500"))
    parser.add_argument("--max-subtitle-seconds", default=os.getenv("MAX_SUBTITLE_SECONDS", "7"))
    parser.add_argument("--whisper-extra-args", default=os.getenv("WHISPER_EXTRA_ARGS", "-bo 8 -bs 8 -sow -ml 42 -sns"))
    parser.add_argument("--demucs-enable", default=os.getenv("DEMUCS_ENABLE", "1"))
    parser.add_argument("--demucs-model", default=os.getenv("DEMUCS_MODEL", "htdemucs_ft"))
    parser.add_argument("--demucs-shifts", default=os.getenv("DEMUCS_SHIFTS", "1"))
    parser.add_argument("--demucs-overlap", default=os.getenv("DEMUCS_OVERLAP", "0.25"))
    args = parser.parse_args()

    params = {
        "model": args.model,
        "vad_model": args.vad_model,
        "language": args.language,
        "vad_threshold": args.vad_threshold,
        "vad_min_silence_ms": args.vad_min_silence_ms,
        "vad_speech_pad_ms": args.vad_speech_pad_ms,
        "duplicate_window_ms": args.duplicate_window_ms,
        "max_subtitle_seconds": args.max_subtitle_seconds,
        "whisper_extra_args": args.whisper_extra_args,
        "demucs_enable": args.demucs_enable,
        "demucs_model": args.demucs_model,
        "demucs_shifts": args.demucs_shifts,
        "demucs_overlap": args.demucs_overlap,
    }
    url = args.base_url.rstrip("/")
    client = httpx.Client(trust_env=False, timeout=httpx.Timeout(30, read=120))
    job_id = ""
    last_plain_progress: tuple[str, int | None] | None = None
    last_plain_heartbeat = 0.0
    heartbeat_seconds = float(os.getenv("REMOTE_HEARTBEAT_SECONDS", "10"))
    status_retry_seconds = float(os.getenv("REMOTE_STATUS_RETRY_SECONDS", "120"))
    use_rich = (
        Console is not None
        and Progress is not None
        and sys.stderr.isatty()
        and os.getenv("NO_PROGRESS", "0") != "1"
    )
    console = Console(stderr=True) if use_rich else None

    def stop_handler(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop_handler)

    def delete_job() -> None:
        if not job_id:
            return
        try:
            client.delete(f"{url}/jobs/{job_id}")
        except httpx.HTTPError:
            pass

    try:
        print(f"上传音频到远程听译服务: {url}", flush=True)
        upload_progress = make_upload_progress(console) if console is not None else None
        upload_task = None
        total_bytes = args.input_wav.stat().st_size

        def upload_body():
            with args.input_wav.open("rb") as source:
                while True:
                    data = source.read(1024 * 1024)
                    if not data:
                        break
                    yield data
                    if upload_progress is not None and upload_task is not None:
                        upload_progress.advance(upload_task, len(data))

        if upload_progress is not None:
            upload_progress.start()
            upload_task = upload_progress.add_task("上传 WAV", total=total_bytes)
        first_upload_failure: float | None = None
        last_upload_warning = 0.0
        try:
            while True:
                if upload_progress is not None and upload_task is not None:
                    upload_progress.update(upload_task, completed=0)
                try:
                    response = client.post(
                        f"{url}/jobs",
                        params=params,
                        headers={"Content-Length": str(total_bytes), "Content-Type": "audio/wav"},
                        content=upload_body(),
                    )
                    break
                except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                    now = time.monotonic()
                    if first_upload_failure is None:
                        first_upload_failure = now
                    outage = now - first_upload_failure
                    if outage >= status_retry_seconds:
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
        response.raise_for_status()
        job_id = response.json()["id"]
        print(f"远程任务: {job_id}", flush=True)

        progress = make_progress(console) if console is not None else None
        task_id = None
        run_started = time.monotonic()
        first_status_failure: float | None = None
        last_status_warning = 0.0

        if progress is not None:
            progress.start()
        try:
            while True:
                try:
                    state_response = client.get(f"{url}/jobs/{job_id}")
                    state_response.raise_for_status()
                    first_status_failure = None
                except (httpx.RequestError, httpx.HTTPStatusError) as exc:
                    if not is_retryable_http_error(exc):
                        raise
                    now = time.monotonic()
                    if first_status_failure is None:
                        first_status_failure = now
                    outage = now - first_status_failure
                    if outage >= status_retry_seconds:
                        raise RuntimeError(
                            f"远程听译服务连续 {format_duration(outage)} 无响应: {exc}"
                        ) from exc
                    # Only warn if outage > 30s — brief hiccups during Demucs are normal
                    if outage >= 30:
                        if progress is not None:
                            if task_id is None:
                                task_id = progress.add_task("等待服务响应", total=None)
                            progress.update(task_id, description="等待服务响应", total=None)
                        elif now - last_status_warning >= heartbeat_seconds:
                            elapsed = format_duration(now - run_started)
                            print(f"等待服务响应 • 已运行 {elapsed}", flush=True)
                            last_status_warning = now
                    time.sleep(1)
                    continue
                state = state_response.json()
                status = state["state"]
                stage = str(state.get("stage") or status)
                raw_percent = state.get("percent")
                percent = int(raw_percent) if raw_percent is not None else None
                description = stage_description(stage)
                if progress is not None:
                    if task_id is None:
                        task_id = progress.add_task(description, total=None)
                    if percent is None:
                        progress.update(task_id, description=f"{description} • 运行中", total=None)
                    else:
                        progress.update(task_id, completed=percent, total=100, description=description)
                else:
                    now = time.monotonic()
                    progress_changed = last_plain_progress != (stage, percent)
                    heartbeat_due = (
                        heartbeat_seconds > 0
                        and now - last_plain_heartbeat >= heartbeat_seconds
                    )
                    if progress_changed or heartbeat_due:
                        suffix = f" {percent}%" if percent is not None else ""
                        if progress_changed:
                            print(f"{description}{suffix}", flush=True)
                        else:
                            elapsed = format_duration(now - run_started)
                            print(f"{description}{suffix} • 已运行 {elapsed} • 仍在运行", flush=True)
                        last_plain_progress = (stage, percent)
                        last_plain_heartbeat = now
                if status == "completed":
                    break
                if status in {"failed", "cancelled"}:
                    logs = "\n".join(state.get("logs") or [])
                    raise RuntimeError(state.get("error") or logs or status)
                time.sleep(0.5)
        finally:
            if progress is not None:
                progress.stop()

        print("远程结果: 下载日文字幕", flush=True)
        first_result_failure: float | None = None
        last_result_warning = 0.0
        while True:
            try:
                result = client.get(f"{url}/jobs/{job_id}/result")
                result.raise_for_status()
                break
            except (httpx.RequestError, httpx.HTTPStatusError) as exc:
                if not is_retryable_http_error(exc):
                    raise
                now = time.monotonic()
                if first_result_failure is None:
                    first_result_failure = now
                outage = now - first_result_failure
                if outage >= status_retry_seconds:
                    raise RuntimeError(
                        f"远程结果连续 {format_duration(outage)} 无响应: {exc}"
                    ) from exc
                if now - last_result_warning >= heartbeat_seconds:
                    elapsed = format_duration(now - run_started)
                    print(f"远程结果: 下载暂时无响应 • 已运行 {elapsed} • 继续重试", flush=True)
                    last_result_warning = now
                time.sleep(1)
        args.output_srt.write_bytes(result.content)
        client.delete(f"{url}/jobs/{job_id}").raise_for_status()
        job_id = ""
        print(f"远程听译完成: {args.output_srt}", flush=True)
        return 0
    except KeyboardInterrupt:
        if job_id:
            delete_job()
        print("\n已取消", file=sys.stderr)
        return 130
    except Exception as exc:
        if job_id:
            delete_job()
        msg = str(exc).strip()
        if not msg:
            msg = type(exc).__name__
        print(f"远程听译失败: {msg}", file=sys.stderr)
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
