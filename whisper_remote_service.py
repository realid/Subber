#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import asyncio
import logging
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse


HOST = os.getenv("WHISPER_SERVICE_HOST", "0.0.0.0")
PORT = int(os.getenv("WHISPER_SERVICE_PORT", "8082"))
ROOT = Path(os.getenv("WHISPER_SERVICE_JOBS", r"D:\ai\whisper\service_jobs"))
PYTHON = os.getenv("WHISPER_SERVICE_PYTHON", r"D:\ai\demucs\.venv\Scripts\python.exe")
SCRIPT = os.getenv("WHISPER_SERVICE_SCRIPT", r"D:\ai\whisper\transcribe_srt_chunked.py")
WHISPER_CLI = os.getenv("WHISPER_SERVICE_CLI", r"D:\ai\whisper\bin\Release\whisper-cli.exe")
MODEL_DIR = Path(os.getenv("WHISPER_SERVICE_MODEL_DIR", r"D:\ai\models"))
DEMUCS_PYTHON = os.getenv("DEMUCS_PYTHON", r"D:\ai\demucs\.venv\Scripts\python.exe")
DEMUCS_JOBS = Path(os.getenv("DEMUCS_JOBS", r"D:\ai\demucs\jobs"))
FFMPEG = os.getenv("FFMPEG", "ffmpeg")
FFPROBE = os.getenv("FFPROBE", "ffprobe")
KEEP_FAILED_JOBS = os.getenv("WHISPER_KEEP_FAILED_JOBS", "1").strip().lower() in {"1", "true", "yes", "on"}
MIN_AUDIO_DURATION_RATIO = float(os.getenv("WHISPER_MIN_AUDIO_DURATION_RATIO", "0.95"))
MIN_AUDIO_MEAN_DB = float(os.getenv("WHISPER_MIN_AUDIO_MEAN_DB", "-60"))
MIN_AUDIO_MAX_DB = float(os.getenv("WHISPER_MIN_AUDIO_MAX_DB", "-50"))
SSE_STATUS_INTERVAL_SECONDS = float(os.getenv("SSE_STATUS_INTERVAL_SECONDS", "0.5"))
SSE_KEEPALIVE_SECONDS = float(os.getenv("SSE_KEEPALIVE_SECONDS", "10"))
PROGRESS_RE = re.compile(r"(\w+)=([^\s]+)")
TQDM_PERCENT_RE = re.compile(r"(?<!\d)(100|[1-9]?\d)%\|")

jobs: dict[str, dict[str, object]] = {}
jobs_lock = threading.RLock()
app = FastAPI(title="Subber Whisper Service", version="1.0")
logger = logging.getLogger("subber.whisper_service")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname.lower(),
            "component": "whisper_service",
            "event": getattr(record, "event", record.getMessage()),
            "message": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update(fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.setLevel(os.getenv("WHISPER_SERVICE_LOG_LEVEL", "INFO").upper())
    logger.propagate = False


def log_event(level: int, event: str, **fields: Any) -> None:
    logger.log(level, event, extra={"event": event, "fields": fields})


def query_value(query: dict[str, list[str]], name: str, default: str) -> str:
    values = query.get(name)
    return values[0] if values else default


def safe_audio_ext(value: str) -> str:
    ext = value.strip().lower().lstrip(".")
    if ext in {"wav", "flac", "mp3", "m4a", "aac", "ogg", "opus", "wma"}:
        return ext
    return "wav"


def job_public(job: dict[str, object]) -> dict[str, object]:
    public = {
        key: job.get(key)
        for key in (
            "id", "state", "stage", "percent", "error", "logs", "directory", "audio_ready",
            "segment_index", "segment_total", "segment_start_seconds", "segment_end_seconds",
            "segment_completed",
        )
    }
    if isinstance(public.get("logs"), list):
        public["logs"] = list(public["logs"])
    return public


def get_job_snapshot(job_id: str) -> tuple[dict[str, object] | None, dict[str, object] | None]:
    if not jobs_lock.acquire(timeout=2):
        raise TimeoutError("job state lock timeout")
    try:
        job = jobs.get(job_id)
        public = job_public(job) if job else None
        return job, public
    finally:
        jobs_lock.release()


def require_job_snapshot(job_id: str) -> tuple[dict[str, object], dict[str, object]]:
    try:
        job, public = get_job_snapshot(job_id)
    except TimeoutError as exc:
        raise HTTPException(status_code=503, detail="job state is busy") from exc
    if not job or not public:
        raise HTTPException(status_code=404, detail="job not found")
    return job, public


def bool_value(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def set_job_progress(job_id: str, stage: str, percent: int | None = None) -> None:
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return
        previous_stage = job.get("stage")
        previous_percent = job.get("percent")
        job["stage"] = stage
        job["percent"] = percent
    if previous_stage != stage or previous_percent != percent:
        log_event(logging.INFO, "job_progress", job_id=job_id, stage=stage, percent=percent)


def append_job_log(job_id: str, line: str) -> None:
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return
        logs = job["logs"]
        assert isinstance(logs, list)
        logs.append(line)
        del logs[:-20]
    if line.startswith("{"):
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            return
        event = str(payload.get("event") or "")
        with jobs_lock:
            job = jobs.get(job_id)
            if job:
                if event == "segments_built":
                    job["segment_total"] = int(payload.get("count") or 0)
                    job["segment_index"] = 0
                    job["segment_completed"] = 0
                    job["segment_start_seconds"] = None
                    job["segment_end_seconds"] = None
                elif event == "segment_start":
                    job["segment_index"] = int(payload.get("index") or 0)
                    job["segment_total"] = int(payload.get("total") or job.get("segment_total") or 0)
                    job["segment_start_seconds"] = payload.get("start_seconds")
                    job["segment_end_seconds"] = payload.get("end_seconds")
                elif event == "segment_complete":
                    job["segment_completed"] = int(payload.get("index") or job.get("segment_completed") or 0)
                    job["segment_total"] = int(payload.get("total") or job.get("segment_total") or 0)
        level_name = str(payload.get("level") or "info").upper()
        level = getattr(logging, level_name, logging.INFO)
        log_event(
            level,
            "child_event",
            job_id=job_id,
            child_component=payload.get("component"),
            child_event=payload.get("event"),
            child=payload,
        )


def parse_tqdm_percent(line: str) -> int | None:
    match = TQDM_PERCENT_RE.search(line)
    if not match:
        return None
    return int(match.group(1))


def srt_has_captions(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    return "-->" in text


def cleanup_failed_job(job_id: str, job_dir: Path) -> None:
    if KEEP_FAILED_JOBS:
        log_event(logging.INFO, "job_files_kept", job_id=job_id, directory=str(job_dir))
        return
    shutil.rmtree(str(job_dir), ignore_errors=True)
    log_event(logging.INFO, "job_files_removed", job_id=job_id, directory=str(job_dir))


def probe_audio_metadata(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            FFPROBE,
            "-v", "error",
            "-show_entries", "format=duration:stream=codec_type,sample_rate,channels",
            "-of", "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {result.stderr.strip()}")
    data = json.loads(result.stdout or "{}")
    audio_stream = next(
        (stream for stream in data.get("streams", []) if stream.get("codec_type") == "audio"),
        {},
    )
    duration = float(data.get("format", {}).get("duration") or 0)
    return {
        "duration_seconds": duration,
        "sample_rate": int(audio_stream.get("sample_rate") or 0),
        "channels": int(audio_stream.get("channels") or 0),
        "size_bytes": path.stat().st_size if path.exists() else 0,
    }


def probe_audio_volume(path: Path) -> dict[str, float | None]:
    result = subprocess.run(
        [
            FFMPEG,
            "-hide_banner",
            "-nostats",
            "-i", str(path),
            "-af", "volumedetect",
            "-f", "null",
            os.devnull,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg volumedetect failed for {path}: {result.stderr.strip()}")
    stderr = result.stderr or ""
    mean_match = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?) dB", stderr)
    max_match = re.search(r"max_volume:\s*(-?\d+(?:\.\d+)?) dB", stderr)
    return {
        "mean_volume_db": float(mean_match.group(1)) if mean_match else None,
        "max_volume_db": float(max_match.group(1)) if max_match else None,
    }


def validate_audio(
    job_id: str,
    label: str,
    path: Path,
    *,
    reference_duration: float | None = None,
    require_signal: bool = False,
) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError(f"{label} audio missing or empty: {path}")
    metadata = probe_audio_metadata(path)
    duration = float(metadata["duration_seconds"])
    if duration <= 0:
        raise RuntimeError(f"{label} audio has invalid duration: {path}")
    if reference_duration is not None:
        ratio = duration / reference_duration if reference_duration > 0 else 0
        metadata["duration_ratio"] = ratio
        if ratio < MIN_AUDIO_DURATION_RATIO:
            log_event(logging.ERROR, "audio_duration_mismatch", job_id=job_id, label=label, **metadata)
            raise RuntimeError(
                f"{label} audio duration mismatch: {duration:.2f}s vs {reference_duration:.2f}s"
            )
    if require_signal:
        volume = probe_audio_volume(path)
        metadata.update(volume)
        mean_db = volume.get("mean_volume_db")
        max_db = volume.get("max_volume_db")
        if mean_db is None or max_db is None:
            raise RuntimeError(f"{label} audio volume probe failed: {path}")
        if mean_db <= MIN_AUDIO_MEAN_DB or max_db <= MIN_AUDIO_MAX_DB:
            log_event(logging.ERROR, "audio_too_quiet", job_id=job_id, label=label, **metadata)
            raise RuntimeError(
                f"{label} audio appears too quiet: mean {mean_db:.1f} dB, max {max_db:.1f} dB"
            )
    log_event(logging.INFO, "audio_probe_ok", job_id=job_id, label=label, path=str(path), **metadata)
    return metadata


def run_process(job_id: str, args: list[str], progress_stage: str | None = None) -> int:
    started = time.monotonic()
    with jobs_lock:
        job = jobs.get(job_id)
        if not job or job["state"] == "cancelled":
            log_event(logging.INFO, "process_skip_cancelled", job_id=job_id, command=args[:3])
            return 130
        job["state"] = "running"

    log_event(
        logging.INFO,
        "process_start",
        job_id=job_id,
        stage=progress_stage,
        command=args,
    )
    process = subprocess.Popen(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            log_event(logging.WARNING, "process_job_missing", job_id=job_id, pid=process.pid)
            return 130
        if job["state"] == "cancelled":
            log_event(logging.INFO, "process_kill_cancelled", job_id=job_id, pid=process.pid)
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            return 130
        job["process"] = process
        if progress_stage:
            job["stage"] = progress_stage
            job["percent"] = None

    assert process.stdout is not None
    last_progress_time = time.time()
    prev_percent = -1
    model_index = 0
    for raw_line in process.stdout:
        line = raw_line.rstrip()
        now = time.time()
        if line.startswith("KOTOBA_PROGRESS "):
            event = dict(PROGRESS_RE.findall(line))
            with jobs_lock:
                job = jobs.get(job_id)
                if not job:
                    return
                job["stage"] = event.get("stage", job.get("stage", "running"))
                if "percent" in event:
                    job["percent"] = int(event["percent"])
                if "segment_index" in event:
                    job["segment_index"] = int(event["segment_index"])
                if "segment_total" in event:
                    job["segment_total"] = int(event["segment_total"])
                if "segment_start_seconds" in event:
                    job["segment_start_seconds"] = float(event["segment_start_seconds"])
                if "segment_end_seconds" in event:
                    job["segment_end_seconds"] = float(event["segment_end_seconds"])
            log_event(
                logging.INFO,
                "child_progress",
                job_id=job_id,
                stage=event.get("stage"),
                percent=event.get("percent"),
                segment_index=event.get("segment_index"),
                segment_total=event.get("segment_total"),
                segment_start_seconds=event.get("segment_start_seconds"),
                segment_end_seconds=event.get("segment_end_seconds"),
            )
        elif line:
            if progress_stage:
                percent = parse_tqdm_percent(line)
                if percent is not None:
                    last_progress_time = now
                    # Detect model switch: percent dropped > 30 points → new model started
                    if prev_percent > 70 and percent < 30:
                        model_index += 1
                    prev_percent = percent
                    if model_index > 0 and progress_stage == "separating":
                        set_job_progress(job_id, f"separating_{model_index}", percent)
                    else:
                        set_job_progress(job_id, progress_stage, percent)
            append_job_log(job_id, line)

    code = process.wait()
    elapsed = time.monotonic() - started
    log_event(
        logging.INFO if code == 0 else logging.ERROR,
        "process_exit",
        job_id=job_id,
        stage=progress_stage,
        pid=process.pid,
        exit_code=code,
        elapsed_seconds=round(elapsed, 3),
    )
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return code
        job["process"] = None
        if job["state"] == "cancelled":
            return 130
    return code


def separate_vocals(job_id: str, input_path: Path, job_dir: Path, query: dict[str, list[str]]) -> Path:
    input_meta = validate_audio(job_id, "input", input_path)
    if not bool_value(query_value(query, "demucs_enable", "1")):
        if input_path.suffix.lower() != ".wav":
            normalized_input = job_dir / "input.16k.wav"
            log_event(logging.INFO, "input_normalize_start", job_id=job_id, input=str(input_path), output=str(normalized_input))
            set_job_progress(job_id, "normalizing")
            code = run_process(
                job_id,
                [
                    FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(input_path),
                    "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                    str(normalized_input),
                ],
                "normalizing",
            )
            if code != 0:
                log_event(logging.ERROR, "input_normalize_failed", job_id=job_id, exit_code=code)
                raise RuntimeError(f"ffmpeg input normalize exited with code {code}")
            validate_audio(
                job_id,
                "normalized_input",
                normalized_input,
                reference_duration=float(input_meta["duration_seconds"]),
                require_signal=True,
            )
            return normalized_input
        log_event(
            logging.INFO,
            "demucs_skip_fast_path",
            job_id=job_id,
            input=str(input_path),
            duration_seconds=input_meta["duration_seconds"],
            sample_rate=input_meta["sample_rate"],
            channels=input_meta["channels"],
            size_bytes=input_path.stat().st_size,
        )
        with jobs_lock:
            job = jobs.get(job_id)
            if job:
                job["audio"] = ""
                job["audio_ready"] = False
        return input_path

    demucs_python = Path(DEMUCS_PYTHON)
    if not demucs_python.exists():
        log_event(logging.ERROR, "demucs_python_missing", job_id=job_id, path=str(demucs_python))
        raise RuntimeError(f"Demucs Python not found: {demucs_python}")

    model = query_value(query, "demucs_model", "htdemucs_ft")
    shifts = query_value(query, "demucs_shifts", "1")
    overlap = query_value(query, "demucs_overlap", "0.25")
    demucs_root = job_dir / "demucs"
    demucs_input = job_dir / "demucs_input.wav"
    log_event(logging.INFO, "demucs_input_prepare_start", job_id=job_id, input=str(input_path), output=str(demucs_input))
    set_job_progress(job_id, "normalizing")
    code = run_process(
        job_id,
        [
            FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(input_path),
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
            str(demucs_input),
        ],
        "normalizing",
    )
    if code != 0:
        log_event(logging.ERROR, "demucs_input_prepare_failed", job_id=job_id, exit_code=code)
        raise RuntimeError(f"ffmpeg Demucs input prepare exited with code {code}")
    validate_audio(
        job_id,
        "demucs_input",
        demucs_input,
        reference_duration=float(input_meta["duration_seconds"]),
        require_signal=True,
    )
    log_event(
        logging.INFO,
        "demucs_start",
        job_id=job_id,
        model=model,
        shifts=shifts,
        overlap=overlap,
        input=str(demucs_input),
        output_root=str(demucs_root),
    )
    set_job_progress(job_id, "separating")
    code = run_process(
        job_id,
        [
            str(demucs_python),
            "-m", "demucs",
            "-n", model,
            "--two-stems", "vocals",
            "-d", "cuda",
            "--shifts", shifts,
            "--overlap", overlap,
            "-o", str(demucs_root),
            str(demucs_input),
        ],
        "separating",
    )
    if code != 0:
        log_event(logging.ERROR, "demucs_failed", job_id=job_id, exit_code=code)
        raise RuntimeError(f"Demucs exited with code {code}")

    # Demucs done, move to normalization

    vocals = demucs_root / model / demucs_input.stem / "vocals.wav"
    if not vocals.exists():
        log_event(logging.ERROR, "demucs_output_missing", job_id=job_id, vocals=str(vocals))
        raise RuntimeError(f"Demucs vocals output not found: {vocals}")
    vocals_meta = validate_audio(
        job_id,
        "demucs_vocals",
        vocals,
        reference_duration=float(input_meta["duration_seconds"]),
    )
    log_event(
        logging.INFO,
        "demucs_complete",
        job_id=job_id,
        vocals=str(vocals),
        size_bytes=vocals.stat().st_size,
        duration_seconds=vocals_meta["duration_seconds"],
    )

    normalized = job_dir / "vocals.16k.wav"
    log_event(logging.INFO, "normalize_start", job_id=job_id, input=str(vocals), output=str(normalized))
    set_job_progress(job_id, "normalizing")
    code = run_process(
        job_id,
        [
            FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(vocals),
            "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
            str(normalized),
        ],
        "normalizing",
    )
    if code != 0:
        log_event(logging.ERROR, "normalize_failed", job_id=job_id, exit_code=code)
        raise RuntimeError(f"ffmpeg vocals normalize exited with code {code}")
    if not normalized.exists():
        log_event(logging.ERROR, "normalize_output_missing", job_id=job_id, output=str(normalized))
        raise RuntimeError(f"normalized vocals not found: {normalized}")
    normalized_meta = validate_audio(
        job_id,
        "normalized_vocals",
        normalized,
        reference_duration=float(input_meta["duration_seconds"]),
        require_signal=True,
    )
    log_event(
        logging.INFO,
        "normalize_complete",
        job_id=job_id,
        output=str(normalized),
        size_bytes=normalized.stat().st_size,
        duration_seconds=normalized_meta["duration_seconds"],
        mean_volume_db=normalized_meta.get("mean_volume_db"),
        max_volume_db=normalized_meta.get("max_volume_db"),
    )
    with jobs_lock:
        job = jobs.get(job_id)
        if job:
            job["audio"] = str(normalized)
            job["audio_ready"] = True
    return normalized


def run_job(job_id: str, args: list[str], input_path: Path, job_dir: Path, query: dict[str, list[str]]) -> None:
    started = time.monotonic()
    job_mode = query_value(query, "job_mode", "transcribe").strip().lower()
    log_event(
        logging.INFO,
        "job_start",
        job_id=job_id,
        input=str(input_path),
        output=str(job_dir / "output.ja.srt"),
        demucs_enable=query_value(query, "demucs_enable", "1"),
        job_mode=job_mode,
    )
    try:
        transcribe_input = separate_vocals(job_id, input_path, job_dir, query)
        if job_mode == "demucs":
            with jobs_lock:
                job = jobs.get(job_id)
                if not job:
                    log_event(logging.WARNING, "job_missing_after_demucs", job_id=job_id)
                    return
                if job["state"] == "cancelled":
                    log_event(logging.INFO, "job_cancelled_after_demucs", job_id=job_id)
                    return
                job["state"] = "completed"
                job["stage"] = "completed"
                job["percent"] = 100
            log_event(
                logging.INFO,
                "job_complete",
                job_id=job_id,
                mode=job_mode,
                audio=str(transcribe_input),
                elapsed_seconds=round(time.monotonic() - started, 3),
            )
            return
        args = args.copy()
        args[2] = str(transcribe_input)
        if transcribe_input == input_path:
            validate_audio(job_id, "transcribe_input", transcribe_input, require_signal=True)
        log_event(logging.INFO, "transcribe_start", job_id=job_id, input=str(transcribe_input))
        code = run_process(job_id, args)
        with jobs_lock:
            job = jobs.get(job_id)
            if not job:
                log_event(logging.WARNING, "job_missing_after_transcribe", job_id=job_id)
                return
            if job["state"] == "cancelled":
                log_event(logging.INFO, "job_cancelled_after_transcribe", job_id=job_id)
                return
            output = Path(str(job["output"]))
            if code == 0 and srt_has_captions(output):
                job["state"] = "completed"
                job["stage"] = "completed"
                job["percent"] = 100
                log_event(
                    logging.INFO,
                    "job_complete",
                    job_id=job_id,
                    output=str(output),
                    size_bytes=output.stat().st_size,
                    elapsed_seconds=round(time.monotonic() - started, 3),
                )
            else:
                job["state"] = "failed"
                if code == 0:
                    job["error"] = "transcription produced no valid SRT captions"
                else:
                    job["error"] = f"transcription exited with code {code}"
                log_event(
                    logging.ERROR,
                    "job_failed",
                    job_id=job_id,
                    error=job["error"],
                    exit_code=code,
                    output=str(output),
                    output_exists=output.exists(),
                    output_size_bytes=output.stat().st_size if output.exists() else None,
                    elapsed_seconds=round(time.monotonic() - started, 3),
                )
                cleanup_failed_job(job_id, job_dir)
    except Exception as exc:
        with jobs_lock:
            job = jobs.get(job_id)
            if not job or job["state"] == "cancelled":
                log_event(logging.INFO, "job_exception_after_cancel", job_id=job_id, error=str(exc))
                return
            job["state"] = "failed"
            job["error"] = str(exc)
        log_event(
            logging.ERROR,
            "job_exception",
            job_id=job_id,
            error=str(exc),
            elapsed_seconds=round(time.monotonic() - started, 3),
        )
        cleanup_failed_job(job_id, job_dir)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "whisper"}


@app.post("/jobs", status_code=202)
async def create_job(request: Request) -> dict[str, str]:
    length = int(request.headers.get("Content-Length", "0"))
    if length <= 0:
        log_event(logging.WARNING, "job_create_rejected", reason="empty_audio_body")
        raise HTTPException(status_code=400, detail="empty audio body")

    query = {key: [value] for key, value in request.query_params.items()}
    job_id = uuid.uuid4().hex
    job_dir = ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    input_path = job_dir / f"input.{safe_audio_ext(query_value(query, 'input_ext', 'wav'))}"
    output_path = job_dir / "output.ja.srt"

    received = 0
    upload_started = time.monotonic()
    try:
        with input_path.open("wb") as out:
            async for chunk in request.stream():
                if not chunk:
                    continue
                out.write(chunk)
                received += len(chunk)
    except Exception:
        log_event(logging.ERROR, "upload_exception", job_id=job_id, received_bytes=received)
        shutil.rmtree(job_dir, ignore_errors=True)
        raise
    if received != length:
        log_event(
            logging.WARNING,
            "upload_incomplete",
            job_id=job_id,
            expected_bytes=length,
            received_bytes=received,
        )
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="incomplete audio upload")
    log_event(
        logging.INFO,
        "upload_complete",
        job_id=job_id,
        expected_bytes=length,
        received_bytes=received,
        elapsed_seconds=round(time.monotonic() - upload_started, 3),
    )

    model_file = Path(query_value(query, "model", "ggml-large-v3.bin")).name
    vad_file = Path(query_value(query, "vad_model", "ggml-silero-v6.2.0.bin")).name
    args = [
        PYTHON, SCRIPT,
        str(input_path), str(output_path),
        "--whisper-cli", WHISPER_CLI,
        "--model", str(MODEL_DIR / model_file),
        "--vad-model", str(MODEL_DIR / vad_file),
        "--language", query_value(query, "language", "ja"),
        "--vad-threshold", query_value(query, "vad_threshold", "0.25"),
        "--vad-min-silence-ms", query_value(query, "vad_min_silence_ms", "300"),
        "--vad-speech-pad-ms", query_value(query, "vad_speech_pad_ms", "600"),
        "--duplicate-window-ms", query_value(query, "duplicate_window_ms", "1500"),
        "--max-subtitle-seconds", query_value(query, "max_subtitle_seconds", "7"),
        "--segment-enable", query_value(query, "segment_enable", "0"),
        "--segment-seconds", query_value(query, "segment_seconds", "1800"),
        "--segment-search-window-seconds", query_value(query, "segment_search_window_seconds", "60"),
        "--segment-min-silence-ms", query_value(query, "segment_min_silence_ms", "700"),
        "--segment-silence-threshold-db", query_value(query, "segment_silence_threshold_db", "-40"),
        "--segment-overlap-seconds", query_value(query, "segment_overlap_seconds", "20"),
        "--whisper-extra-args", query_value(query, "whisper_extra_args", "-bo 8 -bs 8 -sow -ml 42 -sns"),
        "--progress-events",
    ]
    job_mode = query_value(query, "job_mode", "transcribe").strip().lower()
    if job_mode not in {"transcribe", "demucs"}:
        log_event(logging.WARNING, "job_create_rejected", reason="bad_job_mode", job_mode=job_mode)
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="bad job_mode")
    job = {
        "id": job_id, "state": "queued", "stage": "queued", "percent": None,
        "error": "", "logs": [],
        "directory": str(job_dir), "output": str(output_path), "audio": "", "audio_ready": False,
        "segment_index": 0, "segment_total": 0,
        "segment_start_seconds": None, "segment_end_seconds": None, "segment_completed": 0,
        "process": None,
    }
    with jobs_lock:
        jobs[job_id] = job
    log_event(
        logging.INFO,
        "job_created",
        job_id=job_id,
        input=str(input_path),
        input_size_bytes=input_path.stat().st_size,
        output=str(output_path),
        model=model_file,
        vad_model=vad_file,
        language=query_value(query, "language", "ja"),
        demucs_enable=query_value(query, "demucs_enable", "1"),
        demucs_model=query_value(query, "demucs_model", "htdemucs_ft"),
        vad_threshold=query_value(query, "vad_threshold", "0.25"),
        vad_min_silence_ms=query_value(query, "vad_min_silence_ms", "300"),
        vad_speech_pad_ms=query_value(query, "vad_speech_pad_ms", "600"),
        whisper_extra_args=query_value(query, "whisper_extra_args", "-bo 8 -bs 8 -sow -ml 42 -sns"),
    )
    threading.Thread(target=run_job, args=(job_id, args, input_path, job_dir, query), daemon=True).start()
    return {"id": job_id, "state": "queued"}


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, object]:
    _job, public = require_job_snapshot(job_id)
    return public


@app.get("/jobs/{job_id}/events")
async def job_events(job_id: str, request: Request) -> StreamingResponse:
    require_job_snapshot(job_id)
    log_event(logging.INFO, "sse_connect", job_id=job_id, client=request.client.host if request.client else None)

    async def stream():
        last_payload = ""
        last_keepalive = time.monotonic()
        while True:
            if await request.is_disconnected():
                log_event(logging.INFO, "sse_disconnect", job_id=job_id)
                return
            try:
                _job, public = require_job_snapshot(job_id)
            except HTTPException as exc:
                payload = {"state": "failed", "error": exc.detail}
                yield f"event: error\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                return
            payload = json.dumps(public, ensure_ascii=False)
            state = str(public.get("state") or "")
            if payload != last_payload:
                yield f"event: status\ndata: {payload}\n\n"
                last_payload = payload
                last_keepalive = time.monotonic()
            else:
                now = time.monotonic()
                if now - last_keepalive >= SSE_KEEPALIVE_SECONDS:
                    yield ": keepalive\n\n"
                    last_keepalive = now
            if state in {"completed", "failed", "cancelled"}:
                return
            await asyncio.sleep(SSE_STATUS_INTERVAL_SECONDS)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/jobs/{job_id}/result")
def get_result(job_id: str) -> Response:
    job, _public = require_job_snapshot(job_id)
    if job["state"] != "completed":
        log_event(logging.WARNING, "result_requested_before_complete", job_id=job_id, state=job["state"])
        raise HTTPException(status_code=409, detail="job not completed")
    data = Path(str(job["output"])).read_bytes()
    log_event(logging.INFO, "result_download", job_id=job_id, size_bytes=len(data))
    return Response(content=data, media_type="application/x-subrip")


@app.get("/jobs/{job_id}/audio")
def get_audio(job_id: str) -> Response:
    job, _public = require_job_snapshot(job_id)
    audio_value = str(job.get("audio") or "")
    if not audio_value:
        raise HTTPException(status_code=404, detail="no separated audio for this job")
    audio_path = Path(audio_value)
    if not audio_path.exists() or audio_path.stat().st_size == 0:
        log_event(logging.WARNING, "audio_requested_missing", job_id=job_id, path=str(audio_path))
        raise HTTPException(status_code=404, detail="separated audio not found")
    log_event(logging.INFO, "audio_download", job_id=job_id, path=str(audio_path), size_bytes=audio_path.stat().st_size)
    return FileResponse(
        path=str(audio_path),
        media_type="audio/wav",
        filename="vocals.16k.wav",
    )


@app.delete("/jobs/{job_id}")
def delete_job(job_id: str) -> dict[str, str]:
    with jobs_lock:
        job = jobs.get(job_id)
        process = job.get("process") if job else None
        if job:
            job["state"] = "cancelled"
    if not job:
        log_event(logging.WARNING, "delete_missing_job", job_id=job_id)
        raise HTTPException(status_code=404, detail="job not found")
    if isinstance(process, subprocess.Popen):
        log_event(logging.INFO, "delete_kill_process", job_id=job_id, pid=process.pid)
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
    shutil.rmtree(str(job["directory"]), ignore_errors=True)
    with jobs_lock:
        jobs.pop(job_id, None)
    log_event(logging.INFO, "job_deleted", job_id=job_id)
    return {"id": job_id, "state": "deleted"}


def main() -> None:
    configure_logging()
    ROOT.mkdir(parents=True, exist_ok=True)
    DEMUCS_JOBS.mkdir(parents=True, exist_ok=True)
    log_event(logging.INFO, "service_start", host=HOST, port=PORT, root=str(ROOT))
    uvicorn.run(app, host=HOST, port=PORT, log_level="info", timeout_keep_alive=30)


if __name__ == "__main__":
    main()
