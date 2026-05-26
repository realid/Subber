"""Audio utilities for Subber whisper service — probe, validate, subprocess runner."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from .jobs import append_job_log, current_mgr, log_event, set_job_progress

FFMPEG = os.getenv("FFMPEG", "ffmpeg")
FFPROBE = os.getenv("FFPROBE", "ffprobe")
KEEP_FAILED_JOBS = os.getenv("WHISPER_KEEP_FAILED_JOBS", "1").strip().lower() in {"1", "true", "yes", "on"}
MIN_AUDIO_DURATION_RATIO = float(os.getenv("WHISPER_MIN_AUDIO_DURATION_RATIO", "0.95"))
MIN_AUDIO_MEAN_DB = float(os.getenv("WHISPER_MIN_AUDIO_MEAN_DB", "-60"))
MIN_AUDIO_MAX_DB = float(os.getenv("WHISPER_MIN_AUDIO_MAX_DB", "-50"))
PROGRESS_RE = re.compile(r"(\w+)=([^\s]+)")
TQDM_PERCENT_RE = re.compile(r"(?<!\d)(100|[1-9]?\d)%\|")


def bool_value(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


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
    mgr = current_mgr()
    started = time.monotonic()
    with mgr.lock:
        job = mgr.jobs.get(job_id)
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

    with mgr.lock:
        job = mgr.jobs.get(job_id)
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
    prev_percent = -1
    model_index = 0
    for raw_line in process.stdout:
        line = raw_line.rstrip()
        if line.startswith("KOTOBA_PROGRESS "):
            event = dict(PROGRESS_RE.findall(line))
            with mgr.lock:
                job = mgr.jobs.get(job_id)
                if not job:
                    return 130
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
    with mgr.lock:
        job = mgr.jobs.get(job_id)
        if not job:
            return code
        job["process"] = None
        if job["state"] == "cancelled":
            return 130
    return code
