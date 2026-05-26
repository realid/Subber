#!/usr/bin/env python3
"""Subber Whisper Service — FastAPI server for Demucs voice separation and Whisper transcription.

Routes are split into three endpoint groups:
  /demucs      — voice separation only
  /transcribe  — speech-to-text only
  /pipeline    — Demucs + transcription
  /jobs        — backward-compatible alias for /pipeline
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import uvicorn
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse

from .engines import (
    preload_demucs_model,
    preload_whisper_model,
    run_demucs_job,
    run_pipeline_job,
    run_transcribe_job,
)
from .jobs import (
    JobManager,
    _job_keys_lock,
    _thread_mgr,
    log_event,
    lookup_idempotency_key,
    model_cache_keys,
    register_idempotency_key,
    remove_idempotency_key_for_job,
)

# ── env vars ──

HOST = os.getenv("WHISPER_SERVICE_HOST", "0.0.0.0")
PORT = int(os.getenv("WHISPER_SERVICE_PORT", "8082"))
ROOT = Path(os.getenv("WHISPER_SERVICE_JOBS", r"D:\ai\whisper\service_jobs"))
DEMUCS_JOBS = Path(os.getenv("DEMUCS_JOBS", r"D:\ai\demucs\jobs"))
SSE_STATUS_INTERVAL_SECONDS = float(os.getenv("SSE_STATUS_INTERVAL_SECONDS", "0.5"))
SSE_KEEPALIVE_SECONDS = float(os.getenv("SSE_KEEPALIVE_SECONDS", "10"))
DEMUCS_PRELOAD = os.getenv("DEMUCS_PRELOAD", "0").strip().lower() in {"1", "true", "yes", "on"}
WHISPER_PRELOAD = os.getenv("WHISPER_PRELOAD", "0").strip().lower() in {"1", "true", "yes", "on"}
DEMUCS_PRELOAD_MODEL = os.getenv("DEMUCS_PRELOAD_MODEL", "htdemucs_ft")
WHISPER_PRELOAD_MODEL = os.getenv("WHISPER_PRELOAD_MODEL", "large-v3")
JOB_TTL_MINUTES = float(os.getenv("JOB_TTL_MINUTES", "10"))

app = FastAPI(title="Subber Whisper Service", version="2.0")
_logger = logging.getLogger("subber.whisper_service")

_all_managers: list[JobManager] = []


def _register_manager(mgr: JobManager) -> JobManager:
    _all_managers.append(mgr)
    return mgr


@dataclass
class JobTask:
    prefix: str
    mgr: JobManager
    job_id: str
    input_path: Path
    job_dir: Path
    query: dict[str, list[str]]
    run_fn: Callable[[str, Path, Path, dict], None]


_job_queue: queue.Queue[JobTask] = queue.Queue()
_queue_lock = threading.RLock()
_pending_tasks: list[JobTask] = []
_worker_lock = threading.Lock()
_worker_started = False
_worker_running: str | None = None
_worker_thread: threading.Thread | None = None


# ── logging ──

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
    _logger.handlers.clear()
    _logger.addHandler(handler)
    _logger.setLevel(os.getenv("WHISPER_SERVICE_LOG_LEVEL", "INFO").upper())
    _logger.propagate = False


# ── helpers ──

def query_value(query: dict[str, list[str]], name: str, default: str) -> str:
    values = query.get(name)
    return values[0] if values else default


def safe_audio_ext(value: str) -> str:
    ext = value.strip().lower().lstrip(".")
    if ext in {"wav", "flac", "mp3", "m4a", "aac", "ogg", "opus", "wma", "mka"}:
        return ext
    return "wav"


# ── worker queue ──

def queue_snapshot() -> dict[str, object]:
    with _queue_lock:
        pending_tasks = list(_pending_tasks)
    pending_items: list[dict[str, object]] = []
    for index, task in enumerate(pending_tasks, start=1):
        with task.mgr.lock:
            job = task.mgr.jobs.get(task.job_id)
            if not job:
                continue
            pending_items.append({
                "id": task.job_id,
                "endpoint": task.prefix,
                "position": index,
                "state": job.get("state"),
                "stage": job.get("stage"),
                "input": str(task.input_path),
            })
    return {
        "pending": len(pending_items),
        "running": _worker_running,
        "worker_started": _worker_started,
        "items": pending_items,
    }


def enqueue_job(task: JobTask) -> None:
    with _queue_lock:
        _pending_tasks.append(task)
        queue_size = len(_pending_tasks)
        position = queue_size
    with task.mgr.lock:
        job = task.mgr.jobs.get(task.job_id)
        if job:
            job["state"] = "queued"
            job["stage"] = "queued"
            job["percent"] = None
            job["queue_position"] = position
            job["queue_size"] = queue_size
    _job_queue.put(task)
    log_event(logging.INFO, "job_enqueued", job_id=task.job_id, prefix=task.prefix,
              position=position, pending=queue_size)


def _refresh_pending_positions() -> None:
    with _queue_lock:
        pending_tasks = list(_pending_tasks)
    queue_size = len(pending_tasks)
    for index, task in enumerate(pending_tasks, start=1):
        with task.mgr.lock:
            job = task.mgr.jobs.get(task.job_id)
            if job and job.get("state") == "queued":
                job["queue_position"] = index
                job["queue_size"] = queue_size


def _remove_pending_task(job_id: str) -> None:
    with _queue_lock:
        _pending_tasks[:] = [task for task in _pending_tasks if task.job_id != job_id]
    _refresh_pending_positions()


def _worker_loop() -> None:
    global _worker_running
    while True:
        task = _job_queue.get()
        _remove_pending_task(task.job_id)
        _worker_running = task.job_id
        try:
            _thread_mgr.mgr = task.mgr
            with task.mgr.lock:
                job = task.mgr.jobs.get(task.job_id)
                if not job or job["state"] == "cancelled":
                    continue
                job["state"] = "running"
                job["started_at"] = time.time()
                job["queue_position"] = 0
                job["queue_size"] = len(_pending_tasks)
            log_event(logging.INFO, "job_dequeued", job_id=task.job_id, prefix=task.prefix,
                      pending=len(_pending_tasks))
            task.run_fn(task.job_id, task.input_path, task.job_dir, task.query)
        except Exception as exc:
            log_event(logging.ERROR, "worker_exception", job_id=task.job_id, error=str(exc))
            with task.mgr.lock:
                job = task.mgr.jobs.get(task.job_id)
                if job and job["state"] != "cancelled":
                    job["state"] = "failed"
                    job["error"] = "worker exception"
        finally:
            with task.mgr.lock:
                job = task.mgr.jobs.get(task.job_id)
                if job and not isinstance(job.get("completed_at"), (int, float)):
                    job["completed_at"] = time.time()
            _worker_running = None
            _job_queue.task_done()


def _cleanup_loop() -> None:
    """Periodically remove expired completed/failed jobs."""
    if JOB_TTL_MINUTES <= 0:
        return
    while True:
        time.sleep(60)
        cutoff = time.time() - JOB_TTL_MINUTES * 60
        for mgr in _all_managers:
            expired: list[str] = []
            with mgr.lock:
                for job_id, job in mgr.jobs.items():
                    if job.get("state") in {"completed", "failed", "cancelled"}:
                        ts = job.get("completed_at")
                        if isinstance(ts, (int, float)) and ts < cutoff:
                            expired.append(job_id)
            for job_id in expired:
                _remove_job(mgr, job_id)


def _remove_job(mgr: JobManager, job_id: str) -> None:
    _remove_pending_task(job_id)
    job_dir = ""
    with mgr.lock:
        job = mgr.jobs.pop(job_id, None)
        if job:
            job_dir = str(job.get("directory", ""))
    if job_dir:
        shutil.rmtree(job_dir, ignore_errors=True)
    remove_idempotency_key_for_job(job_id)
    log_event(logging.INFO, "job_expired", job_id=job_id, ttl_minutes=JOB_TTL_MINUTES)


def start_cleanup_once() -> None:
    if JOB_TTL_MINUTES <= 0:
        return
    t = threading.Thread(target=_cleanup_loop, name="subber-cleanup", daemon=True)
    t.start()
    log_event(logging.INFO, "cleanup_started", ttl_minutes=JOB_TTL_MINUTES)


def start_worker_once() -> None:
    global _worker_started, _worker_thread
    with _worker_lock:
        if _worker_started:
            return
        _worker_thread = threading.Thread(target=_worker_loop, name="subber-gpu-worker", daemon=True)
        _worker_thread.start()
        _worker_started = True
    log_event(logging.INFO, "worker_started")


def preload_models() -> None:
    if DEMUCS_PRELOAD:
        log_event(logging.INFO, "preload_start", model=f"demucs:{DEMUCS_PRELOAD_MODEL}")
        preload_demucs_model(DEMUCS_PRELOAD_MODEL)
        log_event(logging.INFO, "preload_complete", model=f"demucs:{DEMUCS_PRELOAD_MODEL}")
    if WHISPER_PRELOAD:
        log_event(logging.INFO, "preload_start", model=f"whisper:{WHISPER_PRELOAD_MODEL}")
        preload_whisper_model(WHISPER_PRELOAD_MODEL)
        log_event(logging.INFO, "preload_complete", model=f"whisper:{WHISPER_PRELOAD_MODEL}")


# ── shared upload ──

async def _upload_audio(request: Request, job_dir: Path, input_ext: str) -> tuple[str, Path]:
    length = int(request.headers.get("Content-Length", "0"))
    if length <= 0:
        raise HTTPException(status_code=400, detail="empty audio body")
    job_id = uuid.uuid4().hex
    job_dir_full = job_dir / job_id
    job_dir_full.mkdir(parents=True, exist_ok=True)
    input_path = job_dir_full / f"input.{safe_audio_ext(input_ext)}"
    received = 0
    t0 = time.monotonic()
    try:
        with input_path.open("wb") as out:
            async for chunk in request.stream():
                if not chunk:
                    continue
                out.write(chunk)
                received += len(chunk)
    except Exception:
        shutil.rmtree(job_dir_full, ignore_errors=True)
        raise
    if received != length:
        shutil.rmtree(job_dir_full, ignore_errors=True)
        raise HTTPException(status_code=400, detail="incomplete audio upload")
    log_event(logging.INFO, "upload_complete", job_id=job_id, expected_bytes=length,
              received_bytes=received, elapsed_seconds=round(time.monotonic() - t0, 3))
    return job_id, input_path


def _job_dict(prefix: str, job_id: str, job_dir_full: Path, output_path: Path) -> dict[str, object]:
    now = time.time()
    return {
        "id": job_id, "state": "queued", "stage": "queued", "percent": None,
        "error": "", "logs": [], "directory": str(job_dir_full),
        "endpoint": prefix, "queued_at": now, "started_at": None, "completed_at": None,
        "queue_position": None, "queue_size": None,
        "output": str(output_path), "audio": "", "audio_ready": False,
        "segment_index": 0, "segment_total": 0,
        "segment_start_seconds": None, "segment_end_seconds": None, "segment_completed": 0,
        "process": None,
    }


# ── route factory ──

def _make_routes(prefix: str, mgr: JobManager,
                 run_fn: Callable[[str, Path, Path, dict], None],
                 *, has_result: bool, has_audio: bool) -> APIRouter:
    router = APIRouter(prefix=f"/{prefix}", tags=[prefix])

    @router.post("", status_code=202)
    async def create(request: Request) -> dict[str, object]:
        query = {key: [value] for key, value in request.query_params.items()}
        idem_key = query.pop("key", [None])[0]

        if idem_key:
            existing_id = lookup_idempotency_key(idem_key)
            if existing_id:
                job, _public = mgr.snapshot(existing_id)
                if job and job["state"] in {"queued", "running", "completed"}:
                    log_event(logging.INFO, "job_idempotent_hit", job_id=existing_id, key=idem_key, state=job["state"])
                    return {
                        "id": existing_id,
                        "state": str(job["state"]),
                        "queue_position": job.get("queue_position"),
                        "queue_size": job.get("queue_size"),
                    }
                with _job_keys_lock:
                    if lookup_idempotency_key(idem_key) == existing_id:
                        remove_idempotency_key_for_job(existing_id)

        job_base = ROOT / prefix
        job_id, input_path = await _upload_audio(request, job_base, safe_audio_ext(query_value(query, "input_ext", "wav")))
        output_path = (job_base / job_id) / "output.ja.srt"
        job = _job_dict(prefix, job_id, job_base / job_id, output_path)
        with mgr.lock:
            mgr.jobs[job_id] = job
        if idem_key:
            register_idempotency_key(idem_key, job_id)
        log_event(logging.INFO, "job_created", job_id=job_id, prefix=prefix, idem_key=idem_key,
                  input=str(input_path), input_size_bytes=input_path.stat().st_size, output=str(output_path))

        enqueue_job(JobTask(prefix, mgr, job_id, input_path, job_base / job_id, query, run_fn))
        _job, public = mgr.require_snapshot(job_id)
        return {
            "id": job_id,
            "state": "queued",
            "queue_position": public.get("queue_position"),
            "queue_size": public.get("queue_size"),
        }

    @router.get("/{job_id}")
    def get_job(job_id: str) -> dict[str, object]:
        _job, public = mgr.require_snapshot(job_id)
        return public

    @router.get("/{job_id}/events")
    async def job_events(job_id: str, request: Request) -> StreamingResponse:
        mgr.require_snapshot(job_id)
        log_event(logging.INFO, "sse_connect", job_id=job_id, prefix=prefix,
                  client=request.client.host if request.client else None)

        async def stream():
            last_payload = ""
            last_keepalive = time.monotonic()
            while True:
                if await request.is_disconnected():
                    log_event(logging.INFO, "sse_disconnect", job_id=job_id)
                    return
                try:
                    _job, public = mgr.require_snapshot(job_id)
                except HTTPException as exc:
                    yield f"event: error\ndata: {json.dumps({'state': 'failed', 'error': exc.detail}, ensure_ascii=False)}\n\n"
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
            stream(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.delete("/{job_id}")
    def delete_job(job_id: str) -> dict[str, str]:
        with mgr.lock:
            job = mgr.jobs.get(job_id)
            process = job.get("process") if job else None
            state = str(job.get("state")) if job else ""
            if job:
                job["state"] = "cancelled"
                job["stage"] = "cancelled"
                job["percent"] = None
                job["completed_at"] = time.time()
        if not job:
            raise HTTPException(status_code=404, detail="job not found")
        _remove_pending_task(job_id)
        if isinstance(process, subprocess.Popen):
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if state in {"completed", "failed", "cancelled"}:
            shutil.rmtree(str(job["directory"]), ignore_errors=True)
            with mgr.lock:
                mgr.jobs.pop(job_id, None)
            remove_idempotency_key_for_job(job_id)
            log_event(logging.INFO, "job_deleted", job_id=job_id, prefix=prefix)
            return {"id": job_id, "state": "deleted"}
        remove_idempotency_key_for_job(job_id)
        log_event(logging.INFO, "job_cancelled", job_id=job_id, prefix=prefix, previous_state=state)
        return {"id": job_id, "state": "cancelled"}

    if has_result:

        @router.get("/{job_id}/result")
        def get_result(job_id: str) -> Response:
            job, _public = mgr.require_snapshot(job_id)
            if job["state"] != "completed":
                raise HTTPException(status_code=409, detail="job not completed")
            data = Path(str(job["output"])).read_bytes()
            log_event(logging.INFO, "result_download", job_id=job_id, size_bytes=len(data))
            return Response(content=data, media_type="application/x-subrip")

    if has_audio:

        @router.get("/{job_id}/audio")
        def get_audio(job_id: str) -> Response:
            job, _public = mgr.require_snapshot(job_id)
            audio_value = str(job.get("audio") or "")
            if not audio_value:
                raise HTTPException(status_code=404, detail="no separated audio for this job")
            audio_path = Path(audio_value)
            if not audio_path.exists() or audio_path.stat().st_size == 0:
                raise HTTPException(status_code=404, detail="separated audio not found")
            log_event(logging.INFO, "audio_download", job_id=job_id, path=str(audio_path), size_bytes=audio_path.stat().st_size)
            return FileResponse(path=str(audio_path), media_type="audio/wav", filename="vocals.16k.wav")

    return router


# ── instantiate managers and routes ──

demucs_mgr = _register_manager(JobManager())
transcribe_mgr = _register_manager(JobManager())
pipeline_mgr = _register_manager(JobManager())

app.include_router(_make_routes("demucs", demucs_mgr, run_demucs_job, has_result=False, has_audio=True))
app.include_router(_make_routes("transcribe", transcribe_mgr, run_transcribe_job, has_result=True, has_audio=False))
app.include_router(_make_routes("pipeline", pipeline_mgr, run_pipeline_job, has_result=True, has_audio=True))
app.include_router(_make_routes("jobs", pipeline_mgr, run_pipeline_job, has_result=True, has_audio=True))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "whisper"}


@app.get("/ready")
def ready() -> dict[str, object]:
    disk = shutil.disk_usage(ROOT)
    return {
        "status": "ready" if _worker_started else "starting",
        "service": "whisper",
        "gpu": {
            "cuda": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        },
        "models": model_cache_keys(),
        "queue": queue_snapshot(),
        "disk": {
            "root": str(ROOT),
            "free_bytes": disk.free,
            "total_bytes": disk.total,
        },
    }


@app.on_event("startup")
def on_startup() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    DEMUCS_JOBS.mkdir(parents=True, exist_ok=True)
    start_worker_once()
    start_cleanup_once()
    preload_models()


def main() -> None:
    configure_logging()
    ROOT.mkdir(parents=True, exist_ok=True)
    DEMUCS_JOBS.mkdir(parents=True, exist_ok=True)
    log_event(logging.INFO, "service_start", host=HOST, port=PORT, root=str(ROOT))
    uvicorn.run(app, host=HOST, port=PORT, log_level="info", timeout_keep_alive=30)


if __name__ == "__main__":
    main()
