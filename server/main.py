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
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse

from .audio import FFMPEG, FFPROBE, srt_has_captions
from .engines import run_demucs_job, run_pipeline_job, run_transcribe_job
from .jobs import (
    JobManager,
    _job_keys_lock,
    _thread_mgr,
    cached_model,
    current_mgr,
    get_job_snapshot,
    job_public,
    log_event,
    lookup_idempotency_key,
    register_idempotency_key,
    remove_idempotency_key_for_job,
    require_job_snapshot,
    set_job_progress,
)

# ── env vars ──

HOST = os.getenv("WHISPER_SERVICE_HOST", "0.0.0.0")
PORT = int(os.getenv("WHISPER_SERVICE_PORT", "8082"))
ROOT = Path(os.getenv("WHISPER_SERVICE_JOBS", r"D:\ai\whisper\service_jobs"))
DEMUCS_JOBS = Path(os.getenv("DEMUCS_JOBS", r"D:\ai\demucs\jobs"))
SSE_STATUS_INTERVAL_SECONDS = float(os.getenv("SSE_STATUS_INTERVAL_SECONDS", "0.5"))
SSE_KEEPALIVE_SECONDS = float(os.getenv("SSE_KEEPALIVE_SECONDS", "10"))

app = FastAPI(title="Subber Whisper Service", version="2.0")
_logger = logging.getLogger("subber.whisper_service")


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
    if ext in {"wav", "flac", "mp3", "m4a", "aac", "ogg", "opus", "wma"}:
        return ext
    return "wav"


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


def _job_dict(job_id: str, job_dir_full: Path, output_path: Path) -> dict[str, object]:
    return {
        "id": job_id, "state": "queued", "stage": "queued", "percent": None,
        "error": "", "logs": [], "directory": str(job_dir_full),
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
    async def create(request: Request) -> dict[str, str]:
        query = {key: [value] for key, value in request.query_params.items()}
        idem_key = query.pop("key", [None])[0]

        if idem_key:
            existing_id = lookup_idempotency_key(idem_key)
            if existing_id:
                job, _public = mgr.snapshot(existing_id)
                if job and job["state"] in {"queued", "running", "completed"}:
                    log_event(logging.INFO, "job_idempotent_hit", job_id=existing_id, key=idem_key, state=job["state"])
                    return {"id": existing_id, "state": job["state"]}
                with _job_keys_lock:
                    if lookup_idempotency_key(idem_key) == existing_id:
                        remove_idempotency_key_for_job(existing_id)

        job_base = ROOT / prefix
        job_id, input_path = await _upload_audio(request, job_base, safe_audio_ext(query_value(query, "input_ext", "wav")))
        output_path = (job_base / job_id) / "output.ja.srt"
        job = _job_dict(job_id, job_base / job_id, output_path)
        with mgr.lock:
            mgr.jobs[job_id] = job
        if idem_key:
            register_idempotency_key(idem_key, job_id)
        log_event(logging.INFO, "job_created", job_id=job_id, prefix=prefix, idem_key=idem_key,
                  input=str(input_path), input_size_bytes=input_path.stat().st_size, output=str(output_path))

        def _runner():
            _thread_mgr.mgr = mgr
            run_fn(job_id, input_path, job_base / job_id, query)

        threading.Thread(target=_runner, daemon=True).start()
        return {"id": job_id, "state": "queued"}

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
            if job:
                job["state"] = "cancelled"
        if not job:
            raise HTTPException(status_code=404, detail="job not found")
        if isinstance(process, subprocess.Popen):
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        shutil.rmtree(str(job["directory"]), ignore_errors=True)
        with mgr.lock:
            mgr.jobs.pop(job_id, None)
        remove_idempotency_key_for_job(job_id)
        log_event(logging.INFO, "job_deleted", job_id=job_id, prefix=prefix)
        return {"id": job_id, "state": "deleted"}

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

demucs_mgr = JobManager()
transcribe_mgr = JobManager()
pipeline_mgr = JobManager()

app.include_router(_make_routes("demucs", demucs_mgr, run_demucs_job, has_result=False, has_audio=True))
app.include_router(_make_routes("transcribe", transcribe_mgr, run_transcribe_job, has_result=True, has_audio=False))
app.include_router(_make_routes("pipeline", pipeline_mgr, run_pipeline_job, has_result=True, has_audio=True))
app.include_router(_make_routes("jobs", pipeline_mgr, run_pipeline_job, has_result=True, has_audio=True))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "whisper"}


def main() -> None:
    configure_logging()
    ROOT.mkdir(parents=True, exist_ok=True)
    DEMUCS_JOBS.mkdir(parents=True, exist_ok=True)
    log_event(logging.INFO, "service_start", host=HOST, port=PORT, root=str(ROOT))
    uvicorn.run(app, host=HOST, port=PORT, log_level="info", timeout_keep_alive=30)


if __name__ == "__main__":
    main()
