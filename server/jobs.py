"""Job manager, model cache, idempotency keys, progress tracking for Subber whisper service."""

from __future__ import annotations

import json
import logging
import threading
from typing import Any

import torch
from fastapi import HTTPException

logger = logging.getLogger("subber.whisper_service")

# ── model cache ──

_model_cache: dict[str, object] = {}
_model_cache_lock = threading.Lock()


def cached_model(key: str, loader):
    """返回常驻模型；同一音频服务器上允许 Demucs 和 Whisper 同时缓存。"""
    with _model_cache_lock:
        if key in _model_cache:
            return _model_cache[key]
        model = loader()
        _model_cache[key] = model
    return model


def model_cache_keys() -> list[str]:
    with _model_cache_lock:
        return sorted(_model_cache)


def clear_model_cache() -> None:
    with _model_cache_lock:
        _model_cache.clear()
    torch.cuda.empty_cache()


# ── idempotency keys ──

_job_keys: dict[str, str] = {}  # idempotency_key → job_id
_job_keys_lock = threading.Lock()


def register_idempotency_key(key: str, job_id: str) -> None:
    with _job_keys_lock:
        _job_keys[key] = job_id


def lookup_idempotency_key(key: str) -> str | None:
    with _job_keys_lock:
        return _job_keys.get(key)


def remove_idempotency_key_for_job(job_id: str) -> None:
    with _job_keys_lock:
        stale = [k for k, v in _job_keys.items() if v == job_id]
        for k in stale:
            del _job_keys[k]


# ── job public view ──

def job_public(job: dict[str, object]) -> dict[str, object]:
    public = {
        key: job.get(key)
        for key in (
            "id", "state", "stage", "percent", "error", "logs", "directory", "audio_ready",
            "endpoint", "queue_position", "queue_size", "queued_at", "started_at", "completed_at",
            "segment_index", "segment_total", "segment_start_seconds", "segment_end_seconds",
            "segment_completed",
        )
    }
    if isinstance(public.get("logs"), list):
        public["logs"] = list(public["logs"])
    return public


# ── JobManager ──

class JobManager:
    """Per-endpoint job lifecycle: create, query, progress, cancel, clean."""

    def __init__(self) -> None:
        self.jobs: dict[str, dict[str, object]] = {}
        self.lock = threading.RLock()

    def snapshot(self, job_id: str, *, require: bool = False) -> tuple[dict[str, object] | None, dict[str, object] | None]:
        if not self.lock.acquire(timeout=2):
            raise TimeoutError("job state lock timeout")
        try:
            job = self.jobs.get(job_id)
            public = job_public(job) if job else None
            if require and (not job or not public):
                raise HTTPException(status_code=404, detail="job not found")
            return job, public
        finally:
            self.lock.release()

    def require_snapshot(self, job_id: str) -> tuple[dict[str, object], dict[str, object]]:
        try:
            job, public = self.snapshot(job_id)
        except TimeoutError as exc:
            raise HTTPException(status_code=503, detail="job state is busy") from exc
        if not job or not public:
            raise HTTPException(status_code=404, detail="job not found")
        return job, public


# ── thread-local manager switching ──

_default_mgr = JobManager()
_thread_mgr: threading.local = threading.local()


def current_mgr() -> JobManager:
    return getattr(_thread_mgr, "mgr", _default_mgr)


# ── progress tracking ──

def log_event(level: int, event: str, **fields: Any) -> None:
    logger.log(level, event, extra={"event": event, "fields": fields})


def set_job_progress(job_id: str, stage: str, percent: int | None = None) -> None:
    mgr = current_mgr()
    with mgr.lock:
        job = mgr.jobs.get(job_id)
        if not job:
            return
        previous_stage = job.get("stage")
        previous_percent = job.get("percent")
        job["stage"] = stage
        job["percent"] = percent
    if previous_stage != stage or previous_percent != percent:
        log_event(logging.INFO, "job_progress", job_id=job_id, stage=stage, percent=percent)


def append_job_log(job_id: str, line: str) -> None:
    mgr = current_mgr()
    with mgr.lock:
        job = mgr.jobs.get(job_id)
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
        with mgr.lock:
            job = mgr.jobs.get(job_id)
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


# back-compat aliases for old code in the main module
def get_job_snapshot(job_id: str) -> tuple[dict[str, object] | None, dict[str, object] | None]:
    return current_mgr().snapshot(job_id)


def require_job_snapshot(job_id: str) -> tuple[dict[str, object], dict[str, object]]:
    return current_mgr().require_snapshot(job_id)
