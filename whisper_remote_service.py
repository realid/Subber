#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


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
PROGRESS_RE = re.compile(r"(\w+)=([^\s]+)")
TQDM_PERCENT_RE = re.compile(r"(?<!\d)(100|[1-9]?\d)%\|")

jobs: dict[str, dict[str, object]] = {}
jobs_lock = threading.RLock()


def write_json(handler: BaseHTTPRequestHandler, status: int, payload: object) -> None:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def query_value(query: dict[str, list[str]], name: str, default: str) -> str:
    values = query.get(name)
    return values[0] if values else default


def job_public(job: dict[str, object]) -> dict[str, object]:
    public = {
        key: job.get(key)
        for key in ("id", "state", "stage", "percent", "error", "logs")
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


def bool_value(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def set_job_progress(job_id: str, stage: str, percent: int | None = None) -> None:
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return
        job["stage"] = stage
        job["percent"] = percent


def append_job_log(job_id: str, line: str) -> None:
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return
        logs = job["logs"]
        assert isinstance(logs, list)
        logs.append(line)
        del logs[:-20]


def parse_tqdm_percent(line: str) -> int | None:
    match = TQDM_PERCENT_RE.search(line)
    if not match:
        return None
    return int(match.group(1))


def run_process(job_id: str, args: list[str], progress_stage: str | None = None) -> int:
    with jobs_lock:
        job = jobs.get(job_id)
        if not job or job["state"] == "cancelled":
            return 130
        job["state"] = "running"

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
            return 130
        if job["state"] == "cancelled":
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
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return code
        job["process"] = None
        if job["state"] == "cancelled":
            return 130
    return code


def separate_vocals(job_id: str, input_path: Path, job_dir: Path, query: dict[str, list[str]]) -> Path:
    if not bool_value(query_value(query, "demucs_enable", "1")):
        return input_path

    demucs_python = Path(DEMUCS_PYTHON)
    if not demucs_python.exists():
        raise RuntimeError(f"Demucs Python not found: {demucs_python}")

    model = query_value(query, "demucs_model", "htdemucs_ft")
    shifts = query_value(query, "demucs_shifts", "1")
    overlap = query_value(query, "demucs_overlap", "0.25")
    demucs_root = job_dir / "demucs"
    set_job_progress(job_id, "separating")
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
            str(input_path),
        ],
        "separating",
    )
    if code != 0:
        raise RuntimeError(f"Demucs exited with code {code}")

    # Demucs done, move to normalization

    vocals = demucs_root / model / input_path.stem / "vocals.wav"
    if not vocals.exists():
        raise RuntimeError(f"Demucs vocals output not found: {vocals}")

    normalized = job_dir / "vocals.16k.wav"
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
        raise RuntimeError(f"ffmpeg vocals normalize exited with code {code}")
    if not normalized.exists():
        raise RuntimeError(f"normalized vocals not found: {normalized}")
    return normalized


def run_job(job_id: str, args: list[str], input_path: Path, job_dir: Path, query: dict[str, list[str]]) -> None:
    try:
        transcribe_input = separate_vocals(job_id, input_path, job_dir, query)
        args = args.copy()
        args[2] = str(transcribe_input)
        code = run_process(job_id, args)
        with jobs_lock:
            job = jobs.get(job_id)
            if not job:
                return
            if job["state"] == "cancelled":
                return
            if code == 0 and Path(str(job["output"])).exists():
                job["state"] = "completed"
                job["stage"] = "completed"
                job["percent"] = 100
            else:
                job["state"] = "failed"
                job["error"] = f"transcription exited with code {code}"
                # Clean up failed job files immediately
                shutil.rmtree(str(job_dir), ignore_errors=True)
    except Exception as exc:
        with jobs_lock:
            job = jobs.get(job_id)
            if not job or job["state"] == "cancelled":
                return
            job["state"] = "failed"
            job["error"] = str(exc)
        # Clean up failed job files immediately
        shutil.rmtree(str(job_dir), ignore_errors=True)


class Handler(BaseHTTPRequestHandler):
    server_version = "KotobaWhisper/1.0"

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"{self.address_string()} - {fmt % args}", flush=True)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            write_json(self, HTTPStatus.OK, {"status": "ok", "service": "whisper"})
            return

        parts = parsed.path.strip("/").split("/")
        if len(parts) >= 2 and parts[0] == "jobs":
            job_id = parts[1]
            try:
                job, public = get_job_snapshot(job_id)
            except TimeoutError:
                write_json(self, HTTPStatus.SERVICE_UNAVAILABLE, {"error": "job state is busy"})
                return
            if not job:
                write_json(self, HTTPStatus.NOT_FOUND, {"error": "job not found"})
                return
            if len(parts) == 2:
                write_json(self, HTTPStatus.OK, public)
                return
            if len(parts) == 3 and parts[2] == "result":
                if job["state"] != "completed":
                    write_json(self, HTTPStatus.CONFLICT, {"error": "job not completed"})
                    return
                data = Path(str(job["output"])).read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/x-subrip; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

        write_json(self, HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/jobs":
            write_json(self, HTTPStatus.NOT_FOUND, {"error": "not found"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            write_json(self, HTTPStatus.BAD_REQUEST, {"error": "empty audio body"})
            return

        query = parse_qs(parsed.query)
        job_id = uuid.uuid4().hex
        job_dir = ROOT / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        input_path = job_dir / "input.wav"
        output_path = job_dir / "output.ja.srt"

        remaining = length
        with input_path.open("wb") as out:
            while remaining:
                chunk = self.rfile.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                out.write(chunk)
                remaining -= len(chunk)
        if remaining:
            shutil.rmtree(job_dir, ignore_errors=True)
            write_json(self, HTTPStatus.BAD_REQUEST, {"error": "incomplete audio upload"})
            return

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
            "--whisper-extra-args", query_value(query, "whisper_extra_args", "-bo 8 -bs 8 -sow -ml 42 -sns"),
            "--progress-events",
        ]
        job = {
            "id": job_id, "state": "queued", "stage": "queued", "percent": None,
            "error": "", "logs": [],
            "directory": str(job_dir), "output": str(output_path), "process": None,
        }
        with jobs_lock:
            jobs[job_id] = job
        threading.Thread(target=run_job, args=(job_id, args, input_path, job_dir, query), daemon=True).start()
        write_json(self, HTTPStatus.ACCEPTED, {"id": job_id, "state": "queued"})

    def do_DELETE(self) -> None:
        parts = urlparse(self.path).path.strip("/").split("/")
        if len(parts) != 2 or parts[0] != "jobs":
            write_json(self, HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        job_id = parts[1]
        with jobs_lock:
            job = jobs.get(job_id)
            process = job.get("process") if job else None
            if job:
                job["state"] = "cancelled"
        if not job:
            write_json(self, HTTPStatus.NOT_FOUND, {"error": "job not found"})
            return
        if isinstance(process, subprocess.Popen):
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
            )
        shutil.rmtree(str(job["directory"]), ignore_errors=True)
        with jobs_lock:
            jobs.pop(job_id, None)
        write_json(self, HTTPStatus.OK, {"id": job_id, "state": "deleted"})


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    DEMUCS_JOBS.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Whisper service listening on http://{HOST}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
