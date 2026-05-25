#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx


def run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, text=True, capture_output=True, check=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test the remote Whisper service failure path.")
    parser.add_argument("--url", default="http://192.168.1.6:8082")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()

    url = args.url.rstrip("/")
    client = httpx.Client(trust_env=False, timeout=10)
    try:
        health = client.get(f"{url}/health")
        health.raise_for_status()
    finally:
        client.close()

    with tempfile.TemporaryDirectory(prefix="subber-smoke-") as tmp:
        wav = Path(tmp) / "silent.wav"
        out = Path(tmp) / "silent.ja.srt"
        ffmpeg = run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
            "-i", "anullsrc=r=16000:cl=mono", "-t", "1", "-y", str(wav),
        ])
        if ffmpeg.returncode != 0:
            print(ffmpeg.stderr.strip(), file=sys.stderr)
            return ffmpeg.returncode

        script = Path(__file__).resolve().parents[1] / "subber" / "remote_whisper_client.py"
        probe = run([
            args.python, str(script), url, str(wav), str(out), "--demucs-enable", "0",
        ])
        combined = f"{probe.stdout}\n{probe.stderr}"
        match = re.search(r"远程任务:\s*([0-9a-f]+)", combined)
        if not match:
            print(combined, file=sys.stderr)
            print("smoke failed: job id not found", file=sys.stderr)
            return 1
        job_id = match.group(1)
        if probe.returncode == 0:
            print(combined, file=sys.stderr)
            print("smoke failed: silent audio unexpectedly succeeded", file=sys.stderr)
            return 1
        if "too quiet" not in combined:
            print(combined, file=sys.stderr)
            print("smoke failed: expected audio quality gate error", file=sys.stderr)
            return 1

        client = httpx.Client(trust_env=False, timeout=10)
        try:
            state = client.get(f"{url}/jobs/{job_id}")
            state.raise_for_status()
            payload = state.json()
        finally:
            client.close()
        if payload.get("state") != "failed":
            print(payload, file=sys.stderr)
            print("smoke failed: job state is not failed", file=sys.stderr)
            return 1
        if not payload.get("directory"):
            print(payload, file=sys.stderr)
            print("smoke failed: failed job directory is not exposed", file=sys.stderr)
            return 1
        print(f"smoke ok: {job_id} failed fast and kept {payload['directory']}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
