from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .queue_store import queue_db_path


class DaemonAlreadyRunning(RuntimeError):
    pass


def daemon_state_dir() -> Path:
    raw = os.getenv("SUBBER_STATE_DIR")
    if raw:
        return Path(raw).expanduser()
    return queue_db_path().parent


def daemon_lock_path() -> Path:
    return daemon_state_dir() / "daemon.lock"


def daemon_state_path() -> Path:
    return daemon_state_dir() / "daemon.json"


def daemon_log_path() -> Path:
    return daemon_state_dir() / "daemon.log"


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read_lock_pid() -> int | None:
    path = daemon_lock_path()
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def acquire_daemon_lock(pid: int | None = None) -> Path:
    lock_path = daemon_lock_path()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    owner_pid = pid or os.getpid()
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            existing_pid = _read_lock_pid()
            if existing_pid and _pid_alive(existing_pid):
                raise DaemonAlreadyRunning(f"daemon already running: pid {existing_pid}")
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(str(owner_pid))
        return lock_path


def release_daemon_lock(pid: int | None = None) -> None:
    lock_path = daemon_lock_path()
    expected_pid = pid or os.getpid()
    existing_pid = _read_lock_pid()
    if existing_pid is not None and existing_pid != expected_pid:
        return
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass


def read_daemon_state() -> dict[str, Any] | None:
    path = daemon_state_path()
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def write_daemon_state(
    *,
    pid: int | None = None,
    started_at: float | None = None,
    heartbeat_at: float | None = None,
    queue_db: str | None = None,
) -> dict[str, Any]:
    now = time.time()
    state = {
        "pid": pid or os.getpid(),
        "started_at": started_at or now,
        "heartbeat_at": heartbeat_at or now,
        "queue_db": queue_db or str(queue_db_path()),
    }
    path = daemon_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return state


def update_heartbeat() -> dict[str, Any]:
    state = read_daemon_state() or {}
    return write_daemon_state(
        pid=int(state.get("pid") or os.getpid()),
        started_at=float(state.get("started_at") or time.time()),
        heartbeat_at=time.time(),
        queue_db=str(state.get("queue_db") or queue_db_path()),
    )


def clear_daemon_state() -> None:
    for path in (daemon_state_path(), daemon_lock_path()):
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def spawn_daemon(*, dry_run: bool = False, interval: float = 2.0) -> subprocess.Popen[bytes]:
    state_dir = daemon_state_dir()
    state_dir.mkdir(parents=True, exist_ok=True)
    log_path = daemon_log_path()
    args = [
        sys.executable,
        "-m",
        "subber.cli",
        "daemon",
        "run",
        "--interval",
        str(interval),
    ]
    if dry_run:
        args.append("--dry-run")
    env = os.environ.copy()
    env.setdefault("SUBBER_STATE_DIR", str(state_dir))
    env.setdefault("SUBBER_QUEUE_DB", str(queue_db_path()))
    log_file = log_path.open("ab")
    try:
        return subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
    finally:
        log_file.close()


def daemon_status() -> dict[str, Any]:
    state = read_daemon_state()
    if not state:
        lock_pid = _read_lock_pid()
        return {
            "status": "running" if lock_pid and _pid_alive(lock_pid) else "stopped",
            "pid": lock_pid,
            "state_file": str(daemon_state_path()),
            "lock_file": str(daemon_lock_path()),
        }
    pid = int(state.get("pid") or _read_lock_pid() or 0)
    status = "running" if _pid_alive(pid) else "stopped"
    result = dict(state)
    result["status"] = status
    result["state_file"] = str(daemon_state_path())
    result["lock_file"] = str(daemon_lock_path())
    return result
