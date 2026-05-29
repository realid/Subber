from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

RUN_STATUSES = {"pending", "running", "paused", "completed", "failed", "stopped", "interrupted"}
TASK_TYPES = {"run", "demucs", "transcribe", "translate"}
TASK_STATUSES = {
    "pending", "translate_pending", "running", "paused", "completed", "failed", "cancelled", "skipped", "interrupted",
}
TASK_STAGES = {None, "prepare_audio", "remote_audio", "transcribe", "translate", "done"}


def queue_db_path() -> Path:
    raw = os.getenv("SUBBER_QUEUE_DB")
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".local" / "state" / "subber" / "queue.db"


def _now() -> float:
    return time.time()


def _json(data: Any) -> str:
    return json.dumps(data or {}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _connect(path: Path | None = None) -> sqlite3.Connection:
    db_path = path or queue_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {key: row[key] for key in row.keys()}


def init_db(path: str | Path | None = None) -> Path:
    db_path = Path(path).expanduser() if path is not None else queue_db_path()
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                command TEXT NOT NULL,
                status TEXT NOT NULL,
                options_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                started_at REAL,
                finished_at REAL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                task_type TEXT NOT NULL,
                input_path TEXT NOT NULL,
                output_prefix TEXT NOT NULL,
                status TEXT NOT NULL,
                stage TEXT,
                progress INTEGER,
                error TEXT,
                remote_job_id TEXT,
                options_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                started_at REAL,
                finished_at REAL,
                updated_at REAL NOT NULL,
                FOREIGN KEY(run_id) REFERENCES runs(id)
            );

            CREATE INDEX IF NOT EXISTS idx_tasks_run_id ON tasks(run_id);
            CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);

            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT,
                task_id INTEGER,
                level TEXT NOT NULL,
                event TEXT NOT NULL,
                message TEXT,
                payload_json TEXT,
                created_at REAL NOT NULL,
                FOREIGN KEY(run_id) REFERENCES runs(id),
                FOREIGN KEY(task_id) REFERENCES tasks(id)
            );

            CREATE INDEX IF NOT EXISTS idx_events_task_id ON events(task_id);

            CREATE TABLE IF NOT EXISTS control (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            """
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
    return db_path


def create_run(command: str, options: dict[str, Any] | None = None) -> str:
    init_db()
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    now = _now()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO runs(id, command, status, options_json, created_at, updated_at)
            VALUES (?, ?, 'pending', ?, ?, ?)
            """,
            (run_id, command, _json(options), now, now),
        )
    return run_id


def add_task(
    run_id: str,
    task_type: str,
    input_path: str,
    output_prefix: str,
    options: dict[str, Any] | None = None,
) -> int:
    if task_type not in TASK_TYPES:
        raise ValueError(f"unsupported task_type: {task_type}")
    init_db()
    now = _now()
    with _connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO tasks(
                run_id, task_type, input_path, output_prefix, status, options_json, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, 'pending', ?, ?, ?)
            """,
            (run_id, task_type, input_path, output_prefix, _json(options), now, now),
        )
        return int(cursor.lastrowid)


def list_tasks(run_id: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
    init_db()
    clauses: list[str] = []
    params: list[Any] = []
    if run_id is not None:
        clauses.append("run_id = ?")
        params.append(run_id)
    if status is not None:
        clauses.append("status = ?")
        params.append(status)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM tasks{where} ORDER BY id ASC",
            params,
        ).fetchall()
    return [_row_to_dict(row) for row in rows]


def get_task(task_id: int) -> dict[str, Any] | None:
    init_db()
    with _connect() as conn:
        row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return _row_to_dict(row) if row else None


def update_task(task_id: int, **fields: Any) -> None:
    allowed = {
        "status", "stage", "progress", "error", "remote_job_id", "started_at", "finished_at",
        "updated_at",
    }
    unknown = sorted(set(fields) - allowed)
    if unknown:
        raise ValueError(f"unsupported task fields: {', '.join(unknown)}")
    if "status" in fields and fields["status"] not in TASK_STATUSES:
        raise ValueError(f"unsupported task status: {fields['status']}")
    if "stage" in fields and fields["stage"] not in TASK_STAGES:
        raise ValueError(f"unsupported task stage: {fields['stage']}")
    if not fields:
        return
    init_db()
    fields.setdefault("updated_at", _now())
    assignments = ", ".join(f"{key} = ?" for key in fields)
    params = list(fields.values()) + [task_id]
    with _connect() as conn:
        conn.execute(f"UPDATE tasks SET {assignments} WHERE id = ?", params)


def delete_task(task_id: int) -> bool:
    init_db()
    with _connect() as conn:
        conn.execute("DELETE FROM events WHERE task_id = ?", (task_id,))
        cursor = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        return cursor.rowcount > 0


def delete_tasks_by_status(statuses: set[str]) -> int:
    unknown = sorted(statuses - TASK_STATUSES)
    if unknown:
        raise ValueError(f"unsupported task status: {', '.join(unknown)}")
    if not statuses:
        return 0
    init_db()
    placeholders = ", ".join("?" for _ in statuses)
    params = tuple(sorted(statuses))
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT id FROM tasks WHERE status IN ({placeholders})",
            params,
        ).fetchall()
        task_ids = [int(row["id"]) for row in rows]
        if not task_ids:
            return 0
        task_placeholders = ", ".join("?" for _ in task_ids)
        conn.execute(f"DELETE FROM events WHERE task_id IN ({task_placeholders})", task_ids)
        cursor = conn.execute(f"DELETE FROM tasks WHERE id IN ({task_placeholders})", task_ids)
        return int(cursor.rowcount)


def append_event(
    run_id: str | None = None,
    task_id: int | None = None,
    level: str = "info",
    event: str = "",
    message: str = "",
    payload: dict[str, Any] | None = None,
) -> int:
    init_db()
    with _connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO events(run_id, task_id, level, event, message, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, task_id, level, event, message, _json(payload), _now()),
        )
        return int(cursor.lastrowid)


def list_events(
    task_id: int | None = None,
    *,
    limit: int | None = None,
    after_id: int | None = None,
) -> list[dict[str, Any]]:
    init_db()
    clauses: list[str] = []
    params: list[Any] = []
    if task_id is not None:
        clauses.append("task_id = ?")
        params.append(task_id)
    if after_id is not None:
        clauses.append("id > ?")
        params.append(after_id)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    limit_sql = ""
    if limit is not None:
        limit_sql = " LIMIT ?"
        params.append(limit)
    sql = f"SELECT * FROM events{where} ORDER BY id ASC{limit_sql}"
    with _connect() as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()
    return [_row_to_dict(row) for row in rows]


def list_recent_events(task_id: int | None = None, *, limit: int = 50) -> list[dict[str, Any]]:
    init_db()
    if task_id is None:
        sql = "SELECT * FROM events ORDER BY id DESC LIMIT ?"
        params: tuple[Any, ...] = (limit,)
    else:
        sql = "SELECT * FROM events WHERE task_id = ? ORDER BY id DESC LIMIT ?"
        params = (task_id, limit)
    with _connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_dict(row) for row in reversed(rows)]


def get_control(key: str, default: str | None = None) -> str | None:
    init_db()
    with _connect() as conn:
        row = conn.execute("SELECT value FROM control WHERE key = ?", (key,)).fetchone()
    return str(row["value"]) if row else default


def set_control(key: str, value: str) -> None:
    init_db()
    now = _now()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO control(key, value, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (key, value, now),
        )
