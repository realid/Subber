import importlib
import queue
import sys
import tempfile
import types
import unittest
from pathlib import Path


class ServerQueueTest(unittest.TestCase):
    def setUp(self) -> None:
        class HTTPException(Exception):
            def __init__(self, status_code: int, detail: str) -> None:
                super().__init__(detail)
                self.status_code = status_code
                self.detail = detail

        class _Route:
            def __call__(self, *_args, **_kwargs):
                def decorator(fn):
                    return fn

                return decorator

        class APIRouter:
            post = _Route()
            get = _Route()
            delete = _Route()

            def __init__(self, *_args, **_kwargs) -> None:
                pass

        class FastAPI:
            get = _Route()

            def __init__(self, *_args, **_kwargs) -> None:
                pass

            def include_router(self, *_args, **_kwargs) -> None:
                pass

            def on_event(self, *_args, **_kwargs):
                def decorator(fn):
                    return fn

                return decorator

        for name in ("server.main", "server.engines", "server.audio"):
            sys.modules.pop(name, None)

        sys.modules["fastapi"] = types.SimpleNamespace(
            FastAPI=FastAPI, APIRouter=APIRouter, HTTPException=HTTPException, Request=object,
        )
        sys.modules["fastapi.responses"] = types.SimpleNamespace(FileResponse=object, Response=object, StreamingResponse=object)
        sys.modules["uvicorn"] = types.SimpleNamespace(run=lambda *_args, **_kwargs: None)
        sys.modules["torch"] = types.SimpleNamespace(cuda=types.SimpleNamespace(
            empty_cache=lambda: None,
            is_available=lambda: False,
            device_count=lambda: 0,
        ))
        torchaudio_functional = types.SimpleNamespace(resample=lambda wav, *_args, **_kwargs: wav)
        sys.modules["torchaudio"] = types.SimpleNamespace(
            load=lambda *_args, **_kwargs: None,
            save=lambda *_args, **_kwargs: None,
            functional=torchaudio_functional,
        )
        sys.modules["torchaudio.functional"] = torchaudio_functional
        sys.modules["demucs"] = types.SimpleNamespace(
            apply=types.SimpleNamespace(BagOfModels=type("BagOfModels", (), {}), apply_model=lambda *_args, **_kwargs: None),
            pretrained=types.SimpleNamespace(get_model=lambda *_args, **_kwargs: None),
        )
        sys.modules["faster_whisper"] = types.SimpleNamespace(WhisperModel=object)

        self.main = importlib.import_module("server.main")
        self.jobs = importlib.import_module("server.jobs")
        self.main._pending_tasks.clear()
        self.main._job_queue = queue.Queue()
        self.main._worker_running = None

    def test_enqueue_updates_queue_positions_and_snapshot(self) -> None:
        mgr = self.jobs.JobManager()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in (1, 2):
                job_id = f"job{idx}"
                job_dir = root / job_id
                job_dir.mkdir()
                mgr.jobs[job_id] = self.main._job_dict("pipeline", job_id, job_dir, job_dir / "output.ja.srt")
                self.main.enqueue_job(self.main.JobTask(
                    "pipeline", mgr, job_id, job_dir / "input.mka", job_dir, {}, lambda *_args: None,
                ))

            self.assertEqual(mgr.jobs["job1"]["queue_position"], 1)
            self.assertEqual(mgr.jobs["job2"]["queue_position"], 2)
            snapshot = self.main.queue_snapshot()
            self.assertEqual(snapshot["pending"], 2)
            self.assertEqual([item["id"] for item in snapshot["items"]], ["job1", "job2"])

            self.main._remove_pending_task("job1")

            self.assertEqual(mgr.jobs["job2"]["queue_position"], 1)
            self.assertEqual(self.main.queue_snapshot()["pending"], 1)


if __name__ == "__main__":
    unittest.main()
