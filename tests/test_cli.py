import argparse
import contextlib
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from subber.cli import (
    _apply_cli_overrides,
    _run_remote_whisper,
    _resolve_prefix,
    _task_plan,
    _validate_task_input,
    build_parser,
    main,
    run_one,
)
from subber.config import Config


def _run_main_quietly() -> int:
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        return main()


def _run_main_capture() -> tuple[int, str]:
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        code = main()
    return code, stream.getvalue()


class CliParserTest(unittest.TestCase):
    def test_parser_accepts_subcommands_and_multi_inputs(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["run", "--output-dir", "out", "a.mp4", "b.mp4"])

        self.assertEqual(args.command, "run")
        self.assertEqual(args.output_dir, "out")
        self.assertEqual(args.inputs, ["a.mp4", "b.mp4"])

    def test_parser_accepts_queue_commands(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["queue", "add", "--task", "run", "--output-dir", "out", "a.mp4"])

        self.assertEqual(args.command, "queue")
        self.assertEqual(args.queue_command, "add")
        self.assertEqual(args.task, "run")
        self.assertEqual(args.output_dir, "out")
        self.assertEqual(args.inputs, ["a.mp4"])

    def test_parser_accepts_daemon_commands(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["daemon", "status"])

        self.assertEqual(args.command, "daemon")
        self.assertEqual(args.daemon_command, "status")

    def test_resolve_prefix_uses_output_dir(self) -> None:
        args = argparse.Namespace(output_prefix=None, output_dir="out")

        self.assertEqual(_resolve_prefix("media/movie.mp4", args), "out/movie")

    def test_resolve_prefix_uses_explicit_prefix(self) -> None:
        args = argparse.Namespace(output_prefix="custom/name", output_dir=None)

        self.assertEqual(_resolve_prefix("media/movie.mp4", args), "custom/name")

    def test_task_plan(self) -> None:
        self.assertEqual(_task_plan("run", "video"), (True, True, False))
        self.assertEqual(_task_plan("run", "srt"), (False, True, False))
        self.assertEqual(_task_plan("demucs", "audio"), (True, False, True))
        self.assertEqual(_task_plan("transcribe", "audio"), (True, False, False))
        self.assertEqual(_task_plan("translate", "srt"), (False, True, False))

    def test_validate_task_input(self) -> None:
        self.assertIn("只支持", _validate_task_input("translate", "video", Path("movie.mp4")) or "")
        self.assertIn("不支持 SRT", _validate_task_input("transcribe", "srt", Path("movie.srt")) or "")

    def test_apply_cli_overrides_for_services(self) -> None:
        cfg = Config()
        args = argparse.Namespace(
            demucs="off",
            whisper_api="http://10.0.0.6:18082",
            translate_api="http://10.0.0.6:18081/v1/",
            translate_model="model-x",
            translate_api_key_env=None,
            translate_stream="off",
            translate_ctx=65536,
        )

        _apply_cli_overrides(cfg, args)

        self.assertFalse(cfg.demucs.enable)
        self.assertEqual(cfg.services.audio.host, "10.0.0.6")
        self.assertEqual(cfg.services.audio.port, 18082)
        self.assertEqual(cfg.translate.api.base_url, "http://10.0.0.6:18081/v1")
        self.assertEqual(cfg.translate.api.model, "model-x")
        self.assertFalse(cfg.translate.api.stream)
        self.assertEqual(cfg.translate.api.ctx, 65536)

    def test_run_remote_whisper_parses_json_events(self) -> None:
        class FakeProcess:
            stdout = io.StringIO(
                '{"type":"workflow_event","stage":"remote_audio","message":"上传音频","progress":42,'
                '"payload":{"remote_job_id":"job-1"}}\n'
                '远端处理\n'
            )

            def wait(self) -> int:
                return 0

        events = []
        with patch("subber.cli.subprocess.Popen", return_value=FakeProcess()) as popen:
            with contextlib.redirect_stdout(io.StringIO()):
                _run_remote_whisper(
                    "input.wav",
                    "output.ja.srt",
                    Config(),
                    "http://127.0.0.1:8082",
                    on_event=events.append,
                )

        args = popen.call_args.args[0]
        self.assertIn("--json-events", args)
        self.assertEqual(events[0].stage, "remote_audio")
        self.assertEqual(events[0].progress, 42)
        self.assertEqual(events[0].payload["remote_job_id"], "job-1")

    def test_queue_add_list_status_watch_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "queue.db")
            with patch.dict("os.environ", {"SUBBER_QUEUE_DB": db_path}):
                with patch("sys.argv", [
                    "subber", "queue", "add", "--task", "run", "--output-dir", "out",
                    "input/A.mp4", "input/B.mp4",
                ]):
                    self.assertEqual(_run_main_quietly(), 0)
                with patch("sys.argv", ["subber", "queue", "list"]):
                    self.assertEqual(_run_main_quietly(), 0)
                with patch("sys.argv", ["subber", "queue", "status"]):
                    self.assertEqual(_run_main_quietly(), 0)
                with patch("sys.argv", ["subber", "queue", "watch", "--once"]):
                    code, output = _run_main_capture()
                self.assertEqual(code, 0)
                self.assertIn("Subber Queue", output)
                self.assertIn("Summary", output)
                self.assertIn("Queue", output)
                with patch("sys.argv", ["subber", "queue", "watch", "--json"]):
                    code, output = _run_main_capture()
                self.assertEqual(code, 0)
                snapshot = json.loads(output)
                self.assertEqual(snapshot["summary"]["pending"], 2)

    def test_queue_control_commands(self) -> None:
        from subber import queue_store

        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "queue.db")
            with patch.dict("os.environ", {"SUBBER_QUEUE_DB": db_path}):
                with patch("sys.argv", ["subber", "queue", "pause"]):
                    self.assertEqual(_run_main_quietly(), 0)
                self.assertEqual(queue_store.get_control("paused"), "true")

                with patch("sys.argv", ["subber", "queue", "resume"]):
                    self.assertEqual(_run_main_quietly(), 0)
                self.assertEqual(queue_store.get_control("paused"), "false")

                with patch("sys.argv", ["subber", "queue", "stop-after-current"]):
                    self.assertEqual(_run_main_quietly(), 0)
                self.assertEqual(queue_store.get_control("stop_after_current"), "true")

                with patch("sys.argv", ["subber", "queue", "cancel-current"]):
                    self.assertEqual(_run_main_quietly(), 0)
                self.assertEqual(queue_store.get_control("cancel_current"), "true")

    def test_queue_run_dry_run_consumes_pending_task(self) -> None:
        from subber import queue_store

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_path = root / "input.wav"
            input_path.write_bytes(b"fake")
            db_path = str(root / "queue.db")
            with patch.dict("os.environ", {"SUBBER_QUEUE_DB": db_path}):
                with patch("sys.argv", [
                    "subber", "queue", "add", "--task", "transcribe", "--output-dir", str(root),
                    str(input_path),
                ]):
                    self.assertEqual(_run_main_quietly(), 0)
                with patch("sys.argv", ["subber", "queue", "run", "--dry-run"]):
                    self.assertEqual(_run_main_quietly(), 0)

                tasks = queue_store.list_tasks()
                self.assertEqual(tasks[0]["status"], "completed")
                self.assertEqual(tasks[0]["stage"], "done")
                events = queue_store.list_events(task_id=int(tasks[0]["id"]))
                event_names = [str(event["event"]) for event in events]
                self.assertIn("prepare_audio", event_names)
                self.assertIn("transcribe", event_names)
                self.assertIn("done", event_names)

    def test_queue_logs_show_recent_events(self) -> None:
        from subber import queue_store

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_path = root / "input.wav"
            input_path.write_bytes(b"fake")
            db_path = str(root / "queue.db")
            with patch.dict("os.environ", {"SUBBER_QUEUE_DB": db_path}):
                with patch("sys.argv", [
                    "subber", "queue", "add", "--task", "transcribe", "--output-dir", str(root),
                    str(input_path),
                ]):
                    self.assertEqual(_run_main_quietly(), 0)
                with patch("sys.argv", ["subber", "queue", "run", "--dry-run"]):
                    self.assertEqual(_run_main_quietly(), 0)

                task_id = int(queue_store.list_tasks()[0]["id"])
                with patch("sys.argv", ["subber", "queue", "logs", "--task", str(task_id), "--limit", "5"]):
                    code, output = _run_main_capture()
                self.assertEqual(code, 0)
                self.assertIn("prepare_audio", output)
                self.assertIn("task_complete", output)
                self.assertIn(f"#{task_id}", output)
                self.assertNotIn("task=", output)

                with patch("sys.argv", ["subber", "queue", "logs", "--task", str(task_id), "--limit", "5", "--verbose"]):
                    code, output = _run_main_capture()
                self.assertEqual(code, 0)
                self.assertIn("payload=", output)

                with patch("sys.argv", ["subber", "queue", "logs", "--task", str(task_id), "--limit", "1", "--jsonl"]):
                    code, output = _run_main_capture()
                self.assertEqual(code, 0)
                row = json.loads(output.strip())
                self.assertEqual(row["task_id"], task_id)
                self.assertIn("payload", row)

                with patch("sys.argv", ["subber", "queue", "logs", "--task", "9999"]):
                    self.assertEqual(_run_main_quietly(), 2)

    def test_queue_run_respects_pause(self) -> None:
        from subber import queue_store

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_path = root / "input.wav"
            input_path.write_bytes(b"fake")
            db_path = str(root / "queue.db")
            with patch.dict("os.environ", {"SUBBER_QUEUE_DB": db_path}):
                with patch("sys.argv", [
                    "subber", "queue", "add", "--task", "transcribe", "--output-dir", str(root),
                    str(input_path),
                ]):
                    self.assertEqual(_run_main_quietly(), 0)
                queue_store.set_control("paused", "true")
                with patch("sys.argv", ["subber", "queue", "run", "--dry-run"]):
                    self.assertEqual(_run_main_quietly(), 0)

                tasks = queue_store.list_tasks()
                self.assertEqual(tasks[0]["status"], "pending")

    def test_queue_run_marks_stale_running_interrupted(self) -> None:
        from subber import queue_store

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = str(root / "queue.db")
            with patch.dict("os.environ", {"SUBBER_QUEUE_DB": db_path}):
                run_id = queue_store.create_run("transcribe", {})
                task_id = queue_store.add_task(run_id, "transcribe", "input.wav", "out/input", {})
                queue_store.update_task(task_id, status="running", stage="remote_audio")

                with patch("sys.argv", ["subber", "queue", "run", "--dry-run"]):
                    self.assertEqual(_run_main_quietly(), 0)

                task = queue_store.list_tasks()[0]
                self.assertEqual(task["status"], "interrupted")
                events = queue_store.list_events(task_id=task_id)
                self.assertEqual(events[0]["event"], "interrupted")

    def test_queue_run_honors_stop_after_current(self) -> None:
        from subber import queue_store

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "a.wav"
            second = root / "b.wav"
            first.write_bytes(b"fake")
            second.write_bytes(b"fake")
            db_path = str(root / "queue.db")
            with patch.dict("os.environ", {"SUBBER_QUEUE_DB": db_path}):
                with patch("sys.argv", [
                    "subber", "queue", "add", "--task", "transcribe", "--output-dir", str(root),
                    str(first), str(second),
                ]):
                    self.assertEqual(_run_main_quietly(), 0)
                queue_store.set_control("stop_after_current", "true")
                with patch("sys.argv", ["subber", "queue", "run", "--dry-run"]):
                    self.assertEqual(_run_main_quietly(), 0)

                tasks = queue_store.list_tasks()
                self.assertEqual(tasks[0]["status"], "completed")
                self.assertEqual(tasks[1]["status"], "pending")
                self.assertEqual(queue_store.get_control("stop_after_current"), "false")

    def test_queue_retry_skip_remove_clear(self) -> None:
        from subber import queue_store

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = str(root / "queue.db")
            with patch.dict("os.environ", {"SUBBER_QUEUE_DB": db_path}):
                run_id = queue_store.create_run("transcribe", {})
                failed_id = queue_store.add_task(run_id, "transcribe", "failed.wav", "out/failed", {})
                pending_id = queue_store.add_task(run_id, "transcribe", "pending.wav", "out/pending", {})
                done_id = queue_store.add_task(run_id, "transcribe", "done.wav", "out/done", {})
                running_id = queue_store.add_task(run_id, "transcribe", "running.wav", "out/running", {})
                queue_store.update_task(failed_id, status="failed", error="bad")
                queue_store.update_task(done_id, status="completed", stage="done", progress=100)
                queue_store.update_task(running_id, status="running", stage="remote_audio")

                with patch("sys.argv", ["subber", "queue", "retry", str(failed_id)]):
                    self.assertEqual(_run_main_quietly(), 0)
                self.assertEqual(queue_store.get_task(failed_id)["status"], "pending")

                with patch("sys.argv", ["subber", "queue", "skip", str(pending_id)]):
                    self.assertEqual(_run_main_quietly(), 0)
                self.assertEqual(queue_store.get_task(pending_id)["status"], "skipped")

                with patch("sys.argv", ["subber", "queue", "remove", str(done_id)]):
                    self.assertEqual(_run_main_quietly(), 0)
                self.assertIsNone(queue_store.get_task(done_id))

                with patch("sys.argv", ["subber", "queue", "remove", str(running_id)]):
                    self.assertEqual(_run_main_quietly(), 2)
                self.assertIsNotNone(queue_store.get_task(running_id))

                completed_id = queue_store.add_task(run_id, "transcribe", "done2.wav", "out/done2", {})
                queue_store.update_task(completed_id, status="completed", stage="done", progress=100)
                with patch("sys.argv", ["subber", "queue", "clear", "--completed"]):
                    self.assertEqual(_run_main_quietly(), 0)
                self.assertIsNone(queue_store.get_task(completed_id))

    def test_queue_retry_failed_bulk(self) -> None:
        from subber import queue_store

        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "queue.db")
            with patch.dict("os.environ", {"SUBBER_QUEUE_DB": db_path}):
                run_id = queue_store.create_run("transcribe", {})
                failed_id = queue_store.add_task(run_id, "transcribe", "failed.wav", "out/failed", {})
                interrupted_id = queue_store.add_task(run_id, "transcribe", "interrupted.wav", "out/interrupted", {})
                queue_store.update_task(failed_id, status="failed", error="bad")
                queue_store.update_task(interrupted_id, status="interrupted", error="stale")

                with patch("sys.argv", ["subber", "queue", "retry", "--failed"]):
                    self.assertEqual(_run_main_quietly(), 0)

                self.assertEqual(queue_store.get_task(failed_id)["status"], "pending")
                self.assertEqual(queue_store.get_task(interrupted_id)["status"], "pending")

    def test_queue_run_cancel_current_at_stage_boundary(self) -> None:
        from subber import queue_store

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_path = root / "input.wav"
            input_path.write_bytes(b"fake")
            db_path = str(root / "queue.db")
            with patch.dict("os.environ", {"SUBBER_QUEUE_DB": db_path}):
                with patch("sys.argv", [
                    "subber", "queue", "add", "--task", "transcribe", "--output-dir", str(root),
                    str(input_path),
                ]):
                    self.assertEqual(_run_main_quietly(), 0)
                queue_store.set_control("cancel_current", "true")
                with patch("sys.argv", ["subber", "queue", "run", "--dry-run"]):
                    self.assertEqual(_run_main_quietly(), 0)

                task = queue_store.list_tasks()[0]
                self.assertEqual(task["status"], "cancelled")
                self.assertEqual(queue_store.get_control("cancel_current"), "false")
                events = queue_store.list_events(task_id=int(task["id"]))
                event_names = [str(event["event"]) for event in events]
                self.assertIn("cancel_requested", event_names)
                self.assertIn("task_cancelled", event_names)

    def test_queue_run_marks_system_exit_failed(self) -> None:
        from subber import queue_store

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_path = root / "input.wav"
            input_path.write_bytes(b"fake")
            db_path = str(root / "queue.db")
            with patch.dict("os.environ", {"SUBBER_QUEUE_DB": db_path}):
                with patch("sys.argv", [
                    "subber", "queue", "add", "--task", "transcribe", "--output-dir", str(root),
                    str(input_path),
                ]):
                    self.assertEqual(_run_main_quietly(), 0)
                with patch("subber.cli.run_workflow_task", side_effect=SystemExit(1)):
                    with patch("sys.argv", ["subber", "queue", "run"]):
                        self.assertEqual(_run_main_quietly(), 3)

                task = queue_store.list_tasks()[0]
                self.assertEqual(task["status"], "failed")
                self.assertEqual(task["error"], "exit 1")

    def test_queue_run_pipelines_audio_and_translate_workers(self) -> None:
        from subber import queue_store
        from subber.workflow import WorkflowEvent

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "a.wav"
            second = root / "b.wav"
            first.write_bytes(b"fake")
            second.write_bytes(b"fake")
            db_path = str(root / "queue.db")
            translate_started = threading.Event()
            second_audio_started = threading.Event()
            translate_saw_audio = []

            def fake_run_workflow_task(workflow_task, cfg, *, runner, on_event=None):
                if workflow_task.task_type == "transcribe":
                    if Path(workflow_task.output_prefix).name == "b":
                        second_audio_started.set()
                    if on_event is not None:
                        on_event(WorkflowEvent("transcribe", "fake transcribe", 100, {}))
                    Path(f"{workflow_task.output_prefix}.ja.srt").write_text(
                        "1\n00:00:01,000 --> 00:00:02,000\nありがとう\n",
                        encoding="utf-8",
                    )
                    return 0
                if workflow_task.task_type == "translate":
                    translate_started.set()
                    translate_saw_audio.append(second_audio_started.wait(timeout=2))
                    if on_event is not None:
                        on_event(WorkflowEvent("translate", "fake translate", 100, {}))
                    Path(f"{workflow_task.output_prefix}.zh.srt").write_text(
                        "1\n00:00:01,000 --> 00:00:02,000\n谢谢\n",
                        encoding="utf-8",
                    )
                    return 0
                return 3

            with patch.dict("os.environ", {"SUBBER_QUEUE_DB": db_path}):
                with patch("sys.argv", [
                    "subber", "queue", "add", "--task", "run", "--output-dir", str(root),
                    str(first), str(second),
                ]):
                    self.assertEqual(_run_main_quietly(), 0)
                with patch("subber.cli.run_workflow_task", side_effect=fake_run_workflow_task):
                    with patch("sys.argv", ["subber", "queue", "run"]):
                        self.assertEqual(_run_main_quietly(), 0)

                tasks = queue_store.list_tasks()
                self.assertEqual([task["status"] for task in tasks], ["completed", "completed"])
                self.assertTrue(translate_started.is_set())
                self.assertIn(True, translate_saw_audio)
                first_events = [str(event["event"]) for event in queue_store.list_events(task_id=int(tasks[0]["id"]))]
                self.assertIn("translate_pending", first_events)

    def test_daemon_status_stopped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "queue.db")
            with patch.dict("os.environ", {"SUBBER_QUEUE_DB": db_path, "SUBBER_STATE_DIR": tmp}):
                stream = io.StringIO()
                with patch("sys.argv", ["subber", "daemon", "status"]):
                    with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                        self.assertEqual(main(), 0)

                self.assertIn("status: stopped", stream.getvalue())

    def test_daemon_run_once_consumes_pending_task(self) -> None:
        from subber import queue_store

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_path = root / "input.wav"
            input_path.write_bytes(b"fake")
            db_path = str(root / "queue.db")
            with patch.dict("os.environ", {"SUBBER_QUEUE_DB": db_path, "SUBBER_STATE_DIR": tmp}):
                with patch("sys.argv", [
                    "subber", "queue", "add", "--task", "transcribe", "--output-dir", str(root),
                    str(input_path),
                ]):
                    self.assertEqual(_run_main_quietly(), 0)
                with patch("sys.argv", ["subber", "daemon", "run", "--once", "--dry-run", "--interval", "0"]):
                    self.assertEqual(_run_main_quietly(), 0)

                tasks = queue_store.list_tasks()
                self.assertEqual(tasks[0]["status"], "completed")
                self.assertEqual(queue_store.get_control("daemon_stop"), "false")


if __name__ == "__main__":
    unittest.main()
