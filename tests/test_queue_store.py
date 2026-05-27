import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from subber import queue_store


class QueueStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "queue.db"
        self.env = patch.dict("os.environ", {"SUBBER_QUEUE_DB": str(self.db_path)})
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()
        self.tmp.cleanup()

    def test_init_db_creates_schema(self) -> None:
        path = queue_store.init_db()

        self.assertEqual(path, self.db_path)
        self.assertTrue(self.db_path.exists())

    def test_create_run_add_tasks_and_query_statuses(self) -> None:
        run_id = queue_store.create_run("run", {"output_dir": "output"})
        first_id = queue_store.add_task(run_id, "run", "input/A.mp4", "output/A", {"demucs": "best"})
        second_id = queue_store.add_task(run_id, "run", "input/B.mp4", "output/B", {})

        pending = queue_store.list_tasks(status="pending")

        self.assertEqual([task["id"] for task in pending], [first_id, second_id])
        self.assertEqual(pending[0]["run_id"], run_id)
        self.assertEqual(json.loads(pending[0]["options_json"]), {"demucs": "best"})

    def test_update_task_and_filter_by_run(self) -> None:
        run_id = queue_store.create_run("transcribe", {})
        task_id = queue_store.add_task(run_id, "transcribe", "input/A.wav", "output/A", {})

        queue_store.update_task(
            task_id,
            status="running",
            stage="remote_audio",
            progress=42,
            remote_job_id="remote-1",
        )
        task = queue_store.list_tasks(run_id=run_id)[0]

        self.assertEqual(task["status"], "running")
        self.assertEqual(task["stage"], "remote_audio")
        self.assertEqual(task["progress"], 42)
        self.assertEqual(task["remote_job_id"], "remote-1")

        queue_store.update_task(task_id, status="completed", stage="done", progress=100)
        completed = queue_store.list_tasks(status="completed")
        self.assertEqual(completed[0]["id"], task_id)

    def test_get_and_delete_tasks(self) -> None:
        run_id = queue_store.create_run("run", {})
        first_id = queue_store.add_task(run_id, "run", "input/A.mp4", "output/A", {})
        second_id = queue_store.add_task(run_id, "run", "input/B.mp4", "output/B", {})
        queue_store.update_task(first_id, status="completed", stage="done")
        queue_store.update_task(second_id, status="failed", error="bad")

        self.assertEqual(queue_store.get_task(first_id)["id"], first_id)
        self.assertEqual(queue_store.delete_tasks_by_status({"completed"}), 1)
        self.assertIsNone(queue_store.get_task(first_id))
        self.assertIsNotNone(queue_store.get_task(second_id))
        self.assertTrue(queue_store.delete_task(second_id))
        self.assertFalse(queue_store.delete_task(second_id))

    def test_events_and_control(self) -> None:
        run_id = queue_store.create_run("run", {})
        task_id = queue_store.add_task(run_id, "run", "input/A.mp4", "output/A", {})

        event_id = queue_store.append_event(
            run_id=run_id,
            task_id=task_id,
            level="info",
            event="stage",
            message="remote audio",
            payload={"stage": "remote_audio"},
        )
        events = queue_store.list_events(task_id=task_id)

        self.assertEqual(events[0]["id"], event_id)
        self.assertEqual(events[0]["event"], "stage")
        self.assertEqual(json.loads(events[0]["payload_json"]), {"stage": "remote_audio"})
        recent = queue_store.list_recent_events(task_id=task_id, limit=1)
        self.assertEqual(recent[0]["id"], event_id)
        self.assertEqual(queue_store.list_events(after_id=event_id), [])

        self.assertEqual(queue_store.get_control("paused", "false"), "false")
        queue_store.set_control("paused", "true")
        self.assertEqual(queue_store.get_control("paused", "false"), "true")

    def test_rejects_invalid_task_values(self) -> None:
        run_id = queue_store.create_run("run", {})
        with self.assertRaises(ValueError):
            queue_store.add_task(run_id, "bad", "input/A.mp4", "output/A", {})

        task_id = queue_store.add_task(run_id, "run", "input/A.mp4", "output/A", {})
        with self.assertRaises(ValueError):
            queue_store.update_task(task_id, status="bad")
        with self.assertRaises(ValueError):
            queue_store.update_task(task_id, unexpected=True)


if __name__ == "__main__":
    unittest.main()
