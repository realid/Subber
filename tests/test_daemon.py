import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from subber import daemon


class DaemonTest(unittest.TestCase):
    def test_lock_rejects_second_owner_and_releases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict("os.environ", {"SUBBER_STATE_DIR": tmp}):
                lock_path = daemon.acquire_daemon_lock()
                self.assertEqual(lock_path, Path(tmp) / "daemon.lock")

                with self.assertRaises(daemon.DaemonAlreadyRunning):
                    daemon.acquire_daemon_lock()

                daemon.release_daemon_lock()
                self.assertFalse(lock_path.exists())

    def test_state_and_heartbeat_are_readable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "queue.db")
            with patch.dict("os.environ", {"SUBBER_STATE_DIR": tmp, "SUBBER_QUEUE_DB": db_path}):
                state = daemon.write_daemon_state(pid=12345, started_at=1.0, heartbeat_at=2.0)
                self.assertEqual(state["queue_db"], db_path)

                heartbeat = daemon.update_heartbeat()
                self.assertEqual(heartbeat["pid"], 12345)
                self.assertGreaterEqual(heartbeat["heartbeat_at"], time.time() - 5)

                status = daemon.daemon_status()
                self.assertEqual(status["status"], "stopped")
                self.assertEqual(status["pid"], 12345)

    def test_spawn_daemon_uses_cli_run_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "queue.db")
            with patch.dict("os.environ", {"SUBBER_STATE_DIR": tmp, "SUBBER_QUEUE_DB": db_path}):
                with patch("subber.daemon.subprocess.Popen") as popen:
                    daemon.spawn_daemon(dry_run=True, interval=0.5)

                args = popen.call_args.args[0]
                self.assertIn("subber.cli", args)
                self.assertIn("daemon", args)
                self.assertIn("run", args)
                self.assertIn("--dry-run", args)
                self.assertIn("--interval", args)


if __name__ == "__main__":
    unittest.main()
