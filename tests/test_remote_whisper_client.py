import unittest

from subber.remote_whisper_client import (
    build_idempotency_key,
    format_clock,
    queue_description,
    segment_description,
    select_endpoint,
    upload_progress_event,
    workflow_progress_event,
    workflow_stage_for_state,
)


class RemoteWhisperClientTest(unittest.TestCase):
    def test_format_clock_uses_minutes_or_hours(self) -> None:
        self.assertEqual(format_clock(65), "01:05")
        self.assertEqual(format_clock(3661), "01:01:01")
        self.assertEqual(format_clock(None), "--:--")

    def test_segment_description_adds_current_segment(self) -> None:
        state = {
            "segment_index": 6,
            "segment_total": 9,
            "segment_start_seconds": 4499.2,
            "segment_end_seconds": 5403.7,
        }

        self.assertEqual(
            segment_description(state, "听译"),
            "听译 6/9 01:14:59-01:30:03",
        )

    def test_segment_description_ignores_single_segment(self) -> None:
        state = {"segment_index": 1, "segment_total": 1}
        self.assertEqual(segment_description(state, "听译"), "听译")

    def test_queue_description_adds_position(self) -> None:
        self.assertEqual(queue_description({"queue_position": 2, "queue_size": 5}), "排队中 2/5")
        self.assertEqual(queue_description({}), "排队中")

    def test_select_endpoint(self) -> None:
        self.assertEqual(select_endpoint("demucs", "1"), "demucs")
        self.assertEqual(select_endpoint("transcribe", "1"), "pipeline")
        self.assertEqual(select_endpoint("transcribe", "0"), "transcribe")
        self.assertEqual(select_endpoint("transcribe", "off"), "transcribe")

    def test_idempotency_key_includes_endpoint_and_params(self) -> None:
        base = build_idempotency_key("abc", "pipeline", {"vad_threshold": "0.25"})
        changed_endpoint = build_idempotency_key("abc", "transcribe", {"vad_threshold": "0.25"})
        changed_param = build_idempotency_key("abc", "pipeline", {"vad_threshold": "0.30"})

        self.assertNotEqual(base, changed_endpoint)
        self.assertNotEqual(base, changed_param)

    def test_workflow_progress_event_maps_remote_state(self) -> None:
        state = {
            "state": "running",
            "stage": "transcribing",
            "percent": 42,
            "segment_index": 2,
            "segment_total": 5,
        }

        event = workflow_progress_event("pipeline", "job-1", state)

        self.assertEqual(event["type"], "workflow_event")
        self.assertEqual(event["stage"], "transcribe")
        self.assertEqual(event["progress"], 42)
        self.assertEqual(event["payload"]["remote_job_id"], "job-1")

    def test_workflow_stage_for_demucs_remains_remote_audio(self) -> None:
        self.assertEqual(
            workflow_stage_for_state("demucs", {"state": "running", "stage": "separating"}),
            "remote_audio",
        )

    def test_upload_progress_event(self) -> None:
        event = upload_progress_event(50, 200)

        self.assertEqual(event["stage"], "remote_audio")
        self.assertEqual(event["progress"], 25)


if __name__ == "__main__":
    unittest.main()
