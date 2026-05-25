import unittest

from subber.remote_whisper_client import format_clock, segment_description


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


if __name__ == "__main__":
    unittest.main()
