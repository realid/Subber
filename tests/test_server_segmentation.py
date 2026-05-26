import unittest

from server.segmentation import build_segments, choose_cut


class ServerSegmentationTest(unittest.TestCase):
    def test_choose_cut_uses_nearest_silence_midpoint(self) -> None:
        cut = choose_cut(1800.0, [(1700.0, 1710.0), (1780.0, 1782.0)], 60)

        self.assertEqual(cut, 1781.0)

    def test_build_segments_uses_overlap_and_silence_cut(self) -> None:
        segments = build_segments(
            3700.0,
            [(1780.0, 1782.0), (3580.0, 3582.0)],
            segment_seconds=1800,
            search_window_seconds=60,
            overlap_seconds=20,
        )

        self.assertEqual(len(segments), 3)
        self.assertAlmostEqual(segments[0].end_s, 1781.0)
        self.assertAlmostEqual(segments[0].extract_end_s, 1801.0)
        self.assertAlmostEqual(segments[1].extract_start_s, 1761.0)
        self.assertAlmostEqual(segments[1].extract_end_s, 3601.0)
        self.assertAlmostEqual(segments[2].extract_start_s, 3561.0)


if __name__ == "__main__":
    unittest.main()
