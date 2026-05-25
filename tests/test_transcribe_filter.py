import unittest

from types import SimpleNamespace
from unittest.mock import patch

from transcribe_srt_chunked import Subtitle, build_segments, filter_subtitles


class FilterSubtitlesTest(unittest.TestCase):
    def test_clamps_overlong_subtitle(self) -> None:
        result = filter_subtitles(
            [Subtitle(start_ms=10_000, end_ms=120_000, text="長すぎる字幕")],
            max_seconds=7,
            duplicate_window_ms=5000,
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].start_ms, 10_000)
        self.assertEqual(result[0].end_ms, 17_000)

    def test_duplicate_merge_cannot_create_overlong_subtitle(self) -> None:
        result = filter_subtitles(
            [
                Subtitle(start_ms=0, end_ms=3000, text="同じ文章です"),
                Subtitle(start_ms=3000, end_ms=9000, text="同じ文章です"),
                Subtitle(start_ms=9000, end_ms=16_000, text="同じ文章です"),
                Subtitle(start_ms=16_000, end_ms=18_000, text="次の字幕"),
            ],
            max_seconds=7,
            duplicate_window_ms=5000,
        )

        self.assertTrue(all(sub.end_ms - sub.start_ms <= 7000 for sub in result))
        self.assertEqual(result[0], Subtitle(start_ms=0, end_ms=3000, text="同じ文章です"))
        self.assertEqual(result[-1].text, "次の字幕")

    def test_long_phrase_runaway_repeats_are_suppressed(self) -> None:
        repeated = "はゆはら光るピカピカの社会人一年生"
        subtitles = [
            Subtitle(start_ms=i * 20_000, end_ms=i * 20_000 + 3000, text=repeated)
            for i in range(5)
        ]
        subtitles.append(Subtitle(start_ms=200_000, end_ms=203_000, text="別の字幕です"))

        result = filter_subtitles(subtitles, max_seconds=7, duplicate_window_ms=5000)

        self.assertEqual([sub.text for sub in result].count(repeated), 2)
        self.assertEqual(result[-1].text, "別の字幕です")

    def test_four_long_phrase_repeats_are_kept(self) -> None:
        repeated = "はゆはら光るピカピカの社会人一年生"
        subtitles = [
            Subtitle(start_ms=i * 20_000, end_ms=i * 20_000 + 3000, text=repeated)
            for i in range(4)
        ]

        result = filter_subtitles(subtitles, max_seconds=7, duplicate_window_ms=5000)

        self.assertEqual([sub.text for sub in result].count(repeated), 4)

    def test_short_repeats_are_not_runaway_suppressed(self) -> None:
        subtitles = [
            Subtitle(start_ms=i * 20_000, end_ms=i * 20_000 + 1000, text="はい")
            for i in range(8)
        ]

        result = filter_subtitles(subtitles, max_seconds=7, duplicate_window_ms=5000)

        self.assertEqual(len(result), 8)

    def test_medium_phrase_runaway_repeats_are_suppressed(self) -> None:
        repeated = "可愛く見えるよ、さ"
        subtitles = [
            Subtitle(start_ms=i * 20_000, end_ms=i * 20_000 + 3000, text=repeated)
            for i in range(5)
        ]

        result = filter_subtitles(subtitles, max_seconds=7, duplicate_window_ms=5000)

        self.assertEqual([sub.text for sub in result].count(repeated), 2)

    def test_segments_use_nearby_silence_cut_and_overlap(self) -> None:
        args = SimpleNamespace(
            input_wav="input.wav",
            segment_seconds=1800,
            segment_search_window_seconds=60,
            segment_min_silence_ms=700,
            segment_silence_threshold_db=-40,
            segment_overlap_seconds=20,
        )

        with patch("transcribe_srt_chunked.detect_silence_ranges", return_value=[(1780.0, 1782.0)]):
            segments = build_segments(3700.0, args)

        self.assertEqual(len(segments), 3)
        self.assertAlmostEqual(segments[0].end_s, 1781.0)
        self.assertAlmostEqual(segments[0].extract_end_s, 1801.0)
        self.assertAlmostEqual(segments[1].extract_start_s, 1761.0)


if __name__ == "__main__":
    unittest.main()
