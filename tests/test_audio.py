import unittest
from pathlib import Path
from types import SimpleNamespace

from subber.audio import (
    default_prefix,
    detect_input,
    is_vocals_wav,
    prepare_audio,
    prepare_audio_command,
    vocals_output_path,
)
from subber.config import Config


class AudioHelpersTest(unittest.TestCase):
    def test_detect_input_and_prefix(self) -> None:
        self.assertEqual(detect_input("movie.MP4"), "video")
        self.assertEqual(detect_input("audio.flac"), "audio")
        self.assertEqual(detect_input("movie.ja.srt"), "srt")
        self.assertIsNone(detect_input("notes.txt"))
        self.assertEqual(default_prefix(Path("movie.ja.srt")), "movie")
        self.assertEqual(default_prefix(Path("movie.vocals.wav")), "movie")

    def test_vocals_output_path(self) -> None:
        self.assertEqual(str(vocals_output_path("movie.ja.srt")), "movie.vocals.wav")
        self.assertEqual(str(vocals_output_path("movie.srt")), "movie.vocals.wav")
        self.assertTrue(is_vocals_wav(Path("movie.vocals.wav")))

    def test_prepare_audio_command_copies_source_audio_stream(self) -> None:
        cfg = Config()
        cmd = prepare_audio_command("in.mp4", "out.mka", cfg)
        self.assertIn("-map", cmd)
        self.assertIn("0:a:0", cmd)
        self.assertIn("copy", cmd)
        self.assertNotIn("-ar", cmd)
        self.assertNotIn("-ac", cmd)

    def test_prepare_audio_command_does_not_apply_local_audio_filter(self) -> None:
        cfg = Config()
        cmd = prepare_audio_command("in.mp4", "out.wav", cfg)
        self.assertNotIn("-af", cmd)

    def test_prepare_audio_uses_audio_input_directly(self) -> None:
        cfg = Config()
        calls: list[list[str]] = []
        messages: list[str] = []

        result = prepare_audio(
            "input.wav",
            "out",
            cfg,
            run=lambda args: calls.append(args) or SimpleNamespace(returncode=0),
            info=messages.append,
            ok=messages.append,
        )

        self.assertEqual(result, "input.wav")
        self.assertEqual(calls, [])

    def test_prepare_audio_extracts_source_stream_from_video(self) -> None:
        cfg = Config()
        calls: list[list[str]] = []

        result = prepare_audio(
            "input.mp4",
            "out/movie",
            cfg,
            run=lambda args: calls.append(args) or SimpleNamespace(returncode=0),
            info=lambda _msg: None,
            ok=lambda _msg: None,
        )

        self.assertEqual(result, "out/movie.mka")
        self.assertEqual(calls[0][-1], "out/movie.mka")
        self.assertIn("copy", calls[0])


if __name__ == "__main__":
    unittest.main()
