import unittest
from pathlib import Path
from types import SimpleNamespace

from subber.audio import (
    default_prefix,
    detect_input,
    is_vocals_wav,
    prepare_audio,
    prepare_audio_command,
    upload_format,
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

    def test_upload_format_auto_tracks_demucs(self) -> None:
        cfg = Config()
        cfg.demucs.enable = True
        cfg.whisper.remote.prefer = True
        cfg.audio.upload_format = "auto"
        self.assertEqual(upload_format(cfg), "flac")

        cfg.demucs.enable = False
        self.assertEqual(upload_format(cfg), "wav")

        cfg.audio.upload_format = "bad-value"
        self.assertEqual(upload_format(cfg), "wav")

    def test_prepare_audio_command_uses_flac_for_flac_output(self) -> None:
        cfg = Config()
        cfg.demucs.enable = True
        cfg.whisper.remote.prefer = True
        cmd = prepare_audio_command("in.mp4", "out.flac", cfg)
        self.assertIn("flac", cmd)
        self.assertIn("48000", cmd)
        self.assertIn("2", cmd)

    def test_prepare_audio_skips_wav_when_demucs_disabled(self) -> None:
        cfg = Config()
        cfg.demucs.enable = False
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

    def test_prepare_audio_builds_flac_upload_for_demucs(self) -> None:
        cfg = Config()
        cfg.demucs.enable = True
        cfg.whisper.remote.prefer = True
        cfg.audio.upload_format = "auto"
        calls: list[list[str]] = []

        result = prepare_audio(
            "input.mp4",
            "out/movie",
            cfg,
            run=lambda args: calls.append(args) or SimpleNamespace(returncode=0),
            info=lambda _msg: None,
            ok=lambda _msg: None,
        )

        self.assertEqual(result, "out/movie.flac")
        self.assertEqual(calls[0][-1], "out/movie.flac")


if __name__ == "__main__":
    unittest.main()
