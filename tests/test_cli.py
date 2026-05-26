import argparse
import unittest
from pathlib import Path

from subber.cli import (
    _apply_cli_overrides,
    _resolve_prefix,
    _task_plan,
    _validate_task_input,
    build_parser,
)
from subber.config import Config


class CliParserTest(unittest.TestCase):
    def test_parser_accepts_subcommands_and_multi_inputs(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["run", "--output-dir", "out", "a.mp4", "b.mp4"])

        self.assertEqual(args.command, "run")
        self.assertEqual(args.output_dir, "out")
        self.assertEqual(args.inputs, ["a.mp4", "b.mp4"])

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
            audio_upload="flac",
            whisper_api="http://10.0.0.6:18082",
            translate_api="http://10.0.0.6:18081/v1/",
            translate_model="model-x",
            translate_api_key_env=None,
            translate_stream="off",
            translate_ctx=65536,
        )

        _apply_cli_overrides(cfg, args)

        self.assertFalse(cfg.demucs.enable)
        self.assertEqual(cfg.audio.upload_format, "flac")
        self.assertEqual(cfg.whisper.remote.host, "10.0.0.6")
        self.assertEqual(cfg.whisper.remote.port, 18082)
        self.assertEqual(cfg.translate.api.base_url, "http://10.0.0.6:18081/v1")
        self.assertEqual(cfg.translate.api.model, "model-x")
        self.assertFalse(cfg.translate.api.stream)
        self.assertEqual(cfg.translate.api.ctx, 65536)


if __name__ == "__main__":
    unittest.main()
