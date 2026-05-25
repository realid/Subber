#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    from rich.console import Console
    from rich.progress import (
        BarColumn,
        Progress,
        SpinnerColumn,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
    )
except ImportError:
    Console = None
    Progress = None


TIMING_RE = re.compile(
    r"^\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*"
    r"(\d{2}):(\d{2}):(\d{2}),(\d{3})"
)
WHISPER_PROGRESS_RE = re.compile(r"whisper_print_progress_callback:\s+progress\s*=\s*(\d+)%")
USE_RICH = Console is not None and Progress is not None and sys.stderr.isatty()
console = Console(stderr=True) if Console is not None else None


@dataclass
class Subtitle:
    start_ms: int
    end_ms: int
    text: str


def capture(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, text=True).strip()


def print_status(message: str, *, style: str | None = None) -> None:
    if USE_RICH and console is not None:
        console.print(message, style=style)
    else:
        print(message, flush=True)


def ffprobe_duration(path: str) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True,
    )
    return float(result.stdout.strip())


def ms_to_srt_time(ms: int) -> str:
    hours, remainder = divmod(ms, 3600000)
    minutes, remainder = divmod(remainder, 60000)
    seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def parse_srt_timings(raw: str) -> list[Subtitle]:
    subtitles = []
    blocks = raw.strip().split("\n\n")
    for block in blocks:
        lines = block.strip().splitlines()
        if len(lines) >= 3:
            match = TIMING_RE.match(lines[1])
            if match:
                start_ms = (int(match.group(1)) * 3600 + int(match.group(2)) * 60 + int(match.group(3))) * 1000 + int(match.group(4))
                end_ms = (int(match.group(5)) * 3600 + int(match.group(6)) * 60 + int(match.group(7))) * 1000 + int(match.group(8))
                text = "\n".join(lines[2:])
                subtitles.append(Subtitle(start_ms=start_ms, end_ms=end_ms, text=text))
    return subtitles


def filter_subtitles(subs: list[Subtitle], max_seconds: int, duplicate_window_ms: int) -> list[Subtitle]:
    if not subs:
        return subs

    merged = []
    for sub in subs:
        duration_s = (sub.end_ms - sub.start_ms) / 1000
        if duration_s > max_seconds:
            mid_ms = (sub.start_ms + sub.end_ms) // 2
            first = Subtitle(start_ms=sub.start_ms, end_ms=mid_ms, text=sub.text)
            second = Subtitle(start_ms=mid_ms, end_ms=sub.end_ms, text=sub.text)
            merged.append(first)
            merged.append(second)
        else:
            merged.append(sub)

    if not merged:
        return merged

    filtered = [merged[0]]
    for sub in merged[1:]:
        last = filtered[-1]
        if sub.start_ms - last.start_ms < duplicate_window_ms and sub.text.strip() == last.text.strip():
            filtered[-1] = Subtitle(start_ms=last.start_ms, end_ms=sub.end_ms, text=sub.text)
        else:
            filtered.append(sub)

    return filtered


def run_whisper(wav_path: str, output_srt: str, args: argparse.Namespace) -> None:
    cmd = [
        args.whisper_cli,
        "-m", args.model,
        "-f", wav_path,
        "-l", args.language,
        "-osrt",
        "--vad",
        "--vad-thold", args.vad_threshold,
        "--vad-min-silence-ms", args.vad_min_silence_ms,
        "--vad-speech-pad-ms", args.vad_speech_pad_ms,
        "--print-progress",
    ]
    if args.whisper_extra_args:
        cmd += args.whisper_extra_args.split()

    model_path = Path(args.model)
    if model_path.exists() and model_path.stat().st_size < 1024 * 1024:
        info = capture(["hf", "download", "ggerganov/whisper.cpp", args.model, "--quiet"])
        cmd[2] = info.strip()

    if args.progress_events:
        cmd.append("--print-progress")

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    raw_lines = []
    assert process.stdout is not None
    for line in process.stdout:
        raw_lines.append(line)
        if args.progress_events:
            match = WHISPER_PROGRESS_RE.search(line)
            if match:
                pct = int(match.group(1))
                print(f"KOTOBA_PROGRESS stage=transcribing percent={pct}", flush=True)

    process.wait()
    if process.returncode != 0:
        raise RuntimeError(f"whisper-cli exited with code {process.returncode}")

    raw = "".join(raw_lines)
    subs = parse_srt_timings(raw)
    subs = filter_subtitles(subs, args.max_subtitle_seconds, args.duplicate_window_ms)

    with open(output_srt, "w", encoding="utf-8") as f:
        for i, sub in enumerate(subs, 1):
            f.write(f"{i}\n")
            f.write(f"{ms_to_srt_time(sub.start_ms)} --> {ms_to_srt_time(sub.end_ms)}\n")
            f.write(f"{sub.text}\n\n")

    print_status(f"完成: {output_srt} ({len(subs)} 条)", style="green")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_wav")
    parser.add_argument("output_srt")
    parser.add_argument("--whisper-cli", default="whisper-cli")
    parser.add_argument("--model", required=True)
    parser.add_argument("--vad-model", default="")
    parser.add_argument("--language", default="ja")
    parser.add_argument("--vad-threshold", default="0.25")
    parser.add_argument("--vad-min-silence-ms", default="300")
    parser.add_argument("--vad-speech-pad-ms", default="600")
    parser.add_argument("--duplicate-window-ms", default="1500")
    parser.add_argument("--max-subtitle-seconds", default="7")
    parser.add_argument("--whisper-extra-args", default="")
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("--progress-events", action="store_true")
    args = parser.parse_args()

    if args.no_gpu:
        os.environ["GGML_METAL_PATH_RESOURCES"] = ""

    run_whisper(args.input_wav, args.output_srt, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
