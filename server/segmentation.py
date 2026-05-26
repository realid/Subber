"""长音频静音切分工具。"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")


@dataclass(frozen=True)
class AudioSegment:
    index: int
    start_s: float
    end_s: float
    extract_start_s: float
    extract_end_s: float


def detect_silence_ranges(
    wav_path: Path,
    *,
    ffmpeg: str,
    noise_db: float,
    min_silence_ms: int,
) -> list[tuple[float, float]]:
    result = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostats",
            "-i", str(wav_path),
            "-af", f"silencedetect=noise={noise_db}dB:d={max(0.1, min_silence_ms / 1000)}",
            "-f", "null",
            os.devnull,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        return []

    ranges: list[tuple[float, float]] = []
    current_start: float | None = None
    for line in result.stderr.splitlines():
        start_match = SILENCE_START_RE.search(line)
        if start_match:
            current_start = float(start_match.group(1))
            continue
        end_match = SILENCE_END_RE.search(line)
        if end_match and current_start is not None:
            end = float(end_match.group(1))
            if end > current_start:
                ranges.append((current_start, end))
            current_start = None
    return ranges


def choose_cut(target_s: float, silences: list[tuple[float, float]], search_window_s: int) -> float:
    best: tuple[float, float] | None = None
    for start, end in silences:
        midpoint = (start + end) / 2
        distance = abs(midpoint - target_s)
        if distance <= search_window_s and (best is None or distance < best[0]):
            best = (distance, midpoint)
    return best[1] if best else target_s


def build_segments(
    duration_s: float,
    silences: list[tuple[float, float]],
    *,
    segment_seconds: int,
    search_window_seconds: int,
    overlap_seconds: int,
) -> list[AudioSegment]:
    segment_s = max(60, int(segment_seconds))
    overlap_s = max(0, int(overlap_seconds))
    if duration_s <= segment_s:
        return [AudioSegment(0, 0.0, duration_s, 0.0, duration_s)]

    cuts = [0.0]
    target = float(segment_s)
    while target < duration_s:
        cut = choose_cut(target, silences, int(search_window_seconds))
        if cut <= cuts[-1] + 60:
            cut = target
        cut = min(max(cut, cuts[-1] + 60), duration_s)
        cuts.append(cut)
        target = cut + segment_s
    cuts.append(duration_s)

    segments: list[AudioSegment] = []
    for idx in range(len(cuts) - 1):
        start = cuts[idx]
        end = cuts[idx + 1]
        segments.append(
            AudioSegment(
                index=idx,
                start_s=start,
                end_s=end,
                extract_start_s=max(0.0, start - (overlap_s if idx > 0 else 0)),
                extract_end_s=min(duration_s, end + (overlap_s if idx < len(cuts) - 2 else 0)),
            )
        )
    return segments
