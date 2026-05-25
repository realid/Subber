#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from rich.console import Console
except ImportError:
    Console = None


TIMING_RE = re.compile(
    r"^\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*"
    r"(\d{2}):(\d{2}):(\d{2}),(\d{3})"
)
WHISPER_PROGRESS_RE = re.compile(r"whisper_print_progress_callback:\s+progress\s*=\s*(\d+)%")
SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")
TEXT_NORMALIZE_RE = re.compile(r"[\s\u3000、。,.!?！？…♪「」『』（）()\[\]【】\"'“”‘’]+")
USE_RICH = Console is not None and sys.stderr.isatty()
RUNAWAY_MIN_TEXT_CHARS = 8
RUNAWAY_MIN_REPEATS = 5
RUNAWAY_MIN_SPAN_MS = 60_000
RUNAWAY_KEEP_REPEATS = 2


def ui_width(default: int = 110) -> int:
    max_width = default
    raw = os.getenv("SUBBER_UI_MAX_WIDTH")
    if raw:
        try:
            max_width = max(40, int(raw))
        except ValueError:
            max_width = default
    columns = shutil.get_terminal_size((max_width, 24)).columns
    return max(40, min(columns, max_width))


console = Console(stderr=True, width=ui_width()) if Console is not None else None


def log_event(event: str, **fields: Any) -> None:
    payload = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "level": fields.pop("level", "info"),
        "component": "transcribe_srt",
        "event": event,
    }
    payload.update(fields)
    print(json.dumps(payload, ensure_ascii=False, default=str), flush=True)


@dataclass
class Subtitle:
    start_ms: int
    end_ms: int
    text: str


@dataclass
class Segment:
    index: int
    start_s: float
    end_s: float
    extract_start_s: float
    extract_end_s: float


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


def bool_arg(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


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


def find_whisper_srt(output_path: Path, output_base: Path) -> Path | None:
    candidates: list[Path] = []
    for candidate in [
        Path(f"{output_base}.srt"),
        output_path,
        Path(f"{output_path}.srt"),
    ]:
        if candidate not in candidates:
            candidates.append(candidate)
    parent = output_path.parent
    patterns = [
        f"{output_base.name}*.srt",
        f"{output_path.name}*.srt",
        "*.srt",
    ]
    for pattern in patterns:
        for candidate in sorted(parent.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True):
            if candidate not in candidates:
                candidates.append(candidate)

    existing = [candidate for candidate in candidates if candidate.exists() and candidate.stat().st_size > 0]
    for candidate in existing:
        text = candidate.read_text(encoding="utf-8-sig", errors="replace")
        if "-->" in text:
            return candidate
    return existing[0] if existing else None


def normalized_subtitle_text(text: str) -> str:
    return TEXT_NORMALIZE_RE.sub("", text).strip()


def duplicate_window_for_text(text: str, base_window_ms: int) -> int:
    length = len(normalized_subtitle_text(text))
    if length <= 3:
        return min(base_window_ms, 800)
    if length < 10:
        return min(base_window_ms, 1500)
    return base_window_ms


def filter_runaway_repeats(subs: list[Subtitle]) -> list[Subtitle]:
    stats: dict[str, list[int]] = {}
    for sub in subs:
        normalized = normalized_subtitle_text(sub.text)
        if len(normalized) < RUNAWAY_MIN_TEXT_CHARS:
            continue
        item = stats.setdefault(normalized, [0, sub.start_ms, sub.start_ms])
        item[0] += 1
        item[2] = sub.start_ms

    runaway = {
        text
        for text, (count, first_ms, last_ms) in stats.items()
        if count >= RUNAWAY_MIN_REPEATS and last_ms - first_ms >= RUNAWAY_MIN_SPAN_MS
    }
    if not runaway:
        return subs

    kept_counts: dict[str, int] = {}
    filtered: list[Subtitle] = []
    for sub in subs:
        normalized = normalized_subtitle_text(sub.text)
        if normalized in runaway:
            kept = kept_counts.get(normalized, 0)
            kept_counts[normalized] = kept + 1
            if kept >= RUNAWAY_KEEP_REPEATS:
                continue
        filtered.append(sub)
    return filtered


def filter_subtitles(subs: list[Subtitle], max_seconds: int, duplicate_window_ms: int) -> list[Subtitle]:
    if not subs:
        return subs

    max_duration_ms = max(1, max_seconds) * 1000
    merged = []
    for sub in subs:
        if sub.end_ms <= sub.start_ms:
            continue
        end_ms = min(sub.end_ms, sub.start_ms + max_duration_ms)
        merged.append(Subtitle(start_ms=sub.start_ms, end_ms=end_ms, text=sub.text))

    if not merged:
        return merged

    filtered = [merged[0]]
    for sub in merged[1:]:
        last = filtered[-1]
        duplicate_gap_ms = sub.start_ms - last.end_ms
        normalized_text = normalized_subtitle_text(sub.text)
        last_normalized_text = normalized_subtitle_text(last.text)
        text_window_ms = duplicate_window_for_text(sub.text, duplicate_window_ms)
        if normalized_text and duplicate_gap_ms <= text_window_ms and normalized_text == last_normalized_text:
            if sub.end_ms - last.start_ms <= max_duration_ms:
                filtered[-1] = Subtitle(start_ms=last.start_ms, end_ms=sub.end_ms, text=sub.text)
        else:
            filtered.append(sub)

    return filter_runaway_repeats(filtered)


def detect_silence_ranges(wav_path: str, noise_db: float, min_silence_ms: int) -> list[tuple[float, float]]:
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i", wav_path,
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
        log_event("silence_detect_failed", level="warning", exit_code=result.returncode)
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
    log_event("silence_detected", count=len(ranges), noise_db=noise_db, min_silence_ms=min_silence_ms)
    return ranges


def choose_cut(target_s: float, silences: list[tuple[float, float]], search_window_s: int) -> float:
    best: tuple[float, float] | None = None
    for start, end in silences:
        midpoint = (start + end) / 2
        distance = abs(midpoint - target_s)
        if distance <= search_window_s and (best is None or distance < best[0]):
            best = (distance, midpoint)
    return best[1] if best else target_s


def build_segments(duration_s: float, args: argparse.Namespace) -> list[Segment]:
    segment_s = max(60, int(args.segment_seconds))
    overlap_s = max(0, int(args.segment_overlap_seconds))
    if duration_s <= segment_s:
        return [Segment(0, 0.0, duration_s, 0.0, duration_s)]

    silences = detect_silence_ranges(
        args.input_wav,
        float(args.segment_silence_threshold_db),
        int(args.segment_min_silence_ms),
    )
    cuts = [0.0]
    target = float(segment_s)
    while target < duration_s:
        cut = choose_cut(target, silences, int(args.segment_search_window_seconds))
        if cut <= cuts[-1] + 60:
            cut = target
        cut = min(max(cut, cuts[-1] + 60), duration_s)
        cuts.append(cut)
        target = cut + segment_s
    cuts.append(duration_s)

    segments: list[Segment] = []
    for idx in range(len(cuts) - 1):
        start = cuts[idx]
        end = cuts[idx + 1]
        segments.append(
            Segment(
                index=idx,
                start_s=start,
                end_s=end,
                extract_start_s=max(0.0, start - (overlap_s if idx > 0 else 0)),
                extract_end_s=min(duration_s, end + (overlap_s if idx < len(cuts) - 2 else 0)),
            )
        )
    log_event(
        "segments_built",
        count=len(segments),
        duration_seconds=round(duration_s, 3),
        segment_seconds=segment_s,
        overlap_seconds=overlap_s,
        cuts=[round(cut, 3) for cut in cuts],
    )
    return segments


def extract_segment(wav_path: str, segment: Segment, output_path: Path) -> None:
    duration = max(0.1, segment.extract_end_s - segment.extract_start_s)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-y",
            "-ss", f"{segment.extract_start_s:.3f}",
            "-i", wav_path,
            "-t", f"{duration:.3f}",
            "-ar", "16000",
            "-ac", "1",
            "-c:a", "pcm_s16le",
            str(output_path),
        ],
        check=True,
    )


def offset_subtitles(subs: list[Subtitle], offset_s: float) -> list[Subtitle]:
    offset_ms = int(round(offset_s * 1000))
    return [
        Subtitle(start_ms=sub.start_ms + offset_ms, end_ms=sub.end_ms + offset_ms, text=sub.text)
        for sub in subs
    ]


def run_whisper(wav_path: str, output_srt: str, args: argparse.Namespace) -> None:
    started = time.monotonic()
    output_path = Path(output_srt)
    whisper_output_base = output_path.with_suffix("")
    whisper_output_srt = Path(f"{whisper_output_base}.srt")

    def build_cmd(input_file: str, output_base: Path, *, use_vad: bool) -> list[str]:
        cmd = [
            args.whisper_cli,
            "-m", args.model,
            "-f", input_file,
            "-l", args.language,
            "-of", str(output_base),
            "-osrt",
            "--print-progress",
        ]
        if use_vad:
            cmd += [
                "--vad",
                "-vm", args.vad_model,
                "--vad-threshold", args.vad_threshold,
                "--vad-min-silence-duration-ms", args.vad_min_silence_ms,
                "--vad-speech-pad-ms", args.vad_speech_pad_ms,
            ]
        if args.whisper_extra_args:
            cmd += args.whisper_extra_args.split()
        return cmd

    model_path = Path(args.model)
    if model_path.exists() and model_path.stat().st_size < 1024 * 1024:
        info = capture(["hf", "download", "ggerganov/whisper.cpp", args.model, "--quiet"])
        args.model = info.strip()

    def run_cmd(
        cmd: list[str],
        *,
        use_vad: bool,
        progress_base: float = 0.0,
        progress_span: float = 100.0,
    ) -> list[str]:
        log_event(
            "whisper_start",
            input=wav_path,
            output=output_srt,
            whisper_output_srt=str(Path(f"{cmd[cmd.index('-of') + 1]}.srt")),
            model=args.model,
            vad_model=args.vad_model,
            language=args.language,
            use_vad=use_vad,
            vad_threshold=args.vad_threshold,
            vad_min_silence_ms=args.vad_min_silence_ms,
            vad_speech_pad_ms=args.vad_speech_pad_ms,
            whisper_extra_args=args.whisper_extra_args,
            command=cmd,
        )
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
                    overall_pct = int(max(0, min(100, progress_base + pct * progress_span / 100)))
                    print(f"KOTOBA_PROGRESS stage=transcribing percent={overall_pct}", flush=True)

        process.wait()
        log_event(
            "whisper_exit",
            exit_code=process.returncode,
            elapsed_seconds=round(time.monotonic() - started, 3),
            stdout_lines=len(raw_lines),
            use_vad=use_vad,
        )
        if process.returncode != 0:
            log_event("whisper_failed", level="error", exit_code=process.returncode, use_vad=use_vad)
            raise RuntimeError(f"whisper-cli exited with code {process.returncode}")
        return raw_lines

    def collect_subs(output_base: Path, raw_lines: list[str], *, use_vad: bool) -> list[Subtitle]:
        expected_srt = Path(f"{output_base}.srt")
        discovered_srt = find_whisper_srt(output_path, output_base)
        raw = discovered_srt.read_text(encoding="utf-8-sig", errors="replace") if discovered_srt else ""
        raw_source = "file" if raw.strip() else "stdout"
        if not raw.strip():
            raw = "".join(raw_lines)
        parsed = parse_srt_timings(raw)
        filtered = filter_subtitles(parsed, args.max_subtitle_seconds, args.duplicate_window_ms)
        log_event(
            "srt_parsed",
            source=raw_source,
            whisper_output_srt=str(expected_srt),
            discovered_srt=str(discovered_srt) if discovered_srt else None,
            whisper_output_exists=expected_srt.exists(),
            whisper_output_size_bytes=expected_srt.stat().st_size if expected_srt.exists() else None,
            raw_bytes=len(raw.encode("utf-8", errors="replace")),
            stdout_tail="".join(raw_lines[-20:])[-4000:],
            parsed_count=len(parsed),
            filtered_count=len(filtered),
            max_subtitle_seconds=args.max_subtitle_seconds,
            duplicate_window_ms=args.duplicate_window_ms,
            use_vad=use_vad,
        )
        return filtered

    if bool_arg(args.segment_enable):
        duration_s = ffprobe_duration(wav_path)
        segments = build_segments(duration_s, args)
        all_subs: list[Subtitle] = []
        segment_dir = output_path.with_name(f"{output_path.stem}.segments")
        segment_dir.mkdir(parents=True, exist_ok=True)
        for segment in segments:
            segment_wav = segment_dir / f"segment_{segment.index:03d}.wav"
            segment_base = segment_dir / f"segment_{segment.index:03d}"
            log_event(
                "segment_start",
                index=segment.index + 1,
                total=len(segments),
                start_seconds=round(segment.start_s, 3),
                end_seconds=round(segment.end_s, 3),
                extract_start_seconds=round(segment.extract_start_s, 3),
                extract_end_seconds=round(segment.extract_end_s, 3),
            )
            if args.progress_events:
                overall = int(segment.index * 100 / max(1, len(segments)))
                print(
                    "KOTOBA_PROGRESS "
                    f"stage=transcribing percent={overall} "
                    f"segment_index={segment.index + 1} segment_total={len(segments)} "
                    f"segment_start_seconds={segment.start_s:.3f} "
                    f"segment_end_seconds={segment.end_s:.3f}",
                    flush=True,
                )
            extract_segment(wav_path, segment, segment_wav)
            progress_base = segment.index * 100 / max(1, len(segments))
            progress_span = 100 / max(1, len(segments))
            raw_lines = run_cmd(
                build_cmd(str(segment_wav), segment_base, use_vad=True),
                use_vad=True,
                progress_base=progress_base,
                progress_span=progress_span,
            )
            segment_subs = collect_subs(segment_base, raw_lines, use_vad=True)
            all_subs.extend(offset_subtitles(segment_subs, segment.extract_start_s))
            log_event(
                "segment_complete",
                index=segment.index + 1,
                total=len(segments),
                count=len(segment_subs),
            )
        subs = filter_subtitles(sorted(all_subs, key=lambda sub: (sub.start_ms, sub.end_ms)), args.max_subtitle_seconds, args.duplicate_window_ms)
        if args.progress_events:
            print("KOTOBA_PROGRESS stage=transcribing percent=100", flush=True)
    else:
        raw_lines = run_cmd(build_cmd(wav_path, whisper_output_base, use_vad=True), use_vad=True)
        subs = collect_subs(whisper_output_base, raw_lines, use_vad=True)

    with output_path.open("w", encoding="utf-8") as f:
        for i, sub in enumerate(subs, 1):
            f.write(f"{i}\n")
            f.write(f"{ms_to_srt_time(sub.start_ms)} --> {ms_to_srt_time(sub.end_ms)}\n")
            f.write(f"{sub.text}\n\n")

    log_event(
        "srt_written",
        output=output_srt,
        count=len(subs),
        size_bytes=output_path.stat().st_size,
        elapsed_seconds=round(time.monotonic() - started, 3),
    )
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
    parser.add_argument("--duplicate-window-ms", type=int, default=1500)
    parser.add_argument("--max-subtitle-seconds", type=int, default=7)
    parser.add_argument("--segment-enable", default="0")
    parser.add_argument("--segment-seconds", type=int, default=1800)
    parser.add_argument("--segment-search-window-seconds", type=int, default=60)
    parser.add_argument("--segment-min-silence-ms", type=int, default=700)
    parser.add_argument("--segment-silence-threshold-db", type=float, default=-40.0)
    parser.add_argument("--segment-overlap-seconds", type=int, default=20)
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
