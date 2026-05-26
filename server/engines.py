"""Demucs voice separation and faster-whisper transcription engines for Subber."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torchaudio
import torchaudio.functional as torchaudio_F  # noqa: N812
import tqdm
from demucs import apply as demucs_apply, pretrained as demucs_pretrained
from faster_whisper import WhisperModel

from .audio import (
    FFMPEG,
    bool_value,
    cleanup_failed_job,
    probe_audio_metadata,
    run_process,
    srt_has_captions,
    validate_audio,
)
from .jobs import (
    JobManager,
    append_job_log,
    cached_model,
    current_mgr,
    log_event,
    set_job_progress,
    _thread_mgr,
)
from .segmentation import AudioSegment, build_segments, detect_silence_ranges


# ── query helpers (shared with main module) ──

def _query_value(query: dict[str, list[str]], name: str, default: str) -> str:
    values = query.get(name)
    return values[0] if values else default


# ── SRT formatting utilities ──

_TEXT_NORMALIZE_RE = re.compile(r"[\s　、。,.!?！？…♪「」『』（）()\[\]【】\"'""''']+")
_RUNAWAY_MIN_TEXT_CHARS = 8
_RUNAWAY_MIN_REPEATS = 5
_RUNAWAY_MIN_SPAN_MS = 60_000
_RUNAWAY_KEEP_REPEATS = 2


@dataclass
class _Subtitle:
    start_ms: int
    end_ms: int
    text: str


def _ms_to_srt_time(ms: int) -> str:
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _normalized_text(text: str) -> str:
    return _TEXT_NORMALIZE_RE.sub("", text).strip()


def _duplicate_window_for_text(text: str, base_ms: int) -> int:
    length = len(_normalized_text(text))
    if length <= 3:
        return min(base_ms, 800)
    if length < 10:
        return min(base_ms, 1500)
    return base_ms


def _filter_runaway_repeats(subs: list[_Subtitle]) -> list[_Subtitle]:
    stats: dict[str, list[int]] = {}
    for sub in subs:
        n = _normalized_text(sub.text)
        if len(n) < _RUNAWAY_MIN_TEXT_CHARS:
            continue
        item = stats.setdefault(n, [0, sub.start_ms, sub.start_ms])
        item[0] += 1
        item[2] = sub.start_ms
    runaway = {
        text
        for text, (count, first_ms, last_ms) in stats.items()
        if count >= _RUNAWAY_MIN_REPEATS and last_ms - first_ms >= _RUNAWAY_MIN_SPAN_MS
    }
    if not runaway:
        return subs
    kept: dict[str, int] = {}
    filtered: list[_Subtitle] = []
    for sub in subs:
        n = _normalized_text(sub.text)
        if n in runaway:
            k = kept.get(n, 0)
            kept[n] = k + 1
            if k >= _RUNAWAY_KEEP_REPEATS:
                continue
        filtered.append(sub)
    return filtered


def _filter_duplicates(subs: list[_Subtitle], max_seconds: int, duplicate_window_ms: int) -> list[_Subtitle]:
    if not subs:
        return subs
    max_duration_ms = max(1, max_seconds) * 1000
    merged: list[_Subtitle] = []
    for sub in subs:
        if sub.end_ms <= sub.start_ms:
            continue
        end_ms = min(sub.end_ms, sub.start_ms + max_duration_ms)
        merged.append(_Subtitle(start_ms=sub.start_ms, end_ms=end_ms, text=sub.text))
    if not merged:
        return merged
    filtered = [merged[0]]
    for sub in merged[1:]:
        last = filtered[-1]
        gap_ms = sub.start_ms - last.end_ms
        text_win = _duplicate_window_for_text(sub.text, duplicate_window_ms)
        if _normalized_text(sub.text) and gap_ms <= text_win and _normalized_text(sub.text) == _normalized_text(last.text):
            if sub.end_ms - last.start_ms <= max_duration_ms:
                filtered[-1] = _Subtitle(start_ms=last.start_ms, end_ms=sub.end_ms, text=sub.text)
        else:
            filtered.append(sub)
    return _filter_runaway_repeats(filtered)


def _write_srt(subs: list[_Subtitle], path: Path) -> None:
    lines: list[str] = []
    for i, sub in enumerate(subs, 1):
        lines.append(str(i))
        lines.append(f"{_ms_to_srt_time(sub.start_ms)} --> {_ms_to_srt_time(sub.end_ms)}")
        lines.append(sub.text)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# ── Demucs engine ──

def get_demucs_model(model_name: str):
    def _load_demucs(name: str):
        m = demucs_pretrained.get_model(name)
        m.to("cuda")
        m.eval()
        return m

    return cached_model(f"demucs:{model_name}", lambda: _load_demucs(model_name))


def preload_demucs_model(model_name: str) -> None:
    get_demucs_model(model_name)


def separate_vocals(job_id: str, input_path: Path, job_dir: Path, query: dict[str, list[str]]) -> Path:
    mgr = current_mgr()
    input_meta = validate_audio(job_id, "input", input_path)
    if not bool_value(_query_value(query, "demucs_enable", "1")):
        if input_path.suffix.lower() != ".wav":
            normalized_input = job_dir / "input.16k.wav"
            log_event(logging.INFO, "input_normalize_start", job_id=job_id, input=str(input_path), output=str(normalized_input))
            set_job_progress(job_id, "normalizing")
            code = run_process(
                job_id,
                [
                    FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(input_path),
                    "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                    str(normalized_input),
                ],
                "normalizing",
            )
            if code != 0:
                log_event(logging.ERROR, "input_normalize_failed", job_id=job_id, exit_code=code)
                raise RuntimeError(f"ffmpeg input normalize exited with code {code}")
            validate_audio(
                job_id, "normalized_input", normalized_input,
                reference_duration=float(input_meta["duration_seconds"]),
                require_signal=True,
            )
            return normalized_input
        log_event(logging.INFO, "demucs_skip_fast_path", job_id=job_id, input=str(input_path),
                  duration_seconds=input_meta["duration_seconds"], sample_rate=input_meta["sample_rate"],
                  channels=input_meta["channels"], size_bytes=input_path.stat().st_size)
        with mgr.lock:
            job = mgr.jobs.get(job_id)
            if job:
                job["audio"] = ""
                job["audio_ready"] = False
        return input_path

    model_name = _query_value(query, "demucs_model", "htdemucs_ft")
    shifts = int(_query_value(query, "demucs_shifts", "1"))
    overlap = float(_query_value(query, "demucs_overlap", "0.25"))

    model = get_demucs_model(model_name)

    demucs_input = job_dir / "demucs.input.wav"
    log_event(logging.INFO, "demucs_input_decode_start", job_id=job_id, input=str(input_path), output=str(demucs_input),
              sample_rate=model.samplerate, channels=model.audio_channels)
    set_job_progress(job_id, "normalizing")
    code = run_process(
        job_id,
        [
            FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(input_path),
            "-ar", str(model.samplerate), "-ac", str(model.audio_channels),
            "-c:a", "pcm_s16le",
            str(demucs_input),
        ],
        "normalizing",
    )
    if code != 0:
        log_event(logging.ERROR, "demucs_input_decode_failed", job_id=job_id, exit_code=code)
        raise RuntimeError(f"ffmpeg demucs input decode exited with code {code}")
    demucs_input_meta = validate_audio(
        job_id, "demucs_input", demucs_input,
        reference_duration=float(input_meta["duration_seconds"]),
        require_signal=True,
    )
    log_event(logging.INFO, "demucs_input_decode_complete", job_id=job_id, output=str(demucs_input),
              duration_seconds=demucs_input_meta["duration_seconds"],
              sample_rate=demucs_input_meta["sample_rate"], channels=demucs_input_meta["channels"],
              size_bytes=demucs_input.stat().st_size)

    log_event(logging.INFO, "demucs_start", job_id=job_id, model=model_name,
              shifts=str(shifts), overlap=str(overlap), input=str(demucs_input))

    set_job_progress(job_id, "loading", 0)
    wav, sr = torchaudio.load(str(demucs_input))
    if sr != model.samplerate:
        wav = torchaudio_F.resample(wav, sr, model.samplerate)
    if wav.shape[0] < model.audio_channels:
        wav = wav.repeat(model.audio_channels, 1)[:model.audio_channels]
    elif wav.shape[0] > model.audio_channels:
        wav = wav[:model.audio_channels]

    # Tensor-level signal check (replaces ffprobe validate on intermediate file)
    duration_s = wav.shape[1] / model.samplerate
    ref_duration = float(input_meta["duration_seconds"])
    if ref_duration > 0 and duration_s / ref_duration < 0.95:
        log_event(logging.ERROR, "audio_duration_mismatch", job_id=job_id,
                  expected=round(ref_duration, 2), got=round(duration_s, 2))
        raise RuntimeError(f"audio duration mismatch: {duration_s:.2f}s vs {ref_duration:.2f}s")
    rms = wav.pow(2).mean().sqrt().item()
    peak = wav.abs().max().item()
    if rms < 1e-5 and peak < 0.001:
        log_event(logging.ERROR, "audio_silent", job_id=job_id, rms=rms, peak=peak)
        raise RuntimeError(f"audio appears to be silent: rms={rms:.6f} peak={peak:.6f}")
    log_event(logging.INFO, "audio_loaded", job_id=job_id, duration=round(duration_s, 2),
              sample_rate=model.samplerate, channels=wav.shape[0], rms=round(rms, 6), peak=round(peak, 6))

    ref = wav.mean(0)
    wav = wav - ref.mean()
    wav = wav / ref.std()

    _orig_tqdm = tqdm.tqdm
    _job_id_cell = job_id
    _model_total = len(model.models) if isinstance(model, demucs_apply.BagOfModels) else 1
    _model_index = 0

    class _ProgressTqdm(_orig_tqdm):
        def update(self, n: int = 1) -> None:
            super().update(n)
            if self.total and self.total > 0:
                base = _model_index * 100 / _model_total
                span = 100 / _model_total
                pct = int(base + (self.last_print_n / self.total) * span)
                set_job_progress(_job_id_cell, "separating", min(pct, 99))

    tqdm.tqdm = _ProgressTqdm

    try:
        if isinstance(model, demucs_apply.BagOfModels):
            estimates = 0.0
            for i, (sub_model, weights) in enumerate(zip(model.models, model.weights)):
                _model_index = i
                out = demucs_apply.apply_model(sub_model, wav[None], device="cuda",
                                               shifts=shifts, overlap=overlap, split=True, progress=True)
                for k, w in enumerate(weights):
                    out[:, k, :, :] *= w
                estimates = estimates + out
            set_job_progress(job_id, "separating", 100)
        else:
            estimates = demucs_apply.apply_model(model, wav[None], device="cuda",
                                                 shifts=shifts, overlap=overlap, split=True, progress=True)
        sources = estimates[0]
    finally:
        tqdm.tqdm = _orig_tqdm

    sources *= ref.std()
    sources += ref.mean()

    vocals_idx = model.sources.index("vocals")
    vocals = sources[vocals_idx]

    set_job_progress(job_id, "normalizing")
    vocals_mono = vocals.mean(0)
    vocals_16k = torchaudio_F.resample(vocals_mono[None], model.samplerate, 16000)[0]
    normalized = job_dir / "vocals.16k.wav"
    torchaudio.save(str(normalized), vocals_16k[None], 16000, bits_per_sample=16)

    log_event(logging.INFO, "demucs_complete", job_id=job_id, size_bytes=normalized.stat().st_size)

    if not normalized.exists():
        log_event(logging.ERROR, "normalize_output_missing", job_id=job_id, output=str(normalized))
        raise RuntimeError(f"normalized vocals not found: {normalized}")
    normalized_meta = validate_audio(job_id, "normalized_vocals", normalized,
                                     reference_duration=float(input_meta["duration_seconds"]), require_signal=True)
    log_event(logging.INFO, "normalize_complete", job_id=job_id, output=str(normalized),
              size_bytes=normalized.stat().st_size, duration_seconds=normalized_meta["duration_seconds"],
              mean_volume_db=normalized_meta.get("mean_volume_db"), max_volume_db=normalized_meta.get("max_volume_db"))
    with mgr.lock:
        job = mgr.jobs.get(job_id)
        if job:
            job["audio"] = str(normalized)
            job["audio_ready"] = True
    return normalized


# ── Whisper engine ──

def resolve_whisper_model(name: str) -> str:
    model_dir = os.getenv("WHISPER_MODEL_DIR", r"D:\ai\models")
    local_path = Path(model_dir) / f"faster-whisper-{name}"
    return str(local_path) if local_path.is_dir() else name


def get_whisper_model(model_name: str):
    whisper_model = resolve_whisper_model(model_name)

    def _load_whisper(path_or_name: str):
        return WhisperModel(path_or_name, device="cuda", compute_type="float16")

    return cached_model(f"whisper:{whisper_model}", lambda: _load_whisper(whisper_model))


def preload_whisper_model(model_name: str) -> None:
    get_whisper_model(model_name)


def _set_transcribe_segment(
    job_id: str,
    *,
    segment_index: int,
    segment_total: int,
    segment_start_s: float | None,
    segment_end_s: float | None,
    segment_completed: int | None = None,
) -> None:
    mgr = current_mgr()
    with mgr.lock:
        job = mgr.jobs.get(job_id)
        if not job:
            return
        job["segment_index"] = segment_index
        job["segment_total"] = segment_total
        job["segment_start_seconds"] = segment_start_s
        job["segment_end_seconds"] = segment_end_s
        if segment_completed is not None:
            job["segment_completed"] = segment_completed


def _extract_segment(input_path: Path, segment: AudioSegment, output_path: Path) -> None:
    duration = max(0.1, segment.extract_end_s - segment.extract_start_s)
    result = subprocess.run(
        [
            FFMPEG,
            "-hide_banner",
            "-loglevel", "error",
            "-y",
            "-ss", f"{segment.extract_start_s:.3f}",
            "-i", str(input_path),
            "-t", f"{duration:.3f}",
            "-ar", "16000",
            "-ac", "1",
            "-c:a", "pcm_s16le",
            str(output_path),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg segment extract failed: {result.stderr.strip()}")


def transcribe_audio(
    job_id: str,
    audio_path: Path,
    output_path: Path,
    query: dict[str, list[str]],
) -> None:
    audio_duration = probe_audio_metadata(audio_path)["duration_seconds"]
    whisper_model_name = _query_value(query, "whisper_model", "large-v3")
    whisper_model = resolve_whisper_model(whisper_model_name)
    language = _query_value(query, "language", "ja")
    max_sub_s = int(_query_value(query, "max_subtitle_seconds", "7"))
    dup_window_ms = int(_query_value(query, "duplicate_window_ms", "1500"))
    segment_enable = bool_value(_query_value(query, "segment_enable", "0"))
    segment_seconds = int(_query_value(query, "segment_seconds", "1800"))
    segment_search_window_seconds = int(_query_value(query, "segment_search_window_seconds", "60"))
    segment_min_silence_ms = int(_query_value(query, "segment_min_silence_ms", "700"))
    segment_silence_threshold_db = float(_query_value(query, "segment_silence_threshold_db", "-40"))
    segment_overlap_seconds = int(_query_value(query, "segment_overlap_seconds", "20"))

    log_event(logging.INFO, "whisper_load_start", job_id=job_id, model=whisper_model,
              language=language, audio_duration=round(audio_duration, 1))
    set_job_progress(job_id, "loading", 0)

    model = get_whisper_model(whisper_model_name)

    vad_parameters = {
        "threshold": float(_query_value(query, "vad_threshold", "0.25")),
        "min_silence_duration_ms": int(_query_value(query, "vad_min_silence_ms", "300")),
        "speech_pad_ms": int(_query_value(query, "vad_speech_pad_ms", "600")),
    }

    def transcribe_one(input_file: Path, offset_s: float, progress_base: float, progress_span: float) -> tuple[list[_Subtitle], Any]:
        fw_segments, fw_info = model.transcribe(
            str(input_file), language=language, beam_size=8, best_of=8,
            temperature=[0.0],
            vad_filter=True,
            vad_parameters=vad_parameters,
            word_timestamps=True,
        )
        part_subs: list[_Subtitle] = []
        last_pct = -1
        input_duration = probe_audio_metadata(input_file)["duration_seconds"]
        for seg in fw_segments:
            part_subs.append(_Subtitle(
                start_ms=int((seg.start + offset_s) * 1000),
                end_ms=int((seg.end + offset_s) * 1000),
                text=seg.text.strip(),
            ))
            if input_duration > 0:
                local_pct = min(99, int(seg.end / input_duration * 100))
                pct = min(99, int(progress_base + local_pct * progress_span / 100))
                if pct > last_pct:
                    set_job_progress(job_id, "transcribing", pct)
                    last_pct = pct
        return part_subs, fw_info

    subs: list[_Subtitle] = []
    info: Any | None = None
    if segment_enable:
        silences = detect_silence_ranges(
            audio_path,
            ffmpeg=FFMPEG,
            noise_db=segment_silence_threshold_db,
            min_silence_ms=segment_min_silence_ms,
        )
        audio_segments = build_segments(
            audio_duration,
            silences,
            segment_seconds=segment_seconds,
            search_window_seconds=segment_search_window_seconds,
            overlap_seconds=segment_overlap_seconds,
        )
        log_event(
            logging.INFO,
            "segments_built",
            job_id=job_id,
            count=len(audio_segments),
            duration_seconds=round(audio_duration, 3),
            segment_seconds=segment_seconds,
            overlap_seconds=segment_overlap_seconds,
            cuts=[round(seg.start_s, 3) for seg in audio_segments] + [round(audio_segments[-1].end_s, 3)] if audio_segments else [],
        )
        segment_dir = output_path.with_name(f"{output_path.stem}.segments")
        segment_dir.mkdir(parents=True, exist_ok=True)
        _set_transcribe_segment(job_id, segment_index=0, segment_total=len(audio_segments),
                                segment_start_s=None, segment_end_s=None, segment_completed=0)
        for segment in audio_segments:
            _set_transcribe_segment(
                job_id,
                segment_index=segment.index + 1,
                segment_total=len(audio_segments),
                segment_start_s=segment.start_s,
                segment_end_s=segment.end_s,
            )
            log_event(
                logging.INFO,
                "segment_start",
                job_id=job_id,
                index=segment.index + 1,
                total=len(audio_segments),
                start_seconds=round(segment.start_s, 3),
                end_seconds=round(segment.end_s, 3),
                extract_start_seconds=round(segment.extract_start_s, 3),
                extract_end_seconds=round(segment.extract_end_s, 3),
            )
            segment_wav = segment_dir / f"segment_{segment.index:03d}.wav"
            _extract_segment(audio_path, segment, segment_wav)
            progress_base = segment.index * 100 / max(1, len(audio_segments))
            progress_span = 100 / max(1, len(audio_segments))
            part_subs, info = transcribe_one(segment_wav, segment.extract_start_s, progress_base, progress_span)
            subs.extend(part_subs)
            _set_transcribe_segment(
                job_id,
                segment_index=segment.index + 1,
                segment_total=len(audio_segments),
                segment_start_s=segment.start_s,
                segment_end_s=segment.end_s,
                segment_completed=segment.index + 1,
            )
            log_event(logging.INFO, "segment_complete", job_id=job_id,
                      index=segment.index + 1, total=len(audio_segments), count=len(part_subs))
    else:
        set_job_progress(job_id, "transcribing", 0)
        subs, info = transcribe_one(audio_path, 0.0, 0.0, 100.0)

    detected_language = getattr(info, "language", "")
    language_probability = getattr(info, "language_probability", 0.0)
    log_event(logging.INFO, "whisper_raw_segments", job_id=job_id, count=len(subs),
              detected_language=detected_language, language_probability=round(language_probability, 4))

    subs = _filter_duplicates(sorted(subs, key=lambda sub: (sub.start_ms, sub.end_ms)), max_sub_s, dup_window_ms)

    log_event(logging.INFO, "whisper_filtered", job_id=job_id, count=len(subs))

    _write_srt(subs, output_path)


# ── dedicated job runners ──

def run_demucs_job(job_id: str, input_path: Path, job_dir: Path, query: dict[str, list[str]]) -> None:
    mgr = current_mgr()
    started = time.monotonic()
    log_event(logging.INFO, "job_start", job_id=job_id, input=str(input_path), mode="demucs")
    try:
        vocals_path = separate_vocals(job_id, input_path, job_dir, query)
        with mgr.lock:
            job = mgr.jobs.get(job_id)
            if not job:
                return
            if job["state"] == "cancelled":
                return
            job["state"] = "completed"
            job["stage"] = "completed"
            job["percent"] = 100
        log_event(logging.INFO, "job_complete", job_id=job_id, mode="demucs",
                  audio=str(vocals_path), elapsed_seconds=round(time.monotonic() - started, 3))
    except Exception as exc:
        with mgr.lock:
            job = mgr.jobs.get(job_id)
            if not job or job["state"] == "cancelled":
                return
            job["state"] = "failed"
            job["error"] = str(exc)
        log_event(logging.ERROR, "job_exception", job_id=job_id, error=str(exc))
        cleanup_failed_job(job_id, job_dir)


def run_transcribe_job(job_id: str, input_path: Path, job_dir: Path, query: dict[str, list[str]]) -> None:
    mgr = current_mgr()
    started = time.monotonic()
    output_path = job_dir / "output.ja.srt"
    log_event(logging.INFO, "job_start", job_id=job_id, input=str(input_path), output=str(output_path), mode="transcribe")
    try:
        validate_audio(job_id, "transcribe_input", input_path, require_signal=True)
        transcribe_audio(job_id, input_path, output_path, query)
        with mgr.lock:
            job = mgr.jobs.get(job_id)
            if not job:
                return
            if job["state"] == "cancelled":
                return
            if srt_has_captions(output_path):
                job["state"] = "completed"
                job["stage"] = "completed"
                job["percent"] = 100
                log_event(logging.INFO, "job_complete", job_id=job_id, output=str(output_path),
                          size_bytes=output_path.stat().st_size, elapsed_seconds=round(time.monotonic() - started, 3))
            else:
                job["state"] = "failed"
                job["error"] = "transcription produced no valid SRT captions"
                log_event(logging.ERROR, "job_failed", job_id=job_id, error=job["error"])
                cleanup_failed_job(job_id, job_dir)
    except Exception as exc:
        with mgr.lock:
            job = mgr.jobs.get(job_id)
            if not job or job["state"] == "cancelled":
                return
            job["state"] = "failed"
            job["error"] = str(exc)
        log_event(logging.ERROR, "job_exception", job_id=job_id, error=str(exc))
        cleanup_failed_job(job_id, job_dir)


def run_pipeline_job(job_id: str, input_path: Path, job_dir: Path, query: dict[str, list[str]]) -> None:
    mgr = current_mgr()
    started = time.monotonic()
    output_path = job_dir / "output.ja.srt"
    log_event(logging.INFO, "job_start", job_id=job_id, input=str(input_path), output=str(output_path), mode="pipeline")
    try:
        transcribe_input = separate_vocals(job_id, input_path, job_dir, query)
        if transcribe_input == input_path:
            validate_audio(job_id, "transcribe_input", transcribe_input, require_signal=True)
        transcribe_audio(job_id, transcribe_input, output_path, query)
        with mgr.lock:
            job = mgr.jobs.get(job_id)
            if not job:
                return
            if job["state"] == "cancelled":
                return
            if srt_has_captions(output_path):
                job["state"] = "completed"
                job["stage"] = "completed"
                job["percent"] = 100
                log_event(logging.INFO, "job_complete", job_id=job_id, output=str(output_path),
                          size_bytes=output_path.stat().st_size, elapsed_seconds=round(time.monotonic() - started, 3))
            else:
                job["state"] = "failed"
                job["error"] = "transcription produced no valid SRT captions"
                log_event(logging.ERROR, "job_failed", job_id=job_id, error=job["error"])
                cleanup_failed_job(job_id, job_dir)
    except Exception as exc:
        with mgr.lock:
            job = mgr.jobs.get(job_id)
            if not job or job["state"] == "cancelled":
                return
            job["state"] = "failed"
            job["error"] = str(exc)
        log_event(logging.ERROR, "job_exception", job_id=job_id, error=str(exc))
        cleanup_failed_job(job_id, job_dir)
