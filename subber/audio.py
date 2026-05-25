from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable

from .config import Config

VIDEO_EXTS = {"mp4", "m4v", "mov", "mkv", "avi", "webm", "ts", "m2ts"}
AUDIO_EXTS = {"wav", "mp3", "m4a", "aac", "flac", "ogg", "opus", "wma"}


def detect_input(path: str) -> str | None:
    ext = Path(path).suffix.lstrip(".").lower()
    if ext in VIDEO_EXTS:
        return "video"
    if ext in AUDIO_EXTS:
        return "audio"
    if ext == "srt":
        return "srt"
    return None


def is_vocals_wav(path: Path) -> bool:
    return path.name.lower().endswith(".vocals.wav")


def default_prefix(path: Path) -> str:
    name = path.name
    lower = name.lower()
    if lower.endswith(".ja.srt"):
        return str(path.with_suffix("").with_suffix(""))
    if lower.endswith(".vocals.wav"):
        return str(path.with_name(name[:-len(".vocals.wav")]))
    return str(path.with_suffix(""))


def vocals_output_path(ja_srt_path: str) -> Path:
    ja_srt = Path(ja_srt_path)
    if ja_srt.name.endswith(".ja.srt"):
        return ja_srt.with_name(f"{ja_srt.name[:-7]}.vocals.wav")
    return ja_srt.with_suffix(".vocals.wav")


def srt_has_captions(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    return "-->" in text


def upload_format(cfg: Config) -> str:
    value = str(cfg.audio.upload_format or "auto").strip().lower()
    if value == "auto":
        return "flac" if (cfg.demucs.enable and cfg.whisper.remote.prefer) else "wav"
    if value in {"flac", "wav"}:
        return value
    return "wav"


def prepare_audio_command(input_path: str, output_path: str, cfg: Config) -> list[str]:
    ffmpeg_args: list[str] = []
    if cfg.audio.filter:
        ffmpeg_args += ["-af", cfg.audio.filter]
    fmt = Path(output_path).suffix.lower()
    if fmt == ".flac":
        codec = ["-ar", "48000", "-ac", "2", "-c:a", "flac"]
    elif cfg.demucs.enable and cfg.whisper.remote.prefer:
        codec = ["-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le"]
    else:
        codec = ["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le"]
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-stats", "-y", "-nostdin",
        "-i", input_path, "-vn", *ffmpeg_args, *codec, output_path,
    ]


def prepare_audio(
    input_path: str,
    prefix: str,
    cfg: Config,
    *,
    run: Callable[[list[str]], subprocess.CompletedProcess],
    info: Callable[[str], None],
    ok: Callable[[str], None],
) -> str:
    lower = Path(input_path).suffix.lower()
    fmt = upload_format(cfg)
    demucs_enabled = cfg.demucs.enable and cfg.whisper.remote.prefer

    if lower == ".wav" and not demucs_enabled:
        ok(f"直接使用输入 WAV: {input_path}")
        return input_path

    if demucs_enabled:
        if fmt == "flac":
            upload_path = f"{prefix}.flac"
            info(f"本地提取: 48k stereo FLAC -> {Path(upload_path).name}")
        else:
            upload_path = f"{prefix}.wav"
            info(f"本地提取: 48k stereo WAV -> {Path(upload_path).name}")
        run(prepare_audio_command(input_path, upload_path, cfg))
        ok("高质量音频提取完成")
        return upload_path

    upload_path = f"{prefix}.wav"
    info(f"本地提取: 16k mono WAV -> {Path(upload_path).name}")
    run(prepare_audio_command(input_path, upload_path, cfg))
    ok("音频提取完成")
    return upload_path
