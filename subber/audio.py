from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable

from .config import Config

VIDEO_EXTS = {"mp4", "m4v", "mov", "mkv", "avi", "webm", "ts", "m2ts"}
AUDIO_EXTS = {"wav", "mp3", "m4a", "aac", "flac", "ogg", "opus", "wma", "mka"}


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


def prepare_audio_command(input_path: str, output_path: str, cfg: Config) -> list[str]:
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-stats", "-y", "-nostdin",
        "-i", input_path, "-map", "0:a:0", "-vn", "-c:a", "copy", output_path,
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

    if lower.lstrip(".") in AUDIO_EXTS:
        ok(f"直接使用输入音频: {input_path}")
        return input_path

    upload_path = f"{prefix}.mka"
    info(f"本地抽取: 原始音频流 -> {Path(upload_path).name}")
    run(prepare_audio_command(input_path, upload_path, cfg))
    ok("原始音频流抽取完成")
    return upload_path
