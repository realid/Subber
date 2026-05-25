from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


def _find_config_path() -> Path:
    env_path = os.getenv("KOTOBA_CONFIG")
    if env_path:
        return Path(env_path)
    pkg_dir = Path(__file__).resolve().parent.parent
    pkg_cfg = pkg_dir / "config.yaml"
    if pkg_cfg.exists():
        return pkg_cfg
    cwd_cfg = Path.cwd() / "config.yaml"
    if cwd_cfg.exists():
        return cwd_cfg
    return pkg_cfg


def _raw_config() -> dict:
    path = _find_config_path()
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    val = os.getenv(name)
    return int(val) if val is not None else default


def _env_float(name: str, default: float) -> float:
    val = os.getenv(name)
    return float(val) if val is not None else default


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass
class WhisperQuality:
    threshold: float = 0.25
    min_silence_ms: int = 300
    speech_pad_ms: int = 600
    duplicate_window_ms: int = 1500
    max_subtitle_seconds: int = 7


@dataclass
class WhisperModel:
    repo: str = "ggerganov/whisper.cpp"
    file: str = "ggml-large-v3.bin"


@dataclass
class WhisperVad:
    repo: str = "ggml-org/whisper-vad"
    file: str = "ggml-silero-v6.2.0.bin"


@dataclass
class WhisperRemote:
    host: str = "192.168.1.6"
    port: int = 8082
    user: str = "lidan"
    tunnel_port: int = 18082
    prefer: bool = True
    require: bool = True
    remote_root: str = "D:/ai/whisper"


@dataclass
class WhisperConfig:
    remote: WhisperRemote = field(default_factory=WhisperRemote)
    model: WhisperModel = field(default_factory=WhisperModel)
    vad: WhisperVad = field(default_factory=WhisperVad)
    language: str = "ja"
    no_gpu: bool = False
    extra_args: str = "-bo 8 -bs 8 -sow -ml 42 -sns"
    quality: WhisperQuality = field(default_factory=WhisperQuality)


@dataclass
class DemucsConfig:
    enable: bool = True
    model: str = "htdemucs_ft"
    shifts: int = 1
    overlap: float = 0.25


@dataclass
class AudioConfig:
    filter: str = ""


@dataclass
class TranslateRemote:
    host: str = "192.168.1.6"
    port: int = 8081
    user: str = "lidan"
    tunnel_port: int = 18081
    prefer: bool = True
    require: bool = False
    wait_seconds: int = 90
    stop_on_exit: bool = False


@dataclass
class TranslateModel:
    repo: str = "tencent/HY-MT1.5-7B-GGUF"
    file: str = "HY-MT1.5-7B-Q8_0.gguf"
    alias: str = "hy-mt1.5-7b"


@dataclass
class TranslateServer:
    auto_start: bool = True
    host: str = "127.0.0.1"
    port: int = 8081
    ctx: int = 32768
    gpu_layers: str = "auto"
    wait_seconds: int = 180
    log: str = "./translate_server.log"


@dataclass
class TranslateBatch:
    full_text_first: bool = False
    target_tokens: int = 12000
    input_token_budget: int = 22528
    context_reserve_tokens: int = 2048
    max_batch_size: int = 120
    max_tokens: str = "auto"
    max_output_tokens: int = 24576
    min_output_tokens: int = 1024
    stream: bool = True
    prompt_overhead_tokens: int = 360
    partial_retry_ratio: float = 0.10
    partial_retry_min_missing: int = 8


@dataclass
class TranslateDialogue:
    gap_seconds: float = 2.0
    hard_gap_seconds: float = 6.0
    prev_context_lines: int = 12
    next_context_lines: int = 6


@dataclass
class TranslateGeneration:
    temperature: float = 0.2
    top_p: float = 0.9
    top_k: int = 20
    repeat_penalty: float = 1.05


@dataclass
class TranslateConfig:
    remote: TranslateRemote = field(default_factory=TranslateRemote)
    model: TranslateModel = field(default_factory=TranslateModel)
    server: TranslateServer = field(default_factory=TranslateServer)
    batch: TranslateBatch = field(default_factory=TranslateBatch)
    dialogue: TranslateDialogue = field(default_factory=TranslateDialogue)
    generation: TranslateGeneration = field(default_factory=TranslateGeneration)


@dataclass
class RemotePaths:
    whisper_root: str = "D:/ai/whisper"
    models_dir: str = "D:/ai/models"
    demucs_python: str = "D:/ai/demucs/.venv/Scripts/python.exe"
    demucs_jobs: str = "D:/ai/demucs/jobs"
    translate_start_script: str = "D:\\ai\\llama\\start_translate.ps1"
    translate_stop_script: str = "D:\\ai\\llama\\stop_translate.ps1"


@dataclass
class Config:
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    demucs: DemucsConfig = field(default_factory=DemucsConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    translate: TranslateConfig = field(default_factory=TranslateConfig)
    remote_paths: RemotePaths = field(default_factory=RemotePaths)


def _merge_whisper(yaml_section: dict | None) -> WhisperConfig:
    if not yaml_section:
        return WhisperConfig()
    remote = yaml_section.get("remote") or {}
    model = yaml_section.get("model") or {}
    vad = yaml_section.get("vad") or {}
    quality = yaml_section.get("quality") or {}
    return WhisperConfig(
        remote=WhisperRemote(
            host=_env_str("WHISPER_REMOTE_HOST", remote.get("host", "192.168.1.6")),
            port=_env_int("WHISPER_REMOTE_PORT", remote.get("port", 8082)),
            user=_env_str("WHISPER_REMOTE_USER", remote.get("user", "lidan")),
            tunnel_port=_env_int("WHISPER_REMOTE_TUNNEL_PORT", remote.get("tunnel_port", 18082)),
            prefer=_env_bool("WHISPER_REMOTE_PREFER", remote.get("prefer", True)),
            require=_env_bool("WHISPER_REQUIRE_REMOTE", remote.get("require", True)),
            remote_root=_env_str("WHISPER_REMOTE_ROOT", remote.get("remote_root", "D:/ai/whisper")),
        ),
        model=WhisperModel(
            repo=_env_str("WHISPER_REPO", model.get("repo", "ggerganov/whisper.cpp")),
            file=_env_str("WHISPER_MODEL_FILE", model.get("file", "ggml-large-v3.bin")),
        ),
        vad=WhisperVad(
            repo=_env_str("VAD_REPO", vad.get("repo", "ggml-org/whisper-vad")),
            file=_env_str("VAD_MODEL_FILE", vad.get("file", "ggml-silero-v6.2.0.bin")),
        ),
        language=_env_str("WHISPER_LANG", yaml_section.get("language", "ja")),
        no_gpu=_env_bool("WHISPER_NO_GPU", yaml_section.get("no_gpu", False)),
        extra_args=_env_str("WHISPER_EXTRA_ARGS", yaml_section.get("extra_args", "-bo 8 -bs 8 -sow -ml 42 -sns")),
        quality=WhisperQuality(
            threshold=_env_float("VAD_THRESHOLD", quality.get("threshold", 0.25)),
            min_silence_ms=_env_int("VAD_MIN_SILENCE_MS", quality.get("min_silence_ms", 300)),
            speech_pad_ms=_env_int("VAD_SPEECH_PAD_MS", quality.get("speech_pad_ms", 600)),
            duplicate_window_ms=_env_int("DUPLICATE_WINDOW_MS", quality.get("duplicate_window_ms", 1500)),
            max_subtitle_seconds=_env_int("MAX_SUBTITLE_SECONDS", quality.get("max_subtitle_seconds", 7)),
        ),
    )


def _merge_demucs(yaml_section: dict | None) -> DemucsConfig:
    if not yaml_section:
        return DemucsConfig()
    return DemucsConfig(
        enable=_env_bool("DEMUCS_ENABLE", yaml_section.get("enable", True)),
        model=_env_str("DEMUCS_MODEL", yaml_section.get("model", "htdemucs_ft")),
        shifts=_env_int("DEMUCS_SHIFTS", yaml_section.get("shifts", 1)),
        overlap=_env_float("DEMUCS_OVERLAP", yaml_section.get("overlap", 0.25)),
    )


def _merge_audio(yaml_section: dict | None) -> AudioConfig:
    if not yaml_section:
        return AudioConfig()
    return AudioConfig(filter=_env_str("AUDIO_FILTER", yaml_section.get("filter", "")))


def _merge_translate(yaml_section: dict | None) -> TranslateConfig:
    if not yaml_section:
        return TranslateConfig()
    remote = yaml_section.get("remote") or {}
    model = yaml_section.get("model") or {}
    server = yaml_section.get("server") or {}
    batch = yaml_section.get("batch") or {}
    dialogue = yaml_section.get("dialogue") or {}
    generation = yaml_section.get("generation") or {}
    return TranslateConfig(
        remote=TranslateRemote(
            host=_env_str("TRANSLATE_REMOTE_HOST", remote.get("host", "192.168.1.6")),
            port=_env_int("TRANSLATE_REMOTE_PORT", remote.get("port", 8081)),
            user=_env_str("TRANSLATE_REMOTE_USER", remote.get("user", "lidan")),
            tunnel_port=_env_int("TRANSLATE_REMOTE_TUNNEL_PORT", remote.get("tunnel_port", 18081)),
            prefer=_env_bool("TRANSLATE_REMOTE_PREFER", remote.get("prefer", True)),
            require=_env_bool("TRANSLATE_REQUIRE_REMOTE", remote.get("require", False)),
            wait_seconds=_env_int("TRANSLATE_REMOTE_WAIT_SECONDS", remote.get("wait_seconds", 90)),
            stop_on_exit=_env_bool("TRANSLATE_REMOTE_STOP_ON_EXIT", remote.get("stop_on_exit", False)),
        ),
        model=TranslateModel(
            repo=_env_str("TRANSLATE_MODEL_REPO", model.get("repo", "tencent/HY-MT1.5-7B-GGUF")),
            file=_env_str("TRANSLATE_MODEL_FILE", model.get("file", "HY-MT1.5-7B-Q8_0.gguf")),
            alias=_env_str("OPENAI_MODEL", model.get("alias", "hy-mt1.5-7b")),
        ),
        server=TranslateServer(
            auto_start=_env_bool("TRANSLATE_AUTO_START", server.get("auto_start", True)),
            host=_env_str("TRANSLATE_SERVER_HOST", server.get("host", "127.0.0.1")),
            port=_env_int("TRANSLATE_SERVER_PORT", server.get("port", 8081)),
            ctx=_env_int("TRANSLATE_SERVER_CTX", server.get("ctx", 32768)),
            gpu_layers=_env_str("TRANSLATE_SERVER_GPU_LAYERS", str(server.get("gpu_layers", "auto"))),
            wait_seconds=_env_int("TRANSLATE_SERVER_WAIT_SECONDS", server.get("wait_seconds", 180)),
            log=_env_str("TRANSLATE_SERVER_LOG", server.get("log", "./translate_server.log")),
        ),
        batch=TranslateBatch(
            full_text_first=_env_bool("TRANSLATE_FULL_TEXT_FIRST", batch.get("full_text_first", False)),
            target_tokens=_env_int("TRANSLATE_TARGET_TOKENS", batch.get("target_tokens", 12000)),
            input_token_budget=_env_int("TRANSLATE_INPUT_TOKEN_BUDGET", batch.get("input_token_budget", 22528)),
            context_reserve_tokens=_env_int("TRANSLATE_CONTEXT_RESERVE_TOKENS", batch.get("context_reserve_tokens", 2048)),
            max_batch_size=_env_int("TRANSLATE_MAX_BATCH_SIZE", batch.get("max_batch_size", 120)),
            max_tokens=_env_str("TRANSLATE_MAX_TOKENS", str(batch.get("max_tokens", "auto"))),
            max_output_tokens=_env_int("TRANSLATE_MAX_OUTPUT_TOKENS", batch.get("max_output_tokens", 24576)),
            min_output_tokens=_env_int("TRANSLATE_MIN_OUTPUT_TOKENS", batch.get("min_output_tokens", 1024)),
            stream=_env_bool("TRANSLATE_STREAM", batch.get("stream", True)),
            prompt_overhead_tokens=_env_int("TRANSLATE_PROMPT_OVERHEAD_TOKENS", batch.get("prompt_overhead_tokens", 360)),
            partial_retry_ratio=_env_float("TRANSLATE_PARTIAL_RETRY_RATIO", batch.get("partial_retry_ratio", 0.10)),
            partial_retry_min_missing=_env_int("TRANSLATE_PARTIAL_RETRY_MIN_MISSING", batch.get("partial_retry_min_missing", 8)),
        ),
        dialogue=TranslateDialogue(
            gap_seconds=_env_float("TRANSLATE_DIALOGUE_GAP_SECONDS", dialogue.get("gap_seconds", 2.0)),
            hard_gap_seconds=_env_float("TRANSLATE_HARD_GAP_SECONDS", dialogue.get("hard_gap_seconds", 6.0)),
            prev_context_lines=_env_int("TRANSLATE_PREV_CONTEXT_LINES", dialogue.get("prev_context_lines", 12)),
            next_context_lines=_env_int("TRANSLATE_NEXT_CONTEXT_LINES", dialogue.get("next_context_lines", 6)),
        ),
        generation=TranslateGeneration(
            temperature=_env_float("TRANSLATE_TEMPERATURE", generation.get("temperature", 0.2)),
            top_p=_env_float("TRANSLATE_TOP_P", generation.get("top_p", 0.9)),
            top_k=_env_int("TRANSLATE_TOP_K", generation.get("top_k", 20)),
            repeat_penalty=_env_float("TRANSLATE_REPEAT_PENALTY", generation.get("repeat_penalty", 1.05)),
        ),
    )


def _merge_remote_paths(yaml_section: dict | None) -> RemotePaths:
    if not yaml_section:
        return RemotePaths()
    def _get(key: str, env_var: str, default: str) -> str:
        env_val = os.getenv(env_var)
        if env_val is not None:
            return env_val
        yaml_val = yaml_section.get(key)
        if yaml_val:
            return str(yaml_val)
        return default
    return RemotePaths(
        whisper_root=_get("whisper_root", "WHISPER_REMOTE_ROOT", "D:/ai/whisper"),
        models_dir=_get("models_dir", "WHISPER_SERVICE_MODEL_DIR", "D:/ai/models"),
        demucs_python=_get("demucs_python", "DEMUCS_PYTHON", "D:/ai/demucs/.venv/Scripts/python.exe"),
        demucs_jobs=_get("demucs_jobs", "DEMUCS_JOBS", "D:/ai/demucs/jobs"),
        translate_start_script=_get("translate_start_script", "TRANSLATE_REMOTE_START_SCRIPT", "D:\\ai\\llama\\start_translate.ps1"),
        translate_stop_script=_get("translate_stop_script", "TRANSLATE_REMOTE_STOP_SCRIPT", "D:\\ai\\llama\\stop_translate.ps1"),
    )


def load_config() -> Config:
    raw = _raw_config()
    return Config(
        whisper=_merge_whisper(raw.get("whisper")),
        demucs=_merge_demucs(raw.get("demucs")),
        audio=_merge_audio(raw.get("audio")),
        translate=_merge_translate(raw.get("translate")),
        remote_paths=_merge_remote_paths(raw.get("remote_paths")),
    )


config: Config = load_config()
