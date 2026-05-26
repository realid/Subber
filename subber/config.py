from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

AUTO = "auto"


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


def _env_auto_float(name: str, default: object) -> float | str:
    val = os.getenv(name)
    if val is None:
        val = default
    if isinstance(val, str) and val.strip().lower() == AUTO:
        return AUTO
    return float(val)


def _env_auto_int(name: str, default: object) -> int | str:
    val = os.getenv(name)
    if val is None:
        val = default
    if isinstance(val, str) and val.strip().lower() == AUTO:
        return AUTO
    return int(val)


@dataclass
class WhisperQuality:
    profile: str = AUTO
    resolved_profile: str = "normal"
    threshold: float | str = AUTO
    min_silence_ms: int | str = AUTO
    speech_pad_ms: int | str = AUTO
    duplicate_window_ms: int | str = AUTO
    max_subtitle_seconds: int | str = 7


@dataclass
class WhisperSegmentation:
    enable: bool = True
    segment_seconds: int = 900
    search_window_seconds: int = 60
    min_silence_ms: int = 700
    silence_threshold_db: float = -40.0
    overlap_seconds: int = 30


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
class AudioService:
    host: str = "192.168.1.6"
    port: int = 8082
    prefer: bool = True
    require: bool = True


@dataclass
class ServicesConfig:
    audio: AudioService = field(default_factory=AudioService)


@dataclass
class WhisperConfig:
    remote: WhisperRemote = field(default_factory=WhisperRemote)
    model: WhisperModel = field(default_factory=WhisperModel)
    vad: WhisperVad = field(default_factory=WhisperVad)
    language: str = "ja"
    no_gpu: bool = False
    extra_args: str = "-bo 8 -bs 8 -sow -ml 42 -sns"
    quality: WhisperQuality = field(default_factory=WhisperQuality)
    segmentation: WhisperSegmentation = field(default_factory=WhisperSegmentation)


@dataclass
class DemucsPreset:
    model: str = "htdemucs_ft"
    shifts: int = 1
    overlap: float = 0.25


@dataclass
class DemucsConfig:
    mode: str = "fast"
    enable: bool = True
    model: str = "htdemucs"
    shifts: int = 1
    overlap: float = 0.10
    presets: dict[str, DemucsPreset] = field(default_factory=lambda: {
        "fast": DemucsPreset(model="htdemucs", shifts=1, overlap=0.10),
        "best": DemucsPreset(model="htdemucs_ft", shifts=1, overlap=0.25),
    })


@dataclass
class TranslateApi:
    base_url: str = "http://192.168.1.6:8081/v1"
    model: str = "sakura-galtransl-14b"
    api_key: str = "test"
    stream: bool = True
    ctx: int = 32768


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
    repo: str = "SakuraLLM/Sakura-GalTransl-14B-v3.8"
    file: str = "Sakura-Galtransl-14B-v3.8-Q4_K_M.gguf"
    alias: str = "sakura-galtransl-14b"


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
    sentence_split: bool = True
    target_tokens: int = 8000
    input_token_budget: int = 22528
    context_reserve_tokens: int = 2048
    max_batch_size: int = 80
    retry_batch_size: int = 24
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
    temperature: float = 0.3
    top_p: float = 0.8
    top_k: int = 20
    repeat_penalty: float = 1.05


@dataclass
class TranslateConfig:
    api: TranslateApi = field(default_factory=TranslateApi)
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
    services: ServicesConfig = field(default_factory=ServicesConfig)
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    demucs: DemucsConfig = field(default_factory=DemucsConfig)
    translate: TranslateConfig = field(default_factory=TranslateConfig)
    remote_paths: RemotePaths = field(default_factory=RemotePaths)


QUALITY_PRESETS: dict[str, WhisperQuality] = {
    "normal": WhisperQuality(
        profile="normal",
        resolved_profile="normal",
        threshold=0.25,
        min_silence_ms=300,
        speech_pad_ms=600,
        duplicate_window_ms=1500,
        max_subtitle_seconds=7,
    ),
    "demucs": WhisperQuality(
        profile="demucs",
        resolved_profile="demucs",
        threshold=0.15,
        min_silence_ms=200,
        speech_pad_ms=1000,
        duplicate_window_ms=1200,
        max_subtitle_seconds=7,
    ),
    "aggressive": WhisperQuality(
        profile="aggressive",
        resolved_profile="aggressive",
        threshold=0.10,
        min_silence_ms=150,
        speech_pad_ms=1500,
        duplicate_window_ms=1000,
        max_subtitle_seconds=7,
    ),
}


def _is_auto(value: object) -> bool:
    return isinstance(value, str) and value.strip().lower() == AUTO


def resolve_whisper_quality(cfg: Config) -> None:
    q = cfg.whisper.quality
    profile = str(q.profile or AUTO).strip().lower()
    if profile == AUTO:
        resolved = "demucs" if cfg.demucs.enable else "normal"
    elif profile in QUALITY_PRESETS:
        resolved = profile
    elif profile == "custom":
        resolved = "normal"
    else:
        resolved = "demucs" if cfg.demucs.enable else "normal"
        q.profile = AUTO

    preset = QUALITY_PRESETS[resolved]
    q.resolved_profile = resolved
    q.threshold = float(preset.threshold if _is_auto(q.threshold) else q.threshold)
    q.min_silence_ms = int(preset.min_silence_ms if _is_auto(q.min_silence_ms) else q.min_silence_ms)
    q.speech_pad_ms = int(preset.speech_pad_ms if _is_auto(q.speech_pad_ms) else q.speech_pad_ms)
    q.duplicate_window_ms = int(preset.duplicate_window_ms if _is_auto(q.duplicate_window_ms) else q.duplicate_window_ms)
    q.max_subtitle_seconds = int(preset.max_subtitle_seconds if _is_auto(q.max_subtitle_seconds) else q.max_subtitle_seconds)


def _merge_whisper(yaml_section: dict | None) -> WhisperConfig:
    if not yaml_section:
        return WhisperConfig()
    remote = yaml_section.get("remote") or {}
    model = yaml_section.get("model") or {}
    vad = yaml_section.get("vad") or {}
    quality = yaml_section.get("quality") or {}
    segmentation = yaml_section.get("segmentation") or {}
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
            profile=_env_str("VAD_PROFILE", str(quality.get("profile", AUTO))).strip().lower(),
            threshold=_env_auto_float("VAD_THRESHOLD", quality.get("threshold", AUTO)),
            min_silence_ms=_env_auto_int("VAD_MIN_SILENCE_MS", quality.get("min_silence_ms", AUTO)),
            speech_pad_ms=_env_auto_int("VAD_SPEECH_PAD_MS", quality.get("speech_pad_ms", AUTO)),
            duplicate_window_ms=_env_auto_int("DUPLICATE_WINDOW_MS", quality.get("duplicate_window_ms", AUTO)),
            max_subtitle_seconds=_env_auto_int("MAX_SUBTITLE_SECONDS", quality.get("max_subtitle_seconds", 7)),
        ),
        segmentation=WhisperSegmentation(
            enable=_env_bool("WHISPER_SEGMENT_ENABLE", segmentation.get("enable", True)),
            segment_seconds=_env_int("WHISPER_SEGMENT_SECONDS", segmentation.get("segment_seconds", 900)),
            search_window_seconds=_env_int("WHISPER_SEGMENT_SEARCH_WINDOW_SECONDS", segmentation.get("search_window_seconds", 60)),
            min_silence_ms=_env_int("WHISPER_SEGMENT_MIN_SILENCE_MS", segmentation.get("min_silence_ms", 700)),
            silence_threshold_db=_env_float("WHISPER_SEGMENT_SILENCE_THRESHOLD_DB", segmentation.get("silence_threshold_db", -40.0)),
            overlap_seconds=_env_int("WHISPER_SEGMENT_OVERLAP_SECONDS", segmentation.get("overlap_seconds", 30)),
        ),
    )


def _merge_services(raw: dict) -> ServicesConfig:
    services = raw.get("services") or {}
    audio = services.get("audio") or {}
    legacy_whisper = raw.get("whisper") or {}
    legacy_remote = legacy_whisper.get("remote") or {}
    default_host = audio.get("host", legacy_remote.get("host", "192.168.1.6"))
    default_port = int(audio.get("port", legacy_remote.get("port", 8082)))
    default_prefer = bool(audio.get("prefer", legacy_remote.get("prefer", True)))
    default_require = bool(audio.get("require", legacy_remote.get("require", True)))
    return ServicesConfig(
        audio=AudioService(
            host=_env_str("AUDIO_SERVICE_HOST", _env_str("WHISPER_REMOTE_HOST", str(default_host))),
            port=_env_int("AUDIO_SERVICE_PORT", _env_int("WHISPER_REMOTE_PORT", default_port)),
            prefer=_env_bool("AUDIO_SERVICE_PREFER", _env_bool("WHISPER_REMOTE_PREFER", default_prefer)),
            require=_env_bool("AUDIO_SERVICE_REQUIRE", _env_bool("WHISPER_REQUIRE_REMOTE", default_require)),
        )
    )


def _merge_demucs(yaml_section: dict | None) -> DemucsConfig:
    yaml_section = yaml_section or {}
    presets_raw = yaml_section.get("presets") or {}
    presets = {
        "fast": DemucsPreset(model="htdemucs", shifts=1, overlap=0.10),
        "best": DemucsPreset(model="htdemucs_ft", shifts=1, overlap=0.25),
    }
    for name, values in presets_raw.items():
        if not isinstance(values, dict):
            continue
        current = presets.get(name, DemucsPreset())
        presets[name] = DemucsPreset(
            model=str(values.get("model", current.model)),
            shifts=int(values.get("shifts", current.shifts)),
            overlap=float(values.get("overlap", current.overlap)),
        )

    default_mode = yaml_section.get("mode")
    if default_mode is None and any(key in yaml_section for key in ("model", "shifts", "overlap")):
        default_mode = "custom"
    mode = _env_str("DEMUCS_MODE", str(default_mode or "fast")).strip().lower()
    if mode not in {"off", "fast", "best", "custom"}:
        mode = "fast"

    legacy_enable = _env_bool("DEMUCS_ENABLE", yaml_section.get("enable", mode != "off"))
    if not legacy_enable:
        mode = "off"

    selected = presets.get(mode) if mode in {"fast", "best"} else None
    default_model = selected.model if selected else yaml_section.get("model", "htdemucs")
    default_shifts = selected.shifts if selected else yaml_section.get("shifts", 1)
    default_overlap = selected.overlap if selected else yaml_section.get("overlap", 0.10)

    return DemucsConfig(
        mode=mode,
        enable=mode != "off",
        model=_env_str("DEMUCS_MODEL", default_model),
        shifts=_env_int("DEMUCS_SHIFTS", default_shifts),
        overlap=_env_float("DEMUCS_OVERLAP", default_overlap),
        presets=presets,
    )


def _merge_translate(yaml_section: dict | None) -> TranslateConfig:
    yaml_section = yaml_section or {}
    api = yaml_section.get("api") or {}
    remote = yaml_section.get("remote") or {}
    model = yaml_section.get("model") or {}
    server = yaml_section.get("server") or {}
    batch = yaml_section.get("batch") or {}
    dialogue = yaml_section.get("dialogue") or {}
    generation = yaml_section.get("generation") or {}
    remote_host = _env_str("TRANSLATE_REMOTE_HOST", remote.get("host", "192.168.1.6"))
    remote_port = _env_int("TRANSLATE_REMOTE_PORT", remote.get("port", 8081))
    model_alias = _env_str("OPENAI_MODEL", model.get("alias", "sakura-galtransl-14b"))
    batch_stream = _env_bool("TRANSLATE_STREAM", batch.get("stream", True))
    server_ctx = _env_int("TRANSLATE_SERVER_CTX", server.get("ctx", 32768))
    return TranslateConfig(
        api=TranslateApi(
            base_url=_env_str(
                "TRANSLATE_API_BASE_URL",
                _env_str("OPENAI_BASE_URL", api.get("base_url", f"http://{remote_host}:{remote_port}/v1")),
            ).rstrip("/"),
            model=_env_str("TRANSLATE_API_MODEL", api.get("model", model_alias)),
            api_key=_env_str("TRANSLATE_API_KEY", _env_str("OPENAI_API_KEY", api.get("api_key", "test"))),
            stream=_env_bool("TRANSLATE_API_STREAM", api.get("stream", batch_stream)),
            ctx=_env_int("TRANSLATE_API_CTX", api.get("ctx", server_ctx)),
        ),
        remote=TranslateRemote(
            host=remote_host,
            port=remote_port,
            user=_env_str("TRANSLATE_REMOTE_USER", remote.get("user", "lidan")),
            tunnel_port=_env_int("TRANSLATE_REMOTE_TUNNEL_PORT", remote.get("tunnel_port", 18081)),
            prefer=_env_bool("TRANSLATE_REMOTE_PREFER", remote.get("prefer", True)),
            require=_env_bool("TRANSLATE_REQUIRE_REMOTE", remote.get("require", False)),
            wait_seconds=_env_int("TRANSLATE_REMOTE_WAIT_SECONDS", remote.get("wait_seconds", 90)),
            stop_on_exit=_env_bool("TRANSLATE_REMOTE_STOP_ON_EXIT", remote.get("stop_on_exit", False)),
        ),
        model=TranslateModel(
            repo=_env_str("TRANSLATE_MODEL_REPO", model.get("repo", "SakuraLLM/Sakura-GalTransl-14B-v3.8")),
            file=_env_str("TRANSLATE_MODEL_FILE", model.get("file", "Sakura-Galtransl-14B-v3.8-Q4_K_M.gguf")),
            alias=model_alias,
        ),
        server=TranslateServer(
            auto_start=_env_bool("TRANSLATE_AUTO_START", server.get("auto_start", True)),
            host=_env_str("TRANSLATE_SERVER_HOST", server.get("host", "127.0.0.1")),
            port=_env_int("TRANSLATE_SERVER_PORT", server.get("port", 8081)),
            ctx=server_ctx,
            gpu_layers=_env_str("TRANSLATE_SERVER_GPU_LAYERS", str(server.get("gpu_layers", "auto"))),
            wait_seconds=_env_int("TRANSLATE_SERVER_WAIT_SECONDS", server.get("wait_seconds", 180)),
            log=_env_str("TRANSLATE_SERVER_LOG", server.get("log", "./translate_server.log")),
        ),
        batch=TranslateBatch(
            full_text_first=_env_bool("TRANSLATE_FULL_TEXT_FIRST", batch.get("full_text_first", False)),
            sentence_split=_env_bool("TRANSLATE_SENTENCE_SPLIT", batch.get("sentence_split", True)),
            target_tokens=_env_int("TRANSLATE_TARGET_TOKENS", batch.get("target_tokens", 8000)),
            input_token_budget=_env_int("TRANSLATE_INPUT_TOKEN_BUDGET", batch.get("input_token_budget", 22528)),
            context_reserve_tokens=_env_int("TRANSLATE_CONTEXT_RESERVE_TOKENS", batch.get("context_reserve_tokens", 2048)),
            max_batch_size=_env_int("TRANSLATE_MAX_BATCH_SIZE", batch.get("max_batch_size", 80)),
            retry_batch_size=_env_int("TRANSLATE_RETRY_BATCH_SIZE", batch.get("retry_batch_size", 24)),
            max_tokens=_env_str("TRANSLATE_MAX_TOKENS", str(batch.get("max_tokens", "auto"))),
            max_output_tokens=_env_int("TRANSLATE_MAX_OUTPUT_TOKENS", batch.get("max_output_tokens", 24576)),
            min_output_tokens=_env_int("TRANSLATE_MIN_OUTPUT_TOKENS", batch.get("min_output_tokens", 1024)),
            stream=batch_stream,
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
            temperature=_env_float("TRANSLATE_TEMPERATURE", generation.get("temperature", 0.3)),
            top_p=_env_float("TRANSLATE_TOP_P", generation.get("top_p", 0.8)),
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
        services=_merge_services(raw),
        whisper=_merge_whisper(raw.get("whisper")),
        demucs=_merge_demucs(raw.get("demucs")),
        translate=_merge_translate(raw.get("translate")),
        remote_paths=_merge_remote_paths(raw.get("remote_paths")),
    )


config: Config = load_config()
