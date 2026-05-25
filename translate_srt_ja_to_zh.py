#!/usr/bin/env python3
from __future__ import annotations

import os
import re
import sys
import time
from math import ceil
from pathlib import Path
import httpx
from openai import OpenAI

try:
    from rich.console import Console
    from rich.progress import (
        BarColumn,
        Progress,
        SpinnerColumn,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )
except ImportError:
    Console = None
    Progress = None

TIMING_RE = re.compile(
    r"^\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*"
    r"(\d{2}):(\d{2}):(\d{2}),(\d{3}).*$"
)
SEGMENT_RE = re.compile(
    r"<seg\s+id\s*=\s*[\"']?(\d+)[\"']?\s*>\s*(.*?)\s*</seg\s*>",
    re.S | re.I,
)
USE_RICH = Console is not None and Progress is not None and sys.stderr.isatty()
console = Console(stderr=True) if Console is not None else None


def print_status(message: str, *, style: str | None = None):
    if USE_RICH and console is not None:
        console.print(message, style=style)
    else:
        print(message, flush=True)


def make_progress():
    assert Progress is not None
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("•"),
        TimeElapsedColumn(),
        TextColumn("elapsed"),
        TextColumn("•"),
        TimeRemainingColumn(),
        TextColumn("remaining"),
        console=console,
        transient=False,
    )


def env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def env_int_or_auto(name: str, default: int | None) -> int | None:
    value = os.getenv(name)
    if value is None or value.strip().lower() == "auto":
        return default
    return int(value)


def split_srt_blocks(raw: str) -> list[str]:
    raw = raw.lstrip("﻿")
    blocks = re.split(r"\n\n+", raw.strip())
    return [b.strip() for b in blocks if b.strip()]


def parse_srt_block(block: str) -> dict | None:
    lines = block.strip().splitlines()
    if len(lines) < 3:
        return None
    match = TIMING_RE.match(lines[1])
    if not match:
        return None
    start_ms = (int(match.group(1)) * 3600 + int(match.group(2)) * 60 + int(match.group(3))) * 1000 + int(match.group(4))
    end_ms = (int(match.group(5)) * 3600 + int(match.group(6)) * 60 + int(match.group(7))) * 1000 + int(match.group(8))
    text = "\n".join(lines[2:])
    return {"start_ms": start_ms, "end_ms": end_ms, "text": text}


def build_translation_batches(translatable: list[dict]) -> list[list[dict]]:
    if env_bool("TRANSLATE_FULL_TEXT_FIRST", False):
        return [translatable]
    target_tokens = translation_target_tokens()
    max_batch_size = env_int("TRANSLATE_MAX_BATCH_SIZE", 120)
    dialogue_gap_ms = int(float(os.getenv("TRANSLATE_DIALOGUE_GAP_SECONDS", "2.0")) * 1000)
    hard_gap_ms = int(float(os.getenv("TRANSLATE_HARD_GAP_SECONDS", "6.0")) * 1000)

    segments = []
    current_segment = []
    for item in translatable:
        if not current_segment:
            current_segment.append(item)
        else:
            gap = item["start_ms"] - current_segment[-1]["end_ms"]
            if gap > hard_gap_ms:
                segments.append(current_segment)
                current_segment = [item]
            elif gap > dialogue_gap_ms:
                segments.append(current_segment)
                current_segment = [item]
            else:
                current_segment.append(item)
    if current_segment:
        segments.append(current_segment)

    batches = []
    current_batch = []
    current_tokens = 0
    for seg in segments:
        seg_tokens = sum(estimate_tokens(item["text"]) for item in seg)
        if current_batch and current_tokens + seg_tokens > target_tokens:
            batches.append(current_batch)
            current_batch = []
            current_tokens = 0
        current_batch.extend(seg)
        current_tokens += seg_tokens
        if len(current_batch) >= max_batch_size:
            batches.append(current_batch)
            current_batch = []
            current_tokens = 0
    if current_batch:
        batches.append(current_batch)
    return batches


def estimate_tokens(text: str) -> int:
    return max(1, len(text))


def validate_batches_cover_once(translatable: list[dict], batches: list[list[dict]]) -> None:
    seen = set()
    for batch in batches:
        for item in batch:
            sid = item["sid"]
            if sid in seen:
                print_status(f"警告: 字幕 {sid} 出现在多个批次中", style="yellow")
            seen.add(sid)
    all_ids = {item["sid"] for item in translatable}
    missing = all_ids - seen
    if missing:
        print_status(f"警告: 字幕 {sorted(missing, key=int)} 未在任何批次中", style="yellow")


def context_for_batch(translatable: list[dict], batch: list[dict]) -> tuple[list[dict], list[dict]]:
    first_idx = batch[0]["pos"]
    last_idx = batch[-1]["pos"]
    prev_context_lines = env_int("TRANSLATE_PREV_CONTEXT_LINES", 12)
    next_context_lines = env_int("TRANSLATE_NEXT_CONTEXT_LINES", 6)
    left = translatable[max(0, first_idx - prev_context_lines):first_idx]
    right = translatable[last_idx + 1:last_idx + 1 + next_context_lines]
    return left, right


def translation_input_token_budget() -> int:
    ctx_tokens = env_int("TRANSLATE_CONTEXT_TOKENS", env_int("TRANSLATE_SERVER_CTX", 32768))
    output_tokens = env_int_or_auto("TRANSLATE_MAX_TOKENS", None)
    if output_tokens is None:
        output_tokens = env_int("TRANSLATE_AUTO_OUTPUT_RESERVE_TOKENS", 8192)
    reserve_tokens = env_int("TRANSLATE_CONTEXT_RESERVE_TOKENS", 2048)
    default_budget = ctx_tokens - output_tokens - reserve_tokens
    return env_int("TRANSLATE_INPUT_TOKEN_BUDGET", default_budget)


def translation_target_tokens() -> int:
    input_budget = translation_input_token_budget()
    return min(env_int("TRANSLATE_TARGET_TOKENS", min(12000, input_budget)), input_budget)


def build_prompt(batch: list[dict], previous_context: list[dict], next_context: list[dict]) -> str:
    lines = []
    if previous_context:
        lines.append("<ctx>")
        for item in previous_context:
            lines.append(f"<seg id=\"{item['sid']}\">{item['text']}</seg>")
        lines.append("</ctx>")
    for item in batch:
        lines.append(f"<seg id=\"{item['sid']}\">{item['text']}</seg>")
    if next_context:
        lines.append("<ctx>")
        for item in next_context:
            lines.append(f"<seg id=\"{item['sid']}\">{item['text']}</seg>")
        lines.append("</ctx>")
    return "\n".join(lines)


def build_system_prompt() -> str:
    return (
        "You are a professional Japanese to Chinese translator specializing in subtitles. "
        "Translate each <seg> element's Japanese text into natural, colloquial Chinese. "
        "Keep exactly the same <seg id=\"N\"> structure. "
        "Do NOT translate <ctx> elements — they are context only. "
        "Do NOT output any <ctx> content in your response. "
        "Preserve all formatting and line breaks within each segment."
    )


def translate_batch(
    client: OpenAI,
    model: str,
    batch: list[dict],
    previous_context: list[dict],
    next_context: list[dict],
    progress_callback=None,
) -> dict[str, str]:
    prompt = build_prompt(batch, previous_context, next_context)
    system = build_system_prompt()
    max_tokens_setting = env_int_or_auto("TRANSLATE_MAX_TOKENS", None)
    if max_tokens_setting is None:
        estimated_input = len(prompt)
        max_tokens_setting = env_int("TRANSLATE_MAX_OUTPUT_TOKENS", 24576)
    max_tokens_setting = max(max_tokens_setting, env_int("TRANSLATE_MIN_OUTPUT_TOKENS", 1024))

    stream = env_bool("TRANSLATE_STREAM", True)
    kwargs: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": float(os.getenv("TRANSLATE_TEMPERATURE", "0.2")),
        "top_p": float(os.getenv("TRANSLATE_TOP_P", "0.9")),
        "max_tokens": max_tokens_setting,
        "extra_body": {
            "top_k": int(os.getenv("TRANSLATE_TOP_K", "20")),
            "repeat_penalty": float(os.getenv("TRANSLATE_REPEAT_PENALTY", "1.05")),
        },
    }

    if stream:
        return translate_batch_stream(client, model, batch, previous_context, next_context, progress_callback, **kwargs)
    else:
        response = client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content or ""
        return parse_translation_response(content)


def translate_batch_stream(
    client: OpenAI,
    model: str,
    batch: list[dict],
    previous_context: list[dict],
    next_context: list[dict],
    progress_callback=None,
    **kwargs,
) -> dict[str, str]:
    kwargs["stream"] = True
    stream = client.chat.completions.create(**kwargs)
    collected = ""
    seen_ids: set[str] = set()
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            collected += chunk.choices[0].delta.content
            current_seen = set()
            for m in SEGMENT_RE.finditer(collected):
                current_seen.add(m.group(1))
            new_ids = current_seen - seen_ids
            if new_ids and progress_callback:
                progress_callback(len(current_seen), max(int(k) for k in current_seen))
            seen_ids = current_seen
    return parse_translation_response(collected)


def parse_translation_response(content: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for m in SEGMENT_RE.finditer(content):
        sid = m.group(1)
        text = m.group(2).strip()
        if sid not in result:
            result[sid] = text
    return result


def translate_batch_resilient(
    client: OpenAI,
    model: str,
    batch: list[dict],
    previous_context=None,
    next_context=None,
    progress_callback=None,
) -> dict[str, str]:
    if previous_context is None:
        previous_context = []
    if next_context is None:
        next_context = []
    result = translate_batch(client, model, batch, previous_context, next_context, progress_callback)

    batch_ids = {item["sid"] for item in batch}
    got_ids = set(result.keys())
    missing = batch_ids - got_ids
    extra = got_ids - batch_ids
    if extra:
        for eid in extra:
            del result[eid]

    if not missing:
        return result

    partial_retry_threshold = float(os.getenv("TRANSLATE_PARTIAL_RETRY_RATIO", "0.10"))
    partial_retry_min = env_int("TRANSLATE_PARTIAL_RETRY_MIN_MISSING", 8)
    if len(missing) <= partial_retry_min or len(missing) / len(batch_ids) <= partial_retry_threshold:
        missing_items = [item for item in batch if item["sid"] in missing]
        retry_result = translate_one_by_one(client, model, missing_items, previous_context, next_context)
        result.update(retry_result)
        return result

    print_status(f"重试整个批次 (缺失 {len(missing)}/{len(batch_ids)})", style="yellow")
    retry_result = translate_batch(client, model, batch, previous_context, next_context, progress_callback)
    retry_missing = batch_ids - set(retry_result.keys())
    if retry_missing:
        missing_items = [item for item in batch if item["sid"] in retry_missing]
        retry_result2 = translate_one_by_one(client, model, missing_items, previous_context, next_context)
        retry_result.update(retry_result2)
    return retry_result


def translate_one_by_one(
    client: OpenAI,
    model: str,
    items: list[dict],
    previous_context: list[dict],
    next_context: list[dict],
) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in items:
        left = previous_context[-int(os.getenv("TRANSLATE_PREV_CONTEXT_LINES", "12")):]
        right = next_context[:int(os.getenv("TRANSLATE_NEXT_CONTEXT_LINES", "6"))]
        prompt = build_prompt([item], left, right)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": build_system_prompt()},
                {"role": "user", "content": prompt},
            ],
            temperature=float(os.getenv("TRANSLATE_TEMPERATURE", "0.2")),
            top_p=float(os.getenv("TRANSLATE_TOP_P", "0.9")),
            max_tokens=int(os.getenv("TRANSLATE_ONE_MAX_TOKENS", "512")),
            extra_body={
                "top_k": int(os.getenv("TRANSLATE_TOP_K", "20")),
                "repeat_penalty": float(os.getenv("TRANSLATE_REPEAT_PENALTY", "1.05")),
            },
        )
        content = response.choices[0].message.content or ""
        parsed = parse_translation_response(content)
        if item["sid"] in parsed:
            result[item["sid"]] = parsed[item["sid"]]
    return result


def validate_translation_completeness(translatable: list[dict], translations: dict[str, str]) -> tuple[list[str], list[str]]:
    missing = []
    empty = []
    for item in translatable:
        sid = item["sid"]
        if sid not in translations:
            missing.append(sid)
        elif not translations[sid].strip():
            empty.append(sid)
    if missing:
        print_status(f"缺失翻译: {sorted(missing, key=int)}", style="yellow")
    if empty:
        print_status(f"空白翻译: {sorted(empty, key=int)}", style="yellow")
    return missing, empty


def warn_duplicate_translations(items: list[dict], translations: dict[str, str]) -> None:
    warnings = env_int("TRANSLATE_DUPLICATE_WARN_LIMIT", 12)
    seen_texts: dict[str, str] = {}
    for item in items:
        sid = item["sid"]
        zh = translations.get(sid, "").strip()
        if not zh:
            continue
        if zh in seen_texts and warnings > 0:
            print_status(f"警告: 字幕 {sid} 和 {seen_texts[zh]} 翻译相同", style="yellow")
            warnings -= 1
        else:
            seen_texts[zh] = sid


def main():
    if len(sys.argv) != 3:
        print("用法: python3 translate_srt_ja_to_zh.py input.ja.srt output.zh.srt")
        sys.exit(1)

    input_srt = Path(sys.argv[1])
    output_srt = Path(sys.argv[2])

    if not input_srt.exists():
        print(f"错误: 输入文件不存在: {input_srt}", file=sys.stderr)
        sys.exit(1)

    base_url = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8081/v1")
    api_key = os.getenv("OPENAI_API_KEY", "test")
    model = os.getenv("OPENAI_MODEL", "hy-mt1.5-7b")
    no_progress = os.getenv("NO_PROGRESS", "0") == "1"

    client = OpenAI(base_url=base_url, api_key=api_key, http_client=httpx.Client(trust_env=False))

    raw = input_srt.read_text(encoding="utf-8-sig")
    blocks = split_srt_blocks(raw)
    items = []
    for block in blocks:
        parsed = parse_srt_block(block)
        if parsed:
            items.append(parsed)
    if not items:
        print("错误: 没有解析到有效 SRT 字幕块。", file=sys.stderr)
        sys.exit(1)

    translations = {}
    translatable = []
    for idx, item in enumerate(items, start=1):
        if item["text"].strip():
            translatable.append({
                "sid": str(idx), "text": item["text"],
                "start_ms": item["start_ms"], "end_ms": item["end_ms"],
                "pos": len(translatable), "zh": "",
            })

    total = len(translatable)
    batches = build_translation_batches(translatable)
    validate_batches_cover_once(translatable, batches)
    total_batches = len(batches)

    print_status(f"翻译 {model} · {total}条字幕 {total_batches}批次", style="dim")

    progress = make_progress() if USE_RICH and not no_progress else None
    if progress is not None:
        with progress:
            task_id = progress.add_task("中文字幕翻译", total=total)
            for batch_index, batch in enumerate(batches, start=1):
                previous_context, next_context = context_for_batch(translatable, batch)
                batch_completed = 0
                def update_batch_progress(done, current_id, *, batch=batch, batch_index=batch_index):
                    nonlocal batch_completed
                    done = min(done, len(batch))
                    delta = max(0, done - batch_completed)
                    batch_completed = max(batch_completed, done)
                    progress.update(task_id, advance=delta,
                        description=f"中文字幕翻译 {batch_index}/{total_batches} ({batch[0]['sid']}-{batch[-1]['sid']} / {total}, 已返回 {done}/{len(batch)}, 当前 {current_id})")
                progress.update(task_id,
                    description=f"中文字幕翻译 {batch_index}/{total_batches} ({batch[0]['sid']}-{batch[-1]['sid']} / {total}, 已返回 0/{len(batch)})")
                result = translate_batch_resilient(client, model, batch,
                    previous_context=previous_context, next_context=next_context, progress_callback=update_batch_progress)
                translations.update(result)
                for entry in batch:
                    entry["zh"] = result.get(entry["sid"], "")
                if batch_completed < len(batch):
                    progress.advance(task_id, len(batch) - batch_completed)
    else:
        for batch_index, batch in enumerate(batches, start=1):
            previous_context, next_context = context_for_batch(translatable, batch)
            print_status(f"翻译批次 {batch_index}/{total_batches}: {batch[0]['sid']}-{batch[-1]['sid']} / {total}")
            result = translate_batch_resilient(client, model, batch,
                previous_context=previous_context, next_context=next_context)
            translations.update(result)
            for entry in batch:
                entry["zh"] = result.get(entry["sid"], "")

    out_blocks = []
    missing, empty = validate_translation_completeness(translatable, translations)
    warn_duplicate_translations(items, translations)
    for idx, item in enumerate(items, start=1):
        sid = str(idx)
        zh = translations.get(sid, "")
        header = f"{idx}\n{ms_to_srt_time(item['start_ms'])} --> {ms_to_srt_time(item['end_ms'])}"
        text = zh.strip() if zh.strip() else item["text"]
        out_blocks.append(f"{header}\n{text}")

    output_srt.write_text("\n\n".join(out_blocks), encoding="utf-8")
    print(f"完成: {output_srt}", flush=True)


def ms_to_srt_time(ms: int) -> str:
    hours, remainder = divmod(ms, 3600000)
    minutes, remainder = divmod(remainder, 60000)
    seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


if __name__ == "__main__":
    main()
