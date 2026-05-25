#!/usr/bin/env python3
from __future__ import annotations

import os
import re
import shutil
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
SENTENCE_ENDINGS = tuple("。.!！？!?…♪")
CLOSING_PUNCTUATION = "」』）)]】》〉\"'”’"
USE_RICH = Console is not None and Progress is not None and sys.stderr.isatty()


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


def terminal_bar(percent: int, width: int) -> str:
    pct = max(0, min(100, percent))
    filled = round(width * pct / 100)
    return "━" * filled + "╺" + "━" * max(0, width - filled - 1) if pct < 100 else "━" * width


def format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class TerminalProgress:
    def __init__(self, label: str, *, total: int) -> None:
        self.label = label
        self.total = max(1, total)
        self.completed = 0
        self.started = time.monotonic()
        self.last_bucket: int | None = None

    def update(self, completed: int, *, label: str | None = None, done: bool = False, force: bool = False) -> None:
        self.completed = max(0, min(self.total, completed))
        if label is not None:
            self.label = label
        pct = int(self.completed * 100 / self.total)
        elapsed = format_duration(time.monotonic() - self.started)
        bar_width = max(10, min(24, ui_width() - len(self.label) - 28))
        suffix = " done" if done else ""
        line = f"{self.label:<16} {terminal_bar(pct, bar_width)} {pct:>3}%  {self.completed}/{self.total}  {elapsed}{suffix}"
        if sys.stderr.isatty():
            sys.stderr.write("\r" + line + "\033[K")
            if done:
                sys.stderr.write("\n")
            sys.stderr.flush()
            return
        bucket = pct // 10
        if force or done or bucket != self.last_bucket:
            print(line, flush=True)
            self.last_bucket = bucket

    def finish(self) -> None:
        self.update(self.total, done=True, force=True)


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


def sentence_complete(text: str) -> bool:
    cleaned = text.strip()
    while cleaned and cleaned[-1] in CLOSING_PUNCTUATION:
        cleaned = cleaned[:-1].rstrip()
    return bool(cleaned) and cleaned.endswith(SENTENCE_ENDINGS)


def build_sentence_groups(translatable: list[dict]) -> list[list[dict]]:
    dialogue_gap_ms = int(float(os.getenv("TRANSLATE_DIALOGUE_GAP_SECONDS", "2.0")) * 1000)
    hard_gap_ms = int(float(os.getenv("TRANSLATE_HARD_GAP_SECONDS", "6.0")) * 1000)
    split_by_sentence = env_bool("TRANSLATE_SENTENCE_SPLIT", True)
    groups = []
    current_group = []
    for item in translatable:
        if not current_group:
            current_group.append(item)
        else:
            gap = item["start_ms"] - current_group[-1]["end_ms"]
            previous_complete = sentence_complete(current_group[-1]["text"])
            if gap > hard_gap_ms or (gap > dialogue_gap_ms and (not split_by_sentence or previous_complete)):
                groups.append(current_group)
                current_group = [item]
            else:
                current_group.append(item)
        if split_by_sentence and sentence_complete(item["text"]):
            groups.append(current_group)
            current_group = []
    if current_group:
        groups.append(current_group)
    return groups


def build_translation_batches(translatable: list[dict]) -> list[list[dict]]:
    if env_bool("TRANSLATE_FULL_TEXT_FIRST", False):
        return [translatable]
    target_tokens = translation_target_tokens()
    max_batch_size = env_int("TRANSLATE_MAX_BATCH_SIZE", 80)
    segments = []
    for group in build_sentence_groups(translatable):
        segments.extend(split_oversized_group(group, target_tokens, max_batch_size))

    batches = []
    current_batch = []
    current_tokens = 0
    for seg in segments:
        seg_tokens = sum(estimate_tokens(item["text"]) for item in seg)
        would_exceed_tokens = current_tokens + seg_tokens > target_tokens
        would_exceed_size = len(current_batch) + len(seg) > max_batch_size
        if current_batch and (would_exceed_tokens or would_exceed_size):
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


def split_oversized_group(group: list[dict], target_tokens: int, max_batch_size: int) -> list[list[dict]]:
    chunks = []
    current = []
    current_tokens = 0
    for item in group:
        item_tokens = estimate_tokens(item["text"])
        would_exceed_tokens = current and current_tokens + item_tokens > target_tokens
        would_exceed_size = len(current) >= max_batch_size
        if would_exceed_tokens or would_exceed_size:
            chunks.append(current)
            current = []
            current_tokens = 0
        current.append(item)
        current_tokens += item_tokens
    if current:
        chunks.append(current)
    return chunks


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
        return translate_batch_stream(client, batch, previous_context, next_context, progress_callback, **kwargs)
    else:
        response = client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content or ""
        return parse_translation_response(content)


def translate_batch_stream(
    client: OpenAI,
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

    print_status(f"批次缺失 {len(missing)}/{len(batch_ids)}，拆小补翻缺失片段。", style="yellow")
    missing_items = [item for item in batch if item["sid"] in missing]
    retry_result = translate_missing_in_chunks(client, model, missing_items, previous_context, next_context)
    result.update(retry_result)
    retry_missing = batch_ids - set(result.keys())
    if retry_missing:
        retry_items = [item for item in batch if item["sid"] in retry_missing]
        result.update(translate_one_by_one(client, model, retry_items, previous_context, next_context))
    return result


def translate_missing_in_chunks(
    client: OpenAI,
    model: str,
    items: list[dict],
    previous_context: list[dict],
    next_context: list[dict],
) -> dict[str, str]:
    chunk_size = max(1, env_int("TRANSLATE_RETRY_BATCH_SIZE", 24))
    result: dict[str, str] = {}
    for start in range(0, len(items), chunk_size):
        chunk = items[start:start + chunk_size]
        translated = translate_batch(client, model, chunk, previous_context, next_context, None)
        result.update({sid: text for sid, text in translated.items() if sid in {item["sid"] for item in chunk}})
    return result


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
                    progress.update(
                        task_id,
                        advance=delta,
                        description=(
                            f"中文字幕翻译 {batch_index}/{total_batches} "
                            f"({batch[0]['sid']}-{batch[-1]['sid']} / {total}, "
                            f"已返回 {done}/{len(batch)}, 当前 {current_id})"
                        ),
                    )

                progress.update(
                    task_id,
                    description=(
                        f"中文字幕翻译 {batch_index}/{total_batches} "
                        f"({batch[0]['sid']}-{batch[-1]['sid']} / {total}, 已返回 0/{len(batch)})"
                    ),
                )
                result = translate_batch_resilient(
                    client,
                    model,
                    batch,
                    previous_context=previous_context,
                    next_context=next_context,
                    progress_callback=update_batch_progress,
                )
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
    warn_duplicate_translations(translatable, translations)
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
