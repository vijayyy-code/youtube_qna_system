from __future__ import annotations

import re


TIMESTAMP_PATTERNS = [
    r"\b\d{1,2}:\d{2}(?::\d{2})?\b",
    r"\b\d{2}:\d{2}:\d{2}\.\d{3}\b",
    r"\b\d{2}:\d{2}\.\d{3}\b",
]


def parse_vtt_text(raw_text: str) -> str:
    lines = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.upper().startswith("WEBVTT"):
            continue
        if stripped.startswith("Kind:") or stripped.startswith("Language:"):
            continue
        if "-->" in stripped:
            continue
        if stripped.isdigit():
            continue
        if stripped.startswith("NOTE"):
            continue
        lines.append(stripped)

    deduped_lines: list[str] = []
    prev_norm = ""
    for line in lines:
        norm = re.sub(r"\s+", " ", line).strip().lower()
        if norm and norm != prev_norm:
            deduped_lines.append(line)
        prev_norm = norm

    text = " ".join(deduped_lines)
    text = _collapse_repeated_phrases(text)
    return normalize_text(text)


def _collapse_repeated_phrases(text: str) -> str:
    words = text.split()
    if not words:
        return text

    out: list[str] = []
    i = 0
    n_words = len(words)
    min_ngram = 4
    max_ngram = 18

    while i < n_words:
        max_window = min(max_ngram, (n_words - i) // 2)
        found = 0

        for ngram in range(max_window, min_ngram - 1, -1):
            first = words[i : i + ngram]
            second = words[i + ngram : i + (2 * ngram)]
            if first == second:
                found = ngram
                break

        if found:
            block = words[i : i + found]
            out.extend(block)
            i += found
            while i + found <= n_words and words[i : i + found] == block:
                i += found
        else:
            out.append(words[i])
            i += 1

    return " ".join(out)


def normalize_text(text: str) -> str:
    cleaned = text
    for pattern in TIMESTAMP_PATTERNS:
        cleaned = re.sub(pattern, " ", cleaned)

    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"\[[^\]]*\]", " ", cleaned)
    cleaned = re.sub(r"\([^)]*music[^)]*\)", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def split_into_chunks(
    text: str,
    min_chars: int = 300,
    target_chars: int = 420,
    max_chars: int = 500,
) -> list[str]:
    normalized = normalize_text(text)
    if not normalized:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", normalized)
    chunks: list[str] = []
    current = ""

    def flush_current() -> None:
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(sentence) > max_chars:
            words = sentence.split()
            part = ""
            for word in words:
                candidate = f"{part} {word}".strip()
                if len(candidate) <= max_chars:
                    part = candidate
                else:
                    if part:
                        if current and len(f"{current} {part}") <= max_chars:
                            current = f"{current} {part}".strip()
                        else:
                            flush_current()
                            current = part
                    part = word
            if part:
                if current and len(f"{current} {part}") <= max_chars:
                    current = f"{current} {part}".strip()
                else:
                    flush_current()
                    current = part
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
            if len(current) >= target_chars:
                flush_current()
        else:
            if len(current) >= min_chars:
                flush_current()
                current = sentence
            else:
                flush_current()
                current = sentence

    flush_current()

    merged: list[str] = []
    buffer = ""
    for chunk in chunks:
        if len(chunk) >= min_chars or not merged:
            if buffer:
                merged.append(buffer)
                buffer = ""
            merged.append(chunk)
            continue

        if len(merged[-1]) + len(chunk) + 1 <= max_chars:
            merged[-1] = f"{merged[-1]} {chunk}".strip()
        else:
            buffer = chunk

    if buffer:
        if merged and len(merged[-1]) + len(buffer) + 1 <= max_chars:
            merged[-1] = f"{merged[-1]} {buffer}".strip()
        else:
            merged.append(buffer)

    return [c for c in merged if c.strip()]
