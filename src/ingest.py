from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import re

from yt_dlp import YoutubeDL

from .config import Settings
from .llm import transcribe_with_whisper
from .state import ProcessResult
from .transcript import parse_vtt_text, split_into_chunks


def _extract_video_info(url: str) -> dict:
    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
    }
    with YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=False)


def _preferred_caption_langs(info: dict) -> list[str]:
    subtitles = info.get("subtitles") or {}
    auto_subs = info.get("automatic_captions") or {}
    available = list({*subtitles.keys(), *auto_subs.keys()})

    priority = ["en", "en-US", "en-GB"]
    english_variants = sorted(
        [
            lang
            for lang in available
            if isinstance(lang, str) and lang.lower().startswith("en") and lang not in priority
        ]
    )
    langs = priority + english_variants
    # Keep a short list to reduce subtitle endpoint requests and avoid 429 risk.
    return langs[:5] if langs else ["en"]


def _extract_speaker(info: dict, title: str) -> str:
    # Prefer explicit creator/uploader metadata from YouTube info.
    metadata_candidates = [
        info.get("creator"),
        info.get("artist"),
        info.get("uploader"),
        info.get("channel"),
    ]
    for value in metadata_candidates:
        if isinstance(value, str) and value.strip():
            name = value.strip()
            if name.lower() not in {"ted", "ted talks", "tedx talks"}:
                return name

    # Fallback: parse common title formats like "Topic | Daniel Levitin | TED".
    parts = [p.strip() for p in title.split("|") if p.strip()]
    if len(parts) >= 2:
        candidate = parts[-2]
        if candidate and not candidate.lower().startswith("ted"):
            return candidate

    # Fallback: "Topic - Speaker" style.
    dash_parts = [p.strip() for p in re.split(r"\s[-–—]\s", title) if p.strip()]
    if len(dash_parts) >= 2:
        return dash_parts[-1]

    return "Unknown speaker"


def _download_captions(url: str, video_id: str, tmp_dir: Path, langs: list[str]) -> Path | None:
    outtmpl = str(tmp_dir / "%(id)s.%(ext)s")
    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": langs,
        "subtitlesformat": "vtt",
        "outtmpl": outtmpl,
    }

    try:
        with YoutubeDL(opts) as ydl:
            ydl.extract_info(url, download=True)
    except Exception:
        # Caption download frequently fails due to missing subtitles,
        # language endpoints, or temporary rate limits (e.g., HTTP 429).
        # Caller should fall back to Whisper.
        return None

    candidates = sorted(tmp_dir.glob(f"{video_id}*.vtt"))
    if not candidates:
        return None

    def score(path: Path) -> tuple[int, int]:
        name = path.name.lower()
        # Prefer manual/simple English files over translated or complex variants.
        if name.endswith(f"{video_id.lower()}.en.vtt"):
            return (0, len(name))
        if ".en-us." in name or ".en-gb." in name:
            return (1, len(name))
        if ".en-" in name:
            return (3, len(name))
        if ".en." in name:
            return (2, len(name))
        return (4, len(name))

    candidates.sort(key=score)
    return candidates[0]


def _download_audio(url: str, video_id: str, tmp_dir: Path) -> Path:
    outtmpl = str(tmp_dir / "%(id)s.%(ext)s")
    opts = {
        "quiet": True,
        "no_warnings": True,
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
    }

    with YoutubeDL(opts) as ydl:
        ydl.extract_info(url, download=True)

    candidates = [
        path
        for path in tmp_dir.glob(f"{video_id}.*")
        if path.suffix.lower() not in {".vtt", ".json", ".part"}
    ]
    if not candidates:
        raise RuntimeError("Audio download failed; no audio file was produced.")
    candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
    return candidates[0]


def _cleanup_video_artifacts(video_id: str, tmp_dir: Path) -> None:
    for path in tmp_dir.glob(f"{video_id}*"):
        if path.suffix.lower() in {".vtt", ".part", ".json"}:
            try:
                path.unlink()
            except OSError:
                continue


def process_video(url: str, settings: Settings) -> ProcessResult:
    info = _extract_video_info(url)
    video_id = info.get("id")
    title = info.get("title") or video_id or "Unknown title"
    speaker = _extract_speaker(info, title)
    if not video_id:
        raise RuntimeError("Unable to resolve YouTube video id.")

    caption_langs = _preferred_caption_langs(info)
    caption_path = _download_captions(url, video_id, settings.tmp_dir, caption_langs)

    if caption_path and caption_path.exists():
        transcript_text = parse_vtt_text(caption_path.read_text(encoding="utf-8", errors="ignore"))
        source_type = "captions"
        _cleanup_video_artifacts(video_id, settings.tmp_dir)
    else:
        audio_path = _download_audio(url, video_id, settings.tmp_dir)
        transcript_text = transcribe_with_whisper(str(audio_path), settings)
        source_type = "whisper"

    chunks = split_into_chunks(
        transcript_text,
        min_chars=settings.chunk_min_chars,
        target_chars=settings.chunk_target_chars,
        max_chars=settings.chunk_max_chars,
    )

    return ProcessResult(
        video_id=video_id,
        title=title,
        speaker=speaker,
        transcript_text=transcript_text,
        source_type=source_type,
        chunk_count=len(chunks),
    )


def process_result_to_dict(result: ProcessResult) -> dict:
    return asdict(result)
