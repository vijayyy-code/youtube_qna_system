from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ProcessResult:
    video_id: str
    title: str
    speaker: str
    transcript_text: str
    source_type: str  # captions | whisper
    chunk_count: int


@dataclass
class ChunkHit:
    text: str
    score: float
    chunk_id: int


@dataclass
class VectorStore:
    index: Any
    chunks: list[str]
    embeddings_model: Any
