from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    llm_model: str = "llama-3.3-70b-versatile"
    whisper_model: str = "whisper-large-v3"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_min_chars: int = 300
    chunk_target_chars: int = 420
    chunk_max_chars: int = 500
    top_k: int = 5
    data_dir: Path = Path("data")

    @property
    def tmp_dir(self) -> Path:
        return self.data_dir / "tmp"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"


def load_settings() -> Settings:
    load_dotenv()
    groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_api_key:
        raise ValueError("Missing GROQ_API_KEY in environment or .env file.")

    llm_model = os.getenv("GROQ_LLM_MODEL", "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile"
    whisper_model = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3").strip() or "whisper-large-v3"

    settings = Settings(
        groq_api_key=groq_api_key,
        llm_model=llm_model,
        whisper_model=whisper_model,
    )
    settings.tmp_dir.mkdir(parents=True, exist_ok=True)
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    return settings
