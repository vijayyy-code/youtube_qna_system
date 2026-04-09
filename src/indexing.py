from __future__ import annotations

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from .config import Settings
from .state import VectorStore


def _get_model(settings: Settings) -> SentenceTransformer:
    return SentenceTransformer(
        settings.embedding_model,
        cache_folder=str(settings.cache_dir),
    )


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return matrix / norms


def build_index(chunks: list[str], settings: Settings) -> VectorStore:
    if not chunks:
        raise ValueError("Cannot build vector index with empty chunks.")

    model = _get_model(settings)
    embeddings = model.encode(chunks, convert_to_numpy=True, show_progress_bar=False)
    embeddings = embeddings.astype("float32")
    embeddings = _normalize_rows(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return VectorStore(index=index, chunks=chunks, embeddings_model=model)


def retrieve_context(question: str, vector_store: VectorStore, k: int = 4) -> tuple[list[int], list[float]]:
    query = vector_store.embeddings_model.encode([question], convert_to_numpy=True, show_progress_bar=False)
    query = query.astype("float32")
    query = _normalize_rows(query)

    top_k = min(max(1, k), len(vector_store.chunks))
    scores, indices = vector_store.index.search(query, top_k)
    return indices[0].tolist(), scores[0].tolist()
