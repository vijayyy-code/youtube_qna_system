from __future__ import annotations

import re

from .indexing import retrieve_context
from .state import ChunkHit, VectorStore


def _is_broad_question(question: str) -> bool:
    q = question.lower().strip()
    broad_markers = [
        "what is this video about",
        "what's this video about",
        "main idea",
        "overall",
        "summary",
        "what is pre-mortem",
        "define",
    ]
    return any(marker in q for marker in broad_markers)


def _token_overlap_score(question: str, text: str) -> float:
    q_tokens = set(re.findall(r"[a-zA-Z]{3,}", question.lower()))
    t_tokens = set(re.findall(r"[a-zA-Z]{3,}", text.lower()))
    if not q_tokens or not t_tokens:
        return 0.0
    return len(q_tokens & t_tokens) / len(q_tokens)


def get_relevant_chunks(question: str, vector_store: VectorStore, k: int = 4) -> list[ChunkHit]:
    candidate_k = max(k + 3, k)
    indices, scores = retrieve_context(question, vector_store, k=candidate_k)
    hits: list[ChunkHit] = []
    for idx, score in zip(indices, scores):
        if idx < 0:
            continue
        text = vector_store.chunks[idx]
        overlap = _token_overlap_score(question, text)
        reranked_score = float(score) + (0.2 * overlap)
        hits.append(
            ChunkHit(
                text=text,
                score=reranked_score,
                chunk_id=int(idx),
            )
        )

    hits.sort(key=lambda h: h.score, reverse=True)
    top_hits = hits[:k]

    if _is_broad_question(question):
        summary_hit = next((h for h in hits if h.text.lower().startswith("video summary:")), None)
        if summary_hit and all(h.chunk_id != summary_hit.chunk_id for h in top_hits):
            if top_hits:
                top_hits[-1] = summary_hit
            else:
                top_hits = [summary_hit]
            top_hits.sort(key=lambda h: h.score, reverse=True)

    return top_hits


def basic_context_answer(hits: list[ChunkHit]) -> str:
    if not hits:
        return "No relevant context found."
    parts = [f"[{hit.chunk_id}] {hit.text}" for hit in hits]
    return "\n\n".join(parts)
