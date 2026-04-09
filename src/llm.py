from __future__ import annotations

from pathlib import Path

from groq import Groq

from .config import Settings
from .state import ChunkHit


def _client(settings: Settings) -> Groq:
    return Groq(api_key=settings.groq_api_key)


def _candidate_chat_models(preferred: str) -> list[str]:
    defaults = [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "mixtral-8x7b-32768",
    ]
    ordered = [preferred] + defaults
    seen: set[str] = set()
    unique: list[str] = []
    for model in ordered:
        key = model.strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(key)
    return unique


def _resolve_chat_model(client: Groq, preferred: str) -> str:
    preferreds = _candidate_chat_models(preferred)
    try:
        models = client.models.list()
        ids = [getattr(m, "id", "") for m in getattr(models, "data", [])]
        available = {mid for mid in ids if isinstance(mid, str) and mid}
    except Exception:
        return preferreds[0]

    for model in preferreds:
        if model in available:
            return model

    non_audio = [mid for mid in available if "whisper" not in mid.lower()]
    if non_audio:
        return sorted(non_audio)[0]
    return preferreds[0]


def _build_qa_prompt(question: str, context: str, is_broad: bool, inference_mode: bool) -> str:
    broad_hint = (
        "If the question is broad, summarize the overall theme first, then key points."
        if is_broad
        else "Answer the question directly with enough detail."
    )
    inference_hint = (
        "If the exact answer is not explicitly stated, infer it by combining multiple context chunks. "
        "Prefer a complete explanation over saying 'not mentioned'. "
        "Only say information is unavailable when there is truly no relevant evidence in the context."
        if inference_mode
        else "Ground the answer in the provided context."
    )
    return (
        "You are answering questions about a YouTube video's transcript. "
        "Use only the provided context from the video. "
        "Do not invent facts outside the context. "
        "Respond in 3-5 sentences with clear explanation and key details.\n\n"
        f"{broad_hint}\n"
        f"{inference_hint}\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )


def _is_overly_literal_answer(answer: str) -> bool:
    text = answer.lower()
    weak_patterns = [
        "not explicitly",
        "does not explicitly",
        "not mentioned",
        "does not mention",
        "no mention",
        "not directly stated",
        "isn't stated",
    ]
    return any(pattern in text for pattern in weak_patterns)


def _call_chat_completion(client: Groq, model: str, prompt: str) -> str:
    completion = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": "Answer using only provided transcript context."},
            {"role": "user", "content": prompt},
        ],
    )
    content = completion.choices[0].message.content if completion.choices else None
    if not content:
        raise RuntimeError("Groq LLM returned an empty response.")
    return content.strip()


def transcribe_with_whisper(audio_path: str, settings: Settings) -> str:
    client = _client(settings)
    file_path = Path(audio_path)
    with file_path.open("rb") as audio_file:
        result = client.audio.transcriptions.create(
            file=(file_path.name, audio_file.read()),
            model=settings.whisper_model,
            response_format="verbose_json",
        )

    text = getattr(result, "text", None)
    if text:
        return text.strip()

    if isinstance(result, dict) and "text" in result:
        return str(result["text"]).strip()

    raise RuntimeError("Whisper response did not contain transcript text.")


def answer_question(question: str, context_hits: list[ChunkHit], settings: Settings) -> str:
    if not context_hits:
        return "I could not find relevant context in the processed transcript."

    context_blocks = [f"Chunk {hit.chunk_id} (score={hit.score:.3f}): {hit.text}" for hit in context_hits]
    context = "\n\n".join(context_blocks)

    lower_q = question.lower().strip()
    is_broad = any(
        token in lower_q
        for token in [
            "what is this video about",
            "what's this video about",
            "main idea",
            "summary",
            "overall",
            "about this video",
        ]
    )
    process_markers = [
        "step",
        "steps",
        "process",
        "how does",
        "how do",
        "how it works",
        "training",
        "learn",
    ]
    asks_for_process = any(token in lower_q for token in process_markers)
    inference_mode = asks_for_process

    prompt = _build_qa_prompt(
        question=question,
        context=context,
        is_broad=is_broad,
        inference_mode=inference_mode,
    )

    client = _client(settings)
    model = _resolve_chat_model(client, settings.llm_model)
    try:
        answer = _call_chat_completion(client, model, prompt)
        if _is_overly_literal_answer(answer) and len(context_hits) >= 2:
            retry_prompt = _build_qa_prompt(
                question=question,
                context=context,
                is_broad=is_broad,
                inference_mode=True,
            )
            answer = _call_chat_completion(client, model, retry_prompt)
    except Exception as exc:
        raise RuntimeError(
            f"Groq chat request failed using model '{model}'. "
            "Set GROQ_LLM_MODEL in .env to a model available on your Groq account."
        ) from exc

    return answer


def summarize_transcript(transcript_text: str, settings: Settings) -> str:
    trimmed = transcript_text.strip()
    if not trimmed:
        return ""

    max_chars = 12000
    if len(trimmed) > max_chars:
        trimmed = trimmed[:max_chars]

    prompt = (
        "Summarize this YouTube transcript in 3-4 sentences.\n"
        "Include: 1) overall theme, 2) core method/idea, 3) practical takeaway.\n"
        "Be concise and factual.\n\n"
        f"Transcript:\n{trimmed}"
    )

    client = _client(settings)
    model = _resolve_chat_model(client, settings.llm_model)
    completion = client.chat.completions.create(
        model=model,
        temperature=0.1,
        messages=[
            {"role": "system", "content": "You summarize transcripts accurately and concisely."},
            {"role": "user", "content": prompt},
        ],
    )
    content = completion.choices[0].message.content if completion.choices else None
    return content.strip() if content else ""
