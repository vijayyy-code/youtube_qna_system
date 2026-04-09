from __future__ import annotations

import re

import streamlit as st

from .config import load_settings
from .indexing import build_index
from .ingest import process_video
from .llm import answer_question, summarize_transcript
from .qa import basic_context_answer, get_relevant_chunks
from .transcript import split_into_chunks


def _init_state() -> None:
    defaults = {
        "settings": None,
        "processed_url": "",
        "process_result": None,
        "chunks": [],
        "vector_store": None,
        "last_hits": [],
        "last_basic_answer": "",
        "last_answer": "",
        "status_log": [],
        "chat_history": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _push_status(message: str) -> None:
    st.session_state.status_log.append(message)


def _render_status() -> None:
    if not st.session_state.status_log:
        return
    st.markdown("### Processing Status")
    for entry in st.session_state.status_log[-8:]:
        st.write(f"- {entry}")


def _process_video_clicked(url: str) -> None:
    settings = st.session_state.settings
    st.session_state.status_log = []

    if st.session_state.processed_url == url and st.session_state.vector_store is not None:
        _push_status("Using cached in-session transcript/index for this video.")
        return

    with st.spinner("Processing video..."):
        _push_status("Fetching video metadata and trying English captions...")
        result = process_video(url, settings)

        _push_status(f"Transcript source: {result.source_type}")
        chunks = split_into_chunks(
            result.transcript_text,
            min_chars=settings.chunk_min_chars,
            target_chars=settings.chunk_target_chars,
            max_chars=settings.chunk_max_chars,
        )
        _push_status(f"Chunking complete: {len(chunks)} chunks")

        try:
            summary = summarize_transcript(result.transcript_text, settings)
            if summary:
                chunks = [f"Video summary: {summary}"] + chunks
                _push_status("Added summary chunk for better broad-question retrieval")
        except Exception:
            _push_status("Skipped summary chunk (LLM summary unavailable)")

        vector_store = build_index(chunks, settings)
        _push_status("Embeddings + FAISS index built")

    st.session_state.processed_url = url
    st.session_state.process_result = result
    st.session_state.chunks = chunks
    st.session_state.vector_store = vector_store
    st.session_state.last_hits = []
    st.session_state.last_basic_answer = ""
    st.session_state.last_answer = ""
    st.session_state.chat_history = []


def _ask_question_clicked(question: str) -> None:
    settings = st.session_state.settings
    vector_store = st.session_state.vector_store

    if vector_store is None:
        st.error("Process a video first.")
        return

    if not question.strip():
        st.error("Enter a question.")
        return

    result = st.session_state.process_result
    lower_q = question.lower().strip()
    asks_speaker = bool(re.search(r"\b(who|speaker|presenter|talker)\b", lower_q)) and (
        "video" in lower_q or "talk" in lower_q or "speaker" in lower_q or "who is" in lower_q
    )
    if asks_speaker and result is not None:
        speaker = result.speaker or "Unknown speaker"
        st.session_state.last_hits = []
        st.session_state.last_basic_answer = "Answered from video metadata."
        answer = (
            f"The speaker in this video is {speaker}. "
            f'Title metadata: "{result.title}".'
        )
        st.session_state.last_answer = answer
        st.session_state.chat_history.append(
            {
                "question": question,
                "answer": answer,
                "basic_answer": st.session_state.last_basic_answer,
                "hits": [],
            }
        )
        return

    with st.spinner("Searching transcript and generating answer..."):
        hits = get_relevant_chunks(question, vector_store, k=st.session_state.get("retrieval_k", settings.top_k))
        basic_answer = basic_context_answer(hits)
        final_answer = answer_question(question, hits, settings)

    st.session_state.last_hits = hits
    st.session_state.last_basic_answer = basic_answer
    st.session_state.last_answer = final_answer
    st.session_state.chat_history.append(
        {
            "question": question,
            "answer": final_answer,
            "basic_answer": basic_answer,
            "hits": hits,
        }
    )


def run_app() -> None:
    st.set_page_config(page_title="YouTube Video Q&A", layout="wide")
    _init_state()

    if st.session_state.settings is None:
        try:
            st.session_state.settings = load_settings()
        except Exception as exc:
            st.error(f"Configuration error: {exc}")
            st.stop()

    st.title("YouTube Video Q&A")
    st.caption("Captions-first ingestion with Whisper fallback, FAISS retrieval, and Groq LLM answers.")

    url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
    col1, col2 = st.columns([1, 2])

    with col1:
        process_clicked = st.button("Process Video", type="primary")

    with col2:
        show_details = st.toggle("Show retrieval details", value=False)

    st.session_state.retrieval_k = st.slider("Retrieval depth (k)", min_value=3, max_value=8, value=5)

    if process_clicked:
        if not url.strip():
            st.error("Enter a valid YouTube URL.")
        else:
            try:
                _process_video_clicked(url.strip())
            except Exception as exc:
                st.error(f"Video processing failed: {exc}")

    _render_status()

    result = st.session_state.process_result
    if result is not None:
        st.markdown("### Transcript")
        st.write(
            f"**Title:** {result.title}  \\\n**Speaker:** {result.speaker}  \\\n**Source:** {result.source_type}  \\\n**Chunks:** {result.chunk_count}"
        )

        preview_chars = 1200
        preview = result.transcript_text[:preview_chars]
        if len(result.transcript_text) > preview_chars:
            preview += "..."

        st.text_area("Transcript Preview", value=preview, height=180)
        with st.expander("View full transcript"):
            st.write(result.transcript_text)

        sample_chunks = st.session_state.chunks[:3]
        if sample_chunks:
            st.markdown("### Chunk Samples")
            for idx, chunk in enumerate(sample_chunks):
                st.write(f"[{idx}] {chunk}")

    st.markdown("### Chat")
    if not st.session_state.chat_history:
        st.caption("Ask anything about the processed video. Follow-up questions are supported.")

    for turn_idx, turn in enumerate(st.session_state.chat_history, start=1):
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            st.write(turn["answer"])
            if show_details:
                with st.expander(f"Retrieved Context (Turn {turn_idx})", expanded=False):
                    st.code(turn["basic_answer"])
                    if turn["hits"]:
                        st.markdown("Source Chunks")
                        for hit in turn["hits"]:
                            st.write(f"Chunk {hit.chunk_id} | score={hit.score:.3f}")
                            st.write(hit.text)
                            st.divider()

    prompt = st.chat_input(
        "Ask a question about this video...",
        disabled=st.session_state.vector_store is None,
    )
    if prompt:
        try:
            _ask_question_clicked(prompt)
            st.rerun()
        except Exception as exc:
            st.error(f"Question processing failed: {exc}")
