# YouTube Video Q&A

Captions-first YouTube transcript Q&A with Whisper fallback, FAISS retrieval, and Groq-powered answers in a multi-turn chat interface.

## What This App Does

- Accepts a YouTube URL
- Tries to fetch English captions first (`en`, `en-US`, `en-GB`, then variants)
- Falls back to Whisper transcription via Groq if captions are unavailable
- Cleans and chunks transcript text
- Builds embeddings with `sentence-transformers/all-MiniLM-L6-v2`
- Stores vectors in a FAISS cosine-similarity index (inner product on normalized vectors)
- Retrieves top chunks for each question
- Answers with Groq LLM using retrieved context only
- Supports continuous chat (`Q1 -> A1 -> Q2 -> A2 -> ...`) per processed video
- Optionally shows retrieval details and source chunks per chat turn

## Implemented So Far (Current State)

### 1) Ingestion Pipeline

- Video metadata extraction with `yt-dlp`
- Speaker inference from metadata/title heuristics
- Captions-first strategy for speed and quality
- Whisper fallback for videos without usable captions

### 2) Transcript Processing

- VTT cleanup (timestamps, headers, notes, duplicate lines removed)
- Text normalization and repeated-phrase collapse
- Sentence-based chunking with min/target/max char thresholds

### 3) Retrieval

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- FAISS `IndexFlatIP` with normalized vectors
- Retrieval reranking using token-overlap bonus
- Broad-question handling that prioritizes a generated "Video summary" chunk

### 4) Answering

- Uses Groq chat model (configurable)
- Grounded answers from retrieved chunks
- Summary generation used for broad-question retrieval quality

### 5) Chat UX Improvements

- Streamlit chat-style UI with `st.chat_input` and chat bubbles
- Preserves full conversation history within session
- Clears chat history when a new video is processed
- Retrieval context is optional via `Show retrieval details`

### 6) Smart Inference Upgrade (Recent Fix)

To avoid weak literal responses like "not explicitly mentioned" when relevant context exists:

- Prompt now instructs model to infer by combining chunks when explicit wording is missing
- Process/steps/training questions automatically trigger inference mode
- Overly-literal answers are detected
- Automatic retry runs with stronger inference instructions

This moves behavior from basic extractive RAG toward smarter synthesized RAG while staying grounded in retrieved context.

## Tech Stack

- Python 3.10+
- Streamlit
- Groq API (`groq`)
- `yt-dlp`
- `sentence-transformers`
- `faiss-cpu`
- `numpy`
- `python-dotenv`

## Project Structure

```text
app.py
requirements.txt
src/
  config.py      # env loading + settings
  ingest.py      # metadata/captions/audio pipeline
  transcript.py  # VTT parsing, cleanup, chunking
  indexing.py    # embeddings + FAISS index + retrieval
  qa.py          # retrieval reranking + basic context formatter
  llm.py         # Groq transcription + answer/summarize logic
  state.py       # dataclasses (ProcessResult, ChunkHit, VectorStore)
  ui.py          # Streamlit UI and chat flow
data/
  tmp/           # temporary artifacts
  cache/         # model cache
```

## Setup

### 1) Create/activate virtual environment

Windows (PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2) Install dependencies

```powershell
pip install -r requirements.txt
```

### 3) Configure environment

Create `.env` in project root:

```env
GROQ_API_KEY=your_groq_api_key_here
# Optional overrides
GROQ_LLM_MODEL=llama-3.3-70b-versatile
GROQ_WHISPER_MODEL=whisper-large-v3
```

### 4) Run app

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit.

## How To Use

1. Paste a YouTube URL.
2. Click `Process Video`.
3. Wait for status logs:
   - metadata fetch
   - captions or whisper source
   - chunking
   - summary chunk
   - embeddings + FAISS index
4. Ask questions in the chat box.
5. Ask follow-up questions naturally; chat history remains in order.
6. Enable `Show retrieval details` if you want per-turn context and chunk scores.

## Configuration Notes

Defaults are defined in `src/config.py`:

- `llm_model`: `llama-3.3-70b-versatile`
- `whisper_model`: `whisper-large-v3`
- `embedding_model`: `sentence-transformers/all-MiniLM-L6-v2`
- chunk sizes: min `300`, target `420`, max `500`
- `top_k`: `5` (UI slider lets you choose 3 to 8)

## Known Behaviors

- Chat history is session-local (in-memory `st.session_state`) and resets on refresh/restart.
- Reprocessing the same URL in same session reuses cached in-session index when available.
- If captions are unavailable or fail, transcription falls back to Whisper.
- Speaker extraction uses metadata/title heuristics and may be `Unknown speaker` in some videos.

## Troubleshooting

### "Missing GROQ_API_KEY"

Add `GROQ_API_KEY` to `.env` and restart Streamlit.

### UI not updating after code changes

`app.py` uses:

```python
os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "auto")
```

If still stale, restart Streamlit process.

### Slow first run

Expected while embedding model downloads to `data/cache`.

### Weak/overly literal answers

The app now includes inference-mode retry logic. If needed, increase retrieval depth (`k`) and ask more specific follow-up questions.

## Future Improvements

- Persistent chat history storage (SQLite/JSON per video)
- Citation-style inline chunk references in final answers
- Confidence labels (`Direct`, `Inferred from multiple chunks`)
- Hybrid retrieval (dense + keyword/BM25)
- Better speaker extraction via channel metadata enrichment

---

Built as a practical, grounded YouTube RAG assistant with a chat-first UX and inference-aware answering.
