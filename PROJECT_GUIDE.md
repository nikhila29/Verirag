# VeriRAG — Project Guide (Plain-English Walkthrough)

This document explains **what this project is**, **how it works end to end**, and **what every folder and file does** — written for your own understanding, so you can explain any part of it confidently in an interview.

---

## 1. What is this project?

VeriRAG is a **Retrieval-Augmented Generation (RAG)** application. In simple terms:

> You upload documents. You ask a question. The system finds the most relevant passages from your documents, writes an answer **based only on those passages**, cites its sources like `[1]` `[2]`, and then **checks its own answer** to measure how trustworthy it is.

Most RAG demos stop at "find passages, generate answer." This project adds three things that real production systems need:

1. **Hybrid retrieval** — two different search techniques combined, so relevant passages aren't missed.
2. **Confidence gating** — if the search results are weak, the system *refuses to answer* instead of making something up.
3. **Self-verification** — after generating an answer, every sentence is scored against the source passages. If a sentence has no support in the documents, the score drops and the UI flags it.

It is split into two applications that talk over HTTP:

- **Backend** — a FastAPI server. All the intelligence lives here: indexing, searching, answering, verifying, metrics.
- **Frontend** — a Streamlit web app. Chat interface, source viewer, and an analytics dashboard.

This separation matters: the backend is a standalone REST API that any client (a React app, a mobile app, another service) could use — the Streamlit UI is just one consumer of it.

---

## 2. How a question flows through the system

When you type a question in the chat, this happens, in order:

```
Question
   │
   ▼
1. RETRIEVAL      Search all indexed chunks two ways:
                  · BM25       → keyword/lexical matching
                  · TF-IDF     → cosine similarity ("meaning overlap")
                  Merge both ranked lists with Reciprocal Rank Fusion (RRF).
   │
   ▼
2. CONFIDENCE     Is the best match strong enough?
   GATE           · No  → return a polite refusal. STOP. (no hallucination)
                  · Yes → continue.
   │
   ▼
3. GENERATION     Compose an answer from the retrieved passages, with
                  [1] [2] citations. Three interchangeable strategies,
                  tried in order (automatic fallback chain):
                  · Hosted LLM API (if an API key is set) → streamed
                    token by token
                  · Open-source models on Groq's hosted API (if a
                    GROQ_API_KEY is set) → e.g. gpt-oss-120b, fast
                    and free-tier friendly
                  · Open-source model via Ollama (if a local Ollama
                    server is running) → Llama 3 / Mistral / Qwen,
                    free and private, no key needed
                  · Extractive mode (always available) → the most
                    relevant sentences are selected and stitched
                    together, fully offline
   │
   ▼
4. VERIFICATION   Split the answer into sentences. Score each sentence
                  against the retrieved passages (cosine similarity).
                  → faithfulness score (0–1) and a verdict:
                    grounded / partially_grounded / ungrounded
   │
   ▼
5. METRICS        Record timings for every stage, the verdict, and the
                  confidence — powers the Analytics dashboard.
```

The answer is streamed to the browser using **Server-Sent Events (SSE)**: first the sources arrive, then the answer tokens one by one, then the final verification report. This is why the answer appears word-by-word instead of after a long pause.

---

## 3. Folder and file walkthrough

```
VeriRAG/
├── backend/                  ← the FastAPI application (the "brain")
│   ├── main.py
│   ├── config.py
│   ├── schemas.py
│   ├── store.py
│   ├── metrics.py
│   └── services/
│       ├── chunking.py
│       ├── retrieval.py
│       ├── generation.py
│       └── evaluation.py
├── frontend/
│   └── app.py                ← the Streamlit web UI
├── tests/                    ← 19 automated tests
├── sample_docs/              ← seed documents for the demo
├── data/                     ← runtime storage (created automatically)
├── scripts_seed.py
├── conftest.py
├── Makefile
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── PROJECT_GUIDE.md          ← this file
```

### `backend/main.py` — the API and the pipeline conductor

The heart of the backend. It does three jobs:

1. **Defines every HTTP endpoint**: uploading documents (`POST /documents/upload`, `POST /documents/text`), listing/deleting them, asking questions (`POST /query` and the streaming `POST /query/stream`), plus `/metrics` and `/health`.
2. **Orchestrates the pipeline** (`_run_pipeline`): calls retrieval → gate → generation → verification in order and times each stage with `time.perf_counter()`.
3. **Startup wiring** (the `lifespan` function): when the server boots, it creates the document store, the metrics registry, and picks the generation strategy — these live on `app.state` and are handed to endpoints through FastAPI's dependency injection (`Depends`).

Interview point: dependency injection means endpoints never construct their own dependencies — tests can swap in temporary stores easily.

### `backend/config.py` — configuration

A `pydantic-settings` class. Every tunable knob lives here: which model to use, how many chunks to retrieve (`top_k`), the refusal threshold (`min_confidence`), chunk size/overlap, where to persist data. Values come from environment variables prefixed `VERIRAG_` or a `.env` file — nothing is hard-coded, which is standard 12-factor app practice.

### `backend/schemas.py` — the API contract

Pydantic models for every request and response: `QueryIn`, `QueryOut`, `SourceChunk`, `EvaluationReport`, `StageTimings`, etc. FastAPI uses these to **validate input automatically** (a question longer than 2000 chars is rejected before your code runs) and to **generate the interactive docs** at `/docs`. Think of this file as the typed contract between backend and frontend.

### `backend/store.py` — document storage + search indexes

The `DocumentStore` class owns all data:

- Splits every uploaded document into **chunks** (via `chunking.py`) and keeps them in memory.
- Builds **two search indexes** over the chunks: a BM25 index (keyword search) and a TF-IDF matrix (similarity search). Both are rebuilt whenever a document is added or deleted.
- **Persists** documents and chunks through a pluggable backend: **MongoDB** (local or Atlas) when `VERIRAG_MONGO_URI` is set, otherwise a JSON file at `data/store.json`. Either way, documents survive a server restart. If Mongo is configured but unreachable, it logs a warning and falls back to the file so the app still boots.
- Uses a **thread lock** so concurrent requests can't corrupt the indexes mid-rebuild.
- Note: the search **indexes always stay in memory** — the database stores the raw text, not the vectors. Rebuilding indexes from stored chunks at startup takes milliseconds at this scale.

Interview point: this class is the single seam for scaling. At demo scale, rebuilding indexes takes milliseconds. For millions of chunks you would reimplement this same interface against a real vector database (Qdrant, pgvector, Pinecone) — nothing else in the codebase would change.

### `backend/metrics.py` — observability

A small in-memory registry. Every query appends a record: timestamp, question, per-stage latencies, faithfulness, verdict, whether it was refused. `snapshot()` computes aggregates — averages, p95 latency, refusal count — that the Analytics tab displays. It uses a `deque(maxlen=500)` so memory can never grow unbounded.

### `backend/services/chunking.py` — cutting documents into pieces

Why chunk at all? Search works badly on whole documents (too much noise) and badly on single sentences (too little context). This module:

- Splits text on **paragraph boundaries** first, packing paragraphs together up to ~900 characters.
- Oversized paragraphs fall back to **sentence-level packing**.
- Consecutive chunks share a **~150-character overlap**, so a fact that sits exactly on a chunk boundary is still findable in at least one chunk.

Also contains `split_sentences()` — a lightweight regex sentence splitter used across the project (no heavy NLP model needed).

### `backend/services/retrieval.py` — hybrid search

The most technically interesting file. Two retrievers run on every query:

- **BM25** — classic keyword ranking. Great at exact terms: names, error codes, acronyms.
- **TF-IDF cosine similarity** — vector-based overlap. Better at paraphrased questions.

Their score scales are incompatible (BM25 is unbounded, cosine is 0–1), so instead of mixing scores, the results are merged by **Reciprocal Rank Fusion (RRF)**: each chunk gets `1/(60 + rank)` from each list, summed. Only *positions* matter, never raw scores — that's why RRF needs no calibration and is what Elasticsearch and Weaviate ship for hybrid search.

Also defines `retrieval_confidence()` — the best cosine similarity across retrieved chunks — which the pipeline compares against the threshold to decide whether to refuse.

### `backend/services/generation.py` — writing the answer

Three answer-writing strategies behind **one shared interface** (`stream()` yielding text pieces), chained as automatic fallbacks:

- **Hosted LLM generator** — when an API key is configured, sends the retrieved passages plus strict rules ("answer ONLY from the passages, cite with [n], say you don't know if the context lacks the answer") to an external language-model API and streams the response.
- **Groq generator** — when a `GROQ_API_KEY` is set, the same prompt goes to an open-source model (e.g. `openai/gpt-oss-120b`) hosted on Groq's very fast, free-tier-friendly API.
- **Open-source generator (Ollama)** — if a local [Ollama](https://ollama.com) server is running, the same prompt goes to an open-source model (Llama 3, Mistral, Qwen, ...) running on your own machine. Free, private, no key. The backend auto-detects the server at startup and even picks whichever model you have pulled.
- **Extractive generator** — the last-resort tier: ranks every sentence in the retrieved chunks by similarity to the question, picks the top ones, keeps them in document order, deduplicates near-copies caused by chunk overlap, strips markdown headings, and attaches citations. Fully offline and deterministic — it can never fail.

A small `FallbackGenerator` wrapper tries them in that order. If the hosted API errors *during* a request (rate limit, outage, bad key), the next tier answers instead — the user gets a degraded answer, never an error page.

Interview point: this is the **strategy pattern** plus **graceful degradation**. The pipeline, the streaming endpoint, and the tests don't know or care which strategy is active — swapping or adding providers means writing one new class.

### `backend/services/evaluation.py` — the self-verification step

This is the project's signature feature. After an answer is generated:

1. Citations like `[1]` are stripped and the answer is split into sentences.
2. All answer sentences and all context sentences are vectorized together (TF-IDF).
3. Each answer sentence gets the **max cosine similarity to any context sentence** — its "support score."
4. **Faithfulness** = the average support score. A fabricated sentence has no supporting context sentence, so it drags the average down.
5. Thresholds map faithfulness to a verdict: `grounded` (≥0.35), `partially_grounded` (≥0.15), `ungrounded`.

It also computes **answer relevance** — did the answer actually address the question?

Interview point: this is a deterministic, free, millisecond-fast *proxy* for hallucination detection — ideal for running on 100% of queries and inside CI tests. A model-based judge (RAGAS-style) could replace it behind the same function signature when budget allows.

### `frontend/app.py` — the Streamlit UI

One file, three areas:

- **Sidebar** — backend health/mode indicator, file uploader (`.txt`/`.md`/`.pdf`), list of indexed documents with delete buttons, and a top-k slider.
- **Chat tab** — a chat interface backed by `st.session_state` history. When you ask a question it opens the backend's SSE stream, renders tokens live with `st.write_stream`, then shows the verification card (verdict, faithfulness, confidence, latency) and an expandable Sources panel showing each cited chunk with its BM25/vector ranks.
- **Analytics tab** — pulls `/metrics` and renders KPI tiles, a latency-by-stage bar chart, a faithfulness-over-time line chart, and a table of recent queries.

Note the frontend contains **zero AI logic** — it is purely a client of the REST API.

### `tests/` — the automated test suite (19 tests)

| File | What it proves |
|---|---|
| `test_chunking.py` | Chunks respect the size limit, no content is lost, huge paragraphs still split |
| `test_retrieval.py` | The relevant document ranks first; off-topic queries score lower confidence; empty store is safe; fused scores are sorted |
| `test_evaluation.py` | A grounded answer scores high faithfulness; a fabricated answer scores low; empty inputs don't crash |
| `test_api.py` | Full HTTP tests: health, document lifecycle, a grounded cited answer, the refusal gate on nonsense queries, the SSE event sequence (`sources → token → done`), metrics accumulation |

Run with `pytest -q`. The API tests use FastAPI's `TestClient` — no server process needed.

### The remaining files

| File | Purpose |
|---|---|
| `sample_docs/*.md` | Three seed articles (transformer architectures, RAG in production, LLM deployment) so the demo has content to search immediately |
| `data/store.json` | Runtime persistence — created automatically, ignored by git |
| `scripts_seed.py` | Posts the sample docs to the running backend (`python scripts_seed.py`) |
| `conftest.py` | Empty marker file; its presence makes pytest put the project root on `sys.path` so `backend.*` imports work in tests |
| `Makefile` | Shortcuts: `make install / backend / frontend / seed / test` |
| `requirements.txt` | All Python dependencies |
| `.env.example` | Template of the environment variables (copy to `.env`) |
| `.gitignore` | Keeps the venv, caches, `.env`, and runtime data out of git |
| `README.md` | Feature overview, quickstart, VS Code setup, API table, design decisions |

---

## 4. Key terms in one line each

- **RAG** — retrieve relevant text first, then generate an answer grounded in it, instead of relying on a model's memorized knowledge.
- **Chunk** — a ~900-character piece of a document; the unit that gets indexed and retrieved.
- **BM25** — a keyword-frequency ranking algorithm; the backbone of classic search engines.
- **TF-IDF** — represents text as weighted word-count vectors; similar texts get similar vectors.
- **Cosine similarity** — measures the angle between two vectors; 1 = same direction (very similar), 0 = unrelated.
- **RRF (Reciprocal Rank Fusion)** — merges multiple ranked lists using positions only: `score = Σ 1/(60 + rank)`.
- **Confidence gating** — refusing to answer when retrieval quality is below a threshold.
- **Faithfulness** — the fraction of the answer that is actually supported by the retrieved passages.
- **SSE (Server-Sent Events)** — a simple HTTP streaming format; the server pushes events over one long-lived response.
- **Strategy pattern** — interchangeable implementations behind one interface; used here for the two generation modes.
- **Dependency injection** — components receive their dependencies from outside instead of creating them; makes testing easy.

---

## 5. Questions you should be able to answer after reading this

1. Why two retrievers instead of one? *(each catches what the other misses: keywords vs. paraphrases)*
2. Why fuse with RRF instead of adding the scores? *(incompatible score scales; ranks need no calibration)*
3. Why gate before generation instead of fixing bad answers after? *(cheaper, and turns silent failures into a measurable refusal rate)*
4. Why do chunks overlap? *(facts on a chunk boundary would otherwise be split across two chunks and match neither)*
5. How does the system detect a hallucinated sentence? *(no context sentence supports it → low max-similarity → low faithfulness)*
6. Why does the demo work without any API key? *(the extractive strategy composes answers from the retrieved sentences themselves)*
7. What would you change to handle 10 million documents? *(replace `DocumentStore` with a vector DB + proper embeddings, add a reranker, move ingestion to a queue)*
