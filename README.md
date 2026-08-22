# 🛡️ VeriRAG — Self-Verifying RAG Platform

A production-style **Retrieval-Augmented Generation** system that doesn't just answer questions — it **verifies its own answers** and refuses to hallucinate.

**Stack:** Python · FastAPI · Streamlit · Anthropic Claude API · open-source LLMs via Ollama · scikit-learn · rank-bm25 · pytest

```
┌─────────────┐   SSE stream    ┌──────────────────────────────────────────┐
│  Streamlit   │ ◄────────────── │                FastAPI                   │
│  frontend    │                 │                                          │
│              │  REST           │  1. Hybrid retrieval (BM25 + TF-IDF)     │
│  · chat UI   │ ──────────────► │     fused with Reciprocal Rank Fusion    │
│  · citations │                 │  2. Confidence gate (refuse > guess)     │
│  · analytics │                 │  3. Generation — Claude API → Ollama     │
│    dashboard │                 │     (open-source) → extractive fallback  │
└─────────────┘                 │  4. Self-verification — per-sentence     │
                                │     faithfulness scoring vs. context     │
                                │  5. Metrics registry (latency, verdicts) │
                                └──────────────────────────────────────────┘
```

## What makes it more than a "chat with your docs" demo

1. **Hybrid retrieval with Reciprocal Rank Fusion** — BM25 (lexical) and TF-IDF cosine
   (vector) rankings are fused rank-wise with RRF, the same technique Elasticsearch and
   Weaviate ship for hybrid search. No score-scale calibration needed.
2. **Hallucination detection** — every generated sentence is scored against the retrieved
   context; the answer gets a `faithfulness` score and a verdict
   (`grounded` / `partially_grounded` / `ungrounded`) shown in the UI.
3. **Confidence gating** — when the best retrieval similarity falls below a threshold, the
   system *refuses* instead of letting the model improvise. Off-topic questions are gated,
   not hallucinated.
4. **Token-level streaming over SSE** — FastAPI streams `sources → token* → done` events;
   Streamlit renders them with `st.write_stream`, so time-to-first-token stays low.
5. **Four-tier generation fallback** — tries the Claude API (if `ANTHROPIC_API_KEY` is set),
   then **open-source models on Groq's hosted API** (if `GROQ_API_KEY` is set), then a
   local **open-source model via Ollama** (auto-detected, free, no key), then a
   deterministic offline extractive composer. If a provider errors at request time,
   the next tier takes over automatically — a query can never fail because a
   provider is down.
   The demo always runs, even fully offline.
6. **Built-in observability** — per-stage latency (retrieval / generation / verification),
   p95 latency, faithfulness trends, and gate rates in a live dashboard.
7. **Tested** — 19 pytest cases covering chunking, retrieval ranking, faithfulness scoring,
   the REST surface, SSE streaming, and the confidence gate.

## Quickstart (macOS / Linux with make)

```bash
cd VeriRAG
make install                 # creates .venv and installs dependencies

# terminal 1 — API
make backend                 # http://localhost:8000  (docs at /docs)

# terminal 2 — seed sample docs, then UI
make seed
make frontend                # http://localhost:8501
```

Optional — enable LLM mode:

```bash
cp .env.example .env         # then set ANTHROPIC_API_KEY in your shell
export ANTHROPIC_API_KEY=sk-ant-...
```

Run tests: `make test`

## Clone & run in VS Code (step by step)

### 1. Clone

```bash
git clone https://github.com/<your-username>/VeriRAG.git
cd VeriRAG
```

### 2. Open in VS Code

```bash
code .
```

(or VS Code → **File → Open Folder…** → select the `VeriRAG` folder)

### 3. Create the virtual environment & install dependencies

Open the integrated terminal (`` Ctrl+` `` / **Terminal → New Terminal**) and run:

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Then tell VS Code to use this interpreter: `Ctrl+Shift+P` → **Python: Select Interpreter** → pick `.venv`.

### 4. Start the backend (terminal 1)

```bash
uvicorn backend.main:app --reload --port 8000
```

API is now at http://localhost:8000 — interactive docs at http://localhost:8000/docs

### 5. Seed sample documents + start the frontend (terminal 2)

Open a second terminal (the ➕ split-terminal button), activate `.venv` the same way, then:

```bash
python scripts_seed.py
streamlit run frontend/app.py
```

The UI opens at http://localhost:8501 — ask something like
*"What guardrails prevent RAG hallucinations?"*

### 6. (Optional) Enable LLM mode

Without any setup the app runs in offline extractive mode. Two ways to get fluent
LLM-generated answers — pick either (or both; they form a fallback chain):

**Option A — open-source model, free, no API key (Ollama):**

Install Ollama from https://ollama.com, then pull a model:

```bash
ollama pull llama3.2
```

That's it — the backend auto-detects the running Ollama server at startup.
Any pulled model works (Llama 3, Mistral, Qwen, Gemma); set
`VERIRAG_OLLAMA_MODEL` to choose a specific one.

**Option B — hosted Claude API:**

macOS / Linux:
```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

Windows (PowerShell):
```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```

**Fallback order:** Claude API → Ollama → extractive. If the hosted API errors
mid-request, the open-source model answers instead; if neither is available,
the offline composer does.

Restart the backend (step 4) — the sidebar will switch to **🤖 LLM mode** and
show which model is active.

### 7. Run the tests

```bash
pytest -q
```

Expected: `19 passed`.

### Troubleshooting

| Symptom | Fix |
|---|---|
| `Backend unreachable` in the sidebar | Start step 4 first; frontend expects the API on port 8000 |
| `command not found: uvicorn / streamlit` | The venv isn't active — rerun the activate command from step 3 |
| Port already in use | `uvicorn ... --port 8001` and set `VERIRAG_API_URL=http://localhost:8001` before starting Streamlit |
| PowerShell blocks `Activate.ps1` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then retry |

## API surface

| Method | Path                | Purpose                                            |
|--------|---------------------|----------------------------------------------------|
| POST   | `/documents/text`   | Index a raw text/markdown document                 |
| POST   | `/documents/upload` | Upload `.txt` / `.md` / `.pdf`                     |
| GET    | `/documents`        | List indexed documents                             |
| DELETE | `/documents/{id}`   | Remove a document (indexes rebuild)                |
| POST   | `/query`            | Full pipeline, JSON response with evaluation       |
| POST   | `/query/stream`     | Same pipeline over Server-Sent Events              |
| GET    | `/metrics`          | Aggregated observability snapshot                  |
| GET    | `/health`           | Mode (llm/extractive), model, index size           |

## Design decisions (interview talking points)

- **Why RRF instead of weighted score fusion?** BM25 scores are unbounded; cosine scores
  live in [0,1]. Rank fusion sidesteps calibration entirely and is robust to either
  retriever misfiring — the standard production answer.
- **Why gate on retrieval confidence *before* generation?** The most common RAG failure is
  confident hallucination on weak context. Gating is cheaper than post-hoc correction and
  turns a silent quality failure into an explicit, measurable refusal rate.
- **Why a lexical faithfulness proxy instead of an LLM judge?** Deterministic, free, and
  fast enough to run on *every* query — suitable for CI regression tests. An LLM judge
  (RAGAS-style) slots in behind the same `evaluate_answer` interface when budget allows.
- **Why the strategy pattern for generation?** `ClaudeGenerator`, `OllamaGenerator`, and
  `ExtractiveGenerator` share one interface, so the pipeline, the SSE endpoint, and the
  tests are all provider-agnostic. `FallbackGenerator` chains them — hosted API →
  local open-source model → offline composer — so a provider outage degrades quality
  instead of causing an error, and adding another provider is one class.
- **Why rebuild indexes on mutation instead of a vector DB?** At portfolio scale a rebuild
  is milliseconds and keeps the system dependency-free. `DocumentStore` is the single
  seam to reimplement against Qdrant/pgvector when scale demands it.
- **Scaling path:** async ingestion queue → embedding model + vector DB → cross-encoder
  reranker → LLM-judge evaluation sampled at N% → OpenTelemetry traces per stage.

## Project layout

```
backend/
  main.py                  # FastAPI app, pipeline orchestration, SSE endpoint
  config.py                # pydantic-settings configuration
  schemas.py               # typed request/response contracts
  store.py                 # document store + BM25/TF-IDF indexes; JSON or MongoDB persistence
  metrics.py               # in-process observability registry
  services/
    chunking.py            # paragraph-aware chunking with overlap
    retrieval.py           # hybrid search + RRF + confidence
    generation.py          # Claude / Ollama (open-source) / extractive fallback chain
    evaluation.py          # per-sentence faithfulness verification
frontend/
  app.py                   # Streamlit chat + analytics dashboard
tests/                     # 19 tests: unit + API + SSE streaming
sample_docs/               # seed corpus (transformers, RAG, LLM deployment)
```
