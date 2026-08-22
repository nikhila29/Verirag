"""VeriRAG API — self-verifying retrieval-augmented generation.

Pipeline per query:
  1. Hybrid retrieval (BM25 + TF-IDF, RRF-fused)
  2. Confidence gate — refuse instead of hallucinating on weak retrieval
  3. Generation fallback chain (Claude API -> local open-source model via
     Ollama -> offline extractive composer)
  4. Self-verification — per-sentence faithfulness scoring against the context
  5. Metrics recording for the observability dashboard
"""
import io
import json
import os
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.config import Settings, get_settings
from backend.metrics import MetricsRegistry
from backend.schemas import (
    DocumentOut,
    EvaluationReport,
    HealthOut,
    MetricsOut,
    QueryIn,
    QueryOut,
    SourceChunk,
    StageTimings,
    TextDocumentIn,
)
from backend.services import evaluation, generation, retrieval
from backend.store import DocumentStore, build_backend


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.store = DocumentStore(
        chunk_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
        backend=build_backend(settings.mongo_uri, settings.mongo_db, settings.store_path),
    )
    app.state.metrics = MetricsRegistry()
    app.state.generator = generation.get_generator(settings)
    yield


app = FastAPI(title="VeriRAG", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


def get_store(request: Request) -> DocumentStore:
    return request.app.state.store


def get_metrics(request: Request) -> MetricsRegistry:
    return request.app.state.metrics


def get_generator(request: Request) -> generation.Generator:
    return request.app.state.generator


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


# --------------------------------------------------------------------- docs
@app.post("/documents/text", response_model=DocumentOut, status_code=201)
def add_text_document(body: TextDocumentIn, store: DocumentStore = Depends(get_store)):
    try:
        doc = store.add_document(body.name, body.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return DocumentOut(id=doc.id, name=doc.name, num_chunks=doc.num_chunks, num_chars=doc.num_chars)


@app.post("/documents/upload", response_model=DocumentOut, status_code=201)
async def upload_document(file: UploadFile, store: DocumentStore = Depends(get_store)):
    raw = await file.read()
    name = file.filename or "upload"
    if name.lower().endswith(".pdf"):
        text = _extract_pdf_text(raw)
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(status_code=415, detail="Only UTF-8 text, markdown, or PDF files are supported")
    if not text.strip():
        raise HTTPException(status_code=422, detail="File contained no extractable text")
    doc = store.add_document(name, text)
    return DocumentOut(id=doc.id, name=doc.name, num_chunks=doc.num_chunks, num_chars=doc.num_chars)


@app.get("/documents", response_model=list[DocumentOut])
def list_documents(store: DocumentStore = Depends(get_store)):
    return [
        DocumentOut(id=d.id, name=d.name, num_chunks=d.num_chunks, num_chars=d.num_chars)
        for d in store.documents.values()
    ]


@app.delete("/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str, store: DocumentStore = Depends(get_store)):
    if not store.delete_document(doc_id):
        raise HTTPException(status_code=404, detail="document not found")


# -------------------------------------------------------------------- query
@app.post("/query", response_model=QueryOut)
def query(
    body: QueryIn,
    store: DocumentStore = Depends(get_store),
    metrics: MetricsRegistry = Depends(get_metrics),
    generator: generation.Generator = Depends(get_generator),
    settings: Settings = Depends(get_app_settings),
):
    result = _run_pipeline(body, store, metrics, generator, settings)
    return result


@app.post("/query/stream")
def query_stream(
    body: QueryIn,
    store: DocumentStore = Depends(get_store),
    metrics: MetricsRegistry = Depends(get_metrics),
    generator: generation.Generator = Depends(get_generator),
    settings: Settings = Depends(get_app_settings),
):
    """Server-Sent Events: `sources` -> many `token` -> `done` (with evaluation)."""

    def event_stream():
        t0 = time.perf_counter()
        top_k = body.top_k or settings.top_k
        results = retrieval.hybrid_search(store, body.question, top_k)
        confidence = retrieval.retrieval_confidence(results)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        sources = [_to_source(i, r) for i, r in enumerate(results, start=1)]
        yield _sse("sources", {"sources": [s.model_dump() for s in sources], "confidence": confidence})

        gated = confidence < settings.min_confidence or not results
        t1 = time.perf_counter()
        if gated:
            answer = generation.REFUSAL_TEXT
            yield _sse("token", {"text": answer})
        else:
            pieces = []
            for token in generator.stream(body.question, results):
                pieces.append(token)
                yield _sse("token", {"text": token})
            answer = "".join(pieces)
        generation_ms = (time.perf_counter() - t1) * 1000

        t2 = time.perf_counter()
        report = _evaluate(body.question, answer, results, confidence, gated)
        evaluation_ms = (time.perf_counter() - t2) * 1000
        total_ms = (time.perf_counter() - t0) * 1000

        timings = StageTimings(
            retrieval_ms=round(retrieval_ms, 2),
            generation_ms=round(generation_ms, 2),
            evaluation_ms=round(evaluation_ms, 2),
            total_ms=round(total_ms, 2),
        )
        metrics.record(
            question=body.question,
            gated=gated,
            faithfulness=report.faithfulness,
            retrieval_confidence=confidence,
            verdict=report.verdict,
            mode=generator.mode,
            timings=timings.model_dump(),
        )
        yield _sse(
            "done",
            {
                "gated": gated,
                "mode": generator.mode,
                "evaluation": report.model_dump(),
                "timings": timings.model_dump(),
            },
        )

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ------------------------------------------------------------------ metrics
@app.get("/metrics", response_model=MetricsOut)
def get_metrics_snapshot(metrics: MetricsRegistry = Depends(get_metrics)):
    return metrics.snapshot()


@app.get("/health", response_model=HealthOut)
def health(
    store: DocumentStore = Depends(get_store),
    generator: generation.Generator = Depends(get_generator),
    settings: Settings = Depends(get_app_settings),
):
    return HealthOut(
        status="ok",
        mode=generator.mode,
        model=getattr(generator, "model_label", None),
        storage=store.storage,
        documents=len(store.documents),
        chunks=len(store.chunks),
    )


# ---------------------------------------------------------------- internals
def _run_pipeline(body, store, metrics, generator, settings) -> QueryOut:
    t0 = time.perf_counter()
    top_k = body.top_k or settings.top_k
    results = retrieval.hybrid_search(store, body.question, top_k)
    confidence = retrieval.retrieval_confidence(results)
    retrieval_ms = (time.perf_counter() - t0) * 1000

    gated = confidence < settings.min_confidence or not results
    t1 = time.perf_counter()
    if gated:
        answer = generation.REFUSAL_TEXT
    else:
        answer = "".join(generator.stream(body.question, results))
    generation_ms = (time.perf_counter() - t1) * 1000

    t2 = time.perf_counter()
    report = _evaluate(body.question, answer, results, confidence, gated)
    evaluation_ms = (time.perf_counter() - t2) * 1000
    total_ms = (time.perf_counter() - t0) * 1000

    timings = StageTimings(
        retrieval_ms=round(retrieval_ms, 2),
        generation_ms=round(generation_ms, 2),
        evaluation_ms=round(evaluation_ms, 2),
        total_ms=round(total_ms, 2),
    )
    metrics.record(
        question=body.question,
        gated=gated,
        faithfulness=report.faithfulness,
        retrieval_confidence=confidence,
        verdict=report.verdict,
        mode=generator.mode,
        timings=timings.model_dump(),
    )
    return QueryOut(
        answer=answer,
        mode=generator.mode,
        gated=gated,
        sources=[_to_source(i, r) for i, r in enumerate(results, start=1)],
        evaluation=report,
        timings=timings,
    )


def _evaluate(question, answer, results, confidence, gated) -> EvaluationReport:
    if gated:
        return EvaluationReport(
            faithfulness=0.0,
            answer_relevance=0.0,
            retrieval_confidence=round(confidence, 4),
            verdict="refused",
            sentence_scores=[],
        )
    report = evaluation.evaluate_answer(question, answer, [r.chunk.text for r in results])
    report.retrieval_confidence = round(confidence, 4)
    return report


def _to_source(citation: int, r) -> SourceChunk:
    return SourceChunk(
        citation=citation,
        doc_name=r.chunk.doc_name,
        chunk_id=r.chunk.id,
        text=r.chunk.text,
        bm25_rank=r.bm25_rank,
        vector_rank=r.vector_rank,
        fused_score=r.fused_score,
        similarity=r.similarity,
    )


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _extract_pdf_text(raw: bytes) -> str:
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception:
        raise HTTPException(status_code=422, detail="Could not extract text from PDF")
