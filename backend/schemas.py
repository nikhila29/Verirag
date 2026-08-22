"""Pydantic request/response models for the VeriRAG API."""
from typing import Literal, Optional

from pydantic import BaseModel, Field


class TextDocumentIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1)


class DocumentOut(BaseModel):
    id: str
    name: str
    num_chunks: int
    num_chars: int


class QueryIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)


class SourceChunk(BaseModel):
    citation: int
    doc_name: str
    chunk_id: str
    text: str
    bm25_rank: Optional[int] = None
    vector_rank: Optional[int] = None
    fused_score: float
    similarity: float


class EvaluationReport(BaseModel):
    faithfulness: float = Field(description="0-1: how grounded the answer is in the retrieved context")
    answer_relevance: float = Field(description="0-1: semantic overlap between answer and question")
    retrieval_confidence: float = Field(description="0-1: strength of the retrieval match")
    verdict: Literal["grounded", "partially_grounded", "ungrounded", "refused"]
    sentence_scores: list[float] = Field(default_factory=list)


class StageTimings(BaseModel):
    retrieval_ms: float
    generation_ms: float
    evaluation_ms: float
    total_ms: float


class QueryOut(BaseModel):
    answer: str
    mode: Literal["llm", "extractive"]
    gated: bool = Field(description="True when low retrieval confidence made the system refuse")
    sources: list[SourceChunk]
    evaluation: EvaluationReport
    timings: StageTimings


class MetricsOut(BaseModel):
    total_queries: int
    gated_queries: int
    avg_faithfulness: Optional[float]
    avg_retrieval_confidence: Optional[float]
    avg_latency_ms: Optional[float]
    p95_latency_ms: Optional[float]
    recent: list[dict]


class HealthOut(BaseModel):
    status: str
    mode: Literal["llm", "extractive"]
    model: Optional[str]
    storage: str
    documents: int
    chunks: int
