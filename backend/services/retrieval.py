"""Hybrid retrieval: BM25 (lexical) + TF-IDF cosine (semantic-ish),
fused with Reciprocal Rank Fusion (RRF).

RRF is rank-based, so the two scorers' incompatible score scales never
need calibrating — the standard trick used in production hybrid search
(Elasticsearch, Vespa, Weaviate all ship it).
"""
from dataclasses import dataclass

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from backend.store import DocumentStore, Chunk, tokenize

RRF_K = 60  # standard damping constant from the original RRF paper


@dataclass
class RetrievedChunk:
    chunk: Chunk
    bm25_rank: int | None
    vector_rank: int | None
    fused_score: float
    similarity: float  # raw TF-IDF cosine, used for confidence gating


def hybrid_search(store: DocumentStore, query: str, top_k: int = 4) -> list[RetrievedChunk]:
    n = len(store.chunks)
    if n == 0:
        return []

    bm25_ranks = _bm25_ranks(store, query)
    cosines, vector_ranks = _vector_ranks(store, query)

    fused: list[tuple[int, float]] = []
    for i in range(n):
        score = 0.0
        if i in bm25_ranks:
            score += 1.0 / (RRF_K + bm25_ranks[i])
        if i in vector_ranks:
            score += 1.0 / (RRF_K + vector_ranks[i])
        if score > 0:
            fused.append((i, score))

    fused.sort(key=lambda pair: pair[1], reverse=True)
    results = []
    for i, score in fused[:top_k]:
        results.append(
            RetrievedChunk(
                chunk=store.chunks[i],
                bm25_rank=bm25_ranks.get(i),
                vector_rank=vector_ranks.get(i),
                fused_score=round(score, 6),
                similarity=round(float(cosines[i]), 4) if cosines is not None else 0.0,
            )
        )
    return results


def retrieval_confidence(results: list[RetrievedChunk]) -> float:
    """Confidence in [0, 1]: best cosine similarity across retrieved chunks.

    Low values mean the query has little overlap with anything indexed —
    the generator should refuse rather than hallucinate.
    """
    if not results:
        return 0.0
    return max(r.similarity for r in results)


def _bm25_ranks(store: DocumentStore, query: str, keep: int = 50) -> dict[int, int]:
    if store.bm25 is None:
        return {}
    scores = store.bm25.get_scores(tokenize(query))
    order = np.argsort(scores)[::-1][:keep]
    return {int(i): rank + 1 for rank, i in enumerate(order) if scores[i] > 0}


def _vector_ranks(store: DocumentStore, query: str, keep: int = 50):
    if store.vectorizer is None or store.chunk_matrix is None:
        return None, {}
    q_vec = store.vectorizer.transform([query])
    cosines = cosine_similarity(q_vec, store.chunk_matrix).ravel()
    order = np.argsort(cosines)[::-1][:keep]
    ranks = {int(i): rank + 1 for rank, i in enumerate(order) if cosines[i] > 0}
    return cosines, ranks
