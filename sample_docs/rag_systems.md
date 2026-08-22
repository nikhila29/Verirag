# Retrieval-Augmented Generation (RAG) in Production

Retrieval-augmented generation grounds a language model's answers in external documents. Instead of relying only on parametric knowledge, the system retrieves relevant passages at query time and passes them to the model as context. RAG reduces hallucinations, keeps answers current without retraining, and makes responses auditable through citations.

## The retrieval stack

Production RAG systems rarely use a single retriever. Hybrid retrieval combines lexical search (BM25) with dense vector search over embeddings. BM25 excels at exact keyword and identifier matches; dense retrieval captures paraphrases and semantic similarity. The two ranked lists are typically merged with Reciprocal Rank Fusion (RRF), which scores each document by the sum of 1/(k + rank) across retrievers and is robust because it ignores incompatible score scales.

Chunking strategy matters as much as the retriever. Chunks that are too large dilute relevance signals; chunks that are too small lose context. A common baseline is 500 to 1000 characters with 10 to 20 percent overlap, aligned to paragraph or sentence boundaries. Overlap prevents answers that span a chunk boundary from becoming unretrievable.

A reranker, usually a cross-encoder, can rescore the top candidates by jointly encoding query and passage. Rerankers meaningfully improve precision at the top ranks at the cost of extra latency.

## Failure modes and guardrails

The classic RAG failure is confident hallucination when retrieval returns weak or irrelevant context. Two guardrails address this. First, confidence gating: if the best retrieval score falls below a threshold, the system refuses to answer instead of letting the model improvise. Second, groundedness or faithfulness checking: after generation, each claim in the answer is verified against the retrieved context, and unsupported claims are flagged or removed.

## Evaluating RAG

RAG evaluation separates retrieval quality from generation quality. Retrieval is measured with recall@k and MRR against a labeled set of query-document pairs. Generation is measured with faithfulness (is every claim supported by the context?), answer relevance (does the answer address the question?), and citation accuracy. Frameworks like RAGAS automate these with LLM judges, but lightweight lexical proxies such as sentence-level cosine similarity are useful for fast, deterministic regression tests in CI pipelines.

Latency budgets in production typically allocate under 100 milliseconds to retrieval and reranking so that total time-to-first-token stays interactive. Streaming the generated answer hides generation latency from the user.
