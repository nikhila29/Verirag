"""Answer self-verification: score every generated sentence against the
retrieved context so hallucinations are caught *before* the user trusts them.

faithfulness       — mean over answer sentences of (max cosine vs any context
                     sentence). A sentence with no support in the context
                     drags the score down.
answer_relevance   — cosine(answer, question): did we answer what was asked.
verdict            — grounded / partially_grounded / ungrounded, from
                     thresholds tuned on the sample corpus.
"""
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.schemas import EvaluationReport
from backend.services.chunking import split_sentences

_CITATION_RE = re.compile(r"\[\d+\]")

GROUNDED_THRESHOLD = 0.35
PARTIAL_THRESHOLD = 0.15


def evaluate_answer(question: str, answer: str, context_texts: list[str]) -> EvaluationReport:
    clean_answer = _CITATION_RE.sub("", answer).strip()
    answer_sentences = [s for s in split_sentences(clean_answer) if len(s.split()) >= 3]
    context_sentences: list[str] = []
    for text in context_texts:
        context_sentences.extend(split_sentences(text))

    if not answer_sentences or not context_sentences:
        return EvaluationReport(
            faithfulness=0.0,
            answer_relevance=0.0,
            retrieval_confidence=0.0,
            verdict="ungrounded",
            sentence_scores=[],
        )

    corpus = answer_sentences + context_sentences + [question, clean_answer]
    try:
        vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)
        matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        return EvaluationReport(
            faithfulness=0.0,
            answer_relevance=0.0,
            retrieval_confidence=0.0,
            verdict="ungrounded",
            sentence_scores=[],
        )

    n_ans = len(answer_sentences)
    ans_vecs = matrix[:n_ans]
    ctx_vecs = matrix[n_ans : n_ans + len(context_sentences)]
    q_vec = matrix[-2]
    full_ans_vec = matrix[-1]

    support = cosine_similarity(ans_vecs, ctx_vecs)  # (n_ans, n_ctx)
    sentence_scores = [round(float(row.max()), 4) for row in support]
    faithfulness = round(sum(sentence_scores) / len(sentence_scores), 4)
    answer_relevance = round(float(cosine_similarity(q_vec, full_ans_vec)[0][0]), 4)

    if faithfulness >= GROUNDED_THRESHOLD:
        verdict = "grounded"
    elif faithfulness >= PARTIAL_THRESHOLD:
        verdict = "partially_grounded"
    else:
        verdict = "ungrounded"

    return EvaluationReport(
        faithfulness=faithfulness,
        answer_relevance=answer_relevance,
        retrieval_confidence=0.0,  # filled in by the pipeline
        verdict=verdict,
        sentence_scores=sentence_scores,
    )
