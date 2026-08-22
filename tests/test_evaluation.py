from backend.services.evaluation import evaluate_answer

CONTEXT = [
    "Reciprocal Rank Fusion merges ranked lists by scoring each document "
    "with the sum of 1/(k + rank) across retrievers. It is robust because "
    "it ignores incompatible score scales between retrievers.",
    "BM25 excels at exact keyword matches while dense retrieval captures "
    "paraphrases and semantic similarity.",
]


def test_grounded_answer_scores_high():
    answer = (
        "Reciprocal Rank Fusion merges ranked lists by scoring each document "
        "with the sum of 1/(k + rank) across retrievers. [1]"
    )
    report = evaluate_answer("How does RRF work?", answer, CONTEXT)
    assert report.faithfulness > 0.5
    assert report.verdict == "grounded"


def test_fabricated_answer_scores_low():
    answer = (
        "The moon landing happened in 1969 and bananas are an excellent "
        "source of potassium for astronauts on long voyages."
    )
    report = evaluate_answer("How does RRF work?", answer, CONTEXT)
    assert report.faithfulness < 0.15
    assert report.verdict == "ungrounded"


def test_grounded_beats_fabricated():
    grounded = evaluate_answer(
        "How does RRF work?",
        "RRF scores each document with the sum of 1/(k + rank) across retrievers. [1]",
        CONTEXT,
    )
    fabricated = evaluate_answer(
        "How does RRF work?",
        "RRF was invented by NASA in 1962 to rank rocket fuel suppliers.",
        CONTEXT,
    )
    assert grounded.faithfulness > fabricated.faithfulness


def test_empty_inputs_do_not_crash():
    report = evaluate_answer("question?", "", CONTEXT)
    assert report.verdict == "ungrounded"
    report = evaluate_answer("question?", "Some answer sentence here.", [])
    assert report.verdict == "ungrounded"
