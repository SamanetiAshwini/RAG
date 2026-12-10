"""Failure diagnosis utilities for inspecting retrieval errors on real examples."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from rag_eval.models import EvalExample, EvaluationReport, QueryEvalResult
from rag_eval.retrieval.sparse import tokenize


class FailureCase(BaseModel):
    """Structured diagnosis of a document-level or chunk-level retrieval failure."""

    query_id: str
    question: str
    query_type: str
    failure_category: str
    expected_docs: dict[str, int]
    retrieved_doc_ids: list[str]
    top_chunk_ids: list[str]
    missing_docs_at_3: list[str]
    distractor_docs_above_relevant: list[str]
    answer_token_coverage_top3_chunks: float
    explanation: str


def _answer_token_coverage(expected_answer: str, chunk_texts: Sequence[str]) -> float:
    """Fraction of non-stopword answer tokens present in the combined retrieved chunk texts."""
    answer_tokens = set(tokenize(expected_answer))
    if not answer_tokens:
        return 1.0
    combined_tokens: set[str] = set()
    for text in chunk_texts:
        combined_tokens.update(tokenize(text))
    hits = sum(1 for tok in answer_tokens if tok in combined_tokens)
    return round(hits / len(answer_tokens), 4)


def _diagnose_query(result: QueryEvalResult, example: EvalExample) -> FailureCase | None:
    expected = result.relevant_docs
    top3_docs = result.retrieved_doc_ids[:3]
    top3_chunks = result.retrieved_chunks[:3]

    missing_at_3 = [doc_id for doc_id in expected if doc_id not in top3_docs]

    # Irrelevant docs appearing before the last relevant doc within top 5
    distractors: list[str] = []
    seen_relevant = 0
    total_relevant = len(expected)
    for doc_id in result.retrieved_doc_ids:
        if doc_id in expected:
            seen_relevant += 1
        elif seen_relevant < total_relevant:
            distractors.append(doc_id)

    coverage = _answer_token_coverage(
        example.expected_answer,
        [rc.chunk.text for rc in top3_chunks],
    )

    categories: list[str] = []
    reasons: list[str] = []

    if result.reciprocal_rank < 1.0:
        categories.append("rank_1_miss")
        top1 = result.retrieved_doc_ids[0] if result.retrieved_doc_ids else "NONE"
        reasons.append(
            f"Rank #1 went to irrelevant distractor '{top1}' (RR={result.reciprocal_rank:.3f})."
        )

    if missing_at_3:
        categories.append("incomplete_recall_at_3")
        reasons.append(
            f"Missed relevant doc(s) {missing_at_3} inside top-3 documents {top3_docs}."
        )

    if coverage < 0.50:
        categories.append("low_chunk_evidence")
        reasons.append(
            f"Top-3 chunks cover only {coverage:.0%} of expected-answer tokens "
            "(right doc may have matched via intro/wrong section or split chunk)."
        )

    if not categories:
        return None

    return FailureCase(
        query_id=result.query_id,
        question=result.question,
        query_type=result.query_type,
        failure_category="+".join(categories),
        expected_docs=expected,
        retrieved_doc_ids=result.retrieved_doc_ids,
        top_chunk_ids=[rc.chunk.chunk_id for rc in top3_chunks],
        missing_docs_at_3=missing_at_3,
        distractor_docs_above_relevant=distractors,
        answer_token_coverage_top3_chunks=coverage,
        explanation=" ".join(reasons),
    )


def analyze_failures(
    report: EvaluationReport,
    eval_examples: Sequence[EvalExample],
) -> list[FailureCase]:
    """Identify and categorize all queries exhibiting document or chunk retrieval failures."""
    example_map = {ex.query_id: ex for ex in eval_examples}
    failures: list[FailureCase] = []
    for result in report.per_query_results:
        example = example_map[result.query_id]
        diagnosis = _diagnose_query(result, example)
        if diagnosis is not None:
            failures.append(diagnosis)
    return failures
