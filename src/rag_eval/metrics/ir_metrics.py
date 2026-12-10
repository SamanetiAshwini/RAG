"""Information Retrieval (IR) evaluation metrics for RAG retrieval."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

from rag_eval.models import RetrievedChunk


def deduplicate_retrieved_docs(retrieved_chunks: Sequence[RetrievedChunk]) -> list[str]:
    """Extract unique doc_ids preserving first-seen rank order.

    Retrievers operate over chunks, so multiple chunks from the same source
    document may appear in top results. Deduplicating by doc_id ensures @K
    metrics measure distinct document retrieval rather than chunk repetition.
    """
    seen: set[str] = set()
    ordered_doc_ids: list[str] = []
    for item in retrieved_chunks:
        doc_id = item.chunk.doc_id
        if doc_id not in seen:
            seen.add(doc_id)
            ordered_doc_ids.append(doc_id)
    return ordered_doc_ids


def _validate_k(k: int) -> None:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")


def precision_at_k(
    ranked_doc_ids: Sequence[str],
    relevant_docs: Mapping[str, int],
    k: int,
) -> float:
    """Fraction of top-k retrieved documents that are relevant (grade > 0)."""
    _validate_k(k)
    top_k = ranked_doc_ids[:k]
    hits = sum(1 for doc_id in top_k if relevant_docs.get(doc_id, 0) > 0)
    return hits / k


def recall_at_k(
    ranked_doc_ids: Sequence[str],
    relevant_docs: Mapping[str, int],
    k: int,
) -> float:
    """Fraction of all ground-truth relevant documents found in top-k."""
    _validate_k(k)
    positive_docs = {doc_id for doc_id, grade in relevant_docs.items() if grade > 0}
    if not positive_docs:
        return 0.0
    top_k = ranked_doc_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in positive_docs)
    return hits / len(positive_docs)


def reciprocal_rank(
    ranked_doc_ids: Sequence[str],
    relevant_docs: Mapping[str, int],
) -> float:
    """Reciprocal of the 1-based rank of the first relevant document (0.0 if missed)."""
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if relevant_docs.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(reciprocal_ranks: Sequence[float]) -> float:
    """Compute Mean Reciprocal Rank (MRR) across queries."""
    if not reciprocal_ranks:
        return 0.0
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def dcg_at_k(relevances: Sequence[int | float], k: int) -> float:
    """Discounted Cumulative Gain using exponential gain: sum((2^rel - 1) / log2(rank + 1))."""
    _validate_k(k)
    total = 0.0
    for rank, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            total += (2.0**rel - 1.0) / math.log2(rank + 1)
    return total


def ndcg_at_k(
    ranked_doc_ids: Sequence[str],
    relevant_docs: Mapping[str, int],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain @K for graded relevance."""
    _validate_k(k)
    ideal_relevances = sorted((grade for grade in relevant_docs.values() if grade > 0), reverse=True)
    ideal_dcg = dcg_at_k(ideal_relevances, k)
    if ideal_dcg == 0.0:
        return 0.0

    actual_relevances = [relevant_docs.get(doc_id, 0) for doc_id in ranked_doc_ids[:k]]
    return dcg_at_k(actual_relevances, k) / ideal_dcg
