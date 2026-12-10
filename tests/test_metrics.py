"""Unit tests verifying IR metric math and edge cases."""

import math

import pytest

from rag_eval.metrics import (
    dcg_at_k,
    deduplicate_retrieved_docs,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag_eval.models import Chunk, RetrievedChunk


def _retrieved(doc_id: str, chunk_idx: int, score: float, rank: int) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=f"{doc_id}::chunk_{chunk_idx:03d}",
        doc_id=doc_id,
        text="sample",
        chunk_index=chunk_idx,
        start_char=0,
        end_char=6,
    )
    return RetrievedChunk(chunk=chunk, score=score, rank=rank)


def test_deduplicate_retrieved_docs_preserves_first_seen_order() -> None:
    items = [
        _retrieved("doc_a", 0, 0.9, 1),
        _retrieved("doc_a", 1, 0.8, 2),
        _retrieved("doc_b", 0, 0.7, 3),
        _retrieved("doc_a", 2, 0.6, 4),
        _retrieved("doc_c", 0, 0.5, 5),
    ]
    assert deduplicate_retrieved_docs(items) == ["doc_a", "doc_b", "doc_c"]


def test_precision_and_recall_at_k() -> None:
    ranked = ["doc_a", "doc_x", "doc_b", "doc_y"]
    relevant = {"doc_a": 2, "doc_b": 1, "doc_c": 2}

    assert precision_at_k(ranked, relevant, k=1) == pytest.approx(1.0)
    assert precision_at_k(ranked, relevant, k=3) == pytest.approx(2.0 / 3.0)
    assert precision_at_k(ranked, relevant, k=5) == pytest.approx(2.0 / 5.0)

    assert recall_at_k(ranked, relevant, k=1) == pytest.approx(1.0 / 3.0)
    assert recall_at_k(ranked, relevant, k=3) == pytest.approx(2.0 / 3.0)
    assert recall_at_k([], relevant, k=3) == 0.0
    assert recall_at_k(ranked, {}, k=3) == 0.0


def test_reciprocal_rank_and_mrr() -> None:
    relevant = {"doc_b": 2}
    assert reciprocal_rank(["doc_b", "doc_a"], relevant) == pytest.approx(1.0)
    assert reciprocal_rank(["doc_a", "doc_x", "doc_b"], relevant) == pytest.approx(1.0 / 3.0)
    assert reciprocal_rank(["doc_a", "doc_x"], relevant) == 0.0

    assert mean_reciprocal_rank([1.0, 0.5, 0.0]) == pytest.approx(0.5)
    assert mean_reciprocal_rank([]) == 0.0


def test_ndcg_at_k_graded_relevance() -> None:
    relevant = {"doc_primary": 2, "doc_support": 1}

    # Ideal ranking: doc_primary at rank 1 (gain 3), doc_support at rank 2 (gain 1)
    assert ndcg_at_k(["doc_primary", "doc_support"], relevant, k=2) == pytest.approx(1.0)

    # Swapped ranking: doc_support at rank 1, doc_primary at rank 2
    # Actual DCG = (2^1 - 1)/log2(2) + (2^2 - 1)/log2(3) = 1 + 3/log2(3)
    # Ideal DCG  = (2^2 - 1)/log2(2) + (2^1 - 1)/log2(3) = 3 + 1/log2(3)
    expected_actual = 1.0 + 3.0 / math.log2(3)
    expected_ideal = 3.0 + 1.0 / math.log2(3)
    assert dcg_at_k([1, 2], k=2) == pytest.approx(expected_actual)
    assert ndcg_at_k(["doc_support", "doc_primary"], relevant, k=2) == pytest.approx(
        expected_actual / expected_ideal
    )

    assert ndcg_at_k(["doc_miss"], relevant, k=3) == 0.0
    assert ndcg_at_k(["doc_primary"], {}, k=3) == 0.0


def test_metrics_validate_positive_k() -> None:
    with pytest.raises(ValueError):
        precision_at_k(["a"], {"a": 1}, k=0)
    with pytest.raises(ValueError):
        recall_at_k(["a"], {"a": 1}, k=-1)
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], {"a": 1}, k=0)


def test_metrics_ignore_zero_grade_and_handle_empty_ranked() -> None:
    relevant = {"doc_zero": 0, "doc_rel": 2}
    assert deduplicate_retrieved_docs([]) == []
    assert precision_at_k([], relevant, k=3) == 0.0
    assert precision_at_k(["doc_zero", "doc_rel"], relevant, k=2) == pytest.approx(0.5)
    assert recall_at_k(["doc_zero", "doc_rel"], relevant, k=2) == pytest.approx(1.0)
    assert reciprocal_rank(["doc_zero", "doc_rel"], relevant) == pytest.approx(0.5)

    # Ideal DCG at k=3 is (2^2 - 1) / log2(2) = 3.0; actual hit at rank 2 gives 3.0 / log2(3)
    expected_ndcg = (3.0 / math.log2(3)) / 3.0
    assert ndcg_at_k(["doc_zero", "doc_rel"], relevant, k=3) == pytest.approx(expected_ndcg)

