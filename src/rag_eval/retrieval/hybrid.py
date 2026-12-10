"""Hybrid retrieval combining multiple retrievers via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from rag_eval.models import Chunk, RetrievedChunk
from rag_eval.retrieval.base import BaseRetriever


class HybridRetriever(BaseRetriever):
    """Fuses rankings from multiple retrievers using weighted Reciprocal Rank Fusion."""

    name: str = "hybrid_rrf"

    def __init__(
        self,
        retrievers: Sequence[BaseRetriever],
        weights: Sequence[float] | None = None,
        rrf_k: int = 60,
        candidate_multiplier: int = 4,
    ) -> None:
        if not retrievers:
            raise ValueError("HybridRetriever requires at least one retriever")
        if rrf_k <= 0:
            raise ValueError(f"rrf_k must be positive, got {rrf_k}")
        if weights is not None and len(weights) != len(retrievers):
            raise ValueError("weights length must match retrievers length")

        self.retrievers = list(retrievers)
        self.weights = list(weights) if weights is not None else [1.0] * len(self.retrievers)
        self.rrf_k = rrf_k
        self.candidate_multiplier = candidate_multiplier
        self._chunk_by_id: dict[str, Chunk] = {}
        self._chunk_order: dict[str, int] = {}
        self._is_indexed = False

    def index(self, chunks: Sequence[Chunk]) -> None:
        chunk_list = list(chunks)
        self._chunk_by_id = {c.chunk_id: c for c in chunk_list}
        self._chunk_order = {c.chunk_id: idx for idx, c in enumerate(chunk_list)}
        for retriever in self.retrievers:
            retriever.index(chunk_list)
        self._is_indexed = True

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        self._validate_query_and_top_k(query, top_k)
        if not self._is_indexed:
            raise RuntimeError("Retriever must be indexed via index(chunks) before calling retrieve().")
        if not self._chunk_by_id or not query.strip():
            return []

        pool_k = max(top_k * self.candidate_multiplier, len(self._chunk_by_id))
        rrf_scores: dict[str, float] = defaultdict(float)

        for retriever, weight in zip(self.retrievers, self.weights):
            hits = retriever.retrieve(query, top_k=pool_k)
            for item in hits:
                rrf_scores[item.chunk.chunk_id] += weight / (self.rrf_k + item.rank)

        ranked = sorted(
            rrf_scores.items(),
            key=lambda kv: (-kv[1], self._chunk_order.get(kv[0], 0)),
        )

        return [
            RetrievedChunk(
                chunk=self._chunk_by_id[chunk_id],
                score=round(score, 6),
                rank=rank,
            )
            for rank, (chunk_id, score) in enumerate(ranked[:top_k], start=1)
        ]
