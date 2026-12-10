"""Base interface for all document/chunk retrievers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from rag_eval.models import Chunk, RetrievedChunk


class BaseRetriever(ABC):
    """Abstract retriever interface operating over indexed Chunk objects."""

    name: str = "base"

    @abstractmethod
    def index(self, chunks: Sequence[Chunk]) -> None:
        """Build the retrieval index over the provided chunks."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Return up to top_k ranked chunks for a query string."""

    @staticmethod
    def _validate_query_and_top_k(query: str, top_k: int) -> None:
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if not isinstance(query, str):
            raise TypeError(f"query must be a string, got {type(query).__name__}")
