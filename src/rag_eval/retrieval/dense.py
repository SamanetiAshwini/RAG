"""Dense semantic retrieval with offline subword LSA and optional transformer embeddings."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from rag_eval.models import Chunk, RetrievedChunk
from rag_eval.retrieval.base import BaseRetriever


class BaseEmbedder(ABC):
    """Abstract text embedder returning L2-normalized float32 matrices."""

    @abstractmethod
    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        """Fit (if applicable) and encode corpus texts into (N, D) normalized vectors."""

    @abstractmethod
    def transform(self, texts: Sequence[str]) -> np.ndarray:
        """Encode query texts into (M, D) normalized vectors."""


class CharNgramLSAEmbedder(BaseEmbedder):
    """Offline dense embedder combining subword char n-grams + TruncatedSVD (LSA).

    Captures morphological variants (e.g., 'streaming' vs 'mid-stream',
    'erasure' vs 'erase') and latent co-occurrence topics deterministically without
    network calls or external model downloads.
    """

    def __init__(
        self,
        n_components: int = 64,
        ngram_range: tuple[int, int] = (3, 5),
        random_state: int = 42,
    ) -> None:
        self.n_components = n_components
        self.ngram_range = ngram_range
        self.random_state = random_state
        self._vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=ngram_range,
            lowercase=True,
            sublinear_tf=True,
        )
        self._svd: TruncatedSVD | None = None
        self._has_vocab: bool = False

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            self._has_vocab = False
            return np.zeros((0, 1), dtype=np.float32)

        try:
            tfidf = self._vectorizer.fit_transform(texts)
        except ValueError:
            self._svd = None
            self._has_vocab = False
            return np.zeros((len(texts), 1), dtype=np.float32)

        self._has_vocab = True
        max_dim = max(1, min(self.n_components, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
        if max_dim >= 2:
            self._svd = TruncatedSVD(n_components=max_dim, random_state=self.random_state)
            dense = self._svd.fit_transform(tfidf)
        else:
            self._svd = None
            dense = tfidf.toarray()
        return normalize(dense, norm="l2", axis=1).astype(np.float32)

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        if not self._has_vocab:
            return np.zeros((len(texts), 1), dtype=np.float32)
        tfidf = self._vectorizer.transform(texts)
        dense = self._svd.transform(tfidf) if self._svd is not None else tfidf.toarray()
        return normalize(dense, norm="l2", axis=1).astype(np.float32)


class DenseRetriever(BaseRetriever):
    """Cosine-similarity retriever over dense L2-normalized chunk embeddings."""

    name: str = "dense"

    def __init__(self, embedder: BaseEmbedder | None = None) -> None:
        self.embedder = embedder or CharNgramLSAEmbedder()
        self._chunks: list[Chunk] = []
        self._embeddings: np.ndarray = np.zeros((0, 1), dtype=np.float32)
        self._is_indexed = False

    def index(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        if self._chunks:
            self._embeddings = self.embedder.fit_transform([c.text for c in self._chunks])
        else:
            self._embeddings = np.zeros((0, 1), dtype=np.float32)
        self._is_indexed = True

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        self._validate_query_and_top_k(query, top_k)
        if not self._is_indexed:
            raise RuntimeError("Retriever must be indexed via index(chunks) before calling retrieve().")
        if not self._chunks or not query.strip():
            return []

        q_vec = self.embedder.transform([query])[0]
        scores = self._embeddings @ q_vec
        ranked_indices = np.argsort(-scores, kind="mergesort")

        results: list[RetrievedChunk] = []
        for idx in ranked_indices[:top_k]:
            score = float(scores[idx])
            if score <= 0.0:
                continue
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[int(idx)],
                    score=round(score, 6),
                    rank=len(results) + 1,
                )
            )
        return results
