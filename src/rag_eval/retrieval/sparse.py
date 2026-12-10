"""Sparse lexical retrievers: Keyword overlap baseline, TF-IDF, and Okapi BM25."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
import math
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from rag_eval.models import Chunk, RetrievedChunk
from rag_eval.retrieval.base import BaseRetriever

_TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")

_DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "should",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


def tokenize(text: str, stopwords: frozenset[str] = _DEFAULT_STOPWORDS) -> list[str]:
    """Lowercase alphanumeric tokenization with basic stopword filtering."""
    return [tok for tok in _TOKEN_PATTERN.findall(text.lower()) if tok not in stopwords]


class KeywordRetriever(BaseRetriever):
    """Simple bag-of-words keyword overlap retriever (no IDF, no stemming, no semantics).

    Scores each chunk as:
        (unique_matched_query_terms + 0.5 * total_matched_term_hits) / sqrt(chunk_token_count)
    """

    name: str = "keyword_baseline"

    def __init__(self, stopwords: frozenset[str] = _DEFAULT_STOPWORDS) -> None:
        self.stopwords = stopwords
        self._chunks: list[Chunk] = []
        self._chunk_term_counts: list[Counter[str]] = []
        self._chunk_norms: list[float] = []
        self._is_indexed = False

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Tokenize and store term-frequency counts for each chunk."""
        self._chunks = list(chunks)
        self._chunk_term_counts = []
        self._chunk_norms = []

        for chunk in self._chunks:
            tokens = tokenize(chunk.text, self.stopwords)
            self._chunk_term_counts.append(Counter(tokens))
            # Mild length normalization so longer chunks don't win purely by length.
            self._chunk_norms.append(math.sqrt(max(len(tokens), 1)))

        self._is_indexed = True

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Rank chunks by exact keyword overlap with the query."""
        self._validate_query_and_top_k(query, top_k)
        if not self._is_indexed:
            raise RuntimeError("Retriever must be indexed via index(chunks) before calling retrieve().")
        if not self._chunks:
            return []

        query_tokens = tokenize(query, self.stopwords)
        if not query_tokens:
            return []

        unique_query_terms = set(query_tokens)
        scored: list[tuple[float, int, Chunk]] = []

        for idx, (chunk, term_counts, norm) in enumerate(
            zip(self._chunks, self._chunk_term_counts, self._chunk_norms)
        ):
            unique_hits = sum(1 for term in unique_query_terms if term_counts.get(term, 0) > 0)
            if unique_hits == 0:
                continue
            total_hits = sum(term_counts.get(term, 0) for term in unique_query_terms)
            score = (unique_hits + 0.5 * total_hits) / norm
            scored.append((score, idx, chunk))

        # Sort by descending score, then deterministic chunk order on ties.
        scored.sort(key=lambda item: (-item[0], item[1]))

        return [
            RetrievedChunk(chunk=chunk, score=round(score, 6), rank=rank)
            for rank, (score, _, chunk) in enumerate(scored[:top_k], start=1)
        ]


class TFIDFRetriever(BaseRetriever):
    """TF-IDF cosine similarity retriever with optional n-grams and sublinear TF."""

    name: str = "tfidf"

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 2),
        sublinear_tf: bool = True,
    ) -> None:
        self.ngram_range = ngram_range
        self.sublinear_tf = sublinear_tf
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=ngram_range,
            sublinear_tf=sublinear_tf,
            token_pattern=r"(?u)\b[a-zA-Z0-9_]+\b",
        )
        self._chunks: list[Chunk] = []
        self._matrix = None
        self._is_indexed = False

    def index(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        if self._chunks:
            try:
                self._matrix = self._vectorizer.fit_transform([c.text for c in self._chunks])
            except ValueError:
                # Occurs when all chunks contain only stopwords or punctuation.
                self._matrix = None
        else:
            self._matrix = None
        self._is_indexed = True

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        self._validate_query_and_top_k(query, top_k)
        if not self._is_indexed:
            raise RuntimeError("Retriever must be indexed via index(chunks) before calling retrieve().")
        if not self._chunks or self._matrix is None or not query.strip():
            return []

        q_vec = self._vectorizer.transform([query])
        scores = (self._matrix @ q_vec.T).toarray().ravel()
        ranked_indices = np.argsort(-scores, kind="mergesort")

        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[int(idx)],
                    score=round(score, 6),
                    rank=len(results) + 1,
                )
            )
            if len(results) >= top_k:
                break
        return results


class BM25Retriever(BaseRetriever):
    """Okapi BM25 retriever with IDF weighting, term saturation (k1), and length norm (b)."""

    name: str = "bm25"

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        stopwords: frozenset[str] = _DEFAULT_STOPWORDS,
    ) -> None:
        if k1 <= 0:
            raise ValueError(f"k1 must be positive, got {k1}")
        if not (0.0 <= b <= 1.0):
            raise ValueError(f"b must be in [0, 1], got {b}")
        self.k1 = k1
        self.b = b
        self.stopwords = stopwords
        self._chunks: list[Chunk] = []
        self._doc_freqs: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        self._term_freqs: list[Counter[str]] = []
        self._doc_lengths: np.ndarray = np.array([], dtype=np.float64)
        self._avgdl: float = 1.0
        self._is_indexed = False

    def index(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        self._term_freqs = []
        self._doc_freqs = defaultdict(int)
        lengths: list[int] = []

        for chunk in self._chunks:
            tokens = tokenize(chunk.text, self.stopwords)
            tf = Counter(tokens)
            self._term_freqs.append(tf)
            lengths.append(len(tokens))
            for term in tf:
                self._doc_freqs[term] += 1

        n_docs = len(self._chunks)
        self._doc_lengths = np.asarray(lengths, dtype=np.float64)
        self._avgdl = float(self._doc_lengths.mean()) if n_docs > 0 and self._doc_lengths.sum() > 0 else 1.0

        self._idf = {
            term: math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)
            for term, df in self._doc_freqs.items()
        }
        self._is_indexed = True

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        self._validate_query_and_top_k(query, top_k)
        if not self._is_indexed:
            raise RuntimeError("Retriever must be indexed via index(chunks) before calling retrieve().")
        if not self._chunks:
            return []

        query_tokens = tokenize(query, self.stopwords)
        if not query_tokens:
            return []

        scores = np.zeros(len(self._chunks), dtype=np.float64)
        length_norm = 1.0 - self.b + self.b * (self._doc_lengths / self._avgdl)

        for term in query_tokens:
            idf = self._idf.get(term)
            if idf is None:
                continue
            tf_arr = np.asarray(
                [tf.get(term, 0) for tf in self._term_freqs],
                dtype=np.float64,
            )
            denom = tf_arr + self.k1 * length_norm
            term_scores = np.where(tf_arr > 0, idf * (tf_arr * (self.k1 + 1.0)) / denom, 0.0)
            scores += term_scores

        ranked_indices = np.argsort(-scores, kind="mergesort")
        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[int(idx)],
                    score=round(score, 6),
                    rank=len(results) + 1,
                )
            )
            if len(results) >= top_k:
                break
        return results

