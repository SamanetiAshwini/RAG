"""Unit and integration tests for keyword-based retrieval."""

from pathlib import Path

import pytest

from rag_eval.ingestion import FixedSizeChunker, load_corpus
from rag_eval.models import Chunk
from rag_eval.retrieval import (
    BM25Retriever,
    CharNgramLSAEmbedder,
    DenseRetriever,
    HybridRetriever,
    KeywordRetriever,
    TFIDFRetriever,
    tokenize,
)


CORPUS_DIR = Path(__file__).resolve().parent.parent / "data" / "corpus"


def _make_chunk(chunk_id: str, doc_id: str, text: str, idx: int = 0) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text=text,
        chunk_index=idx,
        start_char=0,
        end_char=len(text),
    )


def test_tokenize_filters_stopwords_and_lowercases() -> None:
    tokens = tokenize("How does the API Gateway rotate RS256 keys?")
    assert tokens == ["api", "gateway", "rotate", "rs256", "keys"]


def test_keyword_retriever_requires_index() -> None:
    retriever = KeywordRetriever()
    with pytest.raises(RuntimeError, match="indexed"):
        retriever.retrieve("jwt rotation")


def test_keyword_retriever_validates_inputs() -> None:
    retriever = KeywordRetriever()
    retriever.index([])
    assert retriever.retrieve("anything") == []

    with pytest.raises(ValueError):
        retriever.retrieve("anything", top_k=0)


def test_keyword_retriever_ranks_relevant_chunk_first() -> None:
    chunks = [
        _make_chunk("c1", "d1", "PostgreSQL connection pool exhaustion caused latency spike."),
        _make_chunk("c2", "d2", "RS256 JWT signing keys rotate every 30 days via JWKS."),
        _make_chunk("c3", "d3", "Redis online feature store serves inference under 8 ms."),
    ]
    retriever = KeywordRetriever()
    retriever.index(chunks)

    results = retriever.retrieve("How often do RS256 signing keys rotate?", top_k=2)
    assert len(results) == 1  # Only c2 shares query keywords
    assert results[0].chunk.chunk_id == "c2"
    assert results[0].rank == 1
    assert results[0].score > 0


def test_keyword_retriever_handles_empty_or_stopword_query() -> None:
    chunks = [_make_chunk("c1", "d1", "Vector search uses HNSW parameters.")]
    retriever = KeywordRetriever()
    retriever.index(chunks)

    assert retriever.retrieve("") == []
    assert retriever.retrieve("the is at on") == []


def test_keyword_retriever_corpus_smoke_exact_match() -> None:
    docs = load_corpus(CORPUS_DIR)
    chunks = FixedSizeChunker(chunk_size=400, chunk_overlap=50).chunk_documents(docs)
    retriever = KeywordRetriever()
    retriever.index(chunks)

    results = retriever.retrieve("What HNSW ef_search parameter raises Recall@10?", top_k=3)
    assert len(results) == 3
    assert results[0].chunk.doc_id == "doc_05_vector_index_ops"


def test_bm25_validation_empty_corpus_and_idf_preference() -> None:
    with pytest.raises(ValueError):
        BM25Retriever(k1=0.0)
    with pytest.raises(ValueError):
        BM25Retriever(b=1.5)

    bm25 = BM25Retriever()
    bm25.index([])
    assert bm25.retrieve("anything") == []

    # Rare term 'iceberg' should outweigh repeated common term 'service'
    chunks = [
        _make_chunk("c1", "d1", "service service service health check endpoint"),
        _make_chunk("c2", "d2", "service stores offline tables in iceberg format"),
        _make_chunk("c3", "d3", "service handles authentication headers"),
    ]
    bm25.index(chunks)
    hits = bm25.retrieve("service iceberg", top_k=2)
    assert hits[0].chunk.doc_id == "d2"
    assert bm25.retrieve("the and or") == []


@pytest.mark.parametrize(
    "factory",
    [
        lambda: TFIDFRetriever(),
        lambda: DenseRetriever(CharNgramLSAEmbedder(n_components=16)),
    ],
)
def test_tfidf_and_dense_edge_cases(factory) -> None:
    retriever = factory()
    retriever.index([])
    assert retriever.retrieve("query") == []

    # Stopword-only corpus must not crash indexing
    retriever.index([_make_chunk("c1", "d1", "the and or if")])
    assert retriever.retrieve("query") == []

    retriever.index([_make_chunk("c1", "d1", "Argo Rollouts canary rollback threshold")])
    assert retriever.retrieve("") == []
    with pytest.raises(ValueError):
        retriever.retrieve("canary", top_k=0)


def test_hybrid_retriever_validation_and_weighted_rrf() -> None:
    with pytest.raises(ValueError):
        HybridRetriever(retrievers=[])
    with pytest.raises(ValueError):
        HybridRetriever(retrievers=[BM25Retriever()], rrf_k=0)
    with pytest.raises(ValueError):
        HybridRetriever(retrievers=[BM25Retriever(), DenseRetriever()], weights=[1.0])

    chunks = [
        _make_chunk("c1", "d1", "canary deployment rollback"),
        _make_chunk("c2", "d2", "streaming mid-stream sse event"),
    ]
    hybrid = HybridRetriever(
        retrievers=[BM25Retriever(), DenseRetriever(CharNgramLSAEmbedder(n_components=2))],
        weights=[2.0, 1.0],
        rrf_k=60,
    )
    with pytest.raises(RuntimeError):
        hybrid.retrieve("canary")

    hybrid.index(chunks)
    hits = hybrid.retrieve("canary rollback", top_k=2)
    assert hits[0].chunk.doc_id == "d1"
    assert hits[0].score == pytest.approx(3.0 / 61.0, abs=1e-5)

