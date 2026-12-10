"""Tests for MarkdownSectionChunker, BM25/TF-IDF/Dense/Hybrid retrievers, and reporting."""

from pathlib import Path

import pytest

from rag_eval.evaluation import ExperimentRunner, analyze_failures, save_comparison_report
from rag_eval.ingestion import MarkdownSectionChunker, load_corpus, load_eval_dataset
from rag_eval.models import Chunk, Document, ExperimentConfig
from rag_eval.retrieval import (
    BM25Retriever,
    CharNgramLSAEmbedder,
    DenseRetriever,
    HybridRetriever,
    TFIDFRetriever,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
EVAL_PATH = PROJECT_ROOT / "data" / "eval_dataset.jsonl"


def _sample_chunks() -> list[Chunk]:
    texts = [
        ("c1", "d1", "API gateway uses RS256 JWT tokens and Redis denylist revocation."),
        ("c2", "d2", "PostgreSQL PgBouncer pool_mode drifted to session pooling causing saturation."),
        ("c3", "d3", "LLM gateway emits stream_interrupted when model streaming disconnects mid-stream."),
        ("c4", "d4", "Feature store enforces point-in-time ASOF joins to prevent temporal leakage."),
    ]
    return [
        Chunk(
            chunk_id=cid,
            doc_id=did,
            text=txt,
            chunk_index=0,
            start_char=0,
            end_char=len(txt),
        )
        for cid, did, txt in texts
    ]


def test_markdown_section_chunker_preserves_headings_and_word_boundaries() -> None:
    doc = Document(
        doc_id="doc_test",
        title="Test Guide",
        content=(
            "# Test Guide\n\n"
            "## Section One\n"
            "First paragraph about authentication and token rotation.\n\n"
            "## Section Two\n"
            "Second paragraph describing GDPR erasure and Iceberg compaction."
        ),
        source_path="mem",
    )
    chunker = MarkdownSectionChunker(max_chunk_size=300, prepend_metadata=True)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) == 2
    assert chunks[0].section_title == "Section One"
    assert chunks[0].text.startswith("[Test Guide > Section One]")
    assert chunks[1].section_title == "Section Two"
    assert chunks[1].text.startswith("[Test Guide > Section Two]")


def test_markdown_section_chunker_on_sample_corpus() -> None:
    docs = load_corpus(CORPUS_DIR)
    chunker = MarkdownSectionChunker(max_chunk_size=500, prepend_metadata=True)
    chunks = chunker.chunk_documents(docs)

    assert len(chunks) >= len(docs)
    for chunk in chunks:
        assert chunk.section_title is not None
        assert chunk.text.startswith("[")


@pytest.mark.parametrize(
    "retriever_cls",
    [TFIDFRetriever, BM25Retriever, DenseRetriever],
)
def test_single_retrievers_require_index_and_rank_relevant_first(retriever_cls) -> None:
    retriever = retriever_cls()
    with pytest.raises(RuntimeError):
        retriever.retrieve("JWT revocation")

    retriever.index(_sample_chunks())
    hits = retriever.retrieve("PgBouncer connection saturation in PostgreSQL", top_k=2)
    assert len(hits) >= 1
    assert hits[0].chunk.doc_id == "d2"
    assert hits[0].rank == 1


def test_hybrid_retriever_rrf_fuses_sparse_and_dense() -> None:
    chunks = _sample_chunks()
    bm25 = BM25Retriever()
    dense = DenseRetriever(embedder=CharNgramLSAEmbedder(n_components=4))
    hybrid = HybridRetriever(retrievers=[bm25, dense], weights=[1.0, 1.0], rrf_k=60)
    hybrid.index(chunks)

    hits = hybrid.retrieve("What happens when streaming disconnects mid-stream?", top_k=3)
    assert hits[0].chunk.doc_id == "d3"
    assert hits[0].score == pytest.approx(2.0 / 61.0, abs=1e-5)


def test_end_to_end_comparison_and_report_generation(tmp_path: Path) -> None:
    docs = load_corpus(CORPUS_DIR)
    evals = load_eval_dataset(EVAL_PATH, valid_doc_ids={d.doc_id for d in docs})

    cfg_base = ExperimentConfig(
        experiment_name="bm25_test",
        chunker_type="markdown_section",
        chunk_size=500,
        prepend_metadata=True,
        retriever_type="bm25",
    )
    cfg_hyb = ExperimentConfig(
        experiment_name="hybrid_test",
        chunker_type="markdown_section",
        chunk_size=500,
        prepend_metadata=True,
        retriever_type="hybrid",
    )

    chunker = MarkdownSectionChunker(max_chunk_size=500, prepend_metadata=True)
    rep1 = ExperimentRunner(chunker, BM25Retriever()).run(docs, evals, cfg_base)
    rep2 = ExperimentRunner(
        chunker,
        HybridRetriever([BM25Retriever(), DenseRetriever(CharNgramLSAEmbedder())]),
    ).run(docs, evals, cfg_hyb)

    failures = {
        cfg_base.experiment_name: analyze_failures(rep1, evals),
        cfg_hyb.experiment_name: analyze_failures(rep2, evals),
    }
    json_path, md_path = save_comparison_report([rep1, rep2], failures, tmp_path)

    assert json_path.exists()
    assert md_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "bm25_test" in md_text
    assert "hybrid_test" in md_text
