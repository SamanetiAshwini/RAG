"""Unit and corpus-level tests for document loading and chunking."""

from pathlib import Path

import pytest

from rag_eval.ingestion import FixedSizeChunker, MarkdownSectionChunker, load_corpus
from rag_eval.models import Document


CORPUS_DIR = Path(__file__).resolve().parent.parent / "data" / "corpus"


def test_load_corpus_reads_all_sample_documents() -> None:
    docs = load_corpus(CORPUS_DIR)
    assert len(docs) == 8
    assert docs[0].doc_id == "doc_01_auth_gateway"
    assert docs[0].title == "API Gateway Authentication & Token Lifecycle"
    for doc in docs:
        assert doc.metadata["char_count"] == len(doc.content)
        assert doc.metadata["word_count"] > 0


def test_load_corpus_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path / "does_not_exist")

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        load_corpus(empty_dir)


def test_fixed_chunker_validates_hyperparameters() -> None:
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=100, chunk_overlap=-1)
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=100, chunk_overlap=100)


def test_fixed_chunker_handles_empty_and_short_documents() -> None:
    chunker = FixedSizeChunker(chunk_size=200, chunk_overlap=40)

    empty_doc = Document(doc_id="empty", title="Empty", content="   \n\t ", source_path="mem")
    assert chunker.chunk_document(empty_doc) == []

    short_doc = Document(doc_id="short", title="Short", content="Hello RAG", source_path="mem")
    chunks = chunker.chunk_document(short_doc)
    assert len(chunks) == 1
    assert chunks[0].text == "Hello RAG"
    assert chunks[0].start_char == 0
    assert chunks[0].end_char == 9


def test_fixed_chunker_overlap_and_offsets() -> None:
    content = "".join(f"{i:04d} " for i in range(100))  # 500 chars
    doc = Document(doc_id="synthetic", title="Synthetic", content=content, source_path="mem")
    chunker = FixedSizeChunker(chunk_size=200, chunk_overlap=50)

    chunks = chunker.chunk_document(doc)
    assert len(chunks) == 3

    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert chunk.chunk_id == f"synthetic::chunk_{idx:03d}"
        assert chunk.text == content[chunk.start_char : chunk.end_char]
        if idx > 0:
            prev = chunks[idx - 1]
            assert chunk.start_char == prev.end_char - 50


def test_fixed_chunker_on_sample_corpus() -> None:
    docs = load_corpus(CORPUS_DIR)
    chunker = FixedSizeChunker(chunk_size=400, chunk_overlap=50)
    chunks = chunker.chunk_documents(docs)

    assert len(chunks) > len(docs)
    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids)), "chunk_ids must be globally unique"

    doc_map = {d.doc_id: d for d in docs}
    for chunk in chunks:
        assert chunk.doc_id in doc_map
        assert len(chunk.text) <= 400
        assert chunk.text == doc_map[chunk.doc_id].content[chunk.start_char : chunk.end_char]


def test_markdown_chunker_validation_and_empty_doc() -> None:
    with pytest.raises(ValueError):
        MarkdownSectionChunker(max_chunk_size=0)

    chunker = MarkdownSectionChunker(max_chunk_size=300, prepend_metadata=True)
    empty_doc = Document(doc_id="empty", title="Empty", content="   \n", source_path="mem")
    assert chunker.chunk_document(empty_doc) == []


def test_markdown_chunker_skips_heading_only_stub_and_respects_prepend_flag() -> None:
    doc = Document(
        doc_id="doc_md",
        title="Platform Guide",
        content="# Platform Guide\n\n## Caching\nExact match and semantic caching.",
        source_path="mem",
    )
    with_meta = MarkdownSectionChunker(max_chunk_size=300, prepend_metadata=True).chunk_document(doc)
    assert len(with_meta) == 1
    assert with_meta[0].section_title == "Caching"
    assert with_meta[0].text.startswith("[Platform Guide > Caching]\n")

    without_meta = MarkdownSectionChunker(max_chunk_size=300, prepend_metadata=False).chunk_document(doc)
    assert len(without_meta) == 1
    assert not without_meta[0].text.startswith("[")
    assert "Exact match and semantic caching." in without_meta[0].text


def test_markdown_chunker_splits_oversized_paragraph_on_word_boundaries() -> None:
    long_sentence = " ".join(f"token{i:03d}" for i in range(60))  # ~540 chars
    doc = Document(
        doc_id="long_md",
        title="Long Doc",
        content=f"# Long Doc\n\n## Details\n{long_sentence}",
        source_path="mem",
    )
    chunks = MarkdownSectionChunker(max_chunk_size=200, prepend_metadata=False).chunk_document(doc)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk.text) <= 200
        # Ensure words weren't cut mid-token (no truncated 'toke' or 'n001')
        for word in chunk.text.replace("## Details\n", "").split():
            if word.startswith("token"):
                assert len(word) == 8

