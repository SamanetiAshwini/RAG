"""Smoke tests verifying Step 1 project scaffolding, schemas, and sample dataset."""

from pathlib import Path

from rag_eval.models import Document, EvalExample, ExperimentConfig


CORPUS_DIR = Path(__file__).resolve().parent.parent / "data" / "corpus"


def test_sample_corpus_exists_and_non_empty() -> None:
    files = sorted(CORPUS_DIR.glob("*.md"))
    assert len(files) == 8
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert len(text.strip()) > 300, f"{path.name} is unexpectedly short"
        assert text.startswith("# "), f"{path.name} should start with an H1 heading"


def test_core_models_validate() -> None:
    doc = Document(
        doc_id="doc_01",
        title="Test Document",
        content="# Test\nBody text",
        source_path="data/corpus/doc_01.md",
    )
    assert doc.doc_id == "doc_01"

    example = EvalExample(
        query_id="q01",
        question="What is the JWT TTL?",
        expected_answer="15 minutes",
        relevant_docs={"doc_01": 2},
        query_type="exact_keyword",
    )
    assert example.relevant_docs["doc_01"] == 2

    cfg = ExperimentConfig(experiment_name="baseline")
    assert cfg.k_values == [1, 3, 5]
