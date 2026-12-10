"""Validation tests for the evaluation dataset and loader."""

from collections import Counter
from pathlib import Path

import pytest

from rag_eval.ingestion import load_corpus, load_eval_dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
EVAL_PATH = PROJECT_ROOT / "data" / "eval_dataset.jsonl"


def test_eval_dataset_integrity_and_coverage() -> None:
    docs = load_corpus(CORPUS_DIR)
    valid_doc_ids = {d.doc_id for d in docs}

    examples = load_eval_dataset(EVAL_PATH, valid_doc_ids=valid_doc_ids)
    assert len(examples) == 20

    type_counts = Counter(ex.query_type for ex in examples)
    assert set(type_counts.keys()) == {
        "exact_keyword",
        "paraphrase_semantic",
        "section_specific",
        "multi_doc",
    }
    assert all(count >= 4 for count in type_counts.values())

    referenced_docs = {doc_id for ex in examples for doc_id in ex.relevant_docs}
    assert referenced_docs == valid_doc_ids, "Every corpus document should be covered by eval queries"

    for ex in examples:
        assert len(ex.question.strip()) > 10
        assert len(ex.expected_answer.strip()) > 10


def test_load_eval_dataset_rejects_unknown_doc_id(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_eval.jsonl"
    bad_file.write_text(
        '{"query_id":"q1","question":"Test question?","expected_answer":"Test answer.","relevant_docs":{"missing_doc":2},"query_type":"exact_keyword"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown doc_id"):
        load_eval_dataset(bad_file, valid_doc_ids={"doc_01_auth_gateway"})


def test_load_eval_dataset_rejects_invalid_grade_and_duplicate_id(tmp_path: Path) -> None:
    bad_grade = tmp_path / "bad_grade.jsonl"
    bad_grade.write_text(
        '{"query_id":"q1","question":"Test question?","expected_answer":"Test answer.","relevant_docs":{"doc_01":3},"query_type":"exact_keyword"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid relevance grade"):
        load_eval_dataset(bad_grade)

    dup_id = tmp_path / "dup.jsonl"
    dup_id.write_text(
        '{"query_id":"q1","question":"Q1?","expected_answer":"A1.","relevant_docs":{"doc_01":2},"query_type":"exact_keyword"}\n'
        '{"query_id":"q1","question":"Q2?","expected_answer":"A2.","relevant_docs":{"doc_01":2},"query_type":"exact_keyword"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate query_id"):
        load_eval_dataset(dup_id)
