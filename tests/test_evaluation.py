"""Tests for ExperimentRunner and FailureAnalyzer."""

from pathlib import Path

from rag_eval.evaluation import ExperimentRunner, analyze_failures
from rag_eval.ingestion import FixedSizeChunker, load_corpus, load_eval_dataset
from rag_eval.models import ExperimentConfig
from rag_eval.retrieval import KeywordRetriever


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
EVAL_PATH = PROJECT_ROOT / "data" / "eval_dataset.jsonl"


def test_experiment_runner_and_failure_analysis_baseline() -> None:
    docs = load_corpus(CORPUS_DIR)
    evals = load_eval_dataset(EVAL_PATH, valid_doc_ids={d.doc_id for d in docs})

    config = ExperimentConfig(
        experiment_name="baseline_fixed_keyword",
        chunker_type="fixed",
        chunk_size=400,
        chunk_overlap=50,
        retriever_type="keyword",
        top_k=5,
        k_values=[1, 3, 5],
    )
    runner = ExperimentRunner(
        chunker=FixedSizeChunker(chunk_size=400, chunk_overlap=50),
        retriever=KeywordRetriever(),
    )
    report = runner.run(docs, evals, config)

    assert report.num_documents == 8
    assert report.num_chunks == 49
    assert report.num_queries == 20
    assert set(report.slice_metrics.keys()) == {
        "exact_keyword",
        "multi_doc",
        "paraphrase_semantic",
        "section_specific",
    }

    failures = analyze_failures(report, evals)
    assert len(failures) >= 1
    assert any(f.query_id == "q07" for f in failures)
