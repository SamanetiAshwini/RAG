"""CLI entrypoint to run configured RAG retrieval experiments and generate reports."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.table import Table
import yaml

from rag_eval.evaluation import ExperimentRunner, analyze_failures, save_comparison_report
from rag_eval.ingestion import (
    BaseChunker,
    FixedSizeChunker,
    MarkdownSectionChunker,
    load_corpus,
    load_eval_dataset,
)
from rag_eval.models import ExperimentConfig
from rag_eval.retrieval import (
    BM25Retriever,
    BaseRetriever,
    CharNgramLSAEmbedder,
    DenseRetriever,
    HybridRetriever,
    KeywordRetriever,
    TFIDFRetriever,
)


def build_chunker(config: ExperimentConfig) -> BaseChunker:
    if config.chunker_type == "fixed":
        return FixedSizeChunker(chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap)
    if config.chunker_type == "markdown_section":
        return MarkdownSectionChunker(
            max_chunk_size=config.chunk_size,
            prepend_metadata=config.prepend_metadata,
        )
    raise ValueError(f"Unsupported chunker_type: {config.chunker_type}")


def build_retriever(config: ExperimentConfig) -> BaseRetriever:
    params = config.retriever_params
    if config.retriever_type == "keyword":
        return KeywordRetriever()
    if config.retriever_type == "tfidf":
        return TFIDFRetriever(
            ngram_range=tuple(params.get("ngram_range", (1, 2))),
            sublinear_tf=bool(params.get("sublinear_tf", True)),
        )
    if config.retriever_type == "bm25":
        return BM25Retriever(
            k1=float(params.get("k1", 1.5)),
            b=float(params.get("b", 0.75)),
        )
    if config.retriever_type == "dense":
        embedder = CharNgramLSAEmbedder(n_components=int(params.get("n_components", 64)))
        return DenseRetriever(embedder=embedder)
    if config.retriever_type == "hybrid":
        bm25 = BM25Retriever(
            k1=float(params.get("k1", 1.5)),
            b=float(params.get("b", 0.75)),
        )
        dense = DenseRetriever(
            embedder=CharNgramLSAEmbedder(n_components=int(params.get("n_components", 64)))
        )
        return HybridRetriever(
            retrievers=[bm25, dense],
            weights=params.get("weights", [1.0, 1.0]),
            rrf_k=int(params.get("rrf_k", 60)),
        )
    raise ValueError(f"Unsupported retriever_type: {config.retriever_type}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG retrieval evaluation experiments.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments.yaml"),
        help="Path to YAML experiment configuration file.",
    )
    args = parser.parse_args()

    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    documents = load_corpus(raw["corpus_dir"])
    eval_examples = load_eval_dataset(
        raw["eval_dataset_path"],
        valid_doc_ids={d.doc_id for d in documents},
    )

    reports = []
    failures_by_exp = {}

    for exp_dict in raw["experiments"]:
        cfg = ExperimentConfig.model_validate(exp_dict)
        runner = ExperimentRunner(build_chunker(cfg), build_retriever(cfg))
        report = runner.run(documents, eval_examples, cfg)
        failures = analyze_failures(report, eval_examples)
        reports.append(report)
        failures_by_exp[cfg.experiment_name] = failures

    json_path, md_path = save_comparison_report(reports, failures_by_exp, raw["output_dir"])

    console = Console()
    table = Table(title="RAG Retrieval Experiment Comparison")
    for col in ["Experiment", "Chunks", "MRR", "P@1", "P@3", "R@3", "nDCG@3", "nDCG@5", "Failures"]:
        table.add_column(col, justify="right" if col != "Experiment" else "left")

    for rep in reports:
        name = rep.experiment.experiment_name
        table.add_row(
            name,
            str(rep.num_chunks),
            f"{rep.mrr:.4f}",
            f"{rep.mean_precision_at_k[1]:.4f}",
            f"{rep.mean_precision_at_k[3]:.4f}",
            f"{rep.mean_recall_at_k[3]:.4f}",
            f"{rep.mean_ndcg_at_k[3]:.4f}",
            f"{rep.mean_ndcg_at_k[5]:.4f}",
            str(len(failures_by_exp[name])),
        )
    console.print(table)
    console.print(f"Saved JSON report: {json_path}")
    console.print(f"Saved Markdown report: {md_path}")


if __name__ == "__main__":
    main()
