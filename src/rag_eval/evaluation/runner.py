"""Experiment execution pipeline for evaluating chunkers and retrievers."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import time

from rag_eval.ingestion.chunker import BaseChunker
from rag_eval.metrics.ir_metrics import (
    deduplicate_retrieved_docs,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag_eval.models import (
    Document,
    EvalExample,
    EvaluationReport,
    ExperimentConfig,
    QueryEvalResult,
)
from rag_eval.retrieval.base import BaseRetriever


class ExperimentRunner:
    """Runs an end-to-end chunking + retrieval evaluation over an eval dataset."""

    def __init__(self, chunker: BaseChunker, retriever: BaseRetriever) -> None:
        self.chunker = chunker
        self.retriever = retriever

    def run(
        self,
        documents: Sequence[Document],
        eval_examples: Sequence[EvalExample],
        config: ExperimentConfig,
    ) -> EvaluationReport:
        """Index chunked documents, evaluate all queries, and aggregate metrics."""
        if not eval_examples:
            raise ValueError("eval_examples must not be empty")

        chunks = self.chunker.chunk_documents(documents)
        self.retriever.index(chunks)

        max_k = max(config.k_values)
        # Retrieve a larger chunk pool so document deduplication still yields up to max_k unique docs.
        chunk_pool_k = max(config.top_k, max_k * 4)

        per_query_results: list[QueryEvalResult] = []
        slice_buckets: dict[str, list[QueryEvalResult]] = defaultdict(list)

        for example in eval_examples:
            t0 = time.perf_counter()
            retrieved_chunks = self.retriever.retrieve(example.question, top_k=chunk_pool_k)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            deduped_docs = deduplicate_retrieved_docs(retrieved_chunks)[:max_k]

            p_at_k = {
                k: round(precision_at_k(deduped_docs, example.relevant_docs, k), 6)
                for k in config.k_values
            }
            r_at_k = {
                k: round(recall_at_k(deduped_docs, example.relevant_docs, k), 6)
                for k in config.k_values
            }
            n_at_k = {
                k: round(ndcg_at_k(deduped_docs, example.relevant_docs, k), 6)
                for k in config.k_values
            }
            rr = round(reciprocal_rank(deduped_docs, example.relevant_docs), 6)

            result = QueryEvalResult(
                query_id=example.query_id,
                question=example.question,
                query_type=example.query_type,
                relevant_docs=example.relevant_docs,
                retrieved_doc_ids=deduped_docs,
                retrieved_chunks=retrieved_chunks[: config.top_k],
                precision_at_k=p_at_k,
                recall_at_k=r_at_k,
                reciprocal_rank=rr,
                ndcg_at_k=n_at_k,
                latency_ms=round(latency_ms, 3),
            )
            per_query_results.append(result)
            slice_buckets[example.query_type].append(result)

        n_queries = len(per_query_results)
        mean_p = {
            k: round(sum(r.precision_at_k[k] for r in per_query_results) / n_queries, 6)
            for k in config.k_values
        }
        mean_r = {
            k: round(sum(r.recall_at_k[k] for r in per_query_results) / n_queries, 6)
            for k in config.k_values
        }
        mean_n = {
            k: round(sum(r.ndcg_at_k[k] for r in per_query_results) / n_queries, 6)
            for k in config.k_values
        }
        mrr = round(
            mean_reciprocal_rank([r.reciprocal_rank for r in per_query_results]),
            6,
        )
        mean_latency = round(sum(r.latency_ms for r in per_query_results) / n_queries, 3)

        slice_metrics: dict[str, dict[str, float]] = {}
        for query_type, items in sorted(slice_buckets.items()):
            cnt = len(items)
            metrics_dict: dict[str, float] = {
                "count": float(cnt),
                "mrr": round(sum(i.reciprocal_rank for i in items) / cnt, 6),
            }
            for k in config.k_values:
                metrics_dict[f"precision_at_{k}"] = round(
                    sum(i.precision_at_k[k] for i in items) / cnt, 6
                )
                metrics_dict[f"recall_at_{k}"] = round(
                    sum(i.recall_at_k[k] for i in items) / cnt, 6
                )
                metrics_dict[f"ndcg_at_{k}"] = round(
                    sum(i.ndcg_at_k[k] for i in items) / cnt, 6
                )
            slice_metrics[query_type] = metrics_dict

        return EvaluationReport(
            experiment=config,
            num_documents=len(documents),
            num_chunks=len(chunks),
            num_queries=n_queries,
            mean_precision_at_k=mean_p,
            mean_recall_at_k=mean_r,
            mrr=mrr,
            mean_ndcg_at_k=mean_n,
            mean_latency_ms=mean_latency,
            slice_metrics=slice_metrics,
            per_query_results=per_query_results,
        )
