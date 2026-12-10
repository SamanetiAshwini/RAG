"""Core typed data models for the RAG Evaluation System."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A source document in the knowledge base."""

    doc_id: str
    title: str
    content: str
    source_path: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """A retrievable segment extracted from a Document."""

    chunk_id: str
    doc_id: str
    text: str
    chunk_index: int
    start_char: int
    end_char: int
    section_title: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """A retrieved chunk paired with its similarity/relevance score and rank."""

    chunk: Chunk
    score: float
    rank: int


class EvalExample(BaseModel):
    """A ground-truth evaluation query with expected answer and graded document relevance."""

    query_id: str
    question: str
    expected_answer: str
    relevant_docs: dict[str, int] = Field(
        description="Mapping of doc_id -> relevance grade (1=partially relevant, 2=highly relevant)."
    )
    query_type: Literal["exact_keyword", "paraphrase_semantic", "multi_doc", "section_specific"]
    notes: str = ""


class QueryEvalResult(BaseModel):
    """Evaluation output and retrieval provenance for a single query."""

    query_id: str
    question: str
    query_type: str
    relevant_docs: dict[str, int]
    retrieved_doc_ids: list[str]
    retrieved_chunks: list[RetrievedChunk]
    precision_at_k: dict[int, float]
    recall_at_k: dict[int, float]
    reciprocal_rank: float
    ndcg_at_k: dict[int, float]
    latency_ms: float


class ExperimentConfig(BaseModel):
    """Configuration defining a reproducible chunking + retrieval experiment."""

    experiment_name: str
    description: str = ""
    chunker_type: Literal["fixed", "markdown_section"] = "fixed"
    chunk_size: int = 400
    chunk_overlap: int = 50
    prepend_metadata: bool = False
    retriever_type: Literal["keyword", "tfidf", "bm25", "dense", "hybrid"] = "keyword"
    top_k: int = 5
    k_values: list[int] = Field(default_factory=lambda: [1, 3, 5])
    retriever_params: dict[str, Any] = Field(default_factory=dict)


class EvaluationReport(BaseModel):
    """Aggregated evaluation metrics, slice breakdown, and failure diagnostics."""

    experiment: ExperimentConfig
    num_documents: int
    num_chunks: int
    num_queries: int
    mean_precision_at_k: dict[int, float]
    mean_recall_at_k: dict[int, float]
    mrr: float
    mean_ndcg_at_k: dict[int, float]
    mean_latency_ms: float
    slice_metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    per_query_results: list[QueryEvalResult] = Field(default_factory=list)
