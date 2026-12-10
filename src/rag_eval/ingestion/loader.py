"""Document corpus and evaluation dataset loader utilities."""

from __future__ import annotations

import json
from pathlib import Path

from rag_eval.models import Document, EvalExample


def _extract_title(content: str, fallback: str) -> str:
    """Return the first Markdown H1 heading if present, otherwise fallback."""
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip()
            if title:
                return title
    return fallback


def load_corpus(corpus_dir: Path | str, extensions: tuple[str, ...] = (".md", ".txt")) -> list[Document]:
    """Load documents deterministically from a directory.

    Args:
        corpus_dir: Path to directory containing source documents.
        extensions: File suffixes to include.

    Returns:
        List of validated Document instances sorted by filename.

    Raises:
        FileNotFoundError: If corpus_dir does not exist or no matching documents are found.
    """
    root = Path(corpus_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Corpus directory does not exist: {root}")

    files = sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in extensions
    )
    if not files:
        raise FileNotFoundError(f"No documents with extensions {extensions} found in {root}")

    documents: list[Document] = []
    for path in files:
        content = path.read_text(encoding="utf-8")
        doc_id = path.stem
        title = _extract_title(content, fallback=doc_id)
        documents.append(
            Document(
                doc_id=doc_id,
                title=title,
                content=content,
                source_path=path.as_posix(),
                metadata={
                    "filename": path.name,
                    "char_count": len(content),
                    "word_count": len(content.split()),
                    "line_count": len(content.splitlines()),
                },
            )
        )
    return documents


def load_eval_dataset(
    dataset_path: Path | str,
    valid_doc_ids: set[str] | None = None,
) -> list[EvalExample]:
    """Load and validate an evaluation dataset from a JSONL file.

    Args:
        dataset_path: Path to the JSONL file where each line is an EvalExample.
        valid_doc_ids: Optional set of corpus doc_ids to verify referential integrity.

    Returns:
        List of validated EvalExample instances.

    Raises:
        FileNotFoundError: If dataset_path does not exist.
        ValueError: If dataset is empty, contains duplicate query_ids, invalid grades,
            or references unknown doc_ids when valid_doc_ids is provided.
    """
    path = Path(dataset_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset file does not exist: {path}")

    examples: list[EvalExample] = []
    seen_query_ids: set[str] = set()

    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
            example = EvalExample.model_validate(payload)
        except Exception as exc:
            raise ValueError(f"Invalid eval example at {path}:{line_no}: {exc}") from exc

        if example.query_id in seen_query_ids:
            raise ValueError(f"Duplicate query_id '{example.query_id}' at {path}:{line_no}")
        seen_query_ids.add(example.query_id)

        if not example.relevant_docs:
            raise ValueError(f"Query '{example.query_id}' must specify at least one relevant doc")

        for doc_id, grade in example.relevant_docs.items():
            if grade not in (1, 2):
                raise ValueError(
                    f"Query '{example.query_id}' has invalid relevance grade {grade} for '{doc_id}' (expected 1 or 2)"
                )
            if valid_doc_ids is not None and doc_id not in valid_doc_ids:
                raise ValueError(
                    f"Query '{example.query_id}' references unknown doc_id '{doc_id}'"
                )

        examples.append(example)

    if not examples:
        raise ValueError(f"Evaluation dataset is empty: {path}")

    return examples

