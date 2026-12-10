"""Document chunking strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
import re

from rag_eval.models import Chunk, Document

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


class BaseChunker(ABC):
    """Abstract interface for splitting Documents into retrievable Chunks."""

    @abstractmethod
    def chunk_document(self, document: Document) -> list[Chunk]:
        """Split a single Document into ordered Chunk instances."""

    def chunk_documents(self, documents: Sequence[Document]) -> list[Chunk]:
        """Split a sequence of Documents into a flat list of Chunks."""
        chunks: list[Chunk] = []
        for doc in documents:
            chunks.extend(self.chunk_document(doc))
        return chunks


class FixedSizeChunker(BaseChunker):
    """Baseline sliding-window character chunker with configurable overlap."""

    def __init__(self, chunk_size: int = 400, chunk_overlap: int = 50) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if chunk_overlap < 0:
            raise ValueError(f"chunk_overlap must be non-negative, got {chunk_overlap}")
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})"
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, document: Document) -> list[Chunk]:
        """Split document text into fixed-size character windows with overlap."""
        text = document.content
        if not text or not text.strip():
            return []

        chunks: list[Chunk] = []
        step = self.chunk_size - self.chunk_overlap
        n = len(text)
        start = 0
        chunk_idx = 0

        while start < n:
            end = min(start + self.chunk_size, n)
            slice_text = text[start:end]

            if slice_text.strip():
                chunks.append(
                    Chunk(
                        chunk_id=f"{document.doc_id}::chunk_{chunk_idx:03d}",
                        doc_id=document.doc_id,
                        text=slice_text,
                        chunk_index=chunk_idx,
                        start_char=start,
                        end_char=end,
                        section_title=None,
                        metadata={
                            "doc_title": document.title,
                            "source_path": document.source_path,
                            "chunker": "fixed",
                            "char_count": len(slice_text),
                        },
                    )
                )
                chunk_idx += 1

            if end == n:
                break
            start += step

        return chunks


class MarkdownSectionChunker(BaseChunker):
    """Structure-aware Markdown chunker preserving section headings and paragraph boundaries."""

    def __init__(
        self,
        max_chunk_size: int = 500,
        prepend_metadata: bool = True,
    ) -> None:
        if max_chunk_size <= 0:
            raise ValueError(f"max_chunk_size must be positive, got {max_chunk_size}")
        self.max_chunk_size = max_chunk_size
        self.prepend_metadata = prepend_metadata

    @staticmethod
    def _has_body_text(buf: Sequence[str]) -> bool:
        """Return True if buffered lines contain at least one non-empty, non-heading line."""
        return any(
            line.strip() and not _HEADING_RE.match(line.rstrip("\r\n"))
            for line in buf
        )

    @classmethod
    def _split_into_sections(cls, text: str, default_section: str) -> list[tuple[str, int, int, str]]:
        """Return list of (section_title, start_char, end_char, section_body)."""
        lines = text.splitlines(keepends=True)
        sections: list[tuple[str, int, int, str]] = []

        current_title = default_section
        current_start = 0
        buf: list[str] = []
        offset = 0

        for line in lines:
            match = _HEADING_RE.match(line.rstrip("\r\n"))
            if match and buf:
                if cls._has_body_text(buf):
                    sections.append((current_title, current_start, offset, "".join(buf)))
                buf = [line]
                current_start = offset
                current_title = match.group(2).strip()
            else:
                if match and not buf:
                    current_title = match.group(2).strip()
                buf.append(line)
            offset += len(line)

        if buf and (cls._has_body_text(buf) or not sections):
            body = "".join(buf)
            if body.strip():
                sections.append((current_title, current_start, offset, body))

        return sections

    @staticmethod
    def _split_long_block(block: str, limit: int) -> list[str]:
        """Split an oversized block along line or word boundaries without cutting words."""
        if len(block) <= limit:
            return [block]

        pieces: list[str] = []
        lines = block.splitlines(keepends=True)
        current = ""
        for line in lines:
            if len(line) > limit:
                if current.strip():
                    pieces.append(current)
                    current = ""
                words = line.split(" ")
                word_buf = ""
                for word in words:
                    candidate = word if not word_buf else f"{word_buf} {word}"
                    if len(candidate) <= limit:
                        word_buf = candidate
                    else:
                        if word_buf.strip():
                            pieces.append(word_buf)
                        word_buf = word
                if word_buf.strip():
                    pieces.append(word_buf)
                continue

            if len(current) + len(line) <= limit:
                current += line
            else:
                if current.strip():
                    pieces.append(current)
                current = line

        if current.strip():
            pieces.append(current)
        return pieces

    def _split_section_blocks(self, section_text: str, budget: int) -> list[str]:
        """Group paragraphs/blocks up to budget characters without breaking tables or words."""
        raw_blocks = re.split(r"\n{2,}", section_text.strip())
        expanded_blocks: list[str] = []
        for blk in raw_blocks:
            if blk.strip():
                expanded_blocks.extend(self._split_long_block(blk.strip(), budget))

        grouped: list[str] = []
        current = ""
        for blk in expanded_blocks:
            candidate = blk if not current else f"{current}\n\n{blk}"
            if len(candidate) <= budget:
                current = candidate
            else:
                if current.strip():
                    grouped.append(current)
                current = blk
        if current.strip():
            grouped.append(current)
        return grouped

    def chunk_document(self, document: Document) -> list[Chunk]:
        """Split a Markdown document into heading-aware, boundary-safe chunks."""
        text = document.content
        if not text or not text.strip():
            return []

        sections = self._split_into_sections(text, default_section=document.title)
        chunks: list[Chunk] = []
        chunk_idx = 0
        search_cursor = 0

        for section_title, sec_start, _sec_end, sec_body in sections:
            prefix = ""
            if self.prepend_metadata:
                if section_title == document.title:
                    prefix = f"[{document.title}]\n"
                else:
                    prefix = f"[{document.title} > {section_title}]\n"

            body_budget = max(self.max_chunk_size - len(prefix), 120)
            parts = self._split_section_blocks(sec_body, body_budget)

            for part in parts:
                found_at = text.find(part, max(search_cursor, sec_start))
                if found_at == -1:
                    found_at = text.find(part, sec_start)
                start_char = found_at if found_at != -1 else sec_start
                end_char = min(start_char + len(part), len(text))
                search_cursor = start_char

                chunk_text = f"{prefix}{part}" if prefix else part
                chunks.append(
                    Chunk(
                        chunk_id=f"{document.doc_id}::chunk_{chunk_idx:03d}",
                        doc_id=document.doc_id,
                        text=chunk_text,
                        chunk_index=chunk_idx,
                        start_char=start_char,
                        end_char=end_char,
                        section_title=section_title,
                        metadata={
                            "doc_title": document.title,
                            "source_path": document.source_path,
                            "chunker": "markdown_section",
                            "prepend_metadata": self.prepend_metadata,
                            "char_count": len(chunk_text),
                        },
                    )
                )
                chunk_idx += 1

        return chunks

