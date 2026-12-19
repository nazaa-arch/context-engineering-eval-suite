"""Chunking strategies for context engineering evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9#`\"'])|(?:\r?\n){2,}")
_HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass(frozen=True)
class Chunk:
    """Represents a single chunk produced from a source document."""

    chunk_id: str
    doc_id: str
    text: str
    token_count: int
    strategy: str
    priority: int = 1
    heading: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def estimate_tokens(text: str) -> int:
    """Estimate token count using a deterministic regex tokenizer (stdlib only)."""
    if not text or not text.strip():
        return 0
    return len(_TOKEN_PATTERN.findall(text))


def split_sentences(text: str) -> list[str]:
    """Split text into non-empty sentence-like segments."""
    cleaned = text.strip()
    if not cleaned:
        return []
    parts = _SENTENCE_SPLIT_PATTERN.split(cleaned)
    sentences: list[str] = []
    for part in parts:
        normalized = " ".join(part.split())
        if normalized:
            sentences.append(normalized)
    return sentences


def fixed_window_chunker(
    text: str,
    doc_id: str = "doc",
    chunk_size: int = 80,
    overlap: int = 16,
    priority: int = 1,
) -> list[Chunk]:
    """Chunk text into fixed word-window slices with configurable overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks: list[Chunk] = []
    for idx, start in enumerate(range(0, len(words), step)):
        window_words = words[start : start + chunk_size]
        chunk_body = " ".join(window_words)
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}:fixed:{idx}",
                doc_id=doc_id,
                text=chunk_body,
                token_count=estimate_tokens(chunk_body),
                strategy="fixed_window",
                priority=priority,
                metadata={"word_start": start, "word_end": start + len(window_words)},
            )
        )
        if start + chunk_size >= len(words):
            break
    return chunks


def sentence_aware_chunker(
    text: str,
    doc_id: str = "doc",
    chunk_size: int = 80,
    overlap_sentences: int = 1,
    priority: int = 1,
) -> list[Chunk]:
    """Group sentences up to `chunk_size` estimated tokens without splitting sentences."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be >= 0")

    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: list[Chunk] = []
    buffer: list[str] = []
    buffer_tokens = 0
    chunk_idx = 0

    for sentence in sentences:
        sent_tokens = estimate_tokens(sentence)
        if buffer and buffer_tokens + sent_tokens > chunk_size:
            body = " ".join(buffer)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}:sentence:{chunk_idx}",
                    doc_id=doc_id,
                    text=body,
                    token_count=estimate_tokens(body),
                    strategy="sentence_aware",
                    priority=priority,
                    metadata={"sentence_count": len(buffer)},
                )
            )
            chunk_idx += 1
            if overlap_sentences > 0:
                buffer = buffer[-overlap_sentences:]
                buffer_tokens = sum(estimate_tokens(s) for s in buffer)
            else:
                buffer = []
                buffer_tokens = 0

        buffer.append(sentence)
        buffer_tokens += sent_tokens

    if buffer:
        body = " ".join(buffer)
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}:sentence:{chunk_idx}",
                doc_id=doc_id,
                text=body,
                token_count=estimate_tokens(body),
                strategy="sentence_aware",
                priority=priority,
                metadata={"sentence_count": len(buffer)},
            )
        )

    return chunks


def markdown_heading_chunker(
    text: str,
    doc_id: str = "doc",
    chunk_size: int = 100,
    priority: int = 1,
) -> list[Chunk]:
    """Split Markdown documents along heading boundaries, subdividing oversized sections."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not text.strip():
        return []

    sections: list[tuple[str | None, list[str]]] = []
    current_heading: str | None = None
    current_lines: list[str] = []

    for line in text.splitlines():
        match = _HEADING_PATTERN.match(line.strip())
        if match:
            if current_lines or current_heading is not None:
                sections.append((current_heading, current_lines))
            current_heading = match.group(2).strip()
            current_lines = [line.strip()]
        else:
            if line.strip():
                current_lines.append(line.strip())

    if current_lines or current_heading is not None:
        sections.append((current_heading, current_lines))

    chunks: list[Chunk] = []
    chunk_idx = 0
    for heading, lines in sections:
        section_text = "\n".join(lines).strip()
        if not section_text:
            continue

        section_tokens = estimate_tokens(section_text)
        if section_tokens <= chunk_size:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}:md:{chunk_idx}",
                    doc_id=doc_id,
                    text=section_text,
                    token_count=section_tokens,
                    strategy="markdown_heading",
                    priority=priority,
                    heading=heading,
                    metadata={"section_heading": heading},
                )
            )
            chunk_idx += 1
        else:
            sub_chunks = sentence_aware_chunker(
                section_text,
                doc_id=doc_id,
                chunk_size=chunk_size,
                overlap_sentences=0,
                priority=priority,
            )
            for sub in sub_chunks:
                prefixed_text = (
                    f"## {heading}\n{sub.text}"
                    if heading and not sub.text.startswith("#")
                    else sub.text
                )
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}:md:{chunk_idx}",
                        doc_id=doc_id,
                        text=prefixed_text,
                        token_count=estimate_tokens(prefixed_text),
                        strategy="markdown_heading",
                        priority=priority,
                        heading=heading,
                        metadata={"section_heading": heading, "subdivided": True},
                    )
                )
                chunk_idx += 1

    return chunks


def chunk_text(
    text: str,
    strategy: str = "sentence_aware",
    doc_id: str = "doc",
    chunk_size: int = 80,
    overlap: int = 16,
    priority: int = 1,
) -> list[Chunk]:
    """Dispatch chunking by strategy name."""
    if strategy == "fixed_window":
        return fixed_window_chunker(
            text=text,
            doc_id=doc_id,
            chunk_size=chunk_size,
            overlap=min(overlap, max(0, chunk_size - 1)),
            priority=priority,
        )
    if strategy == "sentence_aware":
        overlap_sents = 1 if overlap > 0 else 0
        return sentence_aware_chunker(
            text=text,
            doc_id=doc_id,
            chunk_size=chunk_size,
            overlap_sentences=overlap_sents,
            priority=priority,
        )
    if strategy == "markdown_heading":
        return markdown_heading_chunker(
            text=text,
            doc_id=doc_id,
            chunk_size=chunk_size,
            priority=priority,
        )
    raise ValueError(
        f"Unsupported chunking strategy '{strategy}'. "
        "Expected one of: fixed_window, sentence_aware, markdown_heading."
    )
