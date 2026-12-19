"""Prompt packing and context compression utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Sequence

from context_eval.chunkers import Chunk, estimate_tokens, split_sentences

_WORD_PATTERN = re.compile(r"[a-zA-Z0-9_]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "with",
    }
)


@dataclass(frozen=True)
class Document:
    """Input document for evaluation and packing."""

    id: str
    content: str
    title: str = ""
    priority: int = 1


@dataclass(frozen=True)
class PackedContext:
    """Result of compressing and packing chunks into a fixed token budget."""

    prompt: str
    selected_chunks: list[Chunk]
    dropped_chunks: int
    raw_tokens: int
    compressed_tokens: int
    packed_tokens: int
    token_budget: int
    compression_ratio: float
    budget_utilization: float
    ordering: str
    compression: str
    metadata: dict[str, float | int | str] = field(default_factory=dict)


def _content_terms(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in _WORD_PATTERN.findall(text)
        if len(tok) > 1 and tok.lower() not in _STOPWORDS
    }


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def score_relevance(text: str, query: str) -> float:
    """Compute lightweight lexical relevance between a text span and a query."""
    query_terms = _content_terms(query)
    if not query_terms:
        return 0.0
    text_terms = _content_terms(text)
    if not text_terms:
        return 0.0

    overlap = len(query_terms & text_terms)
    coverage = overlap / len(query_terms)

    # Slight boost for identifier-like tokens (e.g. SLA codes, uppercase constants, numbers)
    special_bonus = 0.0
    if re.search(r"[A-Z]{2,}_[A-Z0-9_]+|\b\d+(?:\.\d+)?%?\b", text):
        special_bonus = 0.15

    return round(min(1.0, coverage + special_bonus), 4)


def compress_context(
    chunks: Sequence[Chunk],
    query: str = "",
    mode: str = "none",
    dedup_threshold: float = 0.8,
    keep_ratio: float = 0.65,
) -> list[Chunk]:
    """Compress chunks using deduplication and/or extractive sentence filtering.

    Modes:
      - ``none``: return chunks unmodified.
      - ``dedup``: remove duplicate / near-duplicate sentences across chunks.
      - ``extractive``: deduplicate sentences and retain the top query-relevant sentences.
    """
    if mode not in {"none", "dedup", "extractive"}:
        raise ValueError(
            f"Unsupported compression mode '{mode}'. Expected one of: none, dedup, extractive."
        )
    if not chunks or mode == "none":
        return list(chunks)

    seen_sentence_sets: list[set[str]] = []
    compressed: list[Chunk] = []

    for chunk in chunks:
        sentences = split_sentences(chunk.text)
        if not sentences:
            continue

        unique_sentences: list[str] = []
        for sentence in sentences:
            terms = _content_terms(sentence)
            is_duplicate = any(
                _jaccard_similarity(terms, prev) >= dedup_threshold
                for prev in seen_sentence_sets
            )
            if not is_duplicate:
                seen_sentence_sets.append(terms)
                unique_sentences.append(sentence)

        if not unique_sentences:
            continue

        if mode == "extractive" and len(unique_sentences) > 1:
            scored = [
                (idx, score_relevance(sent, query), sent)
                for idx, sent in enumerate(unique_sentences)
            ]
            keep_count = max(1, int(round(len(unique_sentences) * keep_ratio)))
            top_items = sorted(scored, key=lambda item: (-item[1], item[0]))[:keep_count]
            # Restore original sentence order for readability
            selected_sentences = [
                item[2] for item in sorted(top_items, key=lambda item: item[0])
            ]
        else:
            selected_sentences = unique_sentences

        new_text = " ".join(selected_sentences)
        compressed.append(
            Chunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                text=new_text,
                token_count=estimate_tokens(new_text),
                strategy=chunk.strategy,
                priority=chunk.priority,
                heading=chunk.heading,
                metadata={**chunk.metadata, "compressed_mode": mode},
            )
        )

    return compressed


def _apply_lost_in_middle_ordering(ranked: list[Chunk]) -> list[Chunk]:
    """Place highest-ranked chunks at the start and end of the prompt."""
    left: list[Chunk] = []
    right: list[Chunk] = []
    for idx, chunk in enumerate(ranked):
        if idx % 2 == 0:
            left.append(chunk)
        else:
            right.insert(0, chunk)
    return left + right


def pack_prompt(
    chunks: Sequence[Chunk],
    token_budget: int,
    query: str = "",
    system_prompt: str = "Answer the user query strictly using the provided context.",
    compression: str = "none",
    ordering: str = "relevance",
) -> PackedContext:
    """Compress and pack chunks into a prompt without exceeding `token_budget`."""
    if token_budget <= 0:
        raise ValueError("token_budget must be positive")
    if ordering not in {"priority", "relevance", "lost_in_middle"}:
        raise ValueError(
            f"Unsupported ordering '{ordering}'. "
            "Expected one of: priority, relevance, lost_in_middle."
        )

    raw_tokens = sum(chunk.token_count for chunk in chunks)
    processed_chunks = compress_context(chunks, query=query, mode=compression)
    compressed_tokens = sum(chunk.token_count for chunk in processed_chunks)

    scored_chunks = [
        (chunk, score_relevance(chunk.text, query)) for chunk in processed_chunks
    ]

    if ordering == "priority":
        scored_chunks.sort(key=lambda item: (-item[0].priority, -item[1], item[0].chunk_id))
    else:
        scored_chunks.sort(key=lambda item: (-item[1], -item[0].priority, item[0].chunk_id))

    header = f"System: {system_prompt}\nQuery: {query}\nContext:\n"
    header_tokens = estimate_tokens(header)
    available_tokens = max(0, token_budget - header_tokens)

    selected: list[Chunk] = []
    used_context_tokens = 0

    for chunk, _rel in scored_chunks:
        block = f"[{chunk.doc_id}] {chunk.text}"
        block_tokens = estimate_tokens(block)
        if used_context_tokens + block_tokens <= available_tokens:
            selected.append(chunk)
            used_context_tokens += block_tokens

    if ordering == "lost_in_middle" and len(selected) > 2:
        selected = _apply_lost_in_middle_ordering(selected)

    context_body = "\n\n".join(f"[{c.doc_id}] {c.text}" for c in selected)
    prompt = f"{header}{context_body}".strip()
    packed_tokens = estimate_tokens(prompt)

    compression_ratio = (
        round(raw_tokens / packed_tokens, 3) if packed_tokens > 0 else 0.0
    )
    budget_utilization = round(min(1.0, packed_tokens / token_budget), 4)

    return PackedContext(
        prompt=prompt,
        selected_chunks=selected,
        dropped_chunks=max(0, len(processed_chunks) - len(selected)),
        raw_tokens=raw_tokens,
        compressed_tokens=compressed_tokens,
        packed_tokens=packed_tokens,
        token_budget=token_budget,
        compression_ratio=compression_ratio,
        budget_utilization=budget_utilization,
        ordering=ordering,
        compression=compression,
        metadata={
            "header_tokens": header_tokens,
            "context_tokens": used_context_tokens,
        },
    )
