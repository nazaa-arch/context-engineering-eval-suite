"""Benchmark runner for evaluating chunking, compression, and packing strategies."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any, Sequence

from context_eval.chunkers import Chunk, chunk_text
from context_eval.packer import Document, pack_prompt


@dataclass(frozen=True)
class StrategyConfig:
    """Configuration for a single context engineering pipeline run."""

    name: str
    chunker: str = "sentence_aware"
    chunk_size: int = 80
    overlap: int = 16
    compression: str = "none"
    ordering: str = "relevance"


@dataclass(frozen=True)
class BenchmarkResult:
    """Measured metrics for one StrategyConfig."""

    strategy: str
    chunker: str
    compression: str
    ordering: str
    chunk_size: int
    overlap: int
    total_chunks: int
    selected_chunks: int
    dropped_chunks: int
    raw_tokens: int
    compressed_tokens: int
    packed_tokens: int
    token_budget: int
    needle_recall: float
    needles_found: int
    needles_total: int
    compression_ratio: float
    budget_utilization: float
    latency_ms: float
    prompt_preview: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkSuiteReport:
    """Aggregated benchmark output across multiple strategies."""

    query: str
    token_budget: int
    document_count: int
    needle_count: int
    results: list[BenchmarkResult]
    best_strategy: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "token_budget": self.token_budget,
            "document_count": self.document_count,
            "needle_count": self.needle_count,
            "best_strategy": self.best_strategy,
            "results": [item.to_dict() for item in self.results],
        }


def default_strategies(chunk_size: int = 75, overlap: int = 15) -> list[StrategyConfig]:
    """Return a balanced matrix of production context engineering strategies."""
    return [
        StrategyConfig(
            name="fixed-none-priority",
            chunker="fixed_window",
            chunk_size=chunk_size,
            overlap=overlap,
            compression="none",
            ordering="priority",
        ),
        StrategyConfig(
            name="sentence-dedup-relevance",
            chunker="sentence_aware",
            chunk_size=chunk_size,
            overlap=overlap,
            compression="dedup",
            ordering="relevance",
        ),
        StrategyConfig(
            name="markdown-extractive-relevance",
            chunker="markdown_heading",
            chunk_size=chunk_size,
            overlap=0,
            compression="extractive",
            ordering="relevance",
        ),
        StrategyConfig(
            name="markdown-extractive-edge",
            chunker="markdown_heading",
            chunk_size=chunk_size,
            overlap=0,
            compression="extractive",
            ordering="lost_in_middle",
        ),
    ]


def evaluate_strategy(
    documents: Sequence[Document],
    query: str,
    needles: Sequence[str],
    token_budget: int,
    config: StrategyConfig,
) -> BenchmarkResult:
    """Run one strategy end-to-end and collect recall, compression, and latency metrics."""
    started = time.perf_counter()

    all_chunks: list[Chunk] = []
    for doc in documents:
        all_chunks.extend(
            chunk_text(
                text=doc.content,
                strategy=config.chunker,
                doc_id=doc.id,
                chunk_size=config.chunk_size,
                overlap=config.overlap,
                priority=doc.priority,
            )
        )

    packed = pack_prompt(
        chunks=all_chunks,
        token_budget=token_budget,
        query=query,
        compression=config.compression,
        ordering=config.ordering,
    )

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)

    prompt_lower = packed.prompt.lower()
    needles_found = sum(1 for needle in needles if needle.lower() in prompt_lower)
    needles_total = len(needles)
    needle_recall = (
        round(needles_found / needles_total, 4) if needles_total > 0 else 1.0
    )

    preview = packed.prompt[:220] + ("..." if len(packed.prompt) > 220 else "")

    return BenchmarkResult(
        strategy=config.name,
        chunker=config.chunker,
        compression=config.compression,
        ordering=config.ordering,
        chunk_size=config.chunk_size,
        overlap=config.overlap,
        total_chunks=len(all_chunks),
        selected_chunks=len(packed.selected_chunks),
        dropped_chunks=packed.dropped_chunks,
        raw_tokens=packed.raw_tokens,
        compressed_tokens=packed.compressed_tokens,
        packed_tokens=packed.packed_tokens,
        token_budget=token_budget,
        needle_recall=needle_recall,
        needles_found=needles_found,
        needles_total=needles_total,
        compression_ratio=packed.compression_ratio,
        budget_utilization=packed.budget_utilization,
        latency_ms=elapsed_ms,
        prompt_preview=preview,
    )


def run_benchmark_suite(
    documents: Sequence[Document],
    query: str,
    needles: Sequence[str],
    token_budget: int = 220,
    strategies: Sequence[StrategyConfig] | None = None,
) -> BenchmarkSuiteReport:
    """Execute a full benchmark matrix and rank the best strategy."""
    active_strategies = list(strategies) if strategies else default_strategies()
    results = [
        evaluate_strategy(
            documents=documents,
            query=query,
            needles=needles,
            token_budget=token_budget,
            config=cfg,
        )
        for cfg in active_strategies
    ]

    # Rank primarily by needle recall, then compression ratio, then lower latency.
    ranked = sorted(
        results,
        key=lambda r: (-r.needle_recall, -r.compression_ratio, r.latency_ms),
    )
    best_strategy = ranked[0].strategy if ranked else ""

    return BenchmarkSuiteReport(
        query=query,
        token_budget=token_budget,
        document_count=len(documents),
        needle_count=len(needles),
        results=results,
        best_strategy=best_strategy,
    )


def format_markdown_report(report: BenchmarkSuiteReport) -> str:
    """Render a BenchmarkSuiteReport as a clean GitHub-flavored Markdown table."""
    lines = [
        "# Context Engineering Benchmark Report",
        "",
        f"- **Query:** {report.query}",
        f"- **Token Budget:** {report.token_budget}",
        f"- **Documents:** {report.document_count} | **Needles:** {report.needle_count}",
        f"- **Best Strategy:** `{report.best_strategy}`",
        "",
        "| Strategy | Chunker | Compression | Ordering | Recall | Packed / Raw Tokens | Compression Ratio | Budget Util | Latency (ms) |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in report.results:
        recall_pct = f"{row.needle_recall * 100:.1f}% ({row.needles_found}/{row.needles_total})"
        util_pct = f"{row.budget_utilization * 100:.1f}%"
        lines.append(
            f"| `{row.strategy}` | {row.chunker} | {row.compression} | {row.ordering} | "
            f"{recall_pct} | {row.packed_tokens} / {row.raw_tokens} | "
            f"{row.compression_ratio:.2f}x | {util_pct} | {row.latency_ms:.3f} |"
        )

    return "\n".join(lines)
