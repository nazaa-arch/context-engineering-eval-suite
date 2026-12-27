"""Context Engineering Evaluation & Benchmark Suite."""

from context_eval.benchmark import (
    BenchmarkResult,
    BenchmarkSuiteReport,
    StrategyConfig,
    default_strategies,
    evaluate_strategy,
    format_markdown_report,
    run_benchmark_suite,
)
from context_eval.chunkers import (
    Chunk,
    chunk_text,
    estimate_tokens,
    fixed_window_chunker,
    markdown_heading_chunker,
    sentence_aware_chunker,
)
from context_eval.packer import (
    Document,
    PackedContext,
    compress_context,
    pack_prompt,
    score_relevance,
)

__all__ = [
    "BenchmarkResult",
    "BenchmarkSuiteReport",
    "Chunk",
    "Document",
    "PackedContext",
    "StrategyConfig",
    "chunk_text",
    "compress_context",
    "default_strategies",
    "estimate_tokens",
    "evaluate_strategy",
    "fixed_window_chunker",
    "format_markdown_report",
    "markdown_heading_chunker",
    "pack_prompt",
    "run_benchmark_suite",
    "score_relevance",
    "sentence_aware_chunker",
]
__version__ = "1.0.0"
