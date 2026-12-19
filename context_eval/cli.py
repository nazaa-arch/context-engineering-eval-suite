"""Command-line interface for the Context Engineering Evaluation & Benchmark Suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from context_eval.benchmark import (
    default_strategies,
    format_markdown_report,
    run_benchmark_suite,
)
from context_eval.packer import Document


def load_dataset(path: str | Path) -> tuple[list[Document], str, list[str]]:
    """Load documents, query, and needles from a JSON dataset file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    documents = [
        Document(
            id=str(item["id"]),
            title=str(item.get("title", "")),
            content=str(item["content"]),
            priority=int(item.get("priority", 1)),
        )
        for item in data.get("documents", [])
    ]
    query = str(data.get("query", ""))
    needles = [str(n) for n in data.get("needles", [])]
    return documents, query, needles


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="context-eval",
        description="Benchmark chunking, prompt packing, and context compression strategies.",
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Path to JSON dataset containing documents, query, and needles.",
    )
    parser.add_argument(
        "--budget",
        "-b",
        type=int,
        default=220,
        help="Maximum prompt token budget (default: 220).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=75,
        help="Target chunk size in estimated tokens (default: 75).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=15,
        help="Chunk overlap in tokens/words for sliding window strategies (default: 15).",
    )
    parser.add_argument(
        "--format",
        "-f",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format: markdown or json (default: markdown).",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Optional file path to write the rendered report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    documents, query, needles = load_dataset(args.input)
    strategies = default_strategies(chunk_size=args.chunk_size, overlap=args.overlap)
    report = run_benchmark_suite(
        documents=documents,
        query=query,
        needles=needles,
        token_budget=args.budget,
        strategies=strategies,
    )

    rendered = (
        json.dumps(report.to_dict(), indent=2)
        if args.format == "json"
        else format_markdown_report(report)
    )

    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
