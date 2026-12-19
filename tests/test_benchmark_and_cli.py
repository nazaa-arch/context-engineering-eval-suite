"""Tests for benchmark runner, Markdown/JSON reporting, and CLI entrypoint."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from context_eval.benchmark import format_markdown_report, run_benchmark_suite
from context_eval.cli import load_dataset, main

SAMPLE_PATH = Path(__file__).resolve().parent.parent / "examples" / "sample_docs.json"


class TestBenchmarkAndCLI(unittest.TestCase):
    def test_run_benchmark_suite_on_sample_docs(self) -> None:
        documents, query, needles = load_dataset(SAMPLE_PATH)
        report = run_benchmark_suite(
            documents=documents,
            query=query,
            needles=needles,
            token_budget=220,
        )
        self.assertEqual(report.document_count, 4)
        self.assertEqual(report.needle_count, 3)
        self.assertEqual(len(report.results), 4)
        self.assertTrue(report.best_strategy)

        for result in report.results:
            self.assertLessEqual(result.packed_tokens, 220)
            self.assertGreaterEqual(result.needle_recall, 0.0)
            self.assertLessEqual(result.needle_recall, 1.0)
            self.assertGreaterEqual(result.latency_ms, 0.0)

        # At least one strategy should achieve full 100% needle recall on the sample set
        best_recall = max(r.needle_recall for r in report.results)
        self.assertEqual(best_recall, 1.0)

        markdown = format_markdown_report(report)
        self.assertIn("# Context Engineering Benchmark Report", markdown)
        self.assertIn(report.best_strategy, markdown)

    def test_cli_json_output_stdout_and_file(self) -> None:
        stdout_buf = io.StringIO()
        with patch("sys.stdout", stdout_buf):
            exit_code = main(
                [
                    "--input",
                    str(SAMPLE_PATH),
                    "--budget",
                    "220",
                    "--format",
                    "json",
                ]
            )
        self.assertEqual(exit_code, 0)
        payload = json.loads(stdout_buf.getvalue())
        self.assertEqual(payload["token_budget"], 220)
        self.assertEqual(len(payload["results"]), 4)
        self.assertIn("best_strategy", payload)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "report.md"
            code = main(
                [
                    "--input",
                    str(SAMPLE_PATH),
                    "--budget",
                    "220",
                    "--format",
                    "markdown",
                    "--output",
                    str(out_path),
                ]
            )
            self.assertEqual(code, 0)
            content = out_path.read_text(encoding="utf-8")
            self.assertIn("| Strategy | Chunker |", content)


if __name__ == "__main__":
    unittest.main()
