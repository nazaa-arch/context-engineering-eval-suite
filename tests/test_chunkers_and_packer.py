"""Tests for chunking strategies, compression, and token-budget prompt packing."""

from __future__ import annotations

import unittest

from context_eval.chunkers import (
    Chunk,
    chunk_text,
    estimate_tokens,
    fixed_window_chunker,
    markdown_heading_chunker,
    sentence_aware_chunker,
)
from context_eval.packer import compress_context, pack_prompt


class TestChunkers(unittest.TestCase):
    def test_fixed_window_chunker_overlap_and_coverage(self) -> None:
        text = " ".join(f"word{i}" for i in range(30))
        chunks = fixed_window_chunker(text, doc_id="doc1", chunk_size=10, overlap=2)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0].strategy, "fixed_window")
        self.assertIn("word0", chunks[0].text)
        self.assertIn("word29", chunks[-1].text)
        # Overlap check: word8 and word9 should appear in both chunk 0 and chunk 1
        self.assertIn("word8", chunks[0].text)
        self.assertIn("word8", chunks[1].text)

    def test_sentence_aware_chunker_preserves_sentences(self) -> None:
        text = (
            "Service alpha handles ingress traffic. "
            "Service beta performs token validation. "
            "Service gamma writes audit logs to cold storage."
        )
        chunks = sentence_aware_chunker(
            text, doc_id="doc2", chunk_size=10, overlap_sentences=0
        )
        self.assertEqual(len(chunks), 3)
        self.assertTrue(all(c.text.endswith(".") for c in chunks))

    def test_markdown_heading_chunker_splits_sections(self) -> None:
        md = (
            "# Overview\nIntro line one.\n\n"
            "## Failover\nSLA is FAILOVER_SLA_99_95_PERCENT.\n\n"
            "## Audits\nPostmortems happen within 48 hours."
        )
        chunks = markdown_heading_chunker(md, doc_id="runbook", chunk_size=60)
        self.assertEqual(len(chunks), 3)
        self.assertEqual([c.heading for c in chunks], ["Overview", "Failover", "Audits"])

    def test_chunk_text_rejects_unknown_strategy(self) -> None:
        with self.assertRaises(ValueError):
            chunk_text("hello world", strategy="unknown_mode")


class TestCompressorAndPacker(unittest.TestCase):
    def test_dedup_compression_removes_duplicate_sentences(self) -> None:
        text = (
            "Automated rollback triggers when error rate exceeds 0.8%. "
            "Automated rollback triggers when error rate exceeds 0.8%. "
            "Artifacts stay in the registry for ninety days."
        )
        chunk = Chunk(
            chunk_id="c1",
            doc_id="deploy",
            text=text,
            token_count=estimate_tokens(text),
            strategy="sentence_aware",
        )
        compressed = compress_context([chunk], query="rollback error rate", mode="dedup")
        self.assertEqual(len(compressed), 1)
        self.assertLess(compressed[0].token_count, chunk.token_count)
        self.assertEqual(compressed[0].text.count("Automated rollback"), 1)

    def test_extractive_compression_retains_relevant_sentence(self) -> None:
        text = (
            "Office snacks are restocked every Monday morning. "
            "The production failover target is FAILOVER_SLA_99_95_PERCENT across zones. "
            "Parking badges can be renewed at reception."
        )
        chunk = Chunk(
            chunk_id="c2",
            doc_id="runbook",
            text=text,
            token_count=estimate_tokens(text),
            strategy="sentence_aware",
        )
        compressed = compress_context(
            [chunk],
            query="What is the production failover SLA?",
            mode="extractive",
            keep_ratio=0.4,
        )
        self.assertEqual(len(compressed), 1)
        self.assertIn("FAILOVER_SLA_99_95_PERCENT", compressed[0].text)
        self.assertLess(compressed[0].token_count, chunk.token_count)

    def test_pack_prompt_enforces_token_budget_and_edge_ordering(self) -> None:
        chunks = [
            Chunk(
                chunk_id=f"c{i}",
                doc_id=f"doc{i}",
                text=f"Chunk {i} discusses failover SLA metrics and canary rollout threshold {i}.",
                token_count=15,
                strategy="sentence_aware",
                priority=3 - (i % 3),
            )
            for i in range(6)
        ]
        packed = pack_prompt(
            chunks=chunks,
            token_budget=95,
            query="failover SLA canary rollout",
            compression="none",
            ordering="lost_in_middle",
        )
        self.assertLessEqual(packed.packed_tokens, 95)
        self.assertGreater(len(packed.selected_chunks), 0)
        self.assertGreater(packed.budget_utilization, 0.0)
        self.assertLessEqual(packed.budget_utilization, 1.0)


if __name__ == "__main__":
    unittest.main()
