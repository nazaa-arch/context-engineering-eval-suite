# Changelog

All notable changes to this project will be documented in this file.

## [1.0.0] - 2026-12-27 (`update`)

### Stable Release
- Promoted to stable `v1.0.0` release.

## [0.1.0] - 2026-12-19

### Added
- Zero-dependency Python 3.10+ core package (`context_eval`) with:
  - Fixed-window, sentence-aware, and Markdown-heading chunking strategies (`chunkers.py`).
  - Token-budget prompt packer and extractive/deduplicating context compressor (`packer.py`).
  - Benchmark runner measuring needle-in-a-haystack recall, token compression ratio, budget utilization, and latency (`benchmark.py`).
  - CLI (`context-eval` / `python -m context_eval`) supporting JSON and Markdown table outputs (`cli.py`).
  - Optional FastAPI HTTP service wrapper guarded by lazy import (`api.py`).
- Next.js App Router interactive evaluation dashboard (`src/app/`, `src/lib/benchmark.ts`).
- Sample multi-document dataset with embedded needles (`examples/sample_docs.json`).
- Comprehensive `unittest` test suite and GitHub Actions CI workflow (Python 3.11 & 3.13).
