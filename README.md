# Context Engineering Evaluation & Benchmark Suite

[![CI](https://github.com/nazafirmansyah/context-engineering-eval-suite/actions/workflows/ci.yml/badge.svg)](https://github.com/nazafirmansyah/context-engineering-eval-suite/actions/workflows/ci.yml)
[![Update](https://img.shields.io/badge/Update-2026--12--19-2563eb.svg)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](LICENSE)

Evaluation and benchmark suite for testing **chunking**, **prompt packing**, and **context compression** strategies before deploying LLM pipelines to production.

Built with a **zero-dependency Python 3.10+ core** (with an optional FastAPI API wrapper) and an interactive **Next.js App Router dashboard**.

## Key Metrics

| Metric | Description |
| --- | --- |
| **Needle-in-a-Haystack Recall** | Fraction of target ground-truth needles preserved inside the final packed prompt under strict token budgets. |
| **Token Compression Ratio** | Ratio of raw input tokens to final packed context tokens (`raw_tokens / packed_tokens`, higher means stronger compression). |
| **Budget Utilization** | Share of the configured prompt token budget actually consumed (`packed_tokens / token_budget`). |
| **Pipeline Latency (ms)** | End-to-end wall-clock execution time for chunking, compression, and packing in milliseconds. |

## Architecture

- **`context_eval/chunkers.py`**: `fixed_window`, `sentence_aware`, and `markdown_heading` chunkers with configurable token limits and overlap.
- **`context_eval/packer.py`**:
  - Extractive + near-duplicate context compressor (sentence-level query relevance scoring + Jaccard deduplication).
  - Token-budget prompt packer supporting `priority`, `relevance`, and `lost_in_middle` (edge-placement) ordering.
- **`context_eval/benchmark.py`**: Matrix runner comparing strategy combinations across documents, queries, and needles.
- **`context_eval/cli.py`**: Command-line runner exporting Markdown tables or structured JSON reports.
- **`context_eval/api.py`**: Optional FastAPI service (`POST /api/benchmark`, `GET /health`) guarded by `try/except` so the core library requires zero third-party packages.
- **`src/` (Next.js App Router)**: Interactive benchmark dashboard to tune token budgets, chunk sizes, compression modes, and inspect strategy trade-offs visually.

## Quickstart (Python Core & CLI)

No `pip install` is required to run the core suite or tests (Python 3.10+ stdlib only):

```bash
# Run the built-in benchmark on the sample dataset
python -m context_eval --input examples/sample_docs.json --budget 220 --format markdown

# Export JSON report
python -m context_eval --input examples/sample_docs.json --budget 220 --format json

# Run unit tests
python -m unittest discover -s tests -v
```

Optional editable install for the `context-eval` CLI command and FastAPI server:

```bash
pip install -e ".[api]"
context-eval --input examples/sample_docs.json --budget 220
uvicorn context_eval.api:app --reload --port 8000
```

## Quickstart (Next.js Dashboard)

```bash
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) to compare chunking strategies (`fixed_window`, `sentence_aware`, `markdown_heading`), compression modes (`none`, `dedup`, `extractive`), and packing orders interactively, or connect to the optional FastAPI backend via `NEXT_PUBLIC_API_URL`.

## License

MIT — see [LICENSE](LICENSE).
