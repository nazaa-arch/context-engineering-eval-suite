"""Optional FastAPI wrapper for the Context Engineering Evaluation Suite.

The core `context_eval` package has zero third-party runtime dependencies.
Install optional API extras (`pip install -e ".[api]"`) to run this server with uvicorn.
"""

from __future__ import annotations

from typing import Any

from context_eval.benchmark import default_strategies, run_benchmark_suite
from context_eval.packer import Document

try:
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field

    HAS_FASTAPI = True
except ImportError:  # pragma: no cover - optional dependency
    HAS_FASTAPI = False
    FastAPI = None  # type: ignore[assignment]
    CORSMiddleware = None  # type: ignore[assignment]
    BaseModel = object  # type: ignore[assignment,misc]
    Field = None  # type: ignore[assignment]


def create_app() -> Any:
    """Create the FastAPI application when fastapi is installed."""
    if not HAS_FASTAPI:
        raise RuntimeError(
            "FastAPI is not installed. Install optional dependencies with: pip install -e '.[api]'"
        )

    class DocumentPayload(BaseModel):  # type: ignore[valid-type,misc]
        id: str
        content: str
        title: str = ""
        priority: int = 1

    class BenchmarkRequest(BaseModel):  # type: ignore[valid-type,misc]
        query: str
        needles: list[str] = Field(default_factory=list)
        documents: list[DocumentPayload]
        token_budget: int = Field(default=220, gt=0)
        chunk_size: int = Field(default=75, gt=0)
        overlap: int = Field(default=15, ge=0)

    api = FastAPI(
        title="Context Engineering Evaluation & Benchmark API",
        version="0.1.0",
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "context-engineering-eval-suite"}

    @api.post("/api/benchmark")
    def run_benchmark(payload: BenchmarkRequest) -> dict[str, Any]:
        docs = [
            Document(
                id=doc.id,
                title=doc.title,
                content=doc.content,
                priority=doc.priority,
            )
            for doc in payload.documents
        ]
        strategies = default_strategies(
            chunk_size=payload.chunk_size,
            overlap=payload.overlap,
        )
        report = run_benchmark_suite(
            documents=docs,
            query=payload.query,
            needles=payload.needles,
            token_budget=payload.token_budget,
            strategies=strategies,
        )
        return report.to_dict()

    return api


app = create_app() if HAS_FASTAPI else None
