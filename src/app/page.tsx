"use client";

import { useMemo, useState } from "react";
import {
  SAMPLE_DATASET,
  runClientBenchmarkSuite,
} from "@/lib/benchmark";

export default function BenchmarkDashboardPage() {
  const [tokenBudget, setTokenBudget] = useState<number>(220);
  const [chunkSize, setChunkSize] = useState<number>(75);
  const [overlap, setOverlap] = useState<number>(15);
  const [query, setQuery] = useState<string>(SAMPLE_DATASET.query);
  const [selectedStrategy, setSelectedStrategy] = useState<string>(
    "markdown-extractive-relevance"
  );

  const report = useMemo(
    () =>
      runClientBenchmarkSuite({
        documents: SAMPLE_DATASET.documents,
        query,
        needles: SAMPLE_DATASET.needles,
        tokenBudget,
        chunkSize,
        overlap,
      }),
    [query, tokenBudget, chunkSize, overlap]
  );

  const activeRow =
    report.results.find((r) => r.strategy === selectedStrategy) ??
    report.results[0];

  const bestRow =
    report.results.find((r) => r.strategy === report.bestStrategy) ??
    report.results[0];

  return (
    <main className="container">
      <header className="header">
        <div>
          <p className="eyebrow">Context Engineering Evaluation Suite</p>
          <h1 className="title">Chunking, Packing &amp; Compression Benchmark</h1>
          <p className="subtitle">
            Compare needle-in-a-haystack recall, token compression ratio, budget
            utilization, and latency across production context strategies.
          </p>
        </div>
        <span className="badge">
          {report.documentCount} docs · {report.needleCount} needles · budget{" "}
          {report.tokenBudget} tok
        </span>
      </header>

      <section className="grid-controls">
        <div className="card">
          <div className="control-label">
            <span>Token Budget</span>
            <span className="control-value">{tokenBudget} tokens</span>
          </div>
          <input
            type="range"
            min={90}
            max={420}
            step={10}
            value={tokenBudget}
            onChange={(e) => setTokenBudget(Number(e.target.value))}
          />
        </div>

        <div className="card">
          <div className="control-label">
            <span>Target Chunk Size</span>
            <span className="control-value">{chunkSize} tokens</span>
          </div>
          <input
            type="range"
            min={35}
            max={140}
            step={5}
            value={chunkSize}
            onChange={(e) => setChunkSize(Number(e.target.value))}
          />
        </div>

        <div className="card">
          <div className="control-label">
            <span>Window Overlap</span>
            <span className="control-value">{overlap} tokens</span>
          </div>
          <input
            type="range"
            min={0}
            max={30}
            step={5}
            value={overlap}
            onChange={(e) => setOverlap(Number(e.target.value))}
          />
        </div>
      </section>

      <section className="card" style={{ marginBottom: "1.5rem" }}>
        <h2 className="card-title">
          <span>Evaluation Query</span>
          <span className="pill">
            Needles: {SAMPLE_DATASET.needles.join(" · ")}
          </span>
        </h2>
        <input
          className="text-input"
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          aria-label="Evaluation Query"
        />
      </section>

      <section className="kpi-grid">
        <div className="card">
          <div className="kpi-label">Top Strategy</div>
          <div className="kpi-value" style={{ fontSize: "1.05rem" }}>
            {bestRow?.strategy}
          </div>
          <div className="kpi-sub">
            {bestRow?.chunker} + {bestRow?.compression}
          </div>
        </div>

        <div className="card">
          <div className="kpi-label">Best Needle Recall</div>
          <div className="kpi-value">
            {((bestRow?.needleRecall ?? 0) * 100).toFixed(1)}%
          </div>
          <div className="kpi-sub">
            {bestRow?.needlesFound} / {bestRow?.needlesTotal} needles preserved
          </div>
        </div>

        <div className="card">
          <div className="kpi-label">Compression Ratio</div>
          <div className="kpi-value">
            {(bestRow?.compressionRatio ?? 0).toFixed(2)}x
          </div>
          <div className="kpi-sub">
            {bestRow?.packedTokens} packed / {bestRow?.rawTokens} raw tokens
          </div>
        </div>

        <div className="card">
          <div className="kpi-label">Budget Utilization</div>
          <div className="kpi-value">
            {((bestRow?.budgetUtilization ?? 0) * 100).toFixed(1)}%
          </div>
          <div className="kpi-sub">
            Latency: {(bestRow?.latencyMs ?? 0).toFixed(2)} ms
          </div>
        </div>
      </section>

      <section className="card">
        <h2 className="card-title">
          <span>Strategy Matrix Comparison</span>
          <span style={{ fontSize: "0.8rem", color: "var(--muted)" }}>
            Click a row to inspect the packed prompt
          </span>
        </h2>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Strategy</th>
                <th>Chunker</th>
                <th>Compression</th>
                <th>Ordering</th>
                <th>Needle Recall</th>
                <th>Packed / Raw</th>
                <th>Compression</th>
                <th>Budget Util</th>
                <th>Latency</th>
              </tr>
            </thead>
            <tbody>
              {report.results.map((row) => {
                const isBest = row.strategy === report.bestStrategy;
                const isSelected = row.strategy === activeRow?.strategy;
                return (
                  <tr
                    key={row.strategy}
                    className={isSelected ? "selected" : undefined}
                    onClick={() => setSelectedStrategy(row.strategy)}
                  >
                    <td>
                      <span className="pill">{row.strategy}</span>
                      {isBest && <span className="pill pill-best">BEST</span>}
                    </td>
                    <td>{row.chunker}</td>
                    <td>{row.compression}</td>
                    <td>{row.ordering}</td>
                    <td>
                      <span className="bar-track">
                        <span
                          className="bar-fill"
                          style={{ width: `${row.needleRecall * 100}%` }}
                        />
                      </span>
                      {(row.needleRecall * 100).toFixed(0)}% ({row.needlesFound}/
                      {row.needlesTotal})
                    </td>
                    <td>
                      {row.packedTokens} / {row.rawTokens}
                    </td>
                    <td>{row.compressionRatio.toFixed(2)}x</td>
                    <td>{(row.budgetUtilization * 100).toFixed(1)}%</td>
                    <td>{row.latencyMs.toFixed(2)} ms</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {activeRow && (
          <div>
            <h3
              className="card-title"
              style={{ marginTop: "1.35rem", marginBottom: "0.5rem" }}
            >
              <span>Packed Prompt Inspector — {activeRow.strategy}</span>
              <span className="pill">
                {activeRow.selectedChunks} selected / {activeRow.droppedChunks}{" "}
                dropped chunks
              </span>
            </h3>
            <pre className="preview-box">{activeRow.promptPreview}</pre>
          </div>
        )}
      </section>
    </main>
  );
}
