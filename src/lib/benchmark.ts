export type ChunkerStrategy = "fixed_window" | "sentence_aware" | "markdown_heading";
export type CompressionMode = "none" | "dedup" | "extractive";
export type OrderingMode = "priority" | "relevance" | "lost_in_middle";

export interface EvalDocument {
  id: string;
  title: string;
  priority: number;
  content: string;
}

export interface StrategyConfig {
  name: string;
  chunker: ChunkerStrategy;
  chunkSize: number;
  overlap: number;
  compression: CompressionMode;
  ordering: OrderingMode;
}

export interface BenchmarkResult {
  strategy: string;
  chunker: ChunkerStrategy;
  compression: CompressionMode;
  ordering: OrderingMode;
  chunkSize: number;
  overlap: number;
  totalChunks: number;
  selectedChunks: number;
  droppedChunks: number;
  rawTokens: number;
  compressedTokens: number;
  packedTokens: number;
  tokenBudget: number;
  needleRecall: number;
  needlesFound: number;
  needlesTotal: number;
  compressionRatio: number;
  budgetUtilization: number;
  latencyMs: number;
  promptPreview: string;
}

export interface BenchmarkSuiteReport {
  query: string;
  tokenBudget: number;
  documentCount: number;
  needleCount: number;
  bestStrategy: string;
  results: BenchmarkResult[];
}

interface InternalChunk {
  chunkId: string;
  docId: string;
  text: string;
  tokenCount: number;
  priority: number;
}

const STOPWORDS = new Set([
  "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
  "is", "it", "of", "on", "or", "that", "the", "to", "was", "were",
  "what", "when", "where", "which", "with",
]);

export const SAMPLE_DATASET: {
  query: string;
  needles: string[];
  documents: EvalDocument[];
} = {
  query:
    "What is the production failover SLA, Canary rollback threshold, and Redis cache TTL?",
  needles: [
    "FAILOVER_SLA_99_95_PERCENT",
    "CANARY_ERROR_THRESHOLD_0_8_PERCENT",
    "REDIS_SESSION_TTL_900_SECONDS",
  ],
  documents: [
    {
      id: "runbook-reliability",
      title: "Production Reliability & Incident Runbook",
      priority: 3,
      content:
        "# Reliability Overview\nOur distributed inference gateway serves regional traffic across three availability zones with automated health checks every five seconds. Every service emits structured telemetry to OpenTelemetry collectors.\n\n## Failover Policy\nRegional failover triggers automatically when two consecutive synthetic probes fail in the primary zone. The contracted production failover target is FAILOVER_SLA_99_95_PERCENT across rolling thirty-day windows. Regional failover triggers automatically when two consecutive synthetic probes fail in the primary zone.\n\n## Post-Incident Audits\nAfter any severity-one incident, engineering leads publish a blameless timeline within forty-eight hours and verify alert thresholds.",
    },
    {
      id: "deploy-canary",
      title: "Progressive Delivery & Canary Playbook",
      priority: 2,
      content:
        "# Progressive Rollouts\nAll backend releases roll out through 5%, 25%, 50%, and 100% traffic stages. Dashboards track p95 latency, saturation, and HTTP 5xx rates per deployment revision.\n\n## Rollback Guardrails\nAutomated rollback halts promotion immediately if the canary error budget exceeds CANARY_ERROR_THRESHOLD_0_8_PERCENT over a three-minute window. Operators can also trigger manual rollbacks from the release console. Automated rollback halts promotion immediately if the canary error budget exceeds CANARY_ERROR_THRESHOLD_0_8_PERCENT over a three-minute window.\n\n## Artifact Retention\nContainer images are signed with Cosign and retained for ninety days in the primary registry.",
    },
    {
      id: "caching-architecture",
      title: "Session & Prompt Caching Guidelines",
      priority: 2,
      content:
        "# Caching Layers\nWe maintain an edge CDN layer for static assets and a regional Redis cluster for low-latency session lookups and semantic prompt caching.\n\n## TTL Configuration\nActive user sessions expire using REDIS_SESSION_TTL_900_SECONDS to balance memory pressure with hit rate. Stale keys are evicted with volatile-lru when cluster memory crosses eighty percent.\n\n## Capacity Planning\nMonthly load tests simulate peak holiday concurrency at 3x baseline traffic.",
    },
    {
      id: "onboarding-notes",
      title: "General Team Onboarding Notes",
      priority: 1,
      content:
        "# Welcome to Platform Engineering\nNew engineers receive laptop provisioning checklists, VPN setup instructions, and links to weekly architecture office hours. Lunch-and-learn sessions happen every Thursday afternoon and are recorded for async viewing.\n\n## Office Logistics\nBadge access requests are handled by workplace operations. Please update your team directory profile during your first week.",
    },
  ],
};

export function estimateTokens(text: string): number {
  const matches = text.match(/\w+|[^\w\s]/g);
  return matches ? matches.length : 0;
}

function splitSentences(text: string): string[] {
  return text
    .trim()
    .split(/(?<=[.!?])\s+(?=[A-Z0-9#`"'])|(?:\r?\n){2,}/)
    .map((s) => s.replace(/\s+/g, " ").trim())
    .filter(Boolean);
}

function contentTerms(text: string): Set<string> {
  const words = text.toLowerCase().match(/[a-z0-9_]+/g) ?? [];
  return new Set(words.filter((w) => w.length > 1 && !STOPWORDS.has(w)));
}

function jaccard(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 && b.size === 0) return 1;
  if (a.size === 0 || b.size === 0) return 0;
  let intersection = 0;
  a.forEach((token) => {
    if (b.has(token)) intersection += 1;
  });
  return intersection / (a.size + b.size - intersection);
}

function scoreRelevance(text: string, query: string): number {
  const qTerms = contentTerms(query);
  const tTerms = contentTerms(text);
  if (qTerms.size === 0 || tTerms.size === 0) return 0;

  let overlap = 0;
  qTerms.forEach((term) => {
    if (tTerms.has(term)) overlap += 1;
  });

  const specialBonus = /[A-Z]{2,}_[A-Z0-9_]+|\b\d+(?:\.\d+)?%?\b/.test(text) ? 0.15 : 0;
  return Math.min(1, Number((overlap / qTerms.size + specialBonus).toFixed(4)));
}

function chunkDocument(doc: EvalDocument, config: StrategyConfig): InternalChunk[] {
  if (config.chunker === "fixed_window") {
    const words = doc.content.split(/\s+/).filter(Boolean);
    const overlap = Math.min(config.overlap, Math.max(0, config.chunkSize - 1));
    const step = Math.max(1, config.chunkSize - overlap);
    const out: InternalChunk[] = [];
    for (let i = 0, idx = 0; i < words.length; i += step, idx += 1) {
      const slice = words.slice(i, i + config.chunkSize).join(" ");
      out.push({
        chunkId: `${doc.id}:fixed:${idx}`,
        docId: doc.id,
        text: slice,
        tokenCount: estimateTokens(slice),
        priority: doc.priority,
      });
      if (i + config.chunkSize >= words.length) break;
    }
    return out;
  }

  if (config.chunker === "markdown_heading") {
    const lines = doc.content.split(/\r?\n/);
    const sections: string[] = [];
    let current: string[] = [];
    for (const raw of lines) {
      const line = raw.trim();
      if (/^#{1,6}\s+/.test(line) && current.length > 0) {
        sections.push(current.join("\n"));
        current = [line];
      } else if (line) {
        current.push(line);
      }
    }
    if (current.length > 0) sections.push(current.join("\n"));

    return sections.map((sec, idx) => ({
      chunkId: `${doc.id}:md:${idx}`,
      docId: doc.id,
      text: sec,
      tokenCount: estimateTokens(sec),
      priority: doc.priority,
    }));
  }

  // sentence_aware
  const sentences = splitSentences(doc.content);
  const out: InternalChunk[] = [];
  let buf: string[] = [];
  let bufTokens = 0;
  let idx = 0;

  for (const sentence of sentences) {
    const t = estimateTokens(sentence);
    if (buf.length > 0 && bufTokens + t > config.chunkSize) {
      const body = buf.join(" ");
      out.push({
        chunkId: `${doc.id}:sentence:${idx++}`,
        docId: doc.id,
        text: body,
        tokenCount: estimateTokens(body),
        priority: doc.priority,
      });
      buf = config.overlap > 0 ? buf.slice(-1) : [];
      bufTokens = buf.reduce((acc, s) => acc + estimateTokens(s), 0);
    }
    buf.push(sentence);
    bufTokens += t;
  }

  if (buf.length > 0) {
    const body = buf.join(" ");
    out.push({
      chunkId: `${doc.id}:sentence:${idx}`,
      docId: doc.id,
      text: body,
      tokenCount: estimateTokens(body),
      priority: doc.priority,
    });
  }
  return out;
}

function compressChunks(
  chunks: InternalChunk[],
  query: string,
  mode: CompressionMode
): InternalChunk[] {
  if (mode === "none") return chunks;

  const seen: Set<string>[] = [];
  const result: InternalChunk[] = [];

  for (const chunk of chunks) {
    const sentences = splitSentences(chunk.text);
    const unique: string[] = [];
    for (const s of sentences) {
      const terms = contentTerms(s);
      if (!seen.some((prev) => jaccard(terms, prev) >= 0.8)) {
        seen.push(terms);
        unique.push(s);
      }
    }
    if (unique.length === 0) continue;

    let selected = unique;
    if (mode === "extractive" && unique.length > 1) {
      const keep = Math.max(1, Math.round(unique.length * 0.65));
      selected = unique
        .map((s, idx) => ({ idx, s, score: scoreRelevance(s, query) }))
        .sort((a, b) => b.score - a.score || a.idx - b.idx)
        .slice(0, keep)
        .sort((a, b) => a.idx - b.idx)
        .map((item) => item.s);
    }

    const text = selected.join(" ");
    result.push({
      ...chunk,
      text,
      tokenCount: estimateTokens(text),
    });
  }

  return result;
}

export function runClientBenchmarkSuite(params: {
  documents: EvalDocument[];
  query: string;
  needles: string[];
  tokenBudget: number;
  chunkSize: number;
  overlap: number;
}): BenchmarkSuiteReport {
  const strategies: StrategyConfig[] = [
    {
      name: "fixed-none-priority",
      chunker: "fixed_window",
      chunkSize: params.chunkSize,
      overlap: params.overlap,
      compression: "none",
      ordering: "priority",
    },
    {
      name: "sentence-dedup-relevance",
      chunker: "sentence_aware",
      chunkSize: params.chunkSize,
      overlap: params.overlap,
      compression: "dedup",
      ordering: "relevance",
    },
    {
      name: "markdown-extractive-relevance",
      chunker: "markdown_heading",
      chunkSize: params.chunkSize,
      overlap: 0,
      compression: "extractive",
      ordering: "relevance",
    },
    {
      name: "markdown-extractive-edge",
      chunker: "markdown_heading",
      chunkSize: params.chunkSize,
      overlap: 0,
      compression: "extractive",
      ordering: "lost_in_middle",
    },
  ];

  const results: BenchmarkResult[] = strategies.map((cfg) => {
    const start = performance.now();
    const rawChunks = params.documents.flatMap((doc) => chunkDocument(doc, cfg));
    const rawTokens = rawChunks.reduce((sum, c) => sum + c.tokenCount, 0);

    const compressed = compressChunks(rawChunks, params.query, cfg.compression);
    const compressedTokens = compressed.reduce((sum, c) => sum + c.tokenCount, 0);

    const scored = compressed.map((chunk) => ({
      chunk,
      rel: scoreRelevance(chunk.text, params.query),
    }));

    if (cfg.ordering === "priority") {
      scored.sort((a, b) => b.chunk.priority - a.chunk.priority || b.rel - a.rel);
    } else {
      scored.sort((a, b) => b.rel - a.rel || b.chunk.priority - a.chunk.priority);
    }

    const header = `System: Answer the user query strictly using the provided context.\nQuery: ${params.query}\nContext:\n`;
    const available = Math.max(0, params.tokenBudget - estimateTokens(header));

    let used = 0;
    let selected: InternalChunk[] = [];
    for (const item of scored) {
      const block = `[${item.chunk.docId}] ${item.chunk.text}`;
      const tokens = estimateTokens(block);
      if (used + tokens <= available) {
        selected.push(item.chunk);
        used += tokens;
      }
    }

    if (cfg.ordering === "lost_in_middle" && selected.length > 2) {
      const left: InternalChunk[] = [];
      const right: InternalChunk[] = [];
      selected.forEach((c, idx) => {
        if (idx % 2 === 0) left.push(c);
        else right.unshift(c);
      });
      selected = [...left, ...right];
    }

    const prompt = `${header}${selected.map((c) => `[${c.docId}] ${c.text}`).join("\n\n")}`.trim();
    const packedTokens = estimateTokens(prompt);
    const elapsedMs = Number((performance.now() - start).toFixed(3));

    const promptLower = prompt.toLowerCase();
    const needlesFound = params.needles.filter((n) =>
      promptLower.includes(n.toLowerCase())
    ).length;
    const needlesTotal = params.needles.length;
    const needleRecall = needlesTotal > 0 ? Number((needlesFound / needlesTotal).toFixed(4)) : 1;

    return {
      strategy: cfg.name,
      chunker: cfg.chunker,
      compression: cfg.compression,
      ordering: cfg.ordering,
      chunkSize: cfg.chunkSize,
      overlap: cfg.overlap,
      totalChunks: rawChunks.length,
      selectedChunks: selected.length,
      droppedChunks: Math.max(0, compressed.length - selected.length),
      rawTokens,
      compressedTokens,
      packedTokens,
      tokenBudget: params.tokenBudget,
      needleRecall,
      needlesFound,
      needlesTotal,
      compressionRatio:
        packedTokens > 0 ? Number((rawTokens / packedTokens).toFixed(3)) : 0,
      budgetUtilization: Number(Math.min(1, packedTokens / params.tokenBudget).toFixed(4)),
      latencyMs: elapsedMs,
      promptPreview: prompt,
    };
  });

  const ranked = [...results].sort(
    (a, b) =>
      b.needleRecall - a.needleRecall ||
      b.compressionRatio - a.compressionRatio ||
      a.latencyMs - b.latencyMs
  );

  return {
    query: params.query,
    tokenBudget: params.tokenBudget,
    documentCount: params.documents.length,
    needleCount: params.needles.length,
    bestStrategy: ranked[0]?.strategy ?? "",
    results,
  };
}
