/**
 * Client-side port of ToolSonar's core analyses: Token X-ray and tool soup scan.
 * Mirrors the Python engine (src/toolsonar/engine.py) so the UI matches CLI results.
 */
// Use the GPT-4o o200k_base encoding to match tiktoken's encoding_for_model("gpt-4o") in the CLI.
import { encode } from 'gpt-tokenizer/encoding/o200k_base';

export interface ToolDefinition {
  name?: string;
  description?: string;
  inputSchema?: unknown;
  [key: string]: unknown;
}

export interface Snapshot {
  server_name?: string;
  version?: string;
  tools?: ToolDefinition[];
}

export interface XrayEntry {
  name: string;
  tokens: number;
  description: string;
}

export interface ConfusablePair {
  tool_a: string;
  tool_b: string;
  score: number;
  raw_score: number;
  reason: string;
}

const STOPWORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'can', 'for', 'from',
  'in', 'is', 'it', 'of', 'on', 'or', 'that', 'the', 'this', 'to', 'with', 'you',
]);

export function tokenize(text: string): string[] {
  const rawTerms = text.toLowerCase().match(/[a-z0-9]+/g) ?? [];
  const filtered = rawTerms.filter((term) => !STOPWORDS.has(term));
  const terms = filtered.length > 0 ? filtered : rawTerms;

  const normalized: string[] = [];
  for (const term of terms) {
    if (term.length > 4 && term.endsWith('ies')) {
      normalized.push(term.slice(0, -3) + 'y');
    } else if (term.length > 3 && term.endsWith('s') && !term.endsWith('ss')) {
      normalized.push(term.slice(0, -1));
    } else {
      normalized.push(term);
    }
  }
  return normalized;
}

/** Positive-IDF BM25Okapi variant (matches _PositiveBM25 in the Python engine). */
class PositiveBM25 {
  private readonly k1 = 1.5;
  private readonly b = 0.75;
  private readonly idf = new Map<string, number>();
  private readonly docFreqs: Map<string, number>[];
  private readonly docLen: number[];
  private readonly avgdl: number;
  private readonly corpusSize: number;

  constructor(corpus: string[][]) {
    this.corpusSize = corpus.length;
    this.docFreqs = corpus.map((tokens) => {
      const freqs = new Map<string, number>();
      for (const token of tokens) freqs.set(token, (freqs.get(token) ?? 0) + 1);
      return freqs;
    });
    this.docLen = corpus.map((tokens) => tokens.length);
    const total = this.docLen.reduce((sum, len) => sum + len, 0);
    this.avgdl = total / (this.corpusSize || 1);

    const nd = new Map<string, number>();
    for (const freqs of this.docFreqs) {
      for (const term of freqs.keys()) nd.set(term, (nd.get(term) ?? 0) + 1);
    }
    for (const [word, freq] of nd) {
      this.idf.set(word, Math.log(1.0 + (this.corpusSize - freq + 0.5) / (freq + 0.5)));
    }
  }

  getScores(query: string[]): number[] {
    if (this.corpusSize === 0) return [];
    const qFreqs = new Map<string, number>();
    for (const token of query) qFreqs.set(token, (qFreqs.get(token) ?? 0) + 1);

    return this.docFreqs.map((freqs, docIndex) => {
      let score = 0;
      for (const [q, qCount] of qFreqs) {
        const idf = this.idf.get(q) ?? 0;
        if (idf === 0) continue;
        const freq = freqs.get(q) ?? 0;
        const denom = freq + this.k1 * (1 - this.b + (this.b * this.docLen[docIndex]) / this.avgdl);
        score += idf * ((freq * (this.k1 + 1)) / denom) * qCount;
      }
      return score;
    });
  }
}

/**
 * Serialize a tool the same way Python's json.dumps(tool, indent=2) does,
 * including escaping non-ASCII characters (ensure_ascii=True is the default),
 * so token counts match the CLI even for accented text or emoji.
 */
function serializeTool(tool: ToolDefinition): string {
  const json = JSON.stringify(tool, null, 2);
  let out = '';
  for (let i = 0; i < json.length; i++) {
    const code = json.charCodeAt(i);
    if (code > 0x7f) {
      out += '\\u' + code.toString(16).padStart(4, '0');
    } else {
      out += json[i];
    }
  }
  return out;
}

/** Calculate per-tool schema token cost with the GPT-4o tokenizer, sorted by token cost (highest first). */
export function xraySnapshot(snapshot: Snapshot): XrayEntry[] {
  const tools = snapshot.tools ?? [];
  const results: XrayEntry[] = tools.map((tool) => ({
    name: tool.name ?? 'unnamed',
    tokens: encode(serializeTool(tool)).length,
    description: tool.description ?? '',
  }));
  results.sort((a, b) => b.tokens - a.tokens);
  return results;
}

/** Run BM25 similarity across tool descriptions and flag confusable pairs. */
export function scanToolSoup(snapshot: Snapshot, threshold = 0.65): ConfusablePair[] {
  const tools = snapshot.tools ?? [];
  if (tools.length < 2) return [];

  const corpus = tools.map((tool) => tokenize(tool.description ?? ''));
  if (!corpus.some((tokens) => tokens.length > 0)) return [];

  const bm25 = new PositiveBM25(corpus);
  const allScores = corpus.map((tokens) => (tokens.length > 0 ? bm25.getScores(tokens) : null));

  const pairs: ConfusablePair[] = [];
  for (let i = 0; i < tools.length; i++) {
    const scoresA = allScores[i];
    if (scoresA === null || scoresA[i] <= 0) continue;

    for (let j = i + 1; j < tools.length; j++) {
      const scoresB = allScores[j];
      if (scoresB === null || scoresB[j] <= 0) continue;

      const normAB = scoresA[j] / scoresA[i];
      const normBA = scoresB[i] / scoresB[j];
      const symNorm = 0.5 * (normAB + normBA);

      if (symNorm >= threshold) {
        const nameA = tools[i].name ?? 'unnamed';
        const nameB = tools[j].name ?? 'unnamed';
        const rawScore = 0.5 * (scoresA[j] + scoresB[i]);
        pairs.push({
          tool_a: nameA,
          tool_b: nameB,
          score: Math.round(symNorm * 1000) / 1000,
          raw_score: Math.round(rawScore * 1000) / 1000,
          reason: `High description overlap between '${nameA}' and '${nameB}'.`,
        });
      }
    }
  }

  pairs.sort((a, b) => b.score - a.score);
  return pairs;
}

/** Parse and validate snapshot JSON text. Throws a readable error on invalid input. */
export function parseSnapshot(text: string): Snapshot {
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    throw new Error('File is not valid JSON.');
  }

  // Also accept a raw tools/list JSON-RPC envelope or a bare tools array.
  const candidate = data as Record<string, unknown> | unknown[];
  if (Array.isArray(candidate)) {
    return { tools: candidate as ToolDefinition[] };
  }
  if (candidate && typeof candidate === 'object') {
    const obj = candidate as Snapshot & { result?: { tools?: ToolDefinition[] } };
    if (Array.isArray(obj.tools)) return obj;
    if (obj.result && Array.isArray(obj.result.tools)) {
      return {
        server_name: obj.server_name,
        version: obj.version,
        tools: obj.result.tools,
      };
    }
  }
  throw new Error('Expected a ToolSonar snapshot with a "tools" array.');
}
