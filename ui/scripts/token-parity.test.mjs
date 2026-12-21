/**
 * Regression check: UI Token X-ray counts must match the Python CLI engine
 * on the bundled example snapshots. The UI uses the GPT-4o o200k_base
 * encoding, matching tiktoken.encoding_for_model("gpt-4o") in engine.py.
 */
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { tmpdir } from 'node:os';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { parseSnapshot, xraySnapshot } from '../src/lib/toolsonar.ts';

const here = dirname(fileURLToPath(import.meta.url));
const uiDir = resolve(here, '..');
const repoRoot = resolve(uiDir, '..');

const CLI_SNIPPET = `
import json
import sys
from pathlib import Path
from toolsonar.engine import xray_snapshot

results = xray_snapshot(Path(sys.argv[1]))
print(json.dumps([{"name": r["name"], "tokens": r["tokens"]} for r in results]))
`;

function runCliXray(snapshotPath) {
  const pythonPath = resolve(repoRoot, 'src');
  const env = { ...process.env, PYTHONPATH: pythonPath };
  const candidates = [];
  if (process.env.TOOLSONAR_PYTHON) {
    candidates.push({ cmd: process.env.TOOLSONAR_PYTHON, args: [] });
  }
  candidates.push(
    { cmd: 'uv', args: ['run', '--project', repoRoot, 'python'] },
    { cmd: 'python', args: [] },
    { cmd: 'python3', args: [] },
  );

  const errors = [];
  for (const { cmd, args } of candidates) {
    try {
      const output = execFileSync(cmd, [...args, '-c', CLI_SNIPPET, snapshotPath], {
        cwd: repoRoot,
        env,
        encoding: 'utf8',
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      return JSON.parse(output.trim());
    } catch (error) {
      errors.push(`${cmd}: ${error.message}`);
    }
  }
  throw new Error(`Could not run the Python CLI xray check:\n${errors.join('\n')}`);
}

for (const example of ['demo_v1.json', 'demo_v2.json']) {
  test(`Token X-ray counts match the CLI for examples/${example}`, () => {
    const snapshotPath = resolve(repoRoot, 'examples', example);
    assert.ok(existsSync(snapshotPath), `Missing fixture: ${snapshotPath}`);

    const snapshot = parseSnapshot(readFileSync(snapshotPath, 'utf8'));
    const uiResults = xraySnapshot(snapshot).map(({ name, tokens }) => ({ name, tokens }));
    const cliResults = runCliXray(snapshotPath);

    assert.deepEqual(uiResults, cliResults);
  });
}

test('Token X-ray counts match the CLI for non-ASCII tool descriptions', () => {
  const dir = mkdtempSync(join(tmpdir(), 'toolsonar-'));
  try {
    const snapshotPath = join(dir, 'snapshot.json');
    const snapshotJson = {
      server_name: 'nonascii-mcp-server',
      version: '1.0.0',
      tools: [
        {
          name: 'greet_user',
          description: 'Say hello: café, naïve, résumé. Emoji: 🎉🚀',
        },
        {
          name: 'search_data',
          description: 'Search records with accented text: Zürich, São Paulo',
        },
      ],
    };
    writeFileSync(snapshotPath, JSON.stringify(snapshotJson, null, 2), 'utf8');

    const snapshot = parseSnapshot(readFileSync(snapshotPath, 'utf8'));
    const uiResults = xraySnapshot(snapshot).map(({ name, tokens }) => ({ name, tokens }));
    const cliResults = runCliXray(snapshotPath);

    assert.deepEqual(uiResults, cliResults);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
