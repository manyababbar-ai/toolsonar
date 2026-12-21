# ToolSonar UI Playground

An optional, standalone React + Vite + TypeScript frontend for visually exploring ToolSonar snapshot files (`snapshot_v1.json`, `snapshot_v2.json`, ...). It runs 100% client-side with no backend, no API keys, and does not touch the Python CLI or `pyproject.toml`.

## Features

- Drag-and-drop (or click-to-choose) JSON uploader for ToolSonar snapshots.
- **Token X-ray**: horizontal bar chart of per-tool schema token cost, sorted by token cost.
- **Confusable tool pairs**: BM25 similarity list with scores and an adjustable threshold.
- Light and dark friendly theme that follows your system preference, with a manual toggle.

All analysis (token counting with the offline GPT-4o `o200k_base` tokenizer and BM25 scoring) runs in the browser, mirroring the Python engine in `src/toolsonar/engine.py`.

## Run Locally

```bash
cd ui
npm install
npm run dev
```

Open the URL printed by Vite, then drop in a snapshot. To create snapshots from the bundled examples, run from the repository root:

```bash
toolsonar snapshot examples/demo_v1.json -o snapshot_v1.json
toolsonar snapshot examples/demo_v2.json -o snapshot_v2.json
```

## Build

```bash
cd ui
npm run build
```

The static production build is written to `ui/dist/`.

## Test

```bash
cd ui
npm test
```

This checks that the Token X-ray counts shown by the UI match the Python CLI engine on the bundled snapshots.
