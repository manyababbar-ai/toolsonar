import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  parseSnapshot,
  scanToolSoup,
  xraySnapshot,
  type Snapshot,
} from './lib/toolsonar';

type Theme = 'system' | 'light' | 'dark';

export default function App() {
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [fileName, setFileName] = useState<string>('');
  const [error, setError] = useState<string>('');
  const [isDragging, setIsDragging] = useState(false);
  const [threshold, setThreshold] = useState(0.65);
  const [theme, setTheme] = useState<Theme>('system');
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (theme === 'system') {
      delete document.documentElement.dataset.theme;
    } else {
      document.documentElement.dataset.theme = theme;
    }
  }, [theme]);

  const loadFile = useCallback(async (file: File) => {
    try {
      const text = await file.text();
      const parsed = parseSnapshot(text);
      setSnapshot(parsed);
      setFileName(file.name);
      setError('');
    } catch (err) {
      setSnapshot(null);
      setFileName('');
      setError(err instanceof Error ? err.message : 'Could not read this file.');
    }
  }, []);

  const handleDrop = useCallback(
    (event: React.DragEvent<HTMLDivElement>) => {
      event.preventDefault();
      setIsDragging(false);
      const file = event.dataTransfer.files?.[0];
      if (file) void loadFile(file);
    },
    [loadFile],
  );

  const handleChange = useCallback(
    (event: React.ChangeEvent<HTMLInputElement>) => {
      const file = event.target.files?.[0];
      if (file) void loadFile(file);
      event.target.value = '';
    },
    [loadFile],
  );

  const xray = useMemo(() => (snapshot ? xraySnapshot(snapshot) : []), [snapshot]);
  const pairs = useMemo(
    () => (snapshot ? scanToolSoup(snapshot, threshold) : []),
    [snapshot, threshold],
  );

  const totalTokens = useMemo(
    () => xray.reduce((sum, item) => sum + item.tokens, 0),
    [xray],
  );
  const maxTokens = useMemo(
    () => xray.reduce((max, item) => Math.max(max, item.tokens), 0),
    [xray],
  );

  const toggleTheme = () => {
    setTheme((current) => {
      const next: Theme = current === 'system' ? 'light' : current === 'light' ? 'dark' : 'system';
      return next;
    });
  };

  return (
    <div className="app">
      <header className="topbar">
        <div>
          <h1>ToolSonar Playground</h1>
          <p className="subtitle">
            Explore MCP tool snapshots in your browser. Zero backend, zero API keys.
          </p>
        </div>
        <button className="ghost-button" type="button" onClick={toggleTheme}>
          Theme: {theme}
        </button>
      </header>

      <main className="content">
        <section
          className={`dropzone${isDragging ? ' dropzone-active' : ''}`}
          onDragOver={(event) => {
            event.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(event) => {
            if (event.key === 'Enter' || event.key === ' ') {
              event.preventDefault();
              fileInputRef.current?.click();
            }
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="application/json,.json"
            onChange={handleChange}
            hidden
          />
          <strong>Drop a ToolSonar snapshot JSON file here</strong>
          <span>or click to choose a file (snapshot_v1.json, snapshot_v2.json, ...)</span>
        </section>

        {error && <div className="error-banner" role="alert">{error}</div>}

        {snapshot && (
          <>
            <section className="summary-grid">
              <div className="stat-card">
                <span className="stat-label">Server</span>
                <span className="stat-value">{snapshot.server_name ?? 'mcp-server'}</span>
              </div>
              <div className="stat-card">
                <span className="stat-label">Version</span>
                <span className="stat-value">{snapshot.version ?? 'unknown'}</span>
              </div>
              <div className="stat-card">
                <span className="stat-label">Tools</span>
                <span className="stat-value">{xray.length}</span>
              </div>
              <div className="stat-card">
                <span className="stat-label">Total Context Footprint</span>
                <span className="stat-value">{totalTokens} tokens</span>
              </div>
              <div className="stat-card">
                <span className="stat-label">Loaded File</span>
                <span className="stat-value stat-value-small">{fileName}</span>
              </div>
            </section>

            <section className="panel">
              <div className="panel-header">
                <h2>Token X-ray</h2>
                <span className="muted">Sorted by token cost (highest first)</span>
              </div>
              {xray.length === 0 ? (
                <p className="empty-state">This snapshot has no tools.</p>
              ) : (
                <div className="bar-chart" role="list">
                  {xray.map((item) => {
                    const width = maxTokens > 0 ? (item.tokens / maxTokens) * 100 : 0;
                    return (
                      <div className="bar-row" role="listitem" key={item.name}>
                        <div className="bar-label" title={item.name}>
                          {item.name}
                        </div>
                        <div className="bar-track">
                          <div className="bar-fill" style={{ width: `${width}%` }} />
                        </div>
                        <div className="bar-value">{item.tokens}</div>
                        <div className="bar-desc" title={item.description}>
                          {item.description.length > 80
                            ? `${item.description.slice(0, 80)}...`
                            : item.description || '—'}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </section>

            <section className="panel">
              <div className="panel-header">
                <h2>Confusable Tool Pairs</h2>
                <label className="threshold-control">
                  Threshold: <strong>{threshold.toFixed(2)}</strong>
                  <input
                    type="range"
                    min={0.1}
                    max={0.99}
                    step={0.01}
                    value={threshold}
                    onChange={(event) => setThreshold(Number(event.target.value))}
                  />
                </label>
              </div>
              {pairs.length === 0 ? (
                <p className="empty-state">
                  No confusable tool pairs at this threshold. Clean schema separation.
                </p>
              ) : (
                <ul className="pair-list">
                  {pairs.map((pair) => (
                    <li className="pair-card" key={`${pair.tool_a}-${pair.tool_b}`}>
                      <div className="pair-names">
                        <code>{pair.tool_a}</code>
                        <span className="pair-vs">vs</span>
                        <code>{pair.tool_b}</code>
                      </div>
                      <div className="pair-score-row">
                        <div className="score-track">
                          <div
                            className="score-fill"
                            style={{ width: `${Math.min(pair.score, 1) * 100}%` }}
                          />
                        </div>
                        <span className="pair-score">{pair.score.toFixed(3)}</span>
                      </div>
                      <p className="pair-reason">{pair.reason}</p>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          </>
        )}
      </main>
    </div>
  );
}
