import React, { useEffect, useRef, useState } from 'react';
import {
  Check,
  Copy,
  Cpu,
  Download,
  Play,
  RefreshCw,
  Square,
  Terminal,
  Upload,
  Zap,
} from 'lucide-react';
import type { DeckStatus, LogLine, OverlayItem, PresetItem, ServeConfig, VramEstimate } from '../types';

interface EngineDeckProps {
  status: DeckStatus | null;
  presets: PresetItem[];
  overlays: OverlayItem[];
  draftConfig: ServeConfig;
  onDraftChange: (next: ServeConfig) => void;
  onRefresh: () => void;
}

export const EngineDeck: React.FC<EngineDeckProps> = ({
  status,
  presets,
  overlays,
  draftConfig,
  onDraftChange,
  onRefresh,
}) => {
  const [estimate, setEstimate] = useState<VramEstimate | null>(null);
  const [cliPreview, setCliPreview] = useState('');
  const [logs, setLogs] = useState<LogLine[]>([]);
  const [busy, setBusy] = useState(false);
  const [vramBusy, setVramBusy] = useState<'load' | 'unload' | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const logRef = useRef<HTMLDivElement | null>(null);

  // Live VRAM estimate + exact CLI preview whenever config changes
  useEffect(() => {
    let active = true;
    fetch('/api/estimate-vram', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(draftConfig),
    })
      .then((r) => r.json())
      .then((d) => {
        if (!active) return;
        setEstimate(d.vram_estimate);
        setCliPreview(d.cli_preview);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [draftConfig]);

  // Live ingine-serve stdout/stderr WebSocket
  useEffect(() => {
    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/logs/serve`);
    ws.onmessage = (ev) => {
      try {
        const line: LogLine = JSON.parse(ev.data);
        setLogs((prev) => [...prev.slice(-300), line]);
      } catch {}
    };
    return () => ws.close();
  }, []);

  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight });
  }, [logs]);

  const setField = <K extends keyof ServeConfig>(key: K, val: ServeConfig[K]) => {
    const next = { ...draftConfig, [key]: val };
    onDraftChange(next);
  };

  const handleStart = async () => {
    setBusy(true);
    setErr(null);
    setLogs([]);
    try {
      const r = await fetch('/api/serve/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(draftConfig),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || 'Failed to start ingine-serve');
      onRefresh();
    } catch (e: any) {
      setErr(e.message || String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    setErr(null);
    try {
      await fetch('/api/serve/stop', { method: 'POST' });
      onRefresh();
    } finally {
      setBusy(false);
    }
  };

  const handleLoad = async () => {
    setVramBusy('load');
    setErr(null);
    try {
      const r = await fetch('/api/serve/load', { method: 'POST' });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || 'Failed to load model weights');
      onRefresh();
    } catch (e: any) {
      setErr(e.message || String(e));
    } finally {
      setVramBusy(null);
    }
  };

  const handleUnload = async () => {
    setVramBusy('unload');
    setErr(null);
    try {
      const r = await fetch('/api/serve/unload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ force: false }),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || 'Failed to unload model weights');
      onRefresh();
    } catch (e: any) {
      setErr(e.message || String(e));
    } finally {
      setVramBusy(null);
    }
  };

  const running = status?.serve.managed_running ?? false;
  const healthy = status?.serve.healthy ?? false;
  const loaded = status?.serve.loaded ?? healthy;
  const serveState = status?.serve.state ?? (healthy ? (loaded ? 'loaded' : 'unloaded') : 'offline');
  const transitioning = vramBusy !== null || serveState === 'loading' || serveState === 'unloading';
  const gpus = status?.gpus ?? [];
  const primaryGpu =
    gpus.find((g) => String(g.index) === draftConfig.cuda_visible_devices) ||
    gpus.find((g) => g.vram_total_mib > 16000) ||
    gpus[0];
  const primaryTotalGb = primaryGpu ? primaryGpu.vram_total_mib / 1024 : 24;
  const estPrimary = estimate?.primary_gb ?? 17.2;
  const estPct = Math.min(100, (estPrimary / primaryTotalGb) * 100);

  return (
    <div className="space-y-4">
      {/* Quick Hardware Presets */}
      <div className="grid grid-cols-1 md:grid-cols-3 xl:grid-cols-5 gap-3">
        {presets.map((p) => {
          const active =
            draftConfig.loop_passes === p.config.loop_passes &&
            draftConfig.kv_sidecar === p.config.kv_sidecar &&
            draftConfig.max_ctx === p.config.max_ctx &&
            draftConfig.es_weights === p.config.es_weights;
          return (
            <button
              key={p.id}
              onClick={() =>
                onDraftChange({
                  ...draftConfig,
                  ...p.config,
                  start_unloaded: draftConfig.start_unloaded,
                  auto_load: draftConfig.auto_load,
                })
              }
              className={`deck-panel rounded-xl p-3.5 text-left transition cursor-pointer ${
                active ? 'deck-glow-cyan border-cyan-400/60' : 'hover:border-cyan-400/35'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-white">{p.name}</span>
              </div>
              <div className="mt-1 inline-block text-[10px] mono-num px-1.5 py-0.5 rounded bg-cyan-500/12 border border-cyan-400/30 text-cyan-300">
                {p.badge}
              </div>
              <p className="mt-2 text-[11px] text-slate-400 leading-snug">{p.description}</p>
            </button>
          );
        })}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left: Flag Configuration Builder */}
        <div className="lg:col-span-7 deck-panel rounded-xl p-4 space-y-4">
          <div className="flex items-center justify-between flex-wrap gap-2 pb-3 border-b border-cyan-400/15">
            <div>
              <h2 className="text-sm font-semibold text-white">Inference Engine Configuration</h2>
              <p className="text-[11px] text-slate-400">
                Configure dynamic loop depth, evolved overlays, KV compression, and sidecar offloading
              </p>
            </div>
            <div className="flex items-center gap-2">
              {healthy && (
                loaded ? (
                  <button
                    onClick={handleUnload}
                    disabled={busy || transitioning}
                    className="px-3 py-1.5 rounded-lg bg-amber-500/15 border border-amber-400/45 text-amber-200 hover:bg-amber-500/25 disabled:opacity-50 text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
                  >
                    <Upload className="w-3.5 h-3.5" /> {vramBusy === 'unload' || serveState === 'unloading' ? 'Unloading...' : 'Unload VRAM'}
                  </button>
                ) : (
                  <button
                    onClick={handleLoad}
                    disabled={busy || transitioning}
                    className="px-3 py-1.5 rounded-lg bg-emerald-500/20 border border-emerald-400/55 text-emerald-100 hover:bg-emerald-500/30 disabled:opacity-50 text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" /> {vramBusy === 'load' || serveState === 'loading' ? 'Loading...' : 'Load Model'}
                  </button>
                )
              )}
              {running ? (
                <>
                  <button
                    onClick={handleStart}
                    disabled={busy}
                    className="px-3 py-1.5 rounded-lg bg-cyan-500/18 border border-cyan-400/50 text-cyan-100 hover:bg-cyan-500/28 text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
                  >
                    <RefreshCw className="w-3.5 h-3.5" /> Restart
                  </button>
                  <button
                    onClick={handleStop}
                    disabled={busy}
                    className="px-3 py-1.5 rounded-lg bg-rose-500/18 border border-rose-400/50 text-rose-200 hover:bg-rose-500/28 text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
                  >
                    <Square className="w-3.5 h-3.5" /> Stop
                  </button>
                </>
              ) : (
                <button
                  onClick={handleStart}
                  disabled={busy}
                  className="px-4 py-1.5 rounded-lg bg-emerald-500/20 border border-emerald-400/55 text-emerald-100 hover:bg-emerald-500/30 text-xs font-semibold flex items-center gap-1.5 cursor-pointer shadow-[0_0_16px_rgba(16,185,129,0.2)]"
                >
                  <Play className="w-3.5 h-3.5" /> Launch ingine-serve
                </button>
              )}
            </div>
          </div>

          {err && (
            <div className="px-3 py-2 rounded-lg border border-rose-500/40 bg-rose-500/12 text-xs text-rose-200">
              {err}
            </div>
          )}

          {/* Primary Controls Grid */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
            {/* Evolved Overlay Picker */}
            <div className="md:col-span-2">
              <label className="block text-[11px] uppercase tracking-wider text-slate-400 mb-1">
                Evolved ES / RSI Overlay (<code className="text-cyan-300">--es-weights</code>)
              </label>
              <select
                value={draftConfig.es_weights}
                onChange={(e) => setField('es_weights', e.target.value)}
                className="w-full bg-[#050b13] border border-slate-700/90 rounded-lg px-3 py-2 mono-num text-xs text-slate-100 focus:border-cyan-400/60 focus:outline-none"
              >
                <option value="">None (Base Inkling-2-Mini)</option>
                {overlays.map((ov) => (
                  <option key={ov.id} value={ov.rel_path}>
                    {ov.name} ({ov.size_mb} MB · {ov.dense_tensors ?? 0} mats · {ov.sparse_unembed_rows ?? 0} sparse rows)
                  </option>
                ))}
              </select>
            </div>

            {/* Dynamic Loop Passes */}
            <div>
              <label className="block text-[11px] uppercase tracking-wider text-slate-400 mb-1">
                Mid-Stack Loop Passes (<code className="text-cyan-300">--loop-passes</code>)
              </label>
              <div className="grid grid-cols-3 gap-1.5">
                {[3, 4, 5].map((p) => (
                  <button
                    key={p}
                    onClick={() => setField('loop_passes', p)}
                    className={`py-2 rounded-lg border mono-num text-xs font-semibold cursor-pointer transition ${
                      draftConfig.loop_passes === p
                        ? 'border-cyan-400/60 bg-cyan-500/18 text-cyan-100'
                        : 'border-slate-800 bg-[#050b13] text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {p}-Pass {p === 3 ? '(Std)' : p === 4 ? '(RSI)' : '(Exp)'}
                  </button>
                ))}
              </div>
            </div>

            {/* KV Cache Compression */}
            <div>
              <label className="block text-[11px] uppercase tracking-wider text-slate-400 mb-1">
                Full-Attention KV Cache
              </label>
              <div className="grid grid-cols-4 gap-1">
                {(
                  [
                    ['loopdelta', 'LD-3b'],
                    ['tq4', 'TQ4'],
                    ['fp8', 'FP8'],
                    ['bf16', 'BF16'],
                  ] as const
                ).map(([id, lbl]) => (
                  <button
                    key={id}
                    onClick={() => setField('kv_mode', id)}
                    className={`py-2 rounded-lg border mono-num text-[11px] cursor-pointer transition ${
                      draftConfig.kv_mode === id
                        ? 'border-cyan-400/60 bg-cyan-500/18 text-cyan-100'
                        : 'border-slate-800 bg-[#050b13] text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>

            {/* Max Context */}
            <div>
              <label className="block text-[11px] uppercase tracking-wider text-slate-400 mb-1">
                Max Context (<code className="text-cyan-300">--max-ctx</code>)
              </label>
              <select
                value={draftConfig.max_ctx}
                onChange={(e) => setField('max_ctx', Number(e.target.value))}
                className="w-full bg-[#050b13] border border-slate-700/90 rounded-lg px-3 py-2 mono-num text-xs text-slate-100"
              >
                {[16384, 32768, 65536, 131072, 262144, 524288, 1048576].map((c) => (
                  <option key={c} value={c}>
                    {c >= 1048576 ? '1,048,576 (1M)' : `${(c / 1024).toFixed(0)}K (${c.toLocaleString()})`}
                  </option>
                ))}
              </select>
            </div>

            {/* Experts FP4 */}
            <div>
              <label className="block text-[11px] uppercase tracking-wider text-slate-400 mb-1">
                FP4 MoE Layers (<code className="text-cyan-300">--experts-fp4</code>):{' '}
                <span className="text-cyan-300 mono-num">{draftConfig.experts_fp4}/4</span>
              </label>
              <input
                type="range"
                min={0}
                max={4}
                step={1}
                value={draftConfig.experts_fp4}
                onChange={(e) => setField('experts_fp4', Number(e.target.value))}
                className="w-full accent-cyan-400 mt-2"
              />
            </div>

            {/* Host / Port / GPU */}
            <div>
              <label className="block text-[11px] uppercase tracking-wider text-slate-400 mb-1">
                Bind Host &amp; Port
              </label>
              <div className="flex gap-2">
                <input
                  value={draftConfig.host}
                  onChange={(e) => setField('host', e.target.value)}
                  className="flex-1 bg-[#050b13] border border-slate-700/90 rounded-lg px-2.5 py-1.5 mono-num text-xs text-slate-100"
                />
                <input
                  type="number"
                  value={draftConfig.port}
                  onChange={(e) => setField('port', Number(e.target.value))}
                  className="w-24 bg-[#050b13] border border-slate-700/90 rounded-lg px-2.5 py-1.5 mono-num text-xs text-slate-100"
                />
              </div>
            </div>

            <div>
              <label className="block text-[11px] uppercase tracking-wider text-slate-400 mb-1">
                CUDA_VISIBLE_DEVICES (PCI Order)
              </label>
              <input
                value={draftConfig.kv_sidecar ? '' : draftConfig.cuda_visible_devices}
                disabled={draftConfig.kv_sidecar}
                onChange={(e) => setField('cuda_visible_devices', e.target.value)}
                placeholder="blank = all GPUs (required for --kv-sidecar)"
                className="w-full bg-[#050b13] border border-slate-700/90 rounded-lg px-2.5 py-1.5 mono-num text-xs text-slate-100 disabled:opacity-50"
              />
            </div>
          </div>

          {/* Toggle Switches */}
          <div className="grid grid-cols-2 md:grid-cols-3 gap-2 pt-2 border-t border-slate-800/80 text-xs">
            {[
              { k: 'spec' as const, label: 'DSpark Spec (--spec)', desc: '2–3× decode speedup' },
              { k: 'dense_fp8' as const, label: 'Dense FP8 (--dense-fp8)', desc: 'Ada/Blackwell fast GEMV' },
              { k: 'embed_cpu' as const, label: 'CPU Embed (--embed-cpu)', desc: 'Saves 0.93 GB lossless' },
              {
                k: 'kv_sidecar' as const,
                label: 'Sidecar GPU (--kv-sidecar)',
                desc: '0 B full KV on 4090 (3p/4p/5p)',
                disabled: false,
              },
              { k: 'no_vision' as const, label: 'Text-Only (--no-vision)', desc: 'Saves 0.60 GB VRAM' },
              {
                k: 'start_unloaded' as const,
                label: 'Start Unloaded (--start-unloaded)',
                desc: '0 B VRAM at boot; load on demand',
              },
              {
                k: 'auto_load' as const,
                label: 'Auto-Load (--auto-load)',
                desc: 'Load weights automatically on chat request',
              },
            ].map((sw) => (
              <label
                key={sw.k}
                className={`deck-card rounded-lg p-2.5 flex items-start gap-2 cursor-pointer ${
                  sw.disabled ? 'opacity-45 cursor-not-allowed' : 'hover:border-cyan-400/35'
                }`}
              >
                <input
                  type="checkbox"
                  disabled={sw.disabled}
                  checked={Boolean(draftConfig[sw.k])}
                  onChange={(e) => setField(sw.k, e.target.checked)}
                  className="accent-cyan-400 mt-0.5"
                />
                <div>
                  <div className="text-[11px] font-medium text-slate-200">{sw.label}</div>
                  <div className="text-[10px] text-slate-500">{sw.desc}</div>
                </div>
              </label>
            ))}

            <label className="deck-card rounded-lg p-2.5 flex items-start gap-2 cursor-pointer hover:border-cyan-400/35">
              <input
                type="checkbox"
                checked={Boolean(draftConfig.tap_socket)}
                onChange={(e) => setField('tap_socket', e.target.checked ? '/tmp/squidling-taps.sock' : '')}
                className="accent-cyan-400 mt-0.5"
              />
              <div>
                <div className="text-[11px] font-medium text-slate-200">Neural Tap Scope</div>
                <div className="text-[10px] text-slate-500">--tap-socket live stream</div>
              </div>
            </label>
          </div>

          {/* VRAM Budget Estimator */}
          <div className="deck-card rounded-lg p-3 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="flex items-center gap-1.5 font-medium text-slate-200">
                <Cpu className="w-3.5 h-3.5 text-cyan-400" /> Estimated VRAM Footprint
              </span>
              <span className="mono-num text-cyan-300">
                Primary {estPrimary.toFixed(2)} GB
                {estimate?.sidecar_active ? ` · Sidecar ${estimate.sidecar_gb.toFixed(2)} GB` : ''} ·{' '}
                {estimate?.kv_kib_per_tok ?? 6.375} KiB/tok
              </span>
            </div>
            <div className="h-2.5 rounded-full bg-slate-950 border border-slate-800 overflow-hidden">
              <div
                className={`h-full transition-all duration-300 ${
                  estPct > 92
                    ? 'bg-gradient-to-r from-amber-500 to-rose-500'
                    : 'bg-gradient-to-r from-sky-500 to-cyan-400'
                }`}
                style={{ width: `${estPct}%` }}
              />
            </div>
            <div className="flex justify-between text-[10px] mono-num text-slate-400">
              <span>
                Target GPU: {primaryGpu?.name ?? 'RTX 4090'} ({primaryTotalGb.toFixed(1)} GiB total,{' '}
                {primaryGpu ? (primaryGpu.vram_free_mib / 1024).toFixed(2) : '—'} GiB currently free)
              </span>
              <span>{estPct.toFixed(0)}% of card</span>
            </div>
          </div>

          {/* Exact Copyable CLI Preview */}
          <div className="rounded-lg border border-slate-800 bg-[#040911] p-2.5">
            <div className="flex items-center justify-between text-[10px] mono-num text-slate-500 mb-1">
              <span>EXACT CLI INVOCATION</span>
              <button
                onClick={() => {
                  navigator.clipboard.writeText(cliPreview);
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1500);
                }}
                className="flex items-center gap-1 text-cyan-300 hover:text-cyan-200 cursor-pointer"
              >
                {copied ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                {copied ? 'Copied' : 'Copy CLI'}
              </button>
            </div>
            <pre className="text-[11px] mono-num text-cyan-200/85 whitespace-pre-wrap break-all leading-snug">
              {cliPreview}
            </pre>
          </div>
        </div>

        {/* Right: Live Engine Console & Health */}
        <div className="lg:col-span-5 deck-panel rounded-xl flex flex-col overflow-hidden min-h-[520px]">
          <div className="px-4 py-2.5 border-b border-cyan-400/15 flex items-center justify-between bg-[#070f1c]/80">
            <div className="flex items-center gap-2">
              <Terminal className="w-4 h-4 text-cyan-400" />
              <span className="text-xs font-semibold uppercase tracking-wider text-cyan-200">
                ingine-serve Console
              </span>
            </div>
            <span
              className={`text-[10px] mono-num px-2 py-0.5 rounded border ${
                healthy && loaded && !transitioning
                  ? 'border-emerald-400/40 bg-emerald-500/15 text-emerald-300'
                  : healthy && !loaded && !transitioning
                  ? 'border-sky-400/40 bg-sky-500/15 text-sky-300'
                  : running || transitioning
                  ? 'border-amber-400/40 bg-amber-500/15 text-amber-300'
                  : 'border-slate-700 text-slate-400'
              }`}
            >
              {serveState === 'loading' || vramBusy === 'load'
                ? 'LOADING WEIGHTS...'
                : serveState === 'unloading' || vramBusy === 'unload'
                ? 'UNLOADING WEIGHTS...'
                : healthy && loaded
                ? `HEALTHY · PID ${status?.serve.pid ?? 'EXT'}`
                : healthy && !loaded
                ? `UNLOADED · 0 B · PID ${status?.serve.pid ?? 'EXT'}`
                : running
                ? 'BOOTING...'
                : 'STOPPED'}
            </span>
          </div>

          <div
            ref={logRef}
            className="flex-1 overflow-y-auto p-3 bg-[#040911] mono-num text-[11px] leading-relaxed space-y-0.5"
          >
            {logs.length === 0 ? (
              <div className="text-slate-500 py-8 text-center">
                No engine output yet. Click <span className="text-emerald-300">Launch ingine-serve</span> to boot Squidling.
              </div>
            ) : (
              logs.map((l, i) => (
                <div
                  key={i}
                  className={
                    l.stream === 'meta'
                      ? 'text-cyan-300'
                      : l.line.includes('error') || l.line.includes('FAIL')
                      ? 'text-rose-300'
                      : l.line.includes('[es]') || l.line.includes('listening') || l.line.includes('ready')
                      ? 'text-emerald-300'
                      : 'text-slate-300'
                  }
                >
                  {l.line}
                </div>
              ))
            )}
          </div>

          <div className="px-3.5 py-2 border-t border-slate-800/80 bg-[#060d18] flex items-center justify-between text-[11px] mono-num text-slate-400">
            <span className="flex items-center gap-1.5">
              <Zap className="w-3.5 h-3.5 text-cyan-400" />
              OpenAI Endpoint: <code className="text-cyan-200">{status?.serve.url}/v1</code>
            </span>
            <span>{logs.length} lines</span>
          </div>
        </div>
      </div>
    </div>
  );
};
