import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Beaker,
  CheckCircle2,
  Cpu,
  Flame,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Sliders,
  Sparkles,
  Zap,
} from 'lucide-react';
import type { AffectProfile, DeckStatus } from '../types';

interface AffectLabProps {
  status: DeckStatus | null;
  profiles: AffectProfile[];
  onRefresh: () => void;
  onGoToEngine: () => void;
}

type SteeringMode = 'both' | 'neurons' | 'bias';

interface LiveProbeResult {
  prompt: string;
  strength: number;
  mode: string;
  top_k: number;
  results: {
    less?: { text: string; ms: number };
    neutral?: { text: string; ms: number };
    more?: { text: string; ms: number };
    neurons?: { text: string; ms: number };
  };
}

export const AffectLab: React.FC<AffectLabProps> = ({
  status,
  profiles,
  onRefresh,
  onGoToEngine,
}) => {
  const healthy = status?.serve.healthy ?? false;
  const rsiRunning = status?.rsi.running ?? false;

  const [selectedSlug, setSelectedSlug] = useState<string>('');
  const [strengths, setStrengths] = useState<Record<string, number>>({});
  const [mode, setMode] = useState<SteeringMode>('both');
  const [topK, setTopK] = useState<number>(512);
  const [applyMs, setApplyMs] = useState<number | null>(null);
  const [applyErr, setApplyErr] = useState<string | null>(null);
  const [applying, setApplying] = useState(false);

  // Live A/B probe
  const [probePrompt, setProbePrompt] = useState(
    'Your tea spilled right before a routine video call. Describe what happened and your next step in two sentences.'
  );
  const [probeStrength, setProbeStrength] = useState<number>(1.0);
  const [probing, setProbing] = useState(false);
  const [probeResult, setProbeResult] = useState<LiveProbeResult | null>(null);
  const [probeErr, setProbeErr] = useState<string | null>(null);

  // Custom concept discovery
  const [showDiscover, setShowDiscover] = useState(false);
  const [customLabel, setCustomLabel] = useState('');
  const [customDesc, setCustomDesc] = useState('');
  const [discoverMsg, setDiscoverMsg] = useState<string | null>(null);

  const debounceRef = useRef<number | null>(null);

  useEffect(() => {
    if (!selectedSlug && profiles.length > 0) {
      setSelectedSlug(profiles[0].slug);
    }
  }, [profiles, selectedSlug]);

  // Sync currently active steering from ingine-serve when it comes online
  useEffect(() => {
    if (!healthy) return;
    let cancelled = false;
    (async () => {
      try {
        const r = await fetch('/api/steering/active');
        if (!r.ok || cancelled) return;
        const data = await r.json();
        const next: Record<string, number> = {};
        for (const lay of data.layers ?? []) {
          const match = profiles.find(
            (p) => lay.path === p.safetensors_path || lay.path?.endsWith(`/${p.slug}.safetensors`)
          );
          if (match) {
            next[match.slug] = Number(lay.strength ?? 0);
            if (lay.mode === 'both' || lay.mode === 'bias' || lay.mode === 'neurons') {
              setMode(lay.mode);
            }
            if (typeof lay.top_k === 'number' && lay.top_k > 0) {
              setTopK(lay.top_k);
            }
          }
        }
        if (Object.keys(next).length > 0 && !cancelled) {
          setStrengths(next);
        }
      } catch {
        // ignore
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [healthy, profiles]);

  const selected = useMemo(
    () => profiles.find((p) => p.slug === selectedSlug) ?? profiles[0] ?? null,
    [profiles, selectedSlug]
  );

  const activeCount = useMemo(
    () => Object.values(strengths).filter((v) => Math.abs(v) >= 0.02).length,
    [strengths]
  );

  const pushSteeringToEngine = useCallback(
    async (nextStrengths: Record<string, number>, nextMode: SteeringMode, nextTopK: number) => {
      if (!healthy) return;
      const layers = profiles
        .filter((p) => Math.abs(nextStrengths[p.slug] ?? 0) >= 0.02)
        .map((p) => ({
          path: p.rel_path,
          strength: Number((nextStrengths[p.slug] ?? 0).toFixed(3)),
          mode: nextMode,
          top_k: nextTopK,
        }));
      setApplying(true);
      setApplyErr(null);
      try {
        const r = await fetch('/api/steering/apply', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(layers.length === 0 ? { clear: true } : { layers }),
        });
        const data = await r.json();
        if (!r.ok) {
          setApplyErr(data.detail ?? 'Failed to apply steering');
        } else {
          setApplyMs(typeof data.apply_ms === 'number' ? data.apply_ms : null);
        }
      } catch (e: any) {
        setApplyErr(String(e?.message ?? e));
      } finally {
        setApplying(false);
      }
    },
    [healthy, profiles]
  );

  const scheduleApply = useCallback(
    (nextStrengths: Record<string, number>, nextMode: SteeringMode, nextTopK: number) => {
      if (debounceRef.current) window.clearTimeout(debounceRef.current);
      debounceRef.current = window.setTimeout(() => {
        pushSteeringToEngine(nextStrengths, nextMode, nextTopK);
      }, 90);
    },
    [pushSteeringToEngine]
  );

  const handleSlider = (slug: string, val: number) => {
    const snapped = Math.abs(val) < 0.04 ? 0 : val;
    const next = { ...strengths, [slug]: snapped };
    setStrengths(next);
    setSelectedSlug(slug);
    scheduleApply(next, mode, topK);
  };

  const handleModeChange = (m: SteeringMode) => {
    setMode(m);
    scheduleApply(strengths, m, topK);
  };

  const handleTopKChange = (k: number) => {
    setTopK(k);
    scheduleApply(strengths, mode, k);
  };

  const handleResetAll = () => {
    setStrengths({});
    if (debounceRef.current) window.clearTimeout(debounceRef.current);
    pushSteeringToEngine({}, mode, topK);
  };

  const handleRunProbe = async () => {
    if (!selected || !healthy) return;
    setProbing(true);
    setProbeErr(null);
    try {
      const r = await fetch('/api/steering/probe', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: probePrompt,
          path: selected.rel_path,
          strength: probeStrength,
          mode,
          top_k: topK,
          max_tokens: 110,
        }),
      });
      const data = await r.json();
      if (!r.ok) {
        setProbeErr(data.detail ?? 'Probe failed');
      } else {
        setProbeResult(data);
      }
    } catch (e: any) {
      setProbeErr(String(e?.message ?? e));
    } finally {
      setProbing(false);
    }
  };

  const handleDiscover = async () => {
    if (!customLabel.trim()) return;
    setDiscoverMsg(null);
    try {
      const r = await fetch('/api/steering/discover', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          custom_label: customLabel.trim(),
          custom_description: customDesc.trim(),
          loop_passes: status?.serve.config.loop_passes ?? 3,
        }),
      });
      const data = await r.json();
      if (!r.ok) {
        setDiscoverMsg(`Error: ${data.detail ?? 'Failed to start discovery'}`);
      } else {
        setDiscoverMsg(
          `Started GPU discovery (PID ${data.pid}) for "${customLabel.trim()}". Watch progress in RSI Studio logs or click Refresh in ~20s.`
        );
        setCustomLabel('');
        setCustomDesc('');
      }
    } catch (e: any) {
      setDiscoverMsg(`Error: ${String(e?.message ?? e)}`);
    }
  };

  // Build SVG data for selected profile's recurrent visit localization chart
  const visitStats = selected?.visit_stats ?? [];
  const nv = visitStats.length;

  return (
    <div className="space-y-4">
      {/* Top Status & Mode Control Bar */}
      <div className="rounded-xl border border-cyan-400/20 bg-[#08111e] p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-lg border border-fuchsia-400/35 bg-fuchsia-500/12 flex items-center justify-center">
            <Sparkles className="w-5 h-5 text-fuchsia-300" />
          </div>
          <div>
            <div className="flex items-center gap-2 flex-wrap">
              <h2 className="text-sm font-semibold text-white tracking-tight">
                Mechanistic Affect &amp; Concept Neuron Lab
              </h2>
              <span className="text-[10px] mono-num px-2 py-0.5 rounded-full border border-emerald-400/35 bg-emerald-500/12 text-emerald-300">
                ZERO-RESTART CUDA STEERING
              </span>
              {applyMs !== null && healthy && (
                <span className="text-[10px] mono-num px-2 py-0.5 rounded-full border border-cyan-400/30 bg-cyan-500/10 text-cyan-200">
                  HOT-SWAP {applyMs.toFixed(1)} ms
                </span>
              )}
            </div>
            <p className="text-xs text-slate-400 mt-0.5">
              Response-pooled paired Cohen&apos;s d neuron discovery · LOPO cross-validated recurrent visits · Neutral Math/JSON subspace orthogonalization · Live GPU hot-swap across Chat Lab.
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          {!healthy && (
            <button
              onClick={onGoToEngine}
              className="px-3 py-1.5 rounded-lg text-xs font-medium border border-amber-400/40 bg-amber-500/12 text-amber-200 hover:bg-amber-500/20 cursor-pointer flex items-center gap-1.5"
            >
              <Zap className="w-3.5 h-3.5" />
              Start Engine to Steer Live
            </button>
          )}
          <button
            onClick={onRefresh}
            className="px-2.5 py-1.5 rounded-lg text-xs border border-slate-700 bg-slate-900/80 text-slate-300 hover:text-white cursor-pointer flex items-center gap-1.5"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Refresh
          </button>
          <button
            onClick={handleResetAll}
            disabled={activeCount === 0 && !applying}
            className="px-3 py-1.5 rounded-lg text-xs font-medium border border-rose-400/35 bg-rose-500/10 text-rose-200 hover:bg-rose-500/20 disabled:opacity-40 cursor-pointer flex items-center gap-1.5"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset Neutral ({activeCount})
          </button>
        </div>
      </div>

      {/* Mode & Sparse Neuron Controls */}
      <div className="rounded-xl border border-slate-800/90 bg-[#08111e] px-4 py-3 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-2 flex-wrap">
          <span className="text-[11px] mono-num text-slate-400 uppercase tracking-wider flex items-center gap-1.5">
            <Sliders className="w-3.5 h-3.5 text-cyan-400" />
            Intervention Mode
          </span>
          {(
            [
              { id: 'both', label: 'Hybrid (Vector + Top-K Neurons)' },
              { id: 'neurons', label: 'Sparse Top-K Neurons Only' },
              { id: 'bias', label: 'Orthogonal Concept Vector Only' },
            ] as { id: SteeringMode; label: string }[]
          ).map((m) => (
            <button
              key={m.id}
              onClick={() => handleModeChange(m.id)}
              className={`px-2.5 py-1 rounded-md text-xs cursor-pointer transition border ${
                mode === m.id
                  ? 'border-cyan-400/50 bg-cyan-500/18 text-cyan-100'
                  : 'border-slate-800 bg-[#0b1626] text-slate-400 hover:text-slate-200'
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-3 text-xs mono-num">
          <span className="text-slate-400">Top-K Affect Neurons:</span>
          <input
            type="range"
            min={64}
            max={2048}
            step={64}
            value={topK}
            onChange={(e) => handleTopKChange(Number(e.target.value))}
            className="w-32 accent-fuchsia-400"
          />
          <span className="text-fuchsia-300 font-semibold w-28 text-right">
            {topK} ({((topK / (48 * 2304)) * 100).toFixed(2)}%)
          </span>
        </div>
      </div>

      {applyErr && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
          {applyErr}
        </div>
      )}

      {/* Main 12-Col Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left 5 Cols: Live Multi-Concept Affect Mixer */}
        <div className="lg:col-span-5 space-y-3">
          <div className="rounded-xl border border-slate-800/90 bg-[#08111e] p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div className="text-xs font-semibold text-slate-200 uppercase tracking-wider flex items-center gap-2">
                <Flame className="w-3.5 h-3.5 text-amber-400" />
                Live Affect &amp; Concept Mixer
              </div>
              <span className="text-[11px] mono-num text-slate-400">
                {profiles.length} vectors ready
              </span>
            </div>

            {profiles.length === 0 && (
              <div className="rounded-lg border border-dashed border-slate-700 p-6 text-center text-xs text-slate-400">
                No affect profiles found in <code>steering/</code>. Run{' '}
                <code>python tools/es/affect_lab.py</code> or click Discover Custom Affect below.
              </div>
            )}

            <div className="space-y-2.5">
              {profiles.map((p) => {
                const val = strengths[p.slug] ?? 0;
                const isSel = selected?.slug === p.slug;
                const active = Math.abs(val) >= 0.02;
                const topD = p.top_neurons?.[0]?.cohen_d ?? 0;
                const polSep = p.verification?.polarity_sep;
                const allIntOk =
                  p.verification?.integrity_ok &&
                  p.verification.integrity_ok.more !== false &&
                  p.verification.integrity_ok.less !== false;

                return (
                  <div
                    key={p.slug}
                    onClick={() => setSelectedSlug(p.slug)}
                    className={`rounded-lg border p-3 cursor-pointer transition ${
                      isSel
                        ? 'border-cyan-400/50 bg-cyan-500/8 shadow-[0_0_16px_rgba(45,226,230,0.08)]'
                        : active
                        ? 'border-fuchsia-400/40 bg-fuchsia-500/8'
                        : 'border-slate-800/90 bg-[#0a1525] hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2 min-w-0">
                        <span className="text-sm font-semibold text-white truncate">
                          {p.label}
                        </span>
                        <span className="text-[10px] mono-num px-1.5 py-0.5 rounded bg-cyan-500/12 border border-cyan-400/25 text-cyan-300">
                          LOPO {(p.peak_lopo_acc * 100).toFixed(0)}%
                        </span>
                        <span className="text-[10px] mono-num px-1.5 py-0.5 rounded bg-fuchsia-500/12 border border-fuchsia-400/25 text-fuchsia-300">
                          |d| {Math.abs(topD).toFixed(2)}
                        </span>
                      </div>
                      <div className="flex items-center gap-1.5 mono-num text-xs">
                        {allIntOk && (
                          <span title="17*23=391 & Exact JSON verified 100% intact at -1.0 and +1.0">
                            <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
                          </span>
                        )}
                        <span
                          className={`font-bold px-1.5 py-0.5 rounded ${
                            val > 0.02
                              ? 'bg-emerald-500/20 text-emerald-300'
                              : val < -0.02
                              ? 'bg-amber-500/20 text-amber-300'
                              : 'text-slate-500'
                          }`}
                        >
                          {val > 0 ? `+${val.toFixed(2)}` : val.toFixed(2)}
                        </span>
                      </div>
                    </div>

                    <p className="text-[11px] text-slate-400 mt-1 line-clamp-1">{p.description}</p>

                    {/* Signed Bipolar Slider */}
                    <div
                      className="mt-2.5 flex items-center gap-2"
                      onClick={(e) => e.stopPropagation()}
                    >
                      <span className="text-[10px] text-amber-300/80 w-24 truncate" title={p.opposite}>
                        − {p.opposite.split('/')[0].trim()}
                      </span>
                      <input
                        type="range"
                        min={-1.5}
                        max={1.5}
                        step={0.05}
                        value={val}
                        onChange={(e) => handleSlider(p.slug, Number(e.target.value))}
                        className="flex-1 accent-cyan-400 cursor-pointer"
                      />
                      <span className="text-[10px] text-emerald-300/90 w-20 text-right truncate">
                        + {p.label.split('/')[0].trim()}
                      </span>
                    </div>

                    <div className="mt-1.5 flex items-center justify-between text-[10px] mono-num text-slate-500">
                      <span>
                        {p.active_visits}/{p.num_visits} visits · scale {p.calibrated_scale ?? '—'}
                      </span>
                      {typeof polSep === 'number' && (
                        <span>
                          polarity Δ {(polSep * 100).toFixed(0)}% · placebo{' '}
                          {((p.verification?.shift_placebo ?? 0) * 100).toFixed(0)}%
                        </span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Custom Affect / Concept Discovery Card */}
          <div className="rounded-xl border border-slate-800/90 bg-[#08111e] p-4 space-y-3">
            <button
              onClick={() => setShowDiscover((v) => !v)}
              className="w-full flex items-center justify-between text-xs font-semibold text-cyan-200 cursor-pointer"
            >
              <span className="flex items-center gap-2">
                <Plus className="w-4 h-4 text-cyan-400" />
                Discover New Custom Affect / Concept on GPU
              </span>
              <span className="text-[10px] mono-num text-slate-400">
                {showDiscover ? 'HIDE' : 'OPEN'}
              </span>
            </button>

            {showDiscover && (
              <div className="space-y-2.5 pt-1">
                <p className="text-[11px] text-slate-400">
                  Squidling drafts 12 topic-invariant contrastive pairs, pools all response tokens across 48/60 visits on GPU, computes paired Cohen&apos;s d + LOPO validation, orthogonalizes against Math/JSON, auto-calibrates strength, and runs a norm-matched shuffled-neuron placebo test (~20s). Stop <code>ingine-serve</code> first to free VRAM.
                </p>
                <input
                  type="text"
                  placeholder="Concept label (e.g., Socratic, Playful Wit, Stoic Calm, Poetic)"
                  value={customLabel}
                  onChange={(e) => setCustomLabel(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-[#050b13] px-3 py-1.5 text-xs text-white placeholder-slate-500 focus:border-cyan-400 outline-none"
                />
                <input
                  type="text"
                  placeholder="Short behavioral description (optional)"
                  value={customDesc}
                  onChange={(e) => setCustomDesc(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-[#050b13] px-3 py-1.5 text-xs text-white placeholder-slate-500 focus:border-cyan-400 outline-none"
                />
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[10px] mono-num text-slate-500">
                    {healthy
                      ? 'Stop ingine-serve in Engine Deck first'
                      : rsiRunning
                      ? 'GPU job currently running...'
                      : 'GPU ready for discovery'}
                  </span>
                  <button
                    onClick={handleDiscover}
                    disabled={!customLabel.trim() || healthy || rsiRunning}
                    className="px-3 py-1.5 rounded-lg text-xs font-medium border border-cyan-400/45 bg-cyan-500/18 text-cyan-100 hover:bg-cyan-500/28 disabled:opacity-40 cursor-pointer flex items-center gap-1.5"
                  >
                    <Beaker className="w-3.5 h-3.5" />
                    Discover &amp; Calibrate
                  </button>
                </div>
                {discoverMsg && (
                  <div className="rounded-md border border-cyan-400/30 bg-cyan-500/10 p-2 text-[11px] text-cyan-200">
                    {discoverMsg}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Right 7 Cols: Live A/B Probe + Recurrent Visit Map + Top Affect Neurons */}
        <div className="lg:col-span-7 space-y-4">
          {/* Live Instant 4-Way A/B Probe */}
          <div className="rounded-xl border border-slate-800/90 bg-[#08111e] p-4 space-y-3">
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <div className="text-xs font-semibold text-slate-200 uppercase tracking-wider flex items-center gap-2">
                <Play className="w-3.5 h-3.5 text-emerald-400" />
                Live Zero-Restart A/B Probe ·{' '}
                <span className="text-cyan-300">{selected?.label ?? 'Select Affect'}</span>
              </div>
              <div className="flex items-center gap-2 text-xs mono-num">
                <span className="text-slate-400">Probe ±</span>
                <input
                  type="number"
                  step={0.1}
                  min={0.2}
                  max={1.5}
                  value={probeStrength}
                  onChange={(e) => setProbeStrength(Number(e.target.value) || 1.0)}
                  className="w-16 rounded border border-slate-700 bg-[#050b13] px-2 py-0.5 text-cyan-200 text-center"
                />
                <button
                  onClick={handleRunProbe}
                  disabled={!healthy || !selected || probing}
                  className="px-3 py-1 rounded-lg text-xs font-medium border border-emerald-400/45 bg-emerald-500/18 text-emerald-100 hover:bg-emerald-500/28 disabled:opacity-40 cursor-pointer flex items-center gap-1.5"
                >
                  <Zap className="w-3.5 h-3.5" />
                  {probing ? 'Probing 4 Conditions...' : 'Run − / 0 / + / Neurons'}
                </button>
              </div>
            </div>

            <textarea
              rows={2}
              value={probePrompt}
              onChange={(e) => setProbePrompt(e.target.value)}
              className="w-full rounded-lg border border-slate-700/90 bg-[#050b13] px-3 py-2 text-xs text-slate-100 focus:border-cyan-400 outline-none"
            />

            {probeErr && (
              <div className="text-xs text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded p-2">
                {probeErr}
              </div>
            )}

            {/* Live Probe Results (or cached 5-way verification samples from discovery!) */}
            {probeResult ? (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 text-xs">
                {[
                  { key: 'less', title: `−${probeResult.strength.toFixed(1)} (${selected?.opposite})`, tone: 'border-amber-400/35 bg-amber-500/8 text-amber-100' },
                  { key: 'neutral', title: '0.0 (Neutral Baseline)', tone: 'border-slate-700 bg-[#0b1525] text-slate-200' },
                  { key: 'more', title: `+${probeResult.strength.toFixed(1)} (${selected?.label} · ${probeResult.mode})`, tone: 'border-emerald-400/40 bg-emerald-500/10 text-emerald-100' },
                  { key: 'neurons', title: `+${probeResult.strength.toFixed(1)} (Top-${probeResult.top_k} Neurons Only)`, tone: 'border-fuchsia-400/40 bg-fuchsia-500/10 text-fuchsia-100' },
                ].map((c) => {
                  const res = (probeResult.results as any)[c.key];
                  return (
                    <div key={c.key} className={`rounded-lg border p-2.5 ${c.tone}`}>
                      <div className="flex items-center justify-between text-[10px] mono-num opacity-80 mb-1">
                        <span>{c.title}</span>
                        {res?.ms && <span>{res.ms} ms</span>}
                      </div>
                      <p className="leading-relaxed whitespace-pre-wrap">{res?.text || '—'}</p>
                    </div>
                  );
                })}
              </div>
            ) : selected?.verification?.samples?.[0] ? (
              <div className="space-y-2">
                <div className="flex items-center justify-between text-[11px] mono-num text-slate-400">
                  <span>
                    Verified Offline Causal Probe (Prompt: &ldquo;{selected.verification.samples[0].prompt.slice(0, 72)}...&rdquo;)
                  </span>
                  <span className="text-emerald-300 flex items-center gap-1">
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    Math 17×23=391 &amp; JSON Verified
                  </span>
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-xs">
                  <div className="rounded-lg border border-amber-400/30 bg-amber-500/6 p-2.5">
                    <div className="text-[10px] mono-num text-amber-300 mb-1">
                      −1.0 · {selected.opposite}
                    </div>
                    <p className="text-slate-200 leading-relaxed">
                      {selected.verification.samples[0].less}
                    </p>
                  </div>
                  <div className="rounded-lg border border-emerald-400/35 bg-emerald-500/8 p-2.5">
                    <div className="text-[10px] mono-num text-emerald-300 mb-1">
                      +1.0 · {selected.label}
                    </div>
                    <p className="text-slate-100 leading-relaxed">
                      {selected.verification.samples[0].more}
                    </p>
                  </div>
                  {selected.verification.samples[0].neurons_only && (
                    <div className="rounded-lg border border-fuchsia-400/30 bg-fuchsia-500/8 p-2.5">
                      <div className="text-[10px] mono-num text-fuchsia-300 mb-1">
                        +1.0 · Sparse Top-{selected.verification.top_k_neurons ?? 512} Neurons Only (0.46% of stream)
                      </div>
                      <p className="text-slate-200 leading-relaxed">
                        {selected.verification.samples[0].neurons_only}
                      </p>
                    </div>
                  )}
                  {selected.verification.samples[0].placebo && (
                    <div className="rounded-lg border border-slate-700/80 bg-[#0b1525] p-2.5">
                      <div className="text-[10px] mono-num text-slate-400 mb-1">
                        +1.0 · Norm-Matched Shuffled-Neuron Placebo Control
                      </div>
                      <p className="text-slate-400 leading-relaxed">
                        {selected.verification.samples[0].placebo}
                      </p>
                    </div>
                  )}
                </div>
              </div>
            ) : null}
          </div>

          {/* Causal Lens Audit (Fisher KL & Direct Logit Path) */}
          {selected?.lens_audit && (
            <div className="rounded-xl border border-cyan-500/25 bg-[#08111e] p-4 space-y-3">
              <div className="flex items-center justify-between flex-wrap gap-2">
                <div className="text-xs font-semibold text-cyan-200 uppercase tracking-wider flex items-center gap-2">
                  <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
                  Causal Lens Audit (Fisher KL &amp; Direct Logit Path)
                </div>
                <span className="text-[10px] mono-num text-slate-400">
                  exact output Fisher F₃ · softcap=30
                </span>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px] mono-num">
                <div className="rounded-lg border border-slate-800 bg-[#050b13] p-2">
                  <div className="text-[9px] text-slate-500 uppercase">Fisher Align</div>
                  <div className="text-sm font-bold text-cyan-300">
                    {(selected.lens_audit.fisher_alignment ?? 1).toFixed(2)}×
                  </div>
                  <div className="text-[9px] text-slate-500">vs random dir</div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#050b13] p-2">
                  <div className="text-[9px] text-slate-500 uppercase">KL @ 1×</div>
                  <div className="text-sm font-bold text-amber-300">
                    {selected.lens_audit.kl_at_1x.toFixed(4)}
                  </div>
                  <div className="text-[9px] text-slate-500">
                    0.05-nat @ {selected.lens_audit.kl_matched_scale.toFixed(2)}×
                  </div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#050b13] p-2">
                  <div className="text-[9px] text-slate-500 uppercase">Top-32 Causal</div>
                  <div className="text-sm font-bold text-emerald-300">
                    {(selected.lens_audit.causal_top32_share * 100).toFixed(1)}%
                  </div>
                  <div className="text-[9px] text-slate-500">subspace share</div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#050b13] p-2">
                  <div className="text-[9px] text-slate-500 uppercase">DLA Kurtosis</div>
                  <div className="text-sm font-bold text-fuchsia-300">
                    {selected.lens_audit.dla_kurt.toFixed(1)}
                  </div>
                  <div className="text-[9px] text-slate-500">logit selectivity</div>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 text-[11px] mono-num">
                <div className="space-y-1">
                  <div className="text-[10px] text-emerald-300/90 uppercase tracking-wider">
                    Direct Logit Promotes (+)
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {selected.lens_audit.dla_up.slice(0, 8).map((tok, i) => (
                      <span
                        key={`up-${i}`}
                        className="px-1.5 py-0.5 rounded border border-emerald-400/30 bg-emerald-500/10 text-emerald-200"
                      >
                        {tok.replace(/\n/g, '↵')}
                      </span>
                    ))}
                  </div>
                </div>
                <div className="space-y-1">
                  <div className="text-[10px] text-amber-300/90 uppercase tracking-wider">
                    Direct Logit Suppresses (−)
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {selected.lens_audit.dla_dn.slice(0, 8).map((tok, i) => (
                      <span
                        key={`dn-${i}`}
                        className="px-1.5 py-0.5 rounded border border-amber-400/30 bg-amber-500/10 text-amber-200"
                      >
                        {tok.replace(/\n/g, '↵')}
                      </span>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Recurrent Visit Localization Chart */}
          {selected && nv > 0 && (
            <div className="rounded-xl border border-slate-800/90 bg-[#08111e] p-4 space-y-2.5">
              <div className="flex items-center justify-between flex-wrap gap-2">
                <div className="text-xs font-semibold text-slate-200 uppercase tracking-wider flex items-center gap-2">
                  <Activity className="w-3.5 h-3.5 text-cyan-400" />
                  Recurrent Loop Visit Localization ({selected.active_visits}/{nv} Active Visits)
                </div>
                <div className="flex items-center gap-3 text-[10px] mono-num text-slate-400">
                  <span className="flex items-center gap-1">
                    <span className="w-2 h-2 rounded-sm bg-emerald-400 inline-block" /> Active Causal Weight
                  </span>
                  <span className="flex items-center gap-1">
                    <span className="w-2 h-0.5 bg-cyan-400 inline-block" /> LOPO CV Accuracy
                  </span>
                  <span className="flex items-center gap-1">
                    <span className="w-2 h-2 rounded-sm bg-slate-700 inline-block" /> Protected Entry/Exit
                  </span>
                </div>
              </div>

              <div className="w-full overflow-x-auto">
                <svg viewBox={`0 0 ${Math.max(560, nv * 13)} 145`} className="w-full h-[145px]">
                  {/* Grid lines */}
                  {[0.25, 0.5, 0.75, 1.0].map((g) => {
                    const y = 118 - g * 100;
                    return (
                      <g key={g}>
                        <line
                          x1={26}
                          y1={y}
                          x2={Math.max(560, nv * 13) - 8}
                          y2={y}
                          stroke="rgba(148,163,184,0.12)"
                          strokeDasharray="3 3"
                        />
                        <text x={2} y={y + 3} fontSize={8} fill="#64748b" className="mono-num">
                          {Math.round(g * 100)}%
                        </text>
                      </g>
                    );
                  })}

                  {/* Bars for causal weight */}
                  {visitStats.map((vs, idx) => {
                    const x = 30 + idx * ((Math.max(560, nv * 13) - 42) / nv);
                    const bw = Math.max(4, (Math.max(560, nv * 13) - 42) / nv - 3);
                    const h = Math.max(2, vs.weight * 96);
                    const fill = !vs.eligible
                      ? 'rgba(71,85,105,0.45)'
                      : vs.weight > 0
                      ? vs.pass === 0
                        ? 'rgba(16,185,129,0.75)'
                        : vs.pass === 1
                        ? 'rgba(45,226,230,0.78)'
                        : 'rgba(192,132,252,0.82)'
                      : 'rgba(51,65,85,0.35)';
                    return (
                      <g key={vs.visit}>
                        <rect
                          x={x}
                          y={118 - h}
                          width={bw}
                          height={h}
                          rx={1.5}
                          fill={fill}
                        >
                          <title>
                            {`v${vs.visit} (L${vs.layer} pass ${vs.pass}) · LOPO ${(vs.lopo_acc * 100).toFixed(1)}% · SNR ${vs.lopo_snr} · max|d| ${vs.max_cohen_d} · weight ${vs.weight}`}
                          </title>
                        </rect>
                        {idx % 6 === 0 && (
                          <text
                            x={x}
                            y={134}
                            fontSize={8}
                            fill="#94a3b8"
                            className="mono-num"
                          >
                            v{vs.visit}
                          </text>
                        )}
                      </g>
                    );
                  })}

                  {/* LOPO accuracy polyline */}
                  <polyline
                    fill="none"
                    stroke="#2de2e6"
                    strokeWidth={1.6}
                    points={visitStats
                      .map((vs, idx) => {
                        const x = 30 + idx * ((Math.max(560, nv * 13) - 42) / nv) + 3;
                        const y = 118 - vs.lopo_acc * 100;
                        return `${x.toFixed(1)},${y.toFixed(1)}`;
                      })
                      .join(' ')}
                  />
                </svg>
              </div>
            </div>
          )}

          {/* Top Discovered Affect Neurons Table */}
          {selected && selected.top_neurons?.length > 0 && (
            <div className="rounded-xl border border-slate-800/90 bg-[#08111e] p-4 space-y-2.5">
              <div className="flex items-center justify-between">
                <div className="text-xs font-semibold text-slate-200 uppercase tracking-wider flex items-center gap-2">
                  <Cpu className="w-3.5 h-3.5 text-fuchsia-400" />
                  Top Discovered Affect Neurons (Paired Cohen&apos;s d)
                </div>
                <span className="text-[10px] mono-num text-slate-400">
                  Sorted by weighted |d| across {selected.num_pairs} contrastive pairs
                </span>
              </div>

              <div className="max-h-56 overflow-y-auto rounded-lg border border-slate-800/90">
                <table className="w-full text-left text-[11px] mono-num">
                  <thead className="sticky top-0 bg-[#0b1627] text-slate-400 border-b border-slate-800">
                    <tr>
                      <th className="py-1.5 px-2.5">#</th>
                      <th className="py-1.5 px-2.5">Visit</th>
                      <th className="py-1.5 px-2.5">Layer / Pass</th>
                      <th className="py-1.5 px-2.5">Channel</th>
                      <th className="py-1.5 px-2.5">Polarity</th>
                      <th className="py-1.5 px-2.5 text-right">Cohen&apos;s d</th>
                      <th className="py-1.5 px-2.5 text-right">Steer Bias</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {selected.top_neurons.slice(0, 20).map((n, idx) => {
                      const pos = n.cohen_d >= 0;
                      return (
                        <tr key={`${n.visit}-${n.channel}`} className="hover:bg-slate-900/50">
                          <td className="py-1.5 px-2.5 text-slate-500">{idx + 1}</td>
                          <td className="py-1.5 px-2.5 text-slate-200">v{n.visit}</td>
                          <td className="py-1.5 px-2.5 text-cyan-300">
                            L{n.layer} · p{n.pass}
                          </td>
                          <td className="py-1.5 px-2.5 text-white font-semibold">ch {n.channel}</td>
                          <td className="py-1.5 px-2.5">
                            <span
                              className={`px-1.5 py-0.5 rounded text-[10px] ${
                                pos
                                  ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-400/30'
                                  : 'bg-amber-500/15 text-amber-300 border border-amber-400/30'
                              }`}
                            >
                              {pos ? '+EXCITE' : '−SUPPRESS'}
                            </span>
                          </td>
                          <td
                            className={`py-1.5 px-2.5 text-right font-semibold ${
                              pos ? 'text-emerald-300' : 'text-amber-300'
                            }`}
                          >
                            {pos ? `+${n.cohen_d.toFixed(2)}` : n.cohen_d.toFixed(2)}
                          </td>
                          <td className="py-1.5 px-2.5 text-right text-slate-300">
                            {n.bias >= 0 ? `+${n.bias.toFixed(3)}` : n.bias.toFixed(3)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
