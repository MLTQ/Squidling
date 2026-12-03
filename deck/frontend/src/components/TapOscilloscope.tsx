import React, { useEffect, useRef, useState } from 'react';
import { Activity, Cpu, Eye, Sparkles, Zap } from 'lucide-react';
import type { DepthPred, GpuInfo, TapFrame } from '../types';

interface TapOscilloscopeProps {
  tap: TapFrame | null;
  gpus: GpuInfo[];
  packetsTotal: number;
}

interface CausalCompInfo {
  rank: number;
  share: number;
  promotes: string[];
  suppresses: string[];
}

interface LensMeta {
  d3_token_alignment?: number;
  fisher?: {
    resample_kl: number;
    pr_causal: number;
    pr_variance: number;
    top64_coverage: number;
  };
  causal_components?: CausalCompInfo[];
}

const HISTORY_LEN = 120;
const CONV_HIST_LEN = 48;
const DEPTH_COLORS = ['#94a3b8', '#38bdf8', '#14b8a6', '#2de2e6'];
const CONV_BADGE = [
  { label: 'LOCKED @ D0 (L5)', cls: 'border-emerald-400/40 bg-emerald-500/15 text-emerald-300', dot: '#34d399' },
  { label: 'LOCKED @ D1 (L11·p1)', cls: 'border-cyan-400/40 bg-cyan-500/15 text-cyan-300', dot: '#2de2e6' },
  { label: 'LOCKED @ D2 (L17·p2)', cls: 'border-sky-400/40 bg-sky-500/15 text-sky-300', dot: '#38bdf8' },
  { label: 'DECIDED @ D3 (OUT)', cls: 'border-amber-400/40 bg-amber-500/15 text-amber-300', dot: '#f59e0b' },
];

function formatTok(tok: string): string {
  if (!tok) return '∅';
  return tok.replace(/\n/g, '↵').replace(/\t/g, '⇥');
}

function nuColor(nu: number | undefined, v: number): string {
  if (typeof nu !== 'number') {
    return v > 0.72 ? '#f59e0b' : v > 0.4 ? '#2de2e6' : '#0ea5e9';
  }
  if (nu >= 0.55) return '#2de2e6'; // early-readable across loop
  if (nu >= 0.30) return '#f59e0b'; // emerges mid-loop
  return '#a855f7';                 // late / dark until final pass
}

export const TapOscilloscope: React.FC<TapOscilloscopeProps> = ({ tap, gpus, packetsTotal }) => {
  const waveRef = useRef<HTMLCanvasElement | null>(null);
  const historyRef = useRef<number[][]>([[], [], [], []]);
  const specRef = useRef<number[]>(new Array(32).fill(0));
  const convHistRef = useRef<number[]>([]);
  const [lensMeta, setLensMeta] = useState<LensMeta | null>(null);
  const [hoverComp, setHoverComp] = useState<number | null>(null);

  useEffect(() => {
    let alive = true;
    fetch('/api/lens/info')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (alive && d?.loaded && d?.meta) setLensMeta(d.meta);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    if (!tap || !tap.connected) return;
    const h = historyRef.current;
    for (let d = 0; d < 4; d++) {
      h[d].push(tap.depth_rms?.[d] ?? 0);
      if (h[d].length > HISTORY_LEN) h[d].shift();
    }
    if (tap.spectrum?.length === 32) {
      specRef.current = tap.spectrum;
    }
    if (tap.lens_active && typeof tap.converge_depth === 'number' && tap.phase !== 'idle') {
      convHistRef.current.push(tap.converge_depth);
      if (convHistRef.current.length > CONV_HIST_LEN) convHistRef.current.shift();
    }
  }, [tap]);

  useEffect(() => {
    let raf = 0;
    const render = () => {
      const cv = waveRef.current;
      if (cv) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = cv.clientWidth || 420;
        const h = cv.clientHeight || 190;
        if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
          cv.width = Math.round(w * dpr);
          cv.height = Math.round(h * dpr);
        }
        const ctx = cv.getContext('2d');
        if (ctx) {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.fillStyle = '#050b13';
          ctx.fillRect(0, 0, w, h);

          // Subtle oscilloscope graticule
          ctx.strokeStyle = 'rgba(45, 226, 230, 0.08)';
          ctx.lineWidth = 1;
          for (let gx = 1; gx < 8; gx++) {
            const x = (w * gx) / 8;
            ctx.beginPath();
            ctx.moveTo(x, 0);
            ctx.lineTo(x, h);
            ctx.stroke();
          }
          for (let gy = 1; gy < 4; gy++) {
            const y = (h * gy) / 4;
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(w, y);
            ctx.stroke();
          }

          const hist = historyRef.current;
          const allVals = hist.flat();
          const maxV = Math.max(1.5, ...allVals);

          for (let d = 0; d < 4; d++) {
            const series = hist[d];
            if (series.length < 2) continue;
            ctx.strokeStyle = DEPTH_COLORS[d];
            ctx.lineWidth = d === 3 ? 2.0 : 1.3;
            ctx.beginPath();
            for (let i = 0; i < series.length; i++) {
              const x = (i / (HISTORY_LEN - 1)) * w;
              const y = h - 12 - (series[i] / maxV) * (h - 24);
              if (i === 0) ctx.moveTo(x, y);
              else ctx.lineTo(x, y);
            }
            ctx.stroke();
          }
        }
      }
      raf = window.requestAnimationFrame(render);
    };
    raf = window.requestAnimationFrame(render);
    return () => window.cancelAnimationFrame(raf);
  }, []);

  const spectrum = tap?.spectrum?.length === 32 ? tap.spectrum : specRef.current;
  const spectrumNu = tap?.spectrum_nu ?? [];
  const depthCos = tap?.depth_cos ?? [1, 1, 1];
  const specWidth = tap?.spec_width || 7;
  const specAcc = tap?.spec_accepted || 0;
  const lensActive = Boolean(tap?.lens_active);
  const depthPreds: DepthPred[] = tap?.depth_preds ?? [];
  const convDepth = Math.max(0, Math.min(3, tap?.converge_depth ?? 3));
  const convBadge = CONV_BADGE[convDepth];
  const activeComp =
    hoverComp !== null && lensMeta?.causal_components?.[hoverComp]
      ? lensMeta.causal_components[hoverComp]
      : null;

  return (
    <div className="flex flex-col gap-4">
      {/* Live 4-Depth KL Loop Lens Readout Strip */}
      {(lensActive || lensMeta) && (
        <div className="deck-panel rounded-xl p-4 flex flex-col gap-3">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div className="flex items-center gap-2">
              <Eye className="w-4 h-4 text-cyan-400" />
              <h3 className="text-xs font-semibold uppercase tracking-wider text-cyan-200">
                Live 4-Depth KL Loop Lens
              </h3>
              <span className={`text-[10px] mono-num px-1.5 py-0.5 rounded border ${convBadge.cls}`}>
                {depthPreds.length === 4 ? convBadge.label : 'READY · AWAITING TOKENS'}
              </span>
            </div>
            <div className="flex items-center gap-3 text-[10px] mono-num text-slate-300">
              <span>
                Fisher ΔKL{' '}
                <span className="text-amber-300 font-semibold">
                  {(tap?.fisher_surprisal ?? 0).toFixed(3)}
                </span>{' '}
                nats
              </span>
              {lensMeta?.fisher && (
                <span className="text-slate-400 hidden sm:inline">
                  PR_causal <span className="text-cyan-300">{lensMeta.fisher.pr_causal}</span> / PR_var{' '}
                  {lensMeta.fisher.pr_variance}
                </span>
              )}
            </div>
          </div>

          {/* 4 Depth Prediction Cards: D0 -> D1 -> D2 -> D3 */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-2.5">
            {(depthPreds.length === 4
              ? depthPreds
              : [
                  { depth: 0, label: 'D0 · L5', entropy: 0, top: [] },
                  { depth: 1, label: 'D1 · L11·p1', entropy: 0, top: [] },
                  { depth: 2, label: 'D2 · L17·p2', entropy: 0, top: [] },
                  { depth: 3, label: 'D3 · Out', entropy: 0, top: [] },
                ]
            ).map((dp, dIdx) => {
              const finalId = depthPreds[3]?.top?.[0]?.id;
              const matched = finalId !== undefined && dp.top[0]?.id === finalId;
              return (
                <div
                  key={dp.label}
                  className={`deck-card rounded-lg p-2.5 flex flex-col gap-1.5 border ${
                    matched && dIdx < 3
                      ? 'border-emerald-400/35 bg-emerald-500/5'
                      : dIdx === 3
                      ? 'border-cyan-400/35 bg-cyan-500/5'
                      : 'border-slate-800/80'
                  }`}
                >
                  <div className="flex items-center justify-between text-[10px] mono-num">
                    <span className="flex items-center gap-1.5 font-semibold text-slate-200">
                      <span className="w-2 h-2 rounded-full" style={{ background: DEPTH_COLORS[dIdx] }} />
                      {dp.label}
                    </span>
                    <span className="text-slate-400">H {dp.entropy.toFixed(1)}</span>
                  </div>
                  {dp.top.length > 0 ? (
                    <div className="flex flex-col gap-1">
                      {dp.top.slice(0, 3).map((item, rank) => (
                        <div key={`${item.id}-${rank}`} className="flex items-center gap-1.5 text-[11px] mono-num">
                          <span
                            className={`px-1 py-0.5 rounded truncate max-w-[92px] ${
                              rank === 0
                                ? matched
                                  ? 'bg-emerald-500/20 text-emerald-200 font-semibold'
                                  : 'bg-cyan-500/15 text-cyan-100 font-semibold'
                                : 'text-slate-400'
                            }`}
                            title={JSON.stringify(item.tok)}
                          >
                            {formatTok(item.tok)}
                          </span>
                          <div className="flex-1 h-1.5 bg-slate-900/90 rounded-full overflow-hidden">
                            <div
                              className="h-full rounded-full transition-all duration-75"
                              style={{
                                width: `${Math.max(3, Math.round(item.p * 100))}%`,
                                background: rank === 0 ? DEPTH_COLORS[dIdx] : '#475569',
                              }}
                            />
                          </div>
                          <span className="w-8 text-right text-[10px] text-slate-400">
                            {(item.p * 100).toFixed(0)}%
                          </span>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="h-[54px] flex items-center justify-center text-[10px] mono-num text-slate-500">
                      idle
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {/* Rolling Convergence Depth Sparkline */}
          {convHistRef.current.length > 0 && (
            <div className="flex items-center gap-2 text-[10px] mono-num text-slate-400">
              <span className="shrink-0">Convergence history:</span>
              <div className="flex-1 flex items-end gap-[2px] h-3.5">
                {convHistRef.current.map((cd, i) => (
                  <div
                    key={i}
                    className="flex-1 rounded-sm"
                    style={{
                      height: `${[100, 75, 50, 28][cd] ?? 28}%`,
                      background: CONV_BADGE[cd]?.dot ?? '#f59e0b',
                      opacity: 0.35 + (i / convHistRef.current.length) * 0.65,
                    }}
                    title={`Token -${convHistRef.current.length - i}: ${CONV_BADGE[cd]?.label}`}
                  />
                ))}
              </div>
              <span className="shrink-0 text-slate-500">tall = early D0 · short = late D3</span>
            </div>
          )}
        </div>
      )}

      {/* 4-Depth Residual Convergence Oscilloscope */}
      <div className="deck-panel rounded-xl p-4 flex flex-col gap-3">
        <div className="flex items-center justify-between flex-wrap gap-2">
          <div className="flex items-center gap-2">
            <Activity className="w-4 h-4 text-cyan-400" />
            <h3 className="text-xs font-semibold uppercase tracking-wider text-cyan-200">
              4-Depth Residual Tap Oscilloscope
            </h3>
            <span className="text-[10px] mono-num px-1.5 py-0.5 rounded border border-cyan-400/25 bg-cyan-500/10 text-cyan-300">
              {tap?.phase?.toUpperCase() ?? 'IDLE'} · {packetsTotal.toLocaleString()} pkts
            </span>
          </div>
          <div className="flex items-center gap-3 text-[10px] mono-num">
            {['D0 (L5)', 'D1 (L11)', 'D2 (L17)', 'D3 (Out)'].map((lbl, idx) => (
              <span key={lbl} className="flex items-center gap-1 text-slate-300">
                <span className="w-2 h-2 rounded-full" style={{ background: DEPTH_COLORS[idx] }} />
                {lbl}: {(tap?.depth_rms?.[idx] ?? 0).toFixed(2)}
              </span>
            ))}
          </div>
        </div>

        <canvas ref={waveRef} className="w-full h-[185px] rounded-lg border border-cyan-400/15" />

        {/* Cross-depth cosine convergence + Top-32 Causal Fisher Spectrum */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          <div className="deck-card rounded-lg p-3 flex flex-col gap-2">
            <div className="flex items-center justify-between text-[11px]">
              <span className="text-slate-400 uppercase tracking-wider">Cross-Depth Loop Convergence</span>
              <span className="mono-num text-amber-300">drift {(tap?.loop_drift ?? 0).toFixed(3)}</span>
            </div>
            {[
              { label: 'D0 → D1', val: depthCos[0] ?? 1 },
              { label: 'D1 → D2', val: depthCos[1] ?? 1 },
              { label: 'D2 → D3', val: depthCos[2] ?? 1 },
            ].map((row) => (
              <div key={row.label} className="flex items-center gap-2 text-[11px] mono-num">
                <span className="w-14 text-slate-400">{row.label}</span>
                <div className="flex-1 h-1.5 bg-slate-900 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-gradient-to-r from-sky-500 to-cyan-300 transition-all duration-150"
                    style={{ width: `${Math.max(4, Math.min(100, Math.abs(row.val) * 100))}%` }}
                  />
                </div>
                <span className="w-12 text-right text-cyan-200">{row.val.toFixed(3)}</span>
              </div>
            ))}
          </div>

          <div className="deck-card rounded-lg p-3 flex flex-col gap-2">
            <div className="flex items-center justify-between text-[11px]">
              <span className="text-slate-400 uppercase tracking-wider flex items-center gap-1.5">
                {lensActive ? (
                  <>
                    <Sparkles className="w-3 h-3 text-cyan-400" />
                    Top-32 Causal Fisher Components
                  </>
                ) : (
                  '2304D Activation Spectrum'
                )}
              </span>
              <span className="mono-num text-cyan-300">pos {tap?.pos ?? 0}</span>
            </div>
            <div
              className="flex items-end gap-[3px] h-14 pt-1"
              onMouseLeave={() => setHoverComp(null)}
            >
              {spectrum.map((v, i) => {
                const nu = spectrumNu[i];
                return (
                  <div
                    key={i}
                    onMouseEnter={() => setHoverComp(i)}
                    className="flex-1 rounded-t-sm transition-all duration-75 cursor-pointer"
                    style={{
                      height: `${Math.max(6, Math.round(v * 100))}%`,
                      background: nuColor(nu, v),
                      opacity: hoverComp === i ? 1.0 : 0.35 + v * 0.65,
                    }}
                  />
                );
              })}
            </div>
            {lensActive && (
              <div className="text-[10px] mono-num text-slate-400 truncate min-h-[15px]">
                {activeComp ? (
                  <span>
                    <span className="text-cyan-300">C{activeComp.rank}</span>{' '}
                    ({(activeComp.share * 100).toFixed(1)}% · ν={(spectrumNu[activeComp.rank - 1] ?? 0).toFixed(2)}){' '}
                    <span className="text-emerald-300">
                      +{activeComp.promotes.slice(0, 3).map(formatTok).join(' ')}
                    </span>{' '}
                    <span className="text-amber-300">
                      −{activeComp.suppresses.slice(0, 2).map(formatTok).join(' ')}
                    </span>
                  </span>
                ) : (
                  <span>hover bar for DLA · cyan=early ν · amber=mid · violet=late</span>
                )}
              </div>
            )}
          </div>
        </div>

        {/* DSpark Speculative Acceptance Strip */}
        <div className="deck-card rounded-lg px-3 py-2.5 flex items-center justify-between flex-wrap gap-3">
          <div className="flex items-center gap-2 text-xs">
            <Zap className="w-4 h-4 text-amber-400" />
            <span className="text-slate-300 font-medium">DSpark Speculative Acceptance</span>
          </div>
          <div className="flex items-center gap-1.5">
            {Array.from({ length: Math.min(8, Math.max(4, specWidth)) }).map((_, i) => (
              <div
                key={i}
                className={`w-5 h-2.5 rounded-sm border transition-all ${
                  i < specAcc
                    ? 'bg-emerald-400/90 border-emerald-300 shadow-[0_0_8px_rgba(16,185,129,0.55)]'
                    : 'bg-slate-900 border-slate-700'
                }`}
              />
            ))}
          </div>
          <div className="text-xs mono-num text-slate-300 flex items-center gap-3">
            <span>
              avg <span className="text-emerald-300">{(tap?.spec_ratio ?? 0).toFixed(2)}</span> tok/verify
            </span>
            <span>
              speed <span className="text-cyan-300">{(tap?.tok_s ?? 0).toFixed(1)}</span> tok/s
            </span>
          </div>
        </div>
      </div>

      {/* Live Multi-GPU Telemetry Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        {gpus.map((g) => {
          const pct = g.vram_total_mib > 0 ? (g.vram_used_mib / g.vram_total_mib) * 100 : 0;
          return (
            <div key={g.index} className="deck-panel rounded-xl p-3.5 flex flex-col gap-2">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Cpu className="w-4 h-4 text-cyan-400" />
                  <span className="text-xs font-semibold text-slate-100">
                    GPU {g.index} · {g.name.replace('NVIDIA GeForce ', '')}
                  </span>
                </div>
                <span className="text-[11px] mono-num text-amber-300">
                  {g.temp_c}°C · {g.power_w}W
                </span>
              </div>
              <div className="h-2 rounded-full bg-slate-900 overflow-hidden border border-slate-800">
                <div
                  className={`h-full transition-all duration-300 ${
                    pct > 90
                      ? 'bg-gradient-to-r from-amber-500 to-rose-500'
                      : 'bg-gradient-to-r from-sky-500 to-cyan-400'
                  }`}
                  style={{ width: `${Math.min(100, pct)}%` }}
                />
              </div>
              <div className="flex items-center justify-between text-[11px] mono-num text-slate-400">
                <span>
                  {(g.vram_used_mib / 1024).toFixed(2)} / {(g.vram_total_mib / 1024).toFixed(1)} GiB (
                  {(g.vram_free_mib / 1024).toFixed(2)} GiB free)
                </span>
                <span>util {g.util_pct}%</span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
