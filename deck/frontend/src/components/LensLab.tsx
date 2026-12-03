import React, { useEffect, useRef, useState } from 'react';
import { ArrowLeft, ArrowRight, Eye, Plus, X } from 'lucide-react';
import type { DepthPred, RaceCandidate, TapFrame } from '../types';

type LensWidgetType =
  | 'word_space'
  | 'flow_volume'
  | 'logit_race'
  | 'poincare_disk'
  | 'depth_matrix'
  | 'attractor_monitor'
  | 'causal_spectrum'
  | 'phase_portrait'
  | 'loop_anatomy'
  | 'steering_dla'
  | 'residual_flow';

interface WordAnchor {
  id: number;
  tok: string;
  x: number;
  y: number;
  z: number;
  group: number;
}

interface WidgetInstance {
  uid: number;
  type: LensWidgetType;
  w: number;
  h: number;
}

interface CatalogEntry {
  type: LensWidgetType;
  title: string;
  shortName: string;
  dot: string;
  defW: number;
  defH: number;
}

interface DepthSnap {
  pos: number;
  preds: DepthPred[];
  depthPos?: [number, number, number][];
  targetPos?: [number, number, number];
  race?: RaceCandidate[];
  sig16?: number[];
  conv: number;
  fisherKl: number;
  entropyD3: number;
  causalConc: number;
}

interface PhasePt {
  x: number;
  y: number;
  z: number;
  kl: number;
}

interface FlowSnap {
  rms: number[];
  drift: number;
}

interface LensMeta {
  model?: string;
  d3_token_alignment?: number;
  fisher?: { resample_kl: number; pr_causal: number; pr_variance: number; top64_coverage: number };
  depths?: Record<
    string,
    {
      label: string;
      raw_logit_lens: { kl: number; top1: number };
      ridge_lens: { kl: number; top1: number };
      kl_lens: { kl: number; top1: number; top5: number };
      nu_weighted_mean: number;
    }
  >;
  causal_components?: Array<{ rank: number; share: number; promotes: string[]; suppresses: string[] }>;
  word_anchors?: WordAnchor[];
  steering_audits?: Array<{
    slug: string;
    fisher_alignment?: number;
    kl_at_1x: number;
    kl_matched_scale: number;
    causal_top32_share: number;
    dla_kurt: number;
    dla_up: string[];
    dla_dn: string[];
  }>;
}

const CATALOG: CatalogEntry[] = [
  { type: 'word_space', title: '3D Embedded Word Space Path', shortName: 'Word Space', dot: '#2de2e6', defW: 540, defH: 340 },
  { type: 'flow_volume', title: '3D Probability Flow Map', shortName: 'Flow Map', dot: '#34d399', defW: 540, defH: 340 },
  { type: 'logit_race', title: '4-Depth Candidate Logit Race', shortName: 'Logit Race', dot: '#38bdf8', defW: 520, defH: 270 },
  { type: 'poincare_disk', title: 'Hyperbolic Poincaré Disk', shortName: 'Poincaré', dot: '#c084fc', defW: 420, defH: 340 },
  { type: 'depth_matrix', title: '4-Depth KL Loop Matrix', shortName: 'Depth Matrix', dot: '#10b981', defW: 540, defH: 300 },
  { type: 'attractor_monitor', title: 'Attractor & Fisher ΔKL Monitor', shortName: 'Attractor', dot: '#f59e0b', defW: 500, defH: 260 },
  { type: 'causal_spectrum', title: 'Top-32 Causal Spectrum + DLA', shortName: 'Spectrum', dot: '#06b6d4', defW: 520, defH: 260 },
  { type: 'phase_portrait', title: '3D Causal Fisher Phase Portrait', shortName: '3D Phase', dot: '#a855f7', defW: 420, defH: 300 },
  { type: 'loop_anatomy', title: 'Looped Transformer Anatomy', shortName: 'Anatomy', dot: '#60a5fa', defW: 520, defH: 280 },
  { type: 'steering_dla', title: 'Steering Fisher & Direct Logit Path', shortName: 'Steer DLA', dot: '#f472b6', defW: 520, defH: 280 },
  { type: 'residual_flow', title: '4-Depth Residual & Drift Heatmap', shortName: 'RMS Map', dot: '#94a3b8', defW: 520, defH: 230 },
];

const DEPTH_COLORS = ['#60a5fa', '#2de2e6', '#c084fc', '#34d399'];

function fmtTok(s: string): string {
  if (!s) return '∅';
  return s.replace(/\n/g, '↵').replace(/\t/g, '⇥');
}

function nuCol(nu: number | undefined): string {
  if (typeof nu !== 'number') return '#2de2e6';
  if (nu >= 0.55) return '#2de2e6';
  if (nu >= 0.30) return '#f59e0b';
  return '#a855f7';
}

interface LensLabProps {
  tap: TapFrame | null;
}

export const LensLab: React.FC<LensLabProps> = ({ tap }) => {
  const [meta, setMeta] = useState<LensMeta | null>(null);
  const [widgets, setWidgets] = useState<WidgetInstance[]>([
    { uid: 1, type: 'word_space', w: 540, h: 340 },
    { uid: 2, type: 'flow_volume', w: 540, h: 340 },
    { uid: 3, type: 'logit_race', w: 520, h: 270 },
    { uid: 4, type: 'poincare_disk', w: 420, h: 340 },
  ]);
  const nextUidRef = useRef(10);
  const [depthHist, setDepthHist] = useState<DepthSnap[]>([]);
  const [phaseHist, setPhaseHist] = useState<PhasePt[]>([]);
  const [flowHist, setFlowHist] = useState<FlowSnap[]>([]);
  const [hoverComp, setHoverComp] = useState<number | null>(null);
  const [steerIdx, setSteerIdx] = useState(0);
  const lastSeqRef = useRef(-1);

  useEffect(() => {
    let alive = true;
    fetch('/api/lens/info')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (alive && d?.loaded && d?.meta) setMeta(d.meta);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    if (!tap || !tap.connected || tap.phase === 'idle' || tap.seq === lastSeqRef.current) return;
    lastSeqRef.current = tap.seq;

    const spec = tap.spectrum ?? [];
    let eTop4 = 0;
    let eAll = 1e-6;
    for (let i = 0; i < spec.length; i++) {
      const sq = spec[i] * spec[i];
      eAll += sq;
      if (i < 4) eTop4 += sq;
    }
    const causalConc = eTop4 / eAll;

    if (tap.depth_preds && tap.depth_preds.length === 4) {
      const snap: DepthSnap = {
        pos: tap.pos,
        preds: tap.depth_preds,
        depthPos: tap.depth_pos,
        targetPos: tap.target_pos,
        race: tap.race,
        sig16: tap.sig16,
        conv: tap.converge_depth ?? 3,
        fisherKl: tap.fisher_surprisal ?? 0,
        entropyD3: tap.depth_preds[3]?.entropy ?? 0,
        causalConc,
      };
      setDepthHist((prev) => [...prev.slice(-31), snap]);
    }
    if (tap.latent_dir) {
      setPhaseHist((prev) => [
        ...prev.slice(-159),
        { x: tap.latent_dir[0], y: tap.latent_dir[1], z: tap.latent_dir[2], kl: tap.fisher_surprisal ?? 0 },
      ]);
    }
    if (tap.depth_rms) {
      setFlowHist((prev) => [...prev.slice(-79), { rms: tap.depth_rms, drift: tap.loop_drift ?? 0 }]);
    }
  }, [tap]);

  const addWidget = (type: LensWidgetType) => {
    const c = CATALOG.find((x) => x.type === type) ?? CATALOG[0];
    setWidgets((prev) => [...prev, { uid: nextUidRef.current++, type, w: c.defW, h: c.defH }]);
  };

  const removeWidget = (uid: number) => setWidgets((prev) => prev.filter((w) => w.uid !== uid));

  const moveWidget = (idx: number, delta: number) => {
    setWidgets((prev) => {
      const j = idx + delta;
      if (j < 0 || j >= prev.length) return prev;
      const copy = [...prev];
      const [item] = copy.splice(idx, 1);
      copy.splice(j, 0, item);
      return copy;
    });
  };

  const resizeWidget = (uid: number, w: number, h: number) => {
    setWidgets((prev) => prev.map((it) => (it.uid === uid ? { ...it, w, h } : it)));
  };

  const startDragResize = (e: React.PointerEvent, it: WidgetInstance) => {
    e.preventDefault();
    const startX = e.clientX;
    const startY = e.clientY;
    const startW = it.w;
    const startH = it.h;
    const onMove = (ev: PointerEvent) => {
      const nw = Math.round(Math.max(300, Math.min(1520, startW + (ev.clientX - startX))));
      const nh = Math.round(Math.max(190, Math.min(700, startH + (ev.clientY - startY))));
      resizeWidget(it.uid, nw, nh);
    };
    const onUp = () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  };

  // Rolling attractor / collapse detector metrics
  const recent16 = depthHist.slice(-16);
  let dupCount = 0;
  const seen = new Set<number>();
  for (const s of recent16) {
    const id = s.preds[3]?.top?.[0]?.id ?? -1;
    if (seen.has(id)) dupCount++;
    seen.add(id);
  }
  const repRate = recent16.length >= 4 ? dupCount / recent16.length : 0;
  const meanH = recent16.length ? recent16.reduce((a, b) => a + b.entropyD3, 0) / recent16.length : 0;
  const meanKl = recent16.length ? recent16.reduce((a, b) => a + b.fisherKl, 0) / recent16.length : 0;

  const renderBody = (type: LensWidgetType, h: number) => {
    if (type === 'word_space') {
      return <WordSpaceCanvas anchors={meta?.word_anchors ?? []} history={depthHist} />;
    }
    if (type === 'flow_volume') {
      return <FlowVolumeCanvas history={depthHist} />;
    }
    if (type === 'logit_race') {
      return <LogitRaceView latest={depthHist[depthHist.length - 1] ?? null} />;
    }
    if (type === 'poincare_disk') {
      return <PoincareDiskCanvas history={depthHist} />;
    }
    if (type === 'depth_matrix') {
      const rows = depthHist.slice(-Math.max(5, Math.floor((h - 90) / 24)));
      return (
        <div className="p-2.5 flex flex-col gap-2 h-full overflow-hidden text-[11px] mono-num">
          <div className="grid grid-cols-[44px_1fr_1fr_1fr_1fr] gap-1 text-[10px] font-semibold">
            <span className="text-slate-500">POS</span>
            {['D0 · L5', 'D1 · L11', 'D2 · L17', 'D3 · OUT'].map((l, i) => (
              <span key={l} style={{ color: DEPTH_COLORS[i] }}>{l}</span>
            ))}
          </div>
          <div className="flex-1 flex flex-col gap-1 overflow-y-auto">
            {rows.length === 0 ? (
              <div className="flex-1 flex items-center justify-center text-slate-500 text-xs">
                Waiting for live decode tokens…
              </div>
            ) : (
              rows.map((r, ri) => {
                const finalId = r.preds[3]?.top?.[0]?.id;
                return (
                  <div key={`${r.pos}-${ri}`} className="grid grid-cols-[44px_1fr_1fr_1fr_1fr] gap-1 items-center">
                    <span className="text-slate-500 text-[10px]">{r.pos}</span>
                    {r.preds.map((dp, di) => {
                      const top = dp.top[0];
                      const matched = top && finalId !== undefined && top.id === finalId;
                      return (
                        <div
                          key={di}
                          className={`px-1.5 py-0.5 rounded border flex items-center justify-between gap-1 truncate ${
                            matched && di < 3
                              ? 'border-emerald-400/40 bg-emerald-500/15 text-emerald-100'
                              : di === 3
                              ? 'border-cyan-400/35 bg-cyan-500/10 text-cyan-100'
                              : 'border-slate-800 bg-slate-900/60 text-slate-300'
                          }`}
                          title={top ? `${JSON.stringify(top.tok)} (${(top.p * 100).toFixed(1)}%)` : ''}
                        >
                          <span className="truncate">{top ? fmtTok(top.tok) : '—'}</span>
                          <span className="text-[9px] opacity-70 shrink-0">
                            {top ? `${Math.round(top.p * 100)}%` : ''}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                );
              })
            )}
          </div>
        </div>
      );
    }

    if (type === 'attractor_monitor') {
      const state =
        recent16.length < 4
          ? { label: 'AWAITING STREAM', cls: 'border-slate-700 bg-slate-900/60 text-slate-400' }
          : repRate >= 0.55
          ? { label: 'ATTRACTOR / REPETITION LOCK', cls: 'border-rose-400/50 bg-rose-500/15 text-rose-300' }
          : repRate >= 0.35 || (meanH < 0.25 && meanKl < 0.12)
          ? { label: 'NARROW BASIN / LOW ENTROPY', cls: 'border-amber-400/50 bg-amber-500/15 text-amber-300' }
          : { label: 'HEALTHY EXPLORATION', cls: 'border-emerald-400/45 bg-emerald-500/12 text-emerald-300' };
      const pts = depthHist.slice(-48);
      const maxKl = Math.max(1.2, ...pts.map((p) => p.fisherKl));
      const maxH = Math.max(3.5, ...pts.map((p) => p.entropyD3));
      const mkPoly = (vals: number[], mx: number) =>
        vals
          .map((v, i) => {
            const x = (i / Math.max(1, vals.length - 1)) * 400;
            const y = 96 - Math.min(1, Math.max(0, v / mx)) * 88;
            return `${x.toFixed(1)},${y.toFixed(1)}`;
          })
          .join(' ');
      return (
        <div className="p-3 flex flex-col gap-2.5 h-full text-[11px] mono-num">
          <div className={`px-2.5 py-1.5 rounded border flex items-center justify-between ${state.cls}`}>
            <span className="font-semibold">● {state.label}</span>
            <span>
              REP {Math.round(repRate * 100)}% · H {meanH.toFixed(2)} · ΔKL {meanKl.toFixed(2)}
            </span>
          </div>
          <svg viewBox="0 0 400 100" preserveAspectRatio="none" className="w-full flex-1 rounded border border-slate-800 bg-[#060b12]">
            {pts.length >= 2 && (
              <>
                <polyline fill="none" stroke="#a855f7" strokeWidth="1.6" points={mkPoly(pts.map((p) => p.causalConc), 1)} />
                <polyline fill="none" stroke="#2de2e6" strokeWidth="1.8" points={mkPoly(pts.map((p) => p.entropyD3), maxH)} />
                <polyline fill="none" stroke="#f59e0b" strokeWidth="2.0" points={mkPoly(pts.map((p) => p.fisherKl), maxKl)} />
              </>
            )}
          </svg>
          <div className="flex items-center gap-4 text-[10px]">
            <span className="text-amber-300">━ Fisher ΔKL</span>
            <span className="text-cyan-300">━ Entropy H(D3)</span>
            <span className="text-purple-400">━ Top-4 Mode Conc</span>
          </div>
        </div>
      );
    }

    if (type === 'causal_spectrum') {
      const spec = tap?.spectrum?.length === 32 ? tap.spectrum : new Array(32).fill(0);
      const nu = tap?.spectrum_nu ?? [];
      const peakIdx = spec.reduce((bi, v, i, arr) => (v > arr[bi] ? i : bi), 0);
      const showIdx = hoverComp ?? peakIdx;
      const cm = meta?.causal_components?.[showIdx];
      return (
        <div className="p-3 flex flex-col gap-2 h-full text-[11px] mono-num">
          <div className="flex items-end gap-[3px] flex-1 min-h-[70px]" onMouseLeave={() => setHoverComp(null)}>
            {spec.map((v, i) => (
              <div
                key={i}
                onMouseEnter={() => setHoverComp(i)}
                className="flex-1 rounded-t-sm cursor-pointer transition-all duration-75"
                style={{
                  height: `${Math.max(6, Math.round(v * 100))}%`,
                  background: nuCol(nu[i]),
                  opacity: hoverComp === i ? 1 : 0.35 + v * 0.65,
                }}
              />
            ))}
          </div>
          <div className="rounded border border-slate-800 bg-[#060b12] px-2.5 py-1.5 text-[10px] space-y-0.5">
            {cm ? (
              <>
                <div className="text-slate-200">
                  {hoverComp !== null ? 'HOVER' : 'PEAK'} <span className="text-cyan-300">C{cm.rank}</span> · share{' '}
                  {(cm.share * 100).toFixed(1)}% · ν={(nu[showIdx] ?? 0).toFixed(2)}
                </div>
                <div className="truncate">
                  <span className="text-emerald-300">+{cm.promotes.slice(0, 4).map(fmtTok).join(' ')}</span>{' '}
                  <span className="text-amber-300">−{cm.suppresses.slice(0, 3).map(fmtTok).join(' ')}</span>
                </div>
              </>
            ) : (
              <span className="text-slate-500">Hover any bar for Direct Logit Attribution</span>
            )}
          </div>
        </div>
      );
    }

    if (type === 'phase_portrait') {
      return <PhasePortraitCanvas points={phaseHist} comps={meta?.causal_components ?? []} />;
    }

    if (type === 'loop_anatomy') {
      const depths = meta?.depths;
      const cos = tap?.depth_cos ?? [1, 1, 1];
      return (
        <div className="p-3 flex flex-col gap-2.5 h-full text-[11px] mono-num overflow-y-auto">
          {meta?.fisher && (
            <div className="flex items-center justify-between text-[10px] text-cyan-200">
              <span>
                PR_causal <b>{meta.fisher.pr_causal}</b> vs PR_var {meta.fisher.pr_variance}
              </span>
              <span>D3 align {((meta.d3_token_alignment ?? 0) * 100).toFixed(1)}%</span>
            </div>
          )}
          {depths && (
            <div className="grid grid-cols-3 gap-2">
              {(['D0', 'D1', 'D2'] as const).map((dk) => {
                const d = depths[dk];
                if (!d) return null;
                return (
                  <div key={dk} className="rounded border border-slate-800 bg-[#060b12] p-2 space-y-1">
                    <div className="text-cyan-300 font-semibold">{dk} · ν={d.nu_weighted_mean.toFixed(2)}</div>
                    <div className="text-[10px] text-slate-400">Raw KL {d.raw_logit_lens.kl.toFixed(1)}</div>
                    <div className="text-[10px] text-sky-300">Ridge KL {d.ridge_lens.kl.toFixed(1)}</div>
                    <div className="text-[10px] text-emerald-300 font-semibold">
                      KL-Lens {d.kl_lens.kl.toFixed(1)} (t5 {Math.round(d.kl_lens.top5 * 100)}%)
                    </div>
                  </div>
                );
              })}
            </div>
          )}
          <div className="space-y-1.5">
            {['D0→D1', 'D1→D2', 'D2→D3'].map((lbl, i) => (
              <div key={lbl} className="flex items-center gap-2 text-[10px]">
                <span className="w-12 text-slate-400">{lbl}</span>
                <div className="flex-1 h-1.5 rounded-full bg-slate-900 overflow-hidden">
                  <div
                    className="h-full bg-gradient-to-r from-sky-500 to-cyan-300"
                    style={{ width: `${Math.max(4, Math.min(100, Math.abs(cos[i] ?? 1) * 100))}%` }}
                  />
                </div>
                <span className="w-10 text-right text-cyan-200">{(cos[i] ?? 1).toFixed(3)}</span>
              </div>
            ))}
          </div>
        </div>
      );
    }

    if (type === 'steering_dla') {
      const audits = meta?.steering_audits ?? [];
      const cur = audits[Math.min(steerIdx, Math.max(0, audits.length - 1))];
      return (
        <div className="p-3 flex flex-col gap-2.5 h-full text-[11px] mono-num overflow-y-auto">
          <div className="flex flex-wrap gap-1">
            {audits.map((a, i) => (
              <button
                key={a.slug}
                onClick={() => setSteerIdx(i)}
                className={`px-2 py-0.5 rounded text-[10px] border cursor-pointer ${
                  i === steerIdx
                    ? 'border-cyan-400/50 bg-cyan-500/20 text-cyan-200'
                    : 'border-slate-800 bg-slate-900/70 text-slate-400 hover:text-slate-200'
                }`}
              >
                {a.slug.toUpperCase()}
              </button>
            ))}
          </div>
          {cur ? (
            <>
              <div className="grid grid-cols-4 gap-1.5 text-[10px]">
                <div className="rounded border border-slate-800 bg-[#060b12] p-1.5">
                  <div className="text-slate-500">ALIGN</div>
                  <div className="text-cyan-300 font-bold">{(cur.fisher_alignment ?? 1).toFixed(2)}×</div>
                </div>
                <div className="rounded border border-slate-800 bg-[#060b12] p-1.5">
                  <div className="text-slate-500">KL@1×</div>
                  <div className="text-amber-300 font-bold">{cur.kl_at_1x.toFixed(4)}</div>
                </div>
                <div className="rounded border border-slate-800 bg-[#060b12] p-1.5">
                  <div className="text-slate-500">CAUSAL</div>
                  <div className="text-emerald-300 font-bold">{(cur.causal_top32_share * 100).toFixed(1)}%</div>
                </div>
                <div className="rounded border border-slate-800 bg-[#060b12] p-1.5">
                  <div className="text-slate-500">KURT</div>
                  <div className="text-purple-300 font-bold">{cur.dla_kurt.toFixed(1)}</div>
                </div>
              </div>
              <div className="flex flex-wrap gap-1">
                {cur.dla_up.slice(0, 7).map((t, i) => (
                  <span key={`u-${i}`} className="px-1.5 py-0.5 rounded border border-emerald-400/35 bg-emerald-500/10 text-emerald-200 text-[10px]">
                    +{fmtTok(t)}
                  </span>
                ))}
              </div>
              <div className="flex flex-wrap gap-1">
                {cur.dla_dn.slice(0, 7).map((t, i) => (
                  <span key={`d-${i}`} className="px-1.5 py-0.5 rounded border border-amber-400/35 bg-amber-500/10 text-amber-200 text-[10px]">
                    −{fmtTok(t)}
                  </span>
                ))}
              </div>
            </>
          ) : (
            <div className="text-slate-500">No steering audits loaded</div>
          )}
        </div>
      );
    }

    // residual_flow
    const maxR = Math.max(1.5, ...flowHist.flatMap((f) => f.rms));
    return (
      <div className="p-3 flex flex-col gap-1.5 h-full text-[10px] mono-num">
        {['D0 L5', 'D1 L11', 'D2 L17', 'D3 OUT', 'DRIFT'].map((lbl, row) => (
          <div key={lbl} className="flex items-center gap-2 flex-1">
            <span className={`w-12 ${row === 4 ? 'text-amber-300' : 'text-slate-400'}`}>{lbl}</span>
            <div className="flex-1 h-full flex gap-[1px] bg-[#060b12] rounded overflow-hidden border border-slate-800/80">
              {flowHist.map((f, i) => {
                const v = row < 4 ? Math.min(1, (f.rms[row] ?? 0) / maxR) : Math.min(1, f.drift * 2);
                const bg = row < 4 ? `rgba(45, 226, 230, ${(0.08 + v * 0.88).toFixed(2)})` : `rgba(245, 158, 11, ${(0.08 + v * 0.88).toFixed(2)})`;
                return <div key={i} className="flex-1 h-full" style={{ background: bg }} />;
              })}
            </div>
          </div>
        ))}
      </div>
    );
  };

  return (
    <div className="flex flex-col gap-3">
      {/* Top Widget Launcher Bar */}
      <div className="deck-panel rounded-xl px-3.5 py-2.5 flex items-center justify-between flex-wrap gap-2">
        <div className="flex items-center gap-2 flex-wrap">
          <Eye className="w-4 h-4 text-cyan-400" />
          <span className="text-xs font-semibold uppercase tracking-wider text-cyan-200 mr-1">
            Lens Workbench
          </span>
          {CATALOG.map((c) => {
            const cnt = widgets.filter((w) => w.type === c.type).length;
            return (
              <button
                key={c.type}
                onClick={() => addWidget(c.type)}
                className={`px-2 py-1 rounded-md text-[11px] mono-num border flex items-center gap-1.5 cursor-pointer transition ${
                  cnt > 0
                    ? 'border-cyan-400/40 bg-cyan-500/12 text-slate-100'
                    : 'border-slate-800 bg-[#08101c] text-slate-400 hover:text-slate-100 hover:border-slate-600'
                }`}
              >
                <Plus className="w-3 h-3" style={{ color: c.dot }} />
                {c.shortName}
                {cnt > 0 && <span className="text-[10px] text-cyan-300">×{cnt}</span>}
              </button>
            );
          })}
        </div>
        <div className="flex items-center gap-1.5 text-[11px] mono-num">
          <button
            onClick={() =>
              setWidgets([
                { uid: nextUidRef.current++, type: 'word_space', w: 540, h: 340 },
                { uid: nextUidRef.current++, type: 'flow_volume', w: 540, h: 340 },
                { uid: nextUidRef.current++, type: 'logit_race', w: 520, h: 270 },
                { uid: nextUidRef.current++, type: 'poincare_disk', w: 420, h: 340 },
              ])
            }
            className="px-2 py-1 rounded border border-slate-700 bg-slate-900/70 text-cyan-300 hover:border-cyan-400/40 cursor-pointer"
          >
            Lens 4-Up
          </button>
          <button
            onClick={() =>
              setWidgets(CATALOG.map((c) => ({ uid: nextUidRef.current++, type: c.type, w: c.defW, h: c.defH })))
            }
            className="px-2 py-1 rounded border border-slate-700 bg-slate-900/70 text-cyan-300 hover:border-cyan-400/40 cursor-pointer"
          >
            All 11
          </button>
          <button
            onClick={() => setWidgets([])}
            className="px-2 py-1 rounded border border-rose-500/35 bg-rose-500/10 text-rose-300 hover:bg-rose-500/20 cursor-pointer"
          >
            Clear
          </button>
        </div>
      </div>

      {/* Modular Resizable Widget Canvas */}
      {widgets.length === 0 ? (
        <div className="deck-panel rounded-xl p-12 text-center text-xs mono-num text-slate-400">
          Lens Workbench empty — click any <b>+ Widget</b> button above (or <b>4-Up</b> / <b>All 7</b>) to spawn live resizable views.
        </div>
      ) : (
        <div className="flex flex-wrap gap-3 items-start">
          {widgets.map((it, idx) => {
            const c = CATALOG.find((x) => x.type === it.type) ?? CATALOG[0];
            return (
              <div
                key={it.uid}
                className="relative deck-panel rounded-xl flex flex-col overflow-hidden"
                style={{ width: it.w, height: it.h, maxWidth: '100%' }}
              >
                <div className="px-3 py-1.5 border-b border-slate-800/90 bg-[#08111e] flex items-center justify-between gap-2 text-[11px] mono-num">
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="w-2 h-2 rounded-full shrink-0" style={{ background: c.dot }} />
                    <span className="font-semibold text-slate-200 truncate">{c.title}</span>
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    <span className="text-[9px] text-slate-500 mr-1">{it.w}×{it.h}</span>
                    {[
                      { lbl: 'S', w: 380, h: 230 },
                      { lbl: 'M', w: 540, h: 300 },
                      { lbl: 'L', w: 760, h: 380 },
                    ].map((sz) => (
                      <button
                        key={sz.lbl}
                        onClick={() => resizeWidget(it.uid, sz.w, sz.h)}
                        className="px-1.5 py-0.5 rounded border border-slate-800 bg-slate-950 text-[9px] text-slate-400 hover:text-cyan-200 cursor-pointer"
                      >
                        {sz.lbl}
                      </button>
                    ))}
                    <button
                      disabled={idx === 0}
                      onClick={() => moveWidget(idx, -1)}
                      className="p-0.5 text-slate-400 hover:text-slate-100 disabled:opacity-25 cursor-pointer"
                    >
                      <ArrowLeft className="w-3 h-3" />
                    </button>
                    <button
                      disabled={idx === widgets.length - 1}
                      onClick={() => moveWidget(idx, 1)}
                      className="p-0.5 text-slate-400 hover:text-slate-100 disabled:opacity-25 cursor-pointer"
                    >
                      <ArrowRight className="w-3 h-3" />
                    </button>
                    <button
                      onClick={() => removeWidget(it.uid)}
                      className="p-0.5 text-slate-400 hover:text-rose-300 cursor-pointer"
                      title="Close widget"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
                <div className="flex-1 min-h-0">{renderBody(it.type, it.h)}</div>
                {/* Bottom-Right Corner Drag-to-Resize Handle */}
                <div
                  onPointerDown={(e) => startDragResize(e, it)}
                  title="Drag to resize widget"
                  className="absolute right-0 bottom-0 w-4 h-4 cursor-nwse-resize flex items-end justify-end p-0.5 text-slate-500 hover:text-cyan-300 select-none"
                >
                  <svg viewBox="0 0 12 12" className="w-3 h-3">
                    <path d="M11 3L3 11M11 7L7 11" stroke="currentColor" strokeWidth="1.4" />
                  </svg>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};

const PhasePortraitCanvas: React.FC<{
  points: PhasePt[];
  comps: Array<{ rank: number; promotes: string[] }>;
}> = ({ points, comps }) => {
  const cvRef = useRef<HTMLCanvasElement | null>(null);
  const camRef = useRef({ yaw: 0.62, pitch: 0.36, drag: false, lx: 0, ly: 0 });

  useEffect(() => {
    let raf = 0;
    const draw = () => {
      const cv = cvRef.current;
      if (cv) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = cv.clientWidth || 320;
        const h = cv.clientHeight || 220;
        if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
          cv.width = Math.round(w * dpr);
          cv.height = Math.round(h * dpr);
        }
        const ctx = cv.getContext('2d');
        if (ctx) {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.fillStyle = '#060b12';
          ctx.fillRect(0, 0, w, h);
          const cam = camRef.current;
          if (!cam.drag) cam.yaw += 0.005;
          const cx = w * 0.5;
          const cy = h * 0.5;
          const rad = Math.min(w, h) * 0.4;
          const proj = (x: number, y: number, z: number) => {
            const sy = Math.sin(cam.yaw);
            const cyw = Math.cos(cam.yaw);
            const yx = x * cyw - z * sy;
            const yz = x * sy + z * cyw;
            const sp = Math.sin(cam.pitch);
            const cp = Math.cos(cam.pitch);
            const ry = y * cp - yz * sp;
            const rz = y * sp + yz * cp + 2.8;
            const sc = (rad * 2.3) / Math.max(0.25, rz);
            return { x: cx + yx * sc, y: cy + ry * sc };
          };

          ctx.strokeStyle = 'rgba(45, 226, 230, 0.22)';
          ctx.beginPath();
          ctx.arc(cx, cy, rad * 0.95, 0, Math.PI * 2);
          ctx.stroke();

          const axes: [number, number, number, string, string][] = [
            [0.9, 0, 0, '#2de2e6', `C1 ${comps[0]?.promotes?.[0] ? fmtTok(comps[0].promotes[0]) : ''}`],
            [0, 0.9, 0, '#f59e0b', `C2 ${comps[1]?.promotes?.[0] ? fmtTok(comps[1].promotes[0]) : ''}`],
            [0, 0, 0.9, '#c084fc', `C3 ${comps[2]?.promotes?.[0] ? fmtTok(comps[2].promotes[0]) : ''}`],
          ];
          ctx.font = '10px monospace';
          for (const [ax, ay, az, col, lbl] of axes) {
            const a = proj(-ax, -ay, -az);
            const b = proj(ax, ay, az);
            ctx.strokeStyle = col + '66';
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();
            ctx.fillStyle = col;
            ctx.fillText(lbl, b.x + 4, b.y);
          }

          if (points.length >= 2) {
            for (let i = 1; i < points.length; i++) {
              const p0 = proj(points[i - 1].x, points[i - 1].y, points[i - 1].z);
              const p1 = proj(points[i].x, points[i].y, points[i].z);
              const age = i / points.length;
              ctx.strokeStyle = points[i].kl > 0.7 ? `rgba(245,158,11,${(0.18 + 0.75 * age).toFixed(2)})` : `rgba(45,226,230,${(0.16 + 0.78 * age).toFixed(2)})`;
              ctx.lineWidth = 1.2 + 1.4 * age;
              ctx.beginPath();
              ctx.moveTo(p0.x, p0.y);
              ctx.lineTo(p1.x, p1.y);
              ctx.stroke();
            }
            const last = proj(points[points.length - 1].x, points[points.length - 1].y, points[points.length - 1].z);
            ctx.fillStyle = '#ffffff';
            ctx.beginPath();
            ctx.arc(last.x, last.y, 3.2, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
      raf = window.requestAnimationFrame(draw);
    };
    raf = window.requestAnimationFrame(draw);
    return () => window.cancelAnimationFrame(raf);
  }, [points, comps]);

  return (
    <canvas
      ref={cvRef}
      className="w-full h-full block cursor-grab active:cursor-grabbing"
      onPointerDown={(e) => {
        camRef.current.drag = true;
        camRef.current.lx = e.clientX;
        camRef.current.ly = e.clientY;
        e.currentTarget.setPointerCapture(e.pointerId);
      }}
      onPointerMove={(e) => {
        if (!camRef.current.drag) return;
        camRef.current.yaw += (e.clientX - camRef.current.lx) * 0.011;
        camRef.current.pitch = Math.max(-1.2, Math.min(1.2, camRef.current.pitch + (e.clientY - camRef.current.ly) * 0.009));
        camRef.current.lx = e.clientX;
        camRef.current.ly = e.clientY;
      }}
      onPointerUp={() => {
        camRef.current.drag = false;
      }}
      onDoubleClick={() => {
        camRef.current.yaw = 0.62;
        camRef.current.pitch = 0.36;
      }}
    />
  );
};

const WordSpaceCanvas: React.FC<{ anchors: WordAnchor[]; history: DepthSnap[] }> = ({ anchors, history }) => {
  const cvRef = useRef<HTMLCanvasElement | null>(null);
  const camRef = useRef({ yaw: 0.62, pitch: 0.36, zoom: 1.0, drag: false, lx: 0, ly: 0 });

  useEffect(() => {
    let raf = 0;
    const draw = () => {
      const cv = cvRef.current;
      if (cv) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = cv.clientWidth || 400;
        const h = cv.clientHeight || 260;
        if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
          cv.width = Math.round(w * dpr);
          cv.height = Math.round(h * dpr);
        }
        const ctx = cv.getContext('2d');
        if (ctx) {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          const cam = camRef.current;
          if (!cam.drag) cam.yaw += 0.004;
          const cx = w * 0.5;
          const cy = h * 0.5;
          const rad = Math.min(w, h) * 0.43 * cam.zoom;
          const bg = ctx.createRadialGradient(cx, cy, 10, cx, cy, Math.max(w, h) * 0.6);
          bg.addColorStop(0, '#0e2236');
          bg.addColorStop(1, '#060a10');
          ctx.fillStyle = bg;
          ctx.fillRect(0, 0, w, h);

          const proj = (x: number, y: number, z: number) => {
            const sy = Math.sin(cam.yaw), cyw = Math.cos(cam.yaw);
            const yx = x * cyw - z * sy;
            const yz = x * sy + z * cyw;
            const sp = Math.sin(cam.pitch), cp = Math.cos(cam.pitch);
            const ry = y * cp - yz * sp;
            const rz = y * sp + yz * cp + 2.8;
            if (rz <= 0.25) return null;
            const sc = (rad * 2.35) / rz;
            return { x: cx + yx * sc, y: cy + ry * sc * 0.92, d: rz };
          };

          ctx.strokeStyle = 'rgba(45,226,230,0.16)';
          ctx.beginPath();
          ctx.ellipse(cx, cy, rad * 0.96, rad * 0.9, 0, 0, Math.PI * 2);
          ctx.stroke();

          const gCols = ['#a78bfa', '#38bdf8', '#fbbf24', '#34d399'];
          const pWords = anchors
            .map((a) => ({ a, p: proj(a.x, a.y, a.z) }))
            .filter((x): x is { a: WordAnchor; p: { x: number; y: number; d: number } } => x.p !== null)
            .sort((u, v) => v.p.d - u.p.d);

          ctx.font = '9px monospace';
          for (let i = 0; i < pWords.length; i++) {
            const { a, p } = pWords[i];
            const front = Math.max(0.14, Math.min(1, 1.38 - 0.34 * p.d));
            const col = gCols[a.group] ?? '#38bdf8';
            ctx.globalAlpha = 0.18 + 0.55 * front;
            ctx.fillStyle = col;
            ctx.beginPath();
            ctx.arc(p.x, p.y, 1.2 + 1.5 * front, 0, Math.PI * 2);
            ctx.fill();
            if (front > 0.56 && (i % 2 === 0 || cam.zoom > 1.25)) {
              ctx.globalAlpha = 0.28 + 0.55 * (front - 0.5);
              ctx.fillText(a.tok, p.x + 4, p.y + 3);
            }
          }
          ctx.globalAlpha = 1;

          // Token-to-token D3 trajectory through the word cloud
          const pts = history
            .filter((s) => s.depthPos && s.depthPos.length === 4)
            .map((s) => ({ s, p: proj(s.depthPos![3][0], s.depthPos![3][1], s.depthPos![3][2]) }))
            .filter((x): x is { s: DepthSnap; p: { x: number; y: number; d: number } } => x.p !== null);

          for (let i = 1; i < pts.length; i++) {
            const age = i / pts.length;
            ctx.strokeStyle = pts[i].s.fisherKl > 0.7 ? `rgba(245,158,11,${(0.2 + 0.75 * age).toFixed(2)})` : `rgba(56,189,248,${(0.2 + 0.75 * age).toFixed(2)})`;
            ctx.lineWidth = 1.2 + 1.8 * age;
            ctx.beginPath();
            ctx.moveTo(pts[i - 1].p.x, pts[i - 1].p.y);
            ctx.lineTo(pts[i].p.x, pts[i].p.y);
            ctx.stroke();
          }
          for (let i = Math.max(0, pts.length - 5); i < pts.length; i++) {
            const tok = pts[i].s.preds[3]?.top?.[0]?.tok ?? '';
            ctx.fillStyle = i === pts.length - 1 ? '#ffffff' : 'rgba(203,213,225,0.75)';
            ctx.font = i === pts.length - 1 ? 'bold 10px monospace' : '9px monospace';
            ctx.fillText(fmtTok(tok), pts[i].p.x + 5, pts[i].p.y - 4);
          }

          // Current token's 4-depth leap D0 -> D1 -> D2 -> D3 -> winning word star
          const cur = history[history.length - 1];
          if (cur?.depthPos?.length === 4) {
            const dp = cur.depthPos.map((v) => proj(v[0], v[1], v[2]));
            for (let k = 0; k < 4; k++) {
              const pt = dp[k];
              if (!pt) continue;
              if (k > 0 && dp[k - 1]) {
                ctx.strokeStyle = DEPTH_COLORS[k];
                ctx.lineWidth = 2.2;
                ctx.beginPath();
                ctx.moveTo(dp[k - 1]!.x, dp[k - 1]!.y);
                ctx.lineTo(pt.x, pt.y);
                ctx.stroke();
              }
              ctx.fillStyle = k === 3 ? '#ffffff' : DEPTH_COLORS[k];
              ctx.beginPath();
              ctx.arc(pt.x, pt.y, k === 3 ? 3.5 : 2.5, 0, Math.PI * 2);
              ctx.fill();
              ctx.fillStyle = DEPTH_COLORS[k];
              ctx.font = 'bold 9px monospace';
              ctx.fillText(`D${k}`, pt.x - 14, pt.y + 12);
            }
            if (cur.targetPos && dp[3]) {
              const tp = proj(cur.targetPos[0], cur.targetPos[1], cur.targetPos[2]);
              if (tp) {
                ctx.setLineDash([4, 3]);
                ctx.strokeStyle = 'rgba(52,211,153,0.75)';
                ctx.lineWidth = 1.3;
                ctx.beginPath();
                ctx.moveTo(dp[3].x, dp[3].y);
                ctx.lineTo(tp.x, tp.y);
                ctx.stroke();
                ctx.setLineDash([]);
                ctx.fillStyle = '#6ee7b7';
                ctx.font = 'bold 10px monospace';
                ctx.fillText(`★ ${fmtTok(cur.preds[3]?.top?.[0]?.tok ?? '')}`, tp.x + 6, tp.y + 3);
              }
            }
          }

          ctx.fillStyle = '#64748b';
          ctx.font = '9px monospace';
          ctx.fillText(`${anchors.length} word anchors · D0→D3 flight path · drag orbit / scroll zoom`, 8, h - 7);
        }
      }
      raf = window.requestAnimationFrame(draw);
    };
    raf = window.requestAnimationFrame(draw);
    return () => window.cancelAnimationFrame(raf);
  }, [anchors, history]);

  return (
    <canvas
      ref={cvRef}
      className="w-full h-full block cursor-grab active:cursor-grabbing"
      onPointerDown={(e) => {
        camRef.current.drag = true;
        camRef.current.lx = e.clientX;
        camRef.current.ly = e.clientY;
        e.currentTarget.setPointerCapture(e.pointerId);
      }}
      onPointerMove={(e) => {
        if (!camRef.current.drag) return;
        camRef.current.yaw += (e.clientX - camRef.current.lx) * 0.011;
        camRef.current.pitch = Math.max(-1.2, Math.min(1.2, camRef.current.pitch + (e.clientY - camRef.current.ly) * 0.009));
        camRef.current.lx = e.clientX;
        camRef.current.ly = e.clientY;
      }}
      onPointerUp={() => { camRef.current.drag = false; }}
      onWheel={(e) => {
        e.preventDefault();
        camRef.current.zoom = Math.max(0.55, Math.min(2.4, camRef.current.zoom * (e.deltaY < 0 ? 1.1 : 0.91)));
      }}
      onDoubleClick={() => { camRef.current.yaw = 0.62; camRef.current.pitch = 0.36; camRef.current.zoom = 1.0; }}
    />
  );
};

const FlowVolumeCanvas: React.FC<{ history: DepthSnap[] }> = ({ history }) => {
  const cvRef = useRef<HTMLCanvasElement | null>(null);
  const camRef = useRef({ yaw: -0.62, pitch: 0.52, zoom: 1.0, drag: false, lx: 0, ly: 0 });

  useEffect(() => {
    let raf = 0;
    const draw = () => {
      const cv = cvRef.current;
      if (cv) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = cv.clientWidth || 400;
        const h = cv.clientHeight || 260;
        if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
          cv.width = Math.round(w * dpr);
          cv.height = Math.round(h * dpr);
        }
        const ctx = cv.getContext('2d');
        if (ctx) {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.fillStyle = '#060b12';
          ctx.fillRect(0, 0, w, h);
          const cam = camRef.current;
          if (!cam.drag) cam.yaw += 0.002;
          const cx = w * 0.5, cy = h * 0.54;
          const rad = Math.min(w, h) * 0.44 * cam.zoom;

          const slice = history.slice(-22);
          if (slice.length < 2) {
            ctx.fillStyle = '#526072';
            ctx.font = '11px monospace';
            ctx.fillText('Awaiting live decode flow…', cx - 80, cy);
          } else {
            const proj = (x: number, y: number, z: number) => {
              const sy = Math.sin(cam.yaw), cyw = Math.cos(cam.yaw);
              const yx = x * cyw - z * sy;
              const yz = x * sy + z * cyw;
              const sp = Math.sin(cam.pitch), cp = Math.cos(cam.pitch);
              const ry = y * cp - yz * sp;
              const rz = y * sp + yz * cp + 2.8;
              if (rz <= 0.25) return null;
              const sc = (rad * 2.35) / rz;
              return { x: cx + yx * sc, y: cy + ry * sc * 0.92, d: rz };
            };
            const gp = (ti: number, d: number, p: number) =>
              proj(-0.78 + (d / 3) * 1.56, 0.36 - Math.max(0, Math.min(1, p)) * 0.86, -0.82 + (ti / (slice.length - 1)) * 1.64);

            const quads: Array<{ pts: { x: number; y: number }[]; depth: number; fill: string; stroke: string }> = [];
            for (let ti = 0; ti < slice.length - 1; ti++) {
              const s0 = slice[ti], s1 = slice[ti + 1];
              for (let d = 0; d < 3; d++) {
                const p00 = s0.preds[d]?.top?.[0]?.p ?? 0;
                const p01 = s0.preds[d + 1]?.top?.[0]?.p ?? 0;
                const p11 = s1.preds[d + 1]?.top?.[0]?.p ?? 0;
                const p10 = s1.preds[d]?.top?.[0]?.p ?? 0;
                const q00 = gp(ti, d, p00), q01 = gp(ti, d + 1, p01), q11 = gp(ti + 1, d + 1, p11), q10 = gp(ti + 1, d, p10);
                if (!q00 || !q01 || !q11 || !q10) continue;
                const avg = 0.25 * (p00 + p01 + p11 + p10);
                const flip = s1.preds[d]?.top?.[0]?.id !== s1.preds[d + 1]?.top?.[0]?.id;
                const a = (0.24 + 0.48 * ((ti + 1) / slice.length)).toFixed(2);
                const fill = flip
                  ? `rgba(245,158,11,${a})`
                  : avg > 0.78
                  ? `rgba(52,211,153,${a})`
                  : `rgba(45,226,230,${(0.18 + 0.55 * avg).toFixed(2)})`;
                const stroke = flip ? 'rgba(251,191,36,0.75)' : 'rgba(103,232,249,0.65)';
                quads.push({ pts: [q00, q01, q11, q10], depth: 0.25 * (q00.d + q01.d + q11.d + q10.d), fill, stroke });
              }
            }
            quads.sort((a, b) => b.depth - a.depth);
            for (const q of quads) {
              ctx.beginPath();
              ctx.moveTo(q.pts[0].x, q.pts[0].y);
              ctx.lineTo(q.pts[1].x, q.pts[1].y);
              ctx.lineTo(q.pts[2].x, q.pts[2].y);
              ctx.lineTo(q.pts[3].x, q.pts[3].y);
              ctx.closePath();
              ctx.fillStyle = q.fill;
              ctx.fill();
              ctx.strokeStyle = q.stroke;
              ctx.lineWidth = 0.9;
              ctx.stroke();
            }
            // Front ridge labels
            const last = slice[slice.length - 1];
            ctx.font = 'bold 10px monospace';
            for (let d = 0; d < 4; d++) {
              const top = last.preds[d]?.top?.[0];
              const pt = gp(slice.length - 1, d, top?.p ?? 0);
              if (!pt) continue;
              ctx.fillStyle = '#ffffff';
              ctx.beginPath();
              ctx.arc(pt.x, pt.y, 3.2, 0, Math.PI * 2);
              ctx.fill();
              ctx.fillStyle = '#e2e8f0';
              ctx.fillText(`D${d}:${fmtTok(top?.tok ?? '')}`, pt.x - 12, pt.y - 8);
            }
          }
          ctx.fillStyle = '#64748b';
          ctx.font = '9px monospace';
          ctx.fillText('3D Depth×Token Probability Terrain · cyan=locked · amber=mind-change flip', 8, h - 7);
        }
      }
      raf = window.requestAnimationFrame(draw);
    };
    raf = window.requestAnimationFrame(draw);
    return () => window.cancelAnimationFrame(raf);
  }, [history]);

  return (
    <canvas
      ref={cvRef}
      className="w-full h-full block cursor-grab active:cursor-grabbing"
      onPointerDown={(e) => {
        camRef.current.drag = true;
        camRef.current.lx = e.clientX;
        camRef.current.ly = e.clientY;
        e.currentTarget.setPointerCapture(e.pointerId);
      }}
      onPointerMove={(e) => {
        if (!camRef.current.drag) return;
        camRef.current.yaw += (e.clientX - camRef.current.lx) * 0.011;
        camRef.current.pitch = Math.max(-1.2, Math.min(1.2, camRef.current.pitch + (e.clientY - camRef.current.ly) * 0.009));
        camRef.current.lx = e.clientX;
        camRef.current.ly = e.clientY;
      }}
      onPointerUp={() => { camRef.current.drag = false; }}
      onWheel={(e) => {
        e.preventDefault();
        camRef.current.zoom = Math.max(0.55, Math.min(2.4, camRef.current.zoom * (e.deltaY < 0 ? 1.1 : 0.91)));
      }}
      onDoubleClick={() => { camRef.current.yaw = -0.62; camRef.current.pitch = 0.52; camRef.current.zoom = 1.0; }}
    />
  );
};

const LogitRaceView: React.FC<{ latest: DepthSnap | null }> = ({ latest }) => {
  const race = latest?.race ?? [];
  const cols = ['#34d399', '#2de2e6', '#f59e0b', '#c084fc', '#fb7185'];
  const xs = [34, 146, 258, 370];
  return (
    <div className="p-2.5 h-full flex flex-col gap-1 text-[10px] mono-num">
      <div className="text-slate-400">
        {latest ? `POS ${latest.pos} · Top-${race.length} competing tokens D0 → D3` : 'Awaiting live candidate race…'}
      </div>
      <svg viewBox="0 0 470 175" className="w-full flex-1 bg-[#060b12] rounded border border-slate-800/80">
        {[0, 0.25, 0.5, 0.75, 1].map((g) => {
          const y = 152 - g * 136;
          return (
            <g key={g}>
              <line x1={34} y1={y} x2={370} y2={y} stroke="rgba(148,163,184,0.12)" strokeDasharray="3 3" />
              <text x={4} y={y + 3} fontSize={8} fill="#64748b">{Math.round(g * 100)}%</text>
            </g>
          );
        })}
        {['D0·L5', 'D1·L11', 'D2·L17', 'D3·OUT'].map((l, d) => (
          <g key={l}>
            <line x1={xs[d]} y1={16} x2={xs[d]} y2={152} stroke="rgba(148,163,184,0.18)" />
            <text x={xs[d]} y={168} textAnchor="middle" fontSize={8} fill={d === 3 ? '#34d399' : '#94a3b8'}>{l}</text>
          </g>
        ))}
        {race.map((rc, ci) => {
          const pts = rc.probs.map((p, d) => ({ x: xs[d], y: 152 - Math.max(0, Math.min(1, p)) * 136 }));
          let dStr = `M ${pts[0].x} ${pts[0].y}`;
          for (let d = 0; d < 3; d++) {
            const mx = 0.5 * (pts[d].x + pts[d + 1].x);
            dStr += ` C ${mx} ${pts[d].y}, ${mx} ${pts[d + 1].y}, ${pts[d + 1].x} ${pts[d + 1].y}`;
          }
          const col = cols[ci] ?? '#94a3b8';
          return (
            <g key={`${rc.id}-${ci}`}>
              <path d={dStr} fill="none" stroke={col} strokeWidth={ci === 0 ? 2.6 : 1.6} opacity={ci === 0 ? 1 : 0.85} />
              {pts.map((pt, d) => (
                <circle key={d} cx={pt.x} cy={pt.y} r={ci === 0 ? 3.5 : 2.5} fill={col} />
              ))}
              <text x={378} y={Math.max(18, Math.min(152, pts[3].y + 3))} fontSize={9} fill={col} fontWeight={ci === 0 ? 'bold' : 'normal'}>
                {fmtTok(rc.tok).slice(0, 9)} {Math.round((rc.probs[3] ?? 0) * 100)}%
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
};

const PoincareDiskCanvas: React.FC<{ history: DepthSnap[] }> = ({ history }) => {
  const cvRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const cv = cvRef.current;
    if (!cv) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = cv.clientWidth || 340;
    const h = cv.clientHeight || 260;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
      cv.width = Math.round(w * dpr);
      cv.height = Math.round(h * dpr);
    }
    const ctx = cv.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#060b12';
    ctx.fillRect(0, 0, w, h);

    const cx = w * 0.5, cy = h * 0.52;
    const R = 0.41 * Math.min(w, h - 18);
    const bg = ctx.createRadialGradient(cx, cy, 4, cx, cy, R);
    bg.addColorStop(0, 'rgba(14,28,46,0.65)');
    bg.addColorStop(1, 'rgba(45,226,230,0.14)');
    ctx.fillStyle = bg;
    ctx.strokeStyle = 'rgba(45,226,230,0.45)';
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    for (const f of [0.35, 0.65, 0.88]) {
      ctx.setLineDash([2, 3]);
      ctx.strokeStyle = 'rgba(100,116,139,0.28)';
      ctx.beginPath();
      ctx.arc(cx, cy, R * f, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    const slice = history.slice(-28);
    const pts = slice.map((s, i) => {
      const ang = -Math.PI / 2 + (2 * Math.PI * i) / Math.max(1, slice.length);
      const rf = 0.44 + 0.145 * Math.max(0, Math.min(3, s.conv));
      return { x: cx + R * rf * Math.cos(ang), y: cy + R * rf * Math.sin(ang), ang, s };
    });

    for (let i = 0; i < pts.length; i++) {
      for (let j = i + 1; j < pts.length; j++) {
        const a = pts[i].s, b = pts[j].s;
        const same = a.preds[3]?.top?.[0]?.id !== undefined && a.preds[3]?.top?.[0]?.id === b.preds[3]?.top?.[0]?.id;
        let sim = 0;
        if (a.sig16 && b.sig16 && a.sig16.length === 16 && b.sig16.length === 16) {
          for (let k = 0; k < 16; k++) sim += a.sig16[k] * b.sig16[k];
        }
        if (sim < 0.6 && !same) continue;
        const mx = 0.5 * (pts[i].x + pts[j].x);
        const my = 0.5 * (pts[i].y + pts[j].y);
        const ctrlX = cx + (mx - cx) * 0.52;
        const ctrlY = cy + (my - cy) * 0.52;
        ctx.strokeStyle = same ? 'rgba(244,63,94,0.65)' : sim > 0.8 ? 'rgba(245,158,11,0.5)' : 'rgba(45,226,230,0.32)';
        ctx.lineWidth = same ? 1.5 : 1.0;
        ctx.beginPath();
        ctx.moveTo(pts[i].x, pts[i].y);
        ctx.quadraticCurveTo(ctrlX, ctrlY, pts[j].x, pts[j].y);
        ctx.stroke();
      }
    }

    const cCols = ['#34d399', '#2de2e6', '#38bdf8', '#f59e0b'];
    ctx.font = '9px monospace';
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      ctx.fillStyle = i === pts.length - 1 ? '#ffffff' : cCols[p.s.conv] ?? '#f59e0b';
      ctx.beginPath();
      ctx.arc(p.x, p.y, i === pts.length - 1 ? 3.8 : 2.6, 0, Math.PI * 2);
      ctx.fill();
      if (pts.length <= 16 || i % 2 === 0 || i === pts.length - 1) {
        const lx = cx + R * 0.99 * Math.cos(p.ang) - 14;
        const ly = cy + R * 0.99 * Math.sin(p.ang) + 3;
        ctx.fillStyle = i === pts.length - 1 ? '#ffffff' : '#94a3b8';
        ctx.fillText(fmtTok(p.s.preds[3]?.top?.[0]?.tok ?? '').slice(0, 6), lx, ly);
      }
    }
    ctx.fillStyle = '#64748b';
    ctx.fillText('Poincaré Disk · radius=lock depth · chords=semantic echo', 8, 12);
  }, [history]);

  return <canvas ref={cvRef} className="w-full h-full block" />;
};
