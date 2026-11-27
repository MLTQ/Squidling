import React, { useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  Dna,
  Play,
  Rocket,
  Sparkles,
  Square,
  Terminal,
  TrendingUp,
} from 'lucide-react';
import type { DeckStatus, LogLine, OverlayItem, SkillItem } from '../types';

interface RsiStudioProps {
  status: DeckStatus | null;
  overlays: OverlayItem[];
  skills: SkillItem[];
  activeOverlayRelPath: string;
  onActivateOverlay: (relPath: string) => void;
  onRefresh: () => void;
}

const HistoryChart: React.FC<{ history: any[] }> = ({ history }) => {
  if (!history || history.length < 2) {
    return (
      <div className="h-44 flex items-center justify-center text-xs text-slate-500 mono-num">
        Select an evolved overlay with an overnight_log.jsonl trace to inspect learning curves.
      </div>
    );
  }
  const w = 640;
  const h = 185;
  const padL = 36;
  const padR = 16;
  const padT = 14;
  const padB = 26;
  const iw = w - padL - padR;
  const ih = h - padT - padB;

  const series = [
    { key: 'composite', label: 'Composite', color: '#2de2e6', fn: (d: any) => d.composite ?? 0 },
    { key: 'math3', label: 'Math 3p', color: '#38bdf8', fn: (d: any) => d.math_3p?.acc ?? 0 },
    { key: 'code4', label: 'Code 4p', color: '#10b981', fn: (d: any) => d.code_4p?.acc ?? 0 },
    { key: 'vz', label: 'Tool vz', color: '#f59e0b', fn: (d: any) => d.tool_3p?.mean_reward ?? 0 },
    { key: 'kl', label: 'Base KL', color: '#fb7185', fn: (d: any) => d.kl ?? 0 },
  ];

  const xOf = (i: number) => padL + (i / Math.max(1, history.length - 1)) * iw;
  const yOf = (v: number) => padT + (1 - Math.max(0, Math.min(1, v))) * ih;

  return (
    <div className="space-y-2">
      <div className="flex items-center gap-4 flex-wrap text-[11px] mono-num">
        {series.map((s) => (
          <span key={s.key} className="flex items-center gap-1.5 text-slate-300">
            <span className="w-2.5 h-2.5 rounded-full" style={{ background: s.color }} />
            {s.label}
          </span>
        ))}
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-48 rounded-lg bg-[#040911] border border-cyan-400/15">
        {[0, 0.25, 0.5, 0.75, 1.0].map((v) => {
          const y = yOf(v);
          return (
            <g key={v}>
              <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="rgba(148,163,184,0.12)" strokeWidth="1" />
              <text x={4} y={y + 3} fill="#64748b" fontSize="9" fontFamily="JetBrains Mono, monospace">
                {v.toFixed(2)}
              </text>
            </g>
          );
        })}
        {series.map((s) => {
          const pts = history.map((d, i) => `${xOf(i).toFixed(1)},${yOf(s.fn(d)).toFixed(1)}`).join(' ');
          return (
            <g key={s.key}>
              <polyline fill="none" stroke={s.color} strokeWidth={s.key === 'composite' ? 2.4 : 1.5} points={pts} />
              {history.map((d, i) => (
                <circle
                  key={i}
                  cx={xOf(i)}
                  cy={yOf(s.fn(d))}
                  r={s.key === 'composite' ? 3.2 : 2.2}
                  fill={s.color}
                />
              ))}
            </g>
          );
        })}
        {history.map((d, i) => (
          <text
            key={i}
            x={xOf(i)}
            y={h - 7}
            textAnchor="middle"
            fill="#94a3b8"
            fontSize="8.5"
            fontFamily="JetBrains Mono, monospace"
          >
            {String(d.stage || i).replace('fp_solve_', 'fp_').replace('rsi_gen_', 'g')}
          </text>
        ))}
      </svg>
    </div>
  );
};

export const RsiStudio: React.FC<RsiStudioProps> = ({
  status,
  overlays,
  skills,
  activeOverlayRelPath,
  onActivateOverlay,
  onRefresh,
}) => {
  const [selectedId, setSelectedId] = useState<string>('');
  const [mode, setMode] = useState<'overnight_rsi' | 'tool_es'>('overnight_rsi');
  const [runName, setRunName] = useState('deck_rsi_run');
  const [skillPath, setSkillPath] = useState(skills[0]?.rel_path || 'tools/es/skills/vizier.json');
  const [skillMd, setSkillMd] = useState('/home/m/Code/vizier/SKILL.md');
  const [rsiGens, setRsiGens] = useState(4);
  const [esPairs, setEsPairs] = useState(6);
  const [maxKl, setMaxKl] = useState(0.13);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [logs, setLogs] = useState<LogLine[]>([]);
  const logRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!selectedId && overlays.length > 0) {
      const preferred = overlays.find((o) => o.rel_path.includes('overnight_rsi_v2/squidling_overnight_best')) || overlays[0];
      setSelectedId(preferred.id);
    }
  }, [overlays, selectedId]);

  useEffect(() => {
    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/logs/rsi`);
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

  const selected = overlays.find((o) => o.id === selectedId) || overlays[0];
  const rsiRunning = status?.rsi.running ?? false;

  const handleLaunch = async () => {
    setBusy(true);
    setErr(null);
    setLogs([]);
    try {
      const r = await fetch('/api/rsi/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mode,
          run_name: runName,
          skill: skillPath,
          skill_md: skillMd,
          rsi_gens: rsiGens,
          es_pairs: esPairs,
          max_kl: maxKl,
          cuda_visible_devices: '1',
        }),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || 'Failed to launch RSI job');
      onRefresh();
    } catch (e: any) {
      setErr(e.message || String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    try {
      await fetch('/api/rsi/stop', { method: 'POST' });
      onRefresh();
    } finally {
      setBusy(false);
    }
  };

  const rep = selected?.report;
  const base = rep?.baseline;
  const fin = rep?.final;

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left: Evolved Overlay Library */}
        <div className="lg:col-span-5 deck-panel rounded-xl p-4 flex flex-col gap-3 max-h-[620px]">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Dna className="w-4 h-4 text-cyan-400" />
              <h2 className="text-xs font-semibold uppercase tracking-wider text-cyan-200">
                Portable Overlays ({overlays.length})
              </h2>
            </div>
            <span className="text-[10px] mono-num text-slate-400">es_runs/**/*.safetensors</span>
          </div>

          <div className="flex-1 overflow-y-auto space-y-2 pr-1">
            {overlays.map((ov) => {
              const isSel = selected?.id === ov.id;
              const isActive = activeOverlayRelPath === ov.rel_path;
              const comp = ov.report?.final?.composite;
              return (
                <div
                  key={ov.id}
                  onClick={() => setSelectedId(ov.id)}
                  className={`rounded-lg p-3 border cursor-pointer transition ${
                    isSel
                      ? 'bg-cyan-500/12 border-cyan-400/55'
                      : 'deck-card hover:border-cyan-400/30'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="text-xs font-semibold text-white truncate">{ov.run_name}</div>
                      <div className="text-[11px] mono-num text-slate-400 truncate">{ov.filename}</div>
                    </div>
                    <div className="flex items-center gap-1.5 shrink-0">
                      {typeof comp === 'number' && (
                        <span className="text-[10px] mono-num px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-400/40 text-emerald-300">
                          {comp.toFixed(3)}
                        </span>
                      )}
                      {isActive && (
                        <span className="text-[10px] mono-num px-1.5 py-0.5 rounded bg-cyan-500/20 border border-cyan-400/50 text-cyan-200 flex items-center gap-1">
                          <CheckCircle2 className="w-3 h-3" /> Active
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="mt-2 flex items-center justify-between text-[10px] mono-num text-slate-400">
                    <span>
                      {ov.dense_tensors ?? 0} mats · {((ov.total_params ?? 0) / 1e6).toFixed(1)}M ·{' '}
                      {ov.sparse_unembed_rows ?? 0} sparse
                    </span>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        onActivateOverlay(ov.rel_path);
                      }}
                      className="px-2 py-0.5 rounded border border-cyan-400/35 bg-cyan-500/10 hover:bg-cyan-500/25 text-cyan-200 cursor-pointer"
                    >
                      Load in Engine
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Right: Selected Overlay 4-Pillar Audit + Learning Curve */}
        <div className="lg:col-span-7 deck-panel rounded-xl p-4 space-y-4">
          <div className="flex items-center justify-between flex-wrap gap-2 pb-3 border-b border-cyan-400/15">
            <div>
              <h2 className="text-sm font-semibold text-white flex items-center gap-2">
                <TrendingUp className="w-4 h-4 text-cyan-400" />
                {selected ? selected.name : 'Select an Overlay'}
              </h2>
              <p className="text-[11px] mono-num text-slate-400 mt-0.5">
                {selected
                  ? `${selected.size_mb} MB · targets: ${(selected.target_groups ?? []).join(', ') || '—'}`
                  : 'Zero-backprop FP-Solve + EGGROLL ES checkpoints'}
              </p>
            </div>
            {selected && (
              <button
                onClick={() => onActivateOverlay(selected.rel_path)}
                className="px-3 py-1.5 rounded-lg bg-cyan-500/18 border border-cyan-400/50 text-cyan-100 hover:bg-cyan-500/30 text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
              >
                <Rocket className="w-3.5 h-3.5" /> Activate in Engine Deck
              </button>
            )}
          </div>

          {base && fin ? (
            <div className="grid grid-cols-2 md:grid-cols-3 gap-2.5 mono-num">
              {[
                {
                  lbl: 'Composite',
                  b: base.composite?.toFixed(4),
                  a: fin.composite?.toFixed(4),
                  accent: 'text-cyan-300',
                },
                {
                  lbl: 'Hard Math 3p',
                  b: `${base.math_3p?.passed}/${base.math_3p?.total}`,
                  a: `${fin.math_3p?.passed}/${fin.math_3p?.total}`,
                  accent: 'text-sky-300',
                },
                {
                  lbl: 'Hard Code 3p / 4p',
                  b: `${base.code_3p?.passed}/8 · ${base.code_4p?.passed}/8`,
                  a: `${fin.code_3p?.passed}/8 · ${fin.code_4p?.passed}/8`,
                  accent: 'text-emerald-300',
                },
                {
                  lbl: 'Zero-Prompt vz',
                  b: base.tool_3p?.mean_reward?.toFixed(3),
                  a: `${fin.tool_3p?.mean_reward?.toFixed(3)} (neg ${fin.tool_3p?.neg_reward?.toFixed(2)})`,
                  accent: 'text-amber-300',
                },
                {
                  lbl: 'Blind Prose',
                  b: `${base.prose_3p?.mean_reward?.toFixed(3)} (slop ${base.prose_3p?.slop_total})`,
                  a: `${fin.prose_3p?.mean_reward?.toFixed(3)} (slop ${fin.prose_3p?.slop_total})`,
                  accent: 'text-cyan-200',
                },
                {
                  lbl: 'Base Anchor KL',
                  b: '0.0000',
                  a: fin.kl?.toFixed(4),
                  accent: 'text-rose-300',
                },
              ].map((m) => (
                <div key={m.lbl} className="deck-card rounded-lg p-2.5">
                  <div className="text-[10px] uppercase text-slate-500">{m.lbl}</div>
                  <div className="text-[11px] text-slate-400 mt-1">{m.b} →</div>
                  <div className={`text-sm font-semibold ${m.accent}`}>{m.a}</div>
                </div>
              ))}
            </div>
          ) : (
            <div className="deck-card rounded-lg p-3 text-xs text-slate-400">
              No 4-pillar <code className="mono-num">overnight_report.json</code> found in this run folder yet.
            </div>
          )}

          {/* Learning Curve Chart */}
          <HistoryChart
            history={
              rsiRunning && (status?.rsi.metrics?.length ?? 0) > 1
                ? status!.rsi.metrics
                : selected?.history ?? []
            }
          />
        </div>
      </div>

      {/* Bottom: Launch Hybrid RSI / Tool Internalization Job */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-5 deck-panel rounded-xl p-4 space-y-3 text-xs">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-amber-400" />
              <h3 className="text-xs font-semibold uppercase tracking-wider text-amber-200">
                Launch Self-Evolution / Skill Run
              </h3>
            </div>
            {rsiRunning ? (
              <button
                onClick={handleStop}
                disabled={busy}
                className="px-3 py-1.5 rounded-lg bg-rose-500/20 border border-rose-400/50 text-rose-200 text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
              >
                <Square className="w-3.5 h-3.5" /> Stop Job
              </button>
            ) : (
              <button
                onClick={handleLaunch}
                disabled={busy}
                className="px-3 py-1.5 rounded-lg bg-amber-500/20 border border-amber-400/50 text-amber-100 hover:bg-amber-500/30 text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
              >
                <Play className="w-3.5 h-3.5" /> Start Run
              </button>
            )}
          </div>

          {err && (
            <div className="px-3 py-2 rounded-lg border border-rose-500/40 bg-rose-500/12 text-rose-200">
              {err}
            </div>
          )}

          <div className="grid grid-cols-2 gap-2">
            <button
              onClick={() => setMode('overnight_rsi')}
              className={`p-2 rounded-lg border text-left cursor-pointer ${
                mode === 'overnight_rsi'
                  ? 'border-cyan-400/50 bg-cyan-500/15 text-cyan-100'
                  : 'border-slate-800 bg-[#050b13] text-slate-400'
              }`}
            >
              <div className="font-semibold">4-Pillar Hybrid RSI</div>
              <div className="text-[10px] text-slate-400">FP-Solve + SKILL.md + EGGROLL</div>
            </button>
            <button
              onClick={() => setMode('tool_es')}
              className={`p-2 rounded-lg border text-left cursor-pointer ${
                mode === 'tool_es'
                  ? 'border-cyan-400/50 bg-cyan-500/15 text-cyan-100'
                  : 'border-slate-800 bg-[#050b13] text-slate-400'
              }`}
            >
              <div className="font-semibold">Tool Internalize ES</div>
              <div className="text-[10px] text-slate-400">Fast CLI skill distillation</div>
            </button>
          </div>

          <div className="grid grid-cols-2 gap-2.5">
            <div>
              <label className="text-[10px] uppercase text-slate-400">Run Folder Name</label>
              <input
                value={runName}
                onChange={(e) => setRunName(e.target.value)}
                className="w-full mt-1 bg-[#050b13] border border-slate-700 rounded-lg px-2.5 py-1.5 mono-num text-slate-100"
              />
            </div>
            <div>
              <label className="text-[10px] uppercase text-slate-400">Skill Spec (.json)</label>
              <select
                value={skillPath}
                onChange={(e) => setSkillPath(e.target.value)}
                className="w-full mt-1 bg-[#050b13] border border-slate-700 rounded-lg px-2.5 py-1.5 mono-num text-slate-100"
              >
                {skills.map((sk) => (
                  <option key={sk.id} value={sk.rel_path}>
                    {sk.name} ({sk.binary})
                  </option>
                ))}
              </select>
            </div>
            <div className="col-span-2">
              <label className="text-[10px] uppercase text-slate-400">SKILL.md Path (for Context Teleportation)</label>
              <input
                value={skillMd}
                onChange={(e) => setSkillMd(e.target.value)}
                className="w-full mt-1 bg-[#050b13] border border-slate-700 rounded-lg px-2.5 py-1.5 mono-num text-slate-100"
              />
            </div>
            <div>
              <label className="text-[10px] uppercase text-slate-400">RSI Generations</label>
              <input
                type="number"
                min={1}
                max={20}
                value={rsiGens}
                onChange={(e) => setRsiGens(Number(e.target.value))}
                className="w-full mt-1 bg-[#050b13] border border-slate-700 rounded-lg px-2.5 py-1.5 mono-num text-slate-100"
              />
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="text-[10px] uppercase text-slate-400">ES Pairs</label>
                <input
                  type="number"
                  min={2}
                  max={32}
                  value={esPairs}
                  onChange={(e) => setEsPairs(Number(e.target.value))}
                  className="w-full mt-1 bg-[#050b13] border border-slate-700 rounded-lg px-2 py-1.5 mono-num text-slate-100"
                />
              </div>
              <div>
                <label className="text-[10px] uppercase text-slate-400">Max KL</label>
                <input
                  type="number"
                  step={0.01}
                  min={0.02}
                  max={0.4}
                  value={maxKl}
                  onChange={(e) => setMaxKl(Number(e.target.value))}
                  className="w-full mt-1 bg-[#050b13] border border-slate-700 rounded-lg px-2 py-1.5 mono-num text-slate-100"
                />
              </div>
            </div>
          </div>
        </div>

        <div className="lg:col-span-7 deck-panel rounded-xl flex flex-col overflow-hidden min-h-[260px]">
          <div className="px-4 py-2 border-b border-cyan-400/15 flex items-center justify-between bg-[#070f1c]/80">
            <span className="text-xs font-semibold uppercase tracking-wider text-cyan-200 flex items-center gap-2">
              <Terminal className="w-4 h-4 text-cyan-400" /> Evolution Runner Log
            </span>
            <span className="text-[10px] mono-num text-slate-400">
              {rsiRunning ? `RUNNING · PID ${status?.rsi.pid}` : 'IDLE'}
            </span>
          </div>
          <div
            ref={logRef}
            className="flex-1 overflow-y-auto p-3 bg-[#040911] mono-num text-[11px] leading-relaxed max-h-[280px]"
          >
            {logs.length === 0 ? (
              <div className="text-slate-500 py-8 text-center">
                Stop <code className="text-cyan-300">ingine-serve</code> first, then launch a Hybrid RSI or Tool Internalization run here.
              </div>
            ) : (
              logs.map((l, i) => (
                <div key={i} className={l.stream === 'meta' ? 'text-cyan-300' : 'text-slate-300'}>
                  {l.line}
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
