import React from 'react';
import { Activity, Cpu, Dna, Eye, MessageSquare, Radio, Sliders, Sparkles } from 'lucide-react';
import type { DeckStatus } from '../types';

export type DeckTab = 'chat' | 'affect' | 'engine' | 'scope' | 'lens' | 'rsi';

interface TopBarProps {
  tab: DeckTab;
  onTabChange: (t: DeckTab) => void;
  status: DeckStatus | null;
  wsConnected: boolean;
}

export const TopBar: React.FC<TopBarProps> = ({ tab, onTabChange, status, wsConnected }) => {
  const healthy = status?.serve.healthy ?? false;
  const loaded = status?.serve.loaded ?? healthy;
  const serveState = status?.serve.state ?? (healthy ? (loaded ? 'loaded' : 'unloaded') : 'offline');
  const managed = status?.serve.managed_running ?? false;
  const rsiRunning = status?.rsi.running ?? false;
  const lp = status?.serve.config.loop_passes ?? 3;
  const hasOverlay = Boolean(status?.serve.config.es_weights);
  const tokS = status?.tap.tok_s ?? 0;
  const transitioning = serveState === 'loading' || serveState === 'unloading';

  const navItems: { id: DeckTab; label: string; icon: React.ReactNode }[] = [
    { id: 'chat', label: 'Chat Lab', icon: <MessageSquare className="w-3.5 h-3.5" /> },
    { id: 'affect', label: 'Affect Lab', icon: <Sparkles className="w-3.5 h-3.5" /> },
    { id: 'engine', label: 'Engine Deck', icon: <Sliders className="w-3.5 h-3.5" /> },
    { id: 'scope', label: 'Neural Scope', icon: <Activity className="w-3.5 h-3.5" /> },
    { id: 'lens', label: 'Lens Lab', icon: <Eye className="w-3.5 h-3.5" /> },
    { id: 'rsi', label: 'RSI Studio', icon: <Dna className="w-3.5 h-3.5" /> },
  ];

  return (
    <header className="sticky top-0 z-30 border-b border-cyan-400/15 bg-[#050b13]/92 backdrop-blur-md">
      <div className="max-w-[1600px] mx-auto px-4 py-2.5 flex items-center justify-between gap-4 flex-wrap">
        {/* Brand Sigil */}
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg border border-cyan-400/40 bg-cyan-500/10 flex items-center justify-center deck-glow-cyan">
            <svg viewBox="0 0 32 32" className="w-5 h-5" fill="none">
              <path
                d="M16 4C10.5 4 7 8.2 7 13.4c0 3.2 1.6 5.4 3.5 6.8-.5 3-1.8 5.6-3.2 7.4 2.4-.8 4.4-2.5 5.4-4.8.4 2.2 0 4.4-.8 6 2-1.1 3.3-3.1 4.1-5.4.8 2.3 2.1 4.3 4.1 5.4-.8-1.6-1.2-3.8-.8-6 1 2.3 3 4 5.4 4.8-1.4-1.8-2.7-4.4-3.2-7.4 1.9-1.4 3.5-3.6 3.5-6.8C25 8.2 21.5 4 16 4Z"
                stroke="#2de2e6"
                strokeWidth="1.7"
                strokeLinejoin="round"
              />
              <circle cx="13" cy="13.5" r="1.4" fill="#2de2e6" />
              <circle cx="19" cy="13.5" r="1.4" fill="#2de2e6" />
            </svg>
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="font-bold tracking-tight text-sm text-white">SQUIDLING</span>
              <span className="text-[10px] mono-num px-1.5 py-0.5 rounded bg-cyan-500/12 border border-cyan-400/30 text-cyan-300">
                CONTROL DECK
              </span>
            </div>
            <div className="text-[10px] mono-num text-slate-400">
              Inkling-2-Mini · LoopDelta-TQ · Hybrid RSI
            </div>
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav className="flex items-center gap-1 bg-[#091220] p-1 rounded-lg border border-slate-800/90">
          {navItems.map((item) => {
            const active = tab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => onTabChange(item.id)}
                className={`px-3 py-1.5 rounded-md text-xs font-medium flex items-center gap-1.5 cursor-pointer transition ${
                  active
                    ? 'bg-cyan-500/18 text-cyan-200 border border-cyan-400/40 shadow-[0_0_12px_rgba(45,226,230,0.14)]'
                    : 'text-slate-400 hover:text-slate-100 border border-transparent'
                }`}
              >
                {item.icon}
                {item.label}
              </button>
            );
          })}
        </nav>

        {/* Live Telemetry Strip */}
        <div className="flex items-center gap-2.5 text-[11px] mono-num flex-wrap">
          {/* Engine status pill */}
          <button
            onClick={() => onTabChange('engine')}
            className={`px-2.5 py-1 rounded-full border flex items-center gap-1.5 cursor-pointer transition ${
              healthy && loaded && !transitioning
                ? 'border-emerald-400/40 bg-emerald-500/12 text-emerald-300'
                : healthy && !loaded && !transitioning
                ? 'border-sky-400/40 bg-sky-500/12 text-sky-300'
                : managed || transitioning
                ? 'border-amber-400/40 bg-amber-500/12 text-amber-300'
                : rsiRunning
                ? 'border-purple-400/40 bg-purple-500/15 text-purple-300'
                : 'border-slate-700 bg-slate-900/70 text-slate-400'
            }`}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                healthy && loaded && !transitioning
                  ? 'bg-emerald-400 shadow-[0_0_8px_#10b981]'
                  : healthy && !loaded && !transitioning
                  ? 'bg-sky-400 shadow-[0_0_8px_#38bdf8]'
                  : managed || transitioning || rsiRunning
                  ? 'bg-amber-400 animate-pulse'
                  : 'bg-slate-500'
              }`}
            />
            {healthy && loaded && !transitioning
              ? `ENGINE LIVE · ${lp}P${hasOverlay ? ' · EVOLVED' : ''}`
              : serveState === 'loading'
              ? 'LOADING MODEL...'
              : serveState === 'unloading'
              ? 'UNLOADING...'
              : healthy && !loaded
              ? 'ENGINE UNLOADED · 0 B'
              : managed
              ? 'BOOTING...'
              : rsiRunning
              ? 'RSI EVOLVING'
              : 'ENGINE OFFLINE'}
          </button>

          {tokS > 0 && (
            <div className="px-2 py-1 rounded-md border border-cyan-400/30 bg-cyan-500/10 text-cyan-200">
              {tokS.toFixed(1)} tok/s
            </div>
          )}

          {/* Compact GPU readouts */}
          {(status?.gpus ?? []).map((g) => (
            <div
              key={g.index}
              className="hidden lg:flex items-center gap-1.5 px-2 py-1 rounded-md border border-slate-800 bg-[#091220] text-slate-300"
              title={`${g.name} (${g.pci_bus_id})`}
            >
              <Cpu className="w-3 h-3 text-cyan-400" />
              <span className="text-slate-400">G{g.index}</span>
              <span>{(g.vram_used_mib / 1024).toFixed(1)}/{(g.vram_total_mib / 1024).toFixed(0)}G</span>
              <span className="text-amber-300">{g.temp_c}°</span>
            </div>
          ))}

          <span
            title={wsConnected ? 'Telemetry WebSocket Connected' : 'Reconnecting WebSocket'}
            className={`p-1 rounded ${wsConnected ? 'text-cyan-400' : 'text-rose-400 animate-pulse'}`}
          >
            <Radio className="w-3.5 h-3.5" />
          </span>
        </div>
      </div>
    </header>
  );
};
