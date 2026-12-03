import React, { useCallback, useEffect, useState } from 'react';
import { AffectLab } from './components/AffectLab';
import { ChatLab } from './components/ChatLab';
import { EngineDeck } from './components/EngineDeck';
import { LensLab } from './components/LensLab';
import { RsiStudio } from './components/RsiStudio';
import { SurprisalSphere } from './components/SurprisalSphere';
import { TapOscilloscope } from './components/TapOscilloscope';
import { TopBar, type DeckTab } from './components/TopBar';
import type {
  AffectProfile,
  DeckStatus,
  OverlayItem,
  PresetItem,
  ServeConfig,
  SkillItem,
  TapFrame,
  TokenStreamEvent,
} from './types';

const FALLBACK_CONFIG: ServeConfig = {
  model_dir: 'models/Inkling-2-Mini',
  ablation: 'models/Inkling-2-Mini/inkling-2-mini-abliterated.safetensors',
  es_weights: 'es_runs/overnight_rsi_v2/squidling_overnight_best.safetensors',
  host: '127.0.0.1',
  port: 8003,
  loop_passes: 3,
  kv_mode: 'loopdelta',
  kv_sidecar: false,
  dense_fp8: true,
  embed_cpu: true,
  experts_fp4: 4,
  prefill_chunk: 1024,
  draft_ctx: 8192,
  max_ctx: 131072,
  spec: true,
  no_vision: false,
  start_unloaded: false,
  auto_load: false,
  tap_socket: '/tmp/squidling-taps.sock',
  cuda_visible_devices: '1',
  extra_args: '',
};

export const App: React.FC = () => {
  const [tab, setTab] = useState<DeckTab>('chat');
  const [status, setStatus] = useState<DeckStatus | null>(null);
  const [presets, setPresets] = useState<PresetItem[]>([]);
  const [overlays, setOverlays] = useState<OverlayItem[]>([]);
  const [skills, setSkills] = useState<SkillItem[]>([]);
  const [affectProfiles, setAffectProfiles] = useState<AffectProfile[]>([]);
  const [draftConfig, setDraftConfig] = useState<ServeConfig>(FALLBACK_CONFIG);
  const [configInitialized, setConfigInitialized] = useState(false);

  const [wsConnected, setWsConnected] = useState(false);
  const [latestTap, setLatestTap] = useState<TapFrame | null>(null);
  const [latestTokenEvent, setLatestTokenEvent] = useState<TokenStreamEvent | null>(null);
  const [tapPackets, setTapPackets] = useState(0);

  const fetchAll = useCallback(async () => {
    try {
      const [stR, prR, ovR, skR, afR] = await Promise.all([
        fetch('/api/status'),
        fetch('/api/presets'),
        fetch('/api/overlays'),
        fetch('/api/skills'),
        fetch('/api/steering/list'),
      ]);
      if (stR.ok) {
        const st: DeckStatus = await stR.json();
        setStatus(st);
        setLatestTap(st.tap);
        if (!configInitialized && st.serve?.config) {
          setDraftConfig(st.serve.config);
          setConfigInitialized(true);
        }
      }
      if (prR.ok) setPresets(await prR.json());
      if (ovR.ok) setOverlays(await ovR.json());
      if (skR.ok) setSkills(await skR.json());
      if (afR.ok) setAffectProfiles(await afR.json());
    } catch {
      // ignore transient network errors
    }
  }, [configInitialized]);

  useEffect(() => {
    fetchAll();
  }, [fetchAll]);

  // Unified live telemetry WebSocket (/ws/telemetry)
  useEffect(() => {
    let ws: WebSocket | null = null;
    let timer: number | null = null;
    let closed = false;

    const connect = () => {
      const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
      ws = new WebSocket(`${proto}://${window.location.host}/ws/telemetry`);
      ws.onopen = () => setWsConnected(true);
      ws.onclose = () => {
        setWsConnected(false);
        if (!closed) timer = window.setTimeout(connect, 1800);
      };
      ws.onerror = () => ws?.close();
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === 'tap') {
            setLatestTap(msg.frame);
            setTapPackets((n) => n + 1);
            setStatus((prev) => (prev ? { ...prev, tap: msg.frame } : prev));
          } else if (msg.type === 'token') {
            setLatestTokenEvent(msg.event);
          } else if (msg.type === 'status') {
            setTapPackets(msg.tap_packets ?? 0);
            setStatus((prev) =>
              prev
                ? {
                    ...prev,
                    gpus: msg.gpus ?? prev.gpus,
                    serve: {
                      ...prev.serve,
                      managed_running: msg.serve_running ?? prev.serve.managed_running,
                      healthy: msg.serve_healthy ?? prev.serve.healthy,
                      loaded: msg.serve_loaded ?? prev.serve.loaded,
                      state: msg.serve_state ?? prev.serve.state,
                    },
                    rsi: {
                      ...prev.rsi,
                      running: msg.rsi_running ?? prev.rsi.running,
                      metrics: msg.rsi_metrics ?? prev.rsi.metrics,
                    },
                  }
                : prev
            );
          }
        } catch {
          // ignore malformed frames
        }
      };
    };

    connect();
    return () => {
      closed = true;
      if (timer) window.clearTimeout(timer);
      ws?.close();
    };
  }, []);

  const handleActivateOverlay = (relPath: string) => {
    setDraftConfig((prev) => ({ ...prev, es_weights: relPath }));
    setTab('engine');
  };

  return (
    <div className="min-h-screen flex flex-col text-slate-100">
      <TopBar tab={tab} onTabChange={setTab} status={status} wsConnected={wsConnected} />

      <main className="flex-1 max-w-[1600px] w-full mx-auto px-4 py-4">
        <div className={tab === 'chat' ? '' : 'hidden'}>
          <ChatLab
            status={status}
            latestTokenEvent={latestTokenEvent}
            latestTap={latestTap}
            onGoToEngine={() => setTab('engine')}
          />
        </div>

        <div className={tab === 'affect' ? '' : 'hidden'}>
          <AffectLab
            status={status}
            profiles={affectProfiles}
            onRefresh={fetchAll}
            onGoToEngine={() => setTab('engine')}
          />
        </div>

        <div className={tab === 'engine' ? '' : 'hidden'}>
          <EngineDeck
            status={status}
            presets={presets}
            overlays={overlays}
            draftConfig={draftConfig}
            onDraftChange={setDraftConfig}
            onRefresh={fetchAll}
          />
        </div>

        <div className={tab === 'scope' ? 'grid grid-cols-1 lg:grid-cols-12 gap-4' : 'hidden'}>
          <div className="lg:col-span-6">
            <SurprisalSphere
              latestTokenEvent={latestTokenEvent}
              latestTap={latestTap}
              humanInteractionNonce={0}
              height={520}
            />
          </div>
          <div className="lg:col-span-6">
            <TapOscilloscope
              tap={latestTap}
              gpus={status?.gpus ?? []}
              packetsTotal={tapPackets}
            />
          </div>
        </div>

        <div className={tab === 'lens' ? '' : 'hidden'}>
          <LensLab tap={latestTap} />
        </div>

        <div className={tab === 'rsi' ? '' : 'hidden'}>
          <RsiStudio
            status={status}
            overlays={overlays}
            skills={skills}
            activeOverlayRelPath={draftConfig.es_weights}
            onActivateOverlay={handleActivateOverlay}
            onRefresh={fetchAll}
          />
        </div>
      </main>
    </div>
  );
};

export default App;
