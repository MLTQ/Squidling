import React, { useEffect, useRef, useState } from 'react';
import { Compass, Eye, Play, RotateCcw, Sparkles, Trash2 } from 'lucide-react';
import type { TapFrame, TokenSample, TokenStreamEvent } from '../types';

const TRACE_LIMIT = 320;
const SPHERE_SEGMENTS = 56;
const SPHERE_LATITUDE_BANDS = 6;
const SPHERE_LONGITUDE_BANDS = 7;

interface Vec3 {
  x: number;
  y: number;
  z: number;
}

interface TracePoint {
  token: string;
  position: Vec3;
  novelty: number;
  emphasis: number;
  latentVelocity: number;
  loopDrift: number;
  channel: 'thinking' | 'content';
  specAccepted: number;
  specWidth: number;
  radius: number;
  stepLength: number;
  usedRealTap: boolean;
}

interface TracePath {
  generationId: string;
  source: string;
  trace: TracePoint[];
  currentPosition: Vec3;
  currentDirection: Vec3;
  sampleIndex: number;
  createdAtMs: number;
  finished: boolean;
  outcome?: string;
}

interface HoverHit {
  screenX: number;
  screenY: number;
  point: TracePoint;
  index: number;
  generationId: string;
  source: string;
  outcome?: string;
}

function vlen(v: Vec3): number {
  return Math.hypot(v.x, v.y, v.z);
}

function vnorm(v: Vec3): Vec3 {
  const l = vlen(v);
  if (l <= 1e-6) return { x: 0, y: 0, z: 1 };
  return { x: v.x / l, y: v.y / l, z: v.z / l };
}

function vlerp(a: Vec3, b: Vec3, t: number): Vec3 {
  return {
    x: a.x * (1 - t) + b.x * t,
    y: a.y * (1 - t) + b.y * t,
    z: a.z * (1 - t) + b.z * t,
  };
}

function rotate3(v: Vec3, yaw: number, pitch: number): Vec3 {
  const sy = Math.sin(yaw);
  const cy = Math.cos(yaw);
  const yx = v.x * cy - v.z * sy;
  const yy = v.y;
  const yz = v.x * sy + v.z * cy;
  const sx = Math.sin(pitch);
  const cx = Math.cos(pitch);
  return {
    x: yx,
    y: yy * cx - yz * sx,
    z: yy * sx + yz * cx,
  };
}

function project3(
  w: number,
  h: number,
  cx: number,
  cy: number,
  radius: number,
  p: Vec3
): { x: number; y: number } | null {
  const depth = p.z + 2.7;
  if (depth <= 0.1) return null;
  const scale = (radius * 2.5) / depth;
  const sx = cx + p.x * scale;
  const sy = cy + p.y * scale * 0.92;
  if (sx < -12 || sx > w + 12 || sy < -12 || sy > h + 12) return null;
  return { x: sx, y: sy };
}

// Faithful FNV-1a + Murmur finalizer from Ponderer's token_monitor.rs
function hashUnit(seed: bigint): number {
  const mask = (1n << 64n) - 1n;
  let v = seed & mask;
  v = (v ^ (v >> 33n)) & mask;
  v = (v * 0xff51afd7ed558ccdn) & mask;
  v = (v ^ (v >> 33n)) & mask;
  v = (v * 0xc4ceb9fe1a85ec53n) & mask;
  v = (v ^ (v >> 33n)) & mask;
  return Number(v >> 11n) / 9007199254740992; // 2^53
}

function hashedDirection(text: string, sampleIndex: number): Vec3 {
  const mask = (1n << 64n) - 1n;
  const idx = BigInt(sampleIndex);
  const rot = ((idx << 17n) | (idx >> 47n)) & mask;
  let seed = (0xcbf29ce484222325n ^ rot) & mask;
  for (let i = 0; i < text.length; i++) {
    seed = ((seed ^ BigInt(text.charCodeAt(i) & 0xff)) * 0x100000001b3n) & mask;
  }
  const a = hashUnit(seed);
  const rot2 = ((seed << 21n) | (seed >> 43n)) & mask;
  const b = hashUnit((rot2 ^ 0x9e3779b97f4a7c15n) & mask);
  const theta = Math.PI * 2 * a;
  const z = 2 * b - 1;
  const radial = Math.sqrt(Math.max(0, 1 - z * z));
  return vnorm({ x: radial * Math.cos(theta), y: z, z: radial * Math.sin(theta) });
}

function blendRgba(
  a: [number, number, number],
  b: [number, number, number],
  t: number,
  alpha: number
): string {
  const k = Math.max(0, Math.min(1, t));
  const r = Math.round(a[0] * (1 - k) + b[0] * k);
  const g = Math.round(a[1] * (1 - k) + b[1] * k);
  const bl = Math.round(a[2] * (1 - k) + b[2] * k);
  return `rgba(${r},${g},${bl},${alpha.toFixed(3)})`;
}

function pathVibrancy(recencyRank: number, ageSec: number): number {
  const recencyFade = Math.pow(0.72, recencyRank);
  const timeFade = Math.pow(2, -(ageSec / 240));
  return Math.max(0.08, Math.min(1.0, 0.12 + 0.88 * recencyFade * timeFade));
}

export interface SurprisalSphereProps {
  latestTokenEvent: TokenStreamEvent | null;
  latestTap: TapFrame | null;
  humanInteractionNonce: number;
  height?: number;
  compact?: boolean;
}

export const SurprisalSphere: React.FC<SurprisalSphereProps> = ({
  latestTokenEvent,
  latestTap,
  humanInteractionNonce,
  height = 360,
  compact = false,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);

  const [retentionMode, setRetentionMode] = useState<'until_human' | 'manual'>('until_human');
  const [orbitWhileGen, setOrbitWhileGen] = useState(true);
  const [steerMode, setSteerMode] = useState<'hybrid_tap' | 'ponderer_walk'>('hybrid_tap');
  const [inspectOpen, setInspectOpen] = useState(false);
  const [inspectGenId, setInspectGenId] = useState<string>('');
  const [inspectIdx, setInspectIdx] = useState<number>(0);
  const [hoverHit, setHoverHit] = useState<HoverHit | null>(null);
  const [stats, setStats] = useState({
    paths: 0,
    points: 0,
    novelty: 0,
    latentVel: 0,
    loopDrift: 0,
    realTap: false,
  });

  // Mutable animation & trace state kept in ref for rock-solid 60 FPS canvas
  const stateRef = useRef({
    paths: [] as TracePath[],
    zoom: 1.0,
    targetZoom: 1.0,
    yawOffset: 0.0,
    pitchOffset: 0.0,
    rotVelX: 0.0,
    rotVelY: 0.0,
    autoYaw: 0.0,
    autoPitchPhase: 0.0,
    autoResumeAt: 0.0,
    dragging: false,
    lastMouseX: 0,
    lastMouseY: 0,
    hovered: false,
    pointerX: -999,
    pointerY: -999,
    steerMode: 'hybrid_tap' as 'hybrid_tap' | 'ponderer_walk',
    orbitWhileGen: true,
    inspectGenId: '',
    inspectIdx: 0,
    demoTimer: null as number | null,
  });

  useEffect(() => {
    stateRef.current.steerMode = steerMode;
  }, [steerMode]);

  useEffect(() => {
    stateRef.current.orbitWhileGen = orbitWhileGen;
  }, [orbitWhileGen]);

  useEffect(() => {
    stateRef.current.inspectGenId = inspectGenId;
    stateRef.current.inspectIdx = inspectIdx;
  }, [inspectGenId, inspectIdx]);

  const syncStats = () => {
    const paths = stateRef.current.paths;
    const totalPts = paths.reduce((acc, p) => acc + p.trace.length, 0);
    const latest = paths[paths.length - 1];
    const lastPt = latest?.trace[latest.trace.length - 1];
    setStats({
      paths: paths.length,
      points: totalPts,
      novelty: lastPt?.novelty ?? 0,
      latentVel: lastPt?.latentVelocity ?? 0,
      loopDrift: lastPt?.loopDrift ?? 0,
      realTap: Boolean(lastPt?.usedRealTap),
    });
  };

  const pushSampleToPath = (path: TracePath, sample: TokenSample) => {
    const novelty = Math.max(0, Math.min(1.35, sample.novelty));
    const hasTap =
      stateRef.current.steerMode === 'hybrid_tap' &&
      Array.isArray(sample.latent_dir) &&
      sample.latent_dir.length === 3;
    const latentVel = sample.latent_velocity ?? novelty * 0.45;
    const loopDrift = sample.loop_drift ?? 0;
    const surprisal = Math.max(0, Math.min(1, hasTap ? 0.5 * novelty + 0.5 * latentVel : novelty));
    const turnStrength = Math.max(0.12, Math.min(0.9, 0.14 + 0.52 * Math.min(1, novelty) + 0.22 * loopDrift));
    const stepLength = 0.04 + 0.1 * Math.min(1, novelty) + 0.045 * surprisal;

    const targetDir: Vec3 = hasTap
      ? vnorm({
          x: sample.latent_dir![0],
          y: sample.latent_dir![1],
          z: sample.latent_dir![2],
        })
      : hashedDirection(sample.text, path.sampleIndex);

    const direction = vnorm(vlerp(path.currentDirection, targetDir, turnStrength));
    const centerPull = Math.max(0.9, Math.min(0.975, 0.965 - 0.03 * Math.min(1, novelty)));
    const nextPos: Vec3 = {
      x: path.currentPosition.x * centerPull + direction.x * stepLength,
      y: path.currentPosition.y * centerPull + direction.y * stepLength,
      z: path.currentPosition.z * centerPull + direction.z * stepLength,
    };

    path.currentDirection = direction;
    path.currentPosition = nextPos;
    path.sampleIndex += 1;
    path.trace.push({
      token: sample.text,
      position: nextPos,
      novelty,
      emphasis: Math.max(0, Math.min(1, 0.55 * surprisal + 0.45 * Math.min(1, loopDrift * 2.2))),
      latentVelocity: latentVel,
      loopDrift,
      channel: sample.channel ?? 'content',
      specAccepted: sample.spec_accepted ?? 0,
      specWidth: sample.spec_width ?? 0,
      radius: vlen(nextPos),
      stepLength,
      usedRealTap: hasTap,
    });
    if (path.trace.length > TRACE_LIMIT) {
      path.trace.splice(0, path.trace.length - TRACE_LIMIT);
    }
  };

  // Clear when user sends a new chat message if retentionMode === 'until_human'
  useEffect(() => {
    if (humanInteractionNonce > 0 && retentionMode === 'until_human') {
      stateRef.current.paths = [];
      setInspectGenId('');
      setHoverHit(null);
      syncStats();
    }
  }, [humanInteractionNonce, retentionMode]);

  // Ingest live streamed token events from backend WebSocket
  useEffect(() => {
    if (!latestTokenEvent) return;
    const st = stateRef.current;
    const ensurePath = (genId: string, source: string): TracePath => {
      let existing = st.paths.find((p) => p.generationId === genId);
      if (!existing) {
        existing = {
          generationId: genId,
          source,
          trace: [],
          currentPosition: { x: 0, y: 0, z: 0 },
          currentDirection: vnorm({ x: 0.22, y: 0.34, z: 0.91 }),
          sampleIndex: 0,
          createdAtMs: performance.now(),
          finished: false,
        };
        st.paths.push(existing);
        if (st.paths.length > 8) st.paths.shift();
      }
      return existing;
    };

    if (latestTokenEvent.kind === 'started') {
      ensurePath(latestTokenEvent.generation_id, latestTokenEvent.source);
    } else if (latestTokenEvent.kind === 'samples') {
      const p = ensurePath(latestTokenEvent.generation_id, latestTokenEvent.source);
      for (const sm of latestTokenEvent.samples) {
        pushSampleToPath(p, sm);
      }
    } else if (latestTokenEvent.kind === 'finished') {
      const p = ensurePath(latestTokenEvent.generation_id, latestTokenEvent.source);
      p.finished = true;
      p.outcome = latestTokenEvent.outcome;
    }
    syncStats();
  }, [latestTokenEvent]);

  // Also ingest external ingine-serve taps (e.g., curl / OpenAI clients outside Deck Chat!)
  useEffect(() => {
    if (!latestTap || !latestTap.connected || latestTap.phase !== 'decode') return;
    const st = stateRef.current;
    const hasActiveChat = st.paths.some((p) => !p.finished && p.source !== 'external_tap');
    if (hasActiveChat) return; // ChatLab token events already fuse latestTap!
    const extId = `tap_${Math.floor(latestTap.pos / 512)}`;
    let p = st.paths.find((x) => x.generationId === extId);
    if (!p) {
      p = {
        generationId: extId,
        source: 'external_tap',
        trace: [],
        currentPosition: { x: 0, y: 0, z: 0 },
        currentDirection: vnorm({ x: 0.22, y: 0.34, z: 0.91 }),
        sampleIndex: 0,
        createdAtMs: performance.now(),
        finished: false,
      };
      st.paths.push(p);
      if (st.paths.length > 6) st.paths.shift();
    }
    pushSampleToPath(p, {
      text: `#${latestTap.token_id}`,
      novelty: Math.min(1.2, 0.25 + latestTap.latent_velocity * 1.4),
      latent_dir: latestTap.latent_dir,
      latent_velocity: latestTap.latent_velocity,
      loop_drift: latestTap.loop_drift,
      spec_accepted: latestTap.spec_accepted,
      spec_width: latestTap.spec_width,
    });
    syncStats();
  }, [latestTap]);

  const handleClear = () => {
    if (stateRef.current.demoTimer) {
      window.clearInterval(stateRef.current.demoTimer);
      stateRef.current.demoTimer = null;
    }
    stateRef.current.paths = [];
    setInspectGenId('');
    setHoverHit(null);
    syncStats();
  };

  const handleResetView = () => {
    const st = stateRef.current;
    st.zoom = 1.0;
    st.targetZoom = 1.0;
    st.yawOffset = 0.0;
    st.pitchOffset = 0.0;
    st.rotVelX = 0.0;
    st.rotVelY = 0.0;
    st.autoResumeAt = 0.0;
  };

  const handleDemoPulse = () => {
    const st = stateRef.current;
    if (st.demoTimer) {
      window.clearInterval(st.demoTimer);
      st.demoTimer = null;
    }
    const genId = `demo_${Date.now().toString(36)}`;
    const demoTokens =
      'Let us compute the 3-modulus Chinese Remainder Theorem step by step: N ≡ 4 (mod 7), N ≡ 9 (mod 11), N ≡ 6 (mod 13). Testing 9 + 11k mod 7 gives k=5 -> 64. Now 64 + 77m ≡ 6 (mod 13) -> 12 + 12m ≡ 6 -> m=6 -> N = 526. Verifying 526 mod 7 = 1, adjust k=2 -> 31 -> 31+77m ≡ 6 mod 13 -> 5+12m ≡ 6 -> m=12 -> 955. \\boxed{955}'.split(
        /(\s+)/
      );
    const p: TracePath = {
      generationId: genId,
      source: 'demo_4pass_pulse',
      trace: [],
      currentPosition: { x: 0, y: 0, z: 0 },
      currentDirection: vnorm({ x: 0.22, y: 0.34, z: 0.91 }),
      sampleIndex: 0,
      createdAtMs: performance.now(),
      finished: false,
    };
    st.paths.push(p);
    if (st.paths.length > 6) st.paths.shift();
    let idx = 0;
    st.demoTimer = window.setInterval(() => {
      if (idx >= demoTokens.length) {
        p.finished = true;
        p.outcome = 'completed';
        if (st.demoTimer) window.clearInterval(st.demoTimer);
        st.demoTimer = null;
        syncStats();
        return;
      }
      const tok = demoTokens[idx++];
      if (tok.trim()) {
        const angle = idx * 0.29;
        const nov = 0.35 + 0.65 * Math.abs(Math.sin(idx * 0.43));
        pushSampleToPath(p, {
          text: tok,
          novelty: nov,
          channel: idx < demoTokens.length - 8 ? 'thinking' : 'content',
          latent_dir: [
            Math.cos(angle) * Math.cos(idx * 0.13),
            Math.sin(idx * 0.19),
            Math.sin(angle) * Math.cos(idx * 0.13),
          ],
          latent_velocity: 0.18 + 0.52 * Math.abs(Math.cos(idx * 0.37)),
          loop_drift: 0.08 + 0.22 * Math.abs(Math.sin(idx * 0.21)),
          spec_accepted: 2 + (idx % 4),
          spec_width: 7,
        });
        syncStats();
      }
    }, 36);
  };

  // Main 60 FPS Canvas Renderer
  useEffect(() => {
    let rafId = 0;
    let lastTime = performance.now();

    const draw = (now: number) => {
      const canvas = canvasRef.current;
      const box = containerRef.current;
      if (canvas && box) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = box.clientWidth || 320;
        const h = height;
        if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
          canvas.width = Math.round(w * dpr);
          canvas.height = Math.round(h * dpr);
        }
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
          lastTime = now;

          const st = stateRef.current;
          st.zoom += (st.targetZoom - st.zoom) * 0.18;
          if (!st.dragging) {
            st.yawOffset += st.rotVelX;
            st.pitchOffset = Math.max(-1.1, Math.min(1.1, st.pitchOffset + st.rotVelY));
            st.rotVelX *= 0.92;
            st.rotVelY *= 0.92;
            if (st.rotVelX * st.rotVelX + st.rotVelY * st.rotVelY < 2e-6) {
              st.rotVelX = 0;
              st.rotVelY = 0;
            }
          }

          const liveTrace = st.paths.some((p) => !p.finished && p.trace.length > 0);
          if (st.orbitWhileGen && (liveTrace || st.paths.length === 0) && now >= st.autoResumeAt) {
            st.autoYaw += dt * (liveTrace ? 0.24 : 0.08);
            st.autoPitchPhase += dt * (liveTrace ? 0.31 : 0.14);
          }

          const yaw = st.autoYaw + st.yawOffset;
          const pitch = Math.max(
            -1.1,
            Math.min(1.1, 0.44 + 0.08 * Math.sin(st.autoPitchPhase) + st.pitchOffset)
          );
          const cx = w * 0.5;
          const cy = h * 0.5;
          const radius = Math.min(w, h) * 0.35 * st.zoom;

          // Deep-sea radial backdrop
          ctx.clearRect(0, 0, w, h);
          const bg = ctx.createRadialGradient(cx, cy, radius * 0.08, cx, cy, Math.max(w, h) * 0.65);
          bg.addColorStop(0, 'rgba(13, 33, 54, 0.55)');
          bg.addColorStop(1, 'rgba(4, 9, 16, 0.95)');
          ctx.fillStyle = bg;
          ctx.fillRect(0, 0, w, h);

          // 1. Wireframe Latitude & Longitude Sphere
          const drawPolyline = (pts: Vec3[], width: number) => {
            for (let i = 0; i < pts.length - 1; i++) {
              const a = rotate3(pts[i], yaw, pitch);
              const b = rotate3(pts[i + 1], yaw, pitch);
              const pa = project3(w, h, cx, cy, radius, a);
              const pb = project3(w, h, cx, cy, radius, b);
              if (!pa || !pb) continue;
              const depth = Math.max(0.08, Math.min(0.95, ((a.z + b.z) * 0.5 + 1.4) / 2.8));
              ctx.strokeStyle = `rgba(45, 226, 230, ${(depth * 0.17).toFixed(3)})`;
              ctx.lineWidth = width;
              ctx.beginPath();
              ctx.moveTo(pa.x, pa.y);
              ctx.lineTo(pb.x, pb.y);
              ctx.stroke();
            }
          };

          for (let band = 0; band < SPHERE_LATITUDE_BANDS; band++) {
            const lat = -0.82 + (1.64 * band) / (SPHERE_LATITUDE_BANDS - 1);
            const y = Math.sin(lat);
            const r = Math.sqrt(Math.max(0.05, 1 - y * y));
            const pts: Vec3[] = [];
            for (let s = 0; s <= SPHERE_SEGMENTS; s++) {
              const ang = (Math.PI * 2 * s) / SPHERE_SEGMENTS;
              pts.push({ x: r * Math.cos(ang), y, z: r * Math.sin(ang) });
            }
            drawPolyline(pts, 0.9);
          }

          for (let band = 0; band < SPHERE_LONGITUDE_BANDS; band++) {
            const lon = (Math.PI * 2 * band) / SPHERE_LONGITUDE_BANDS;
            const pts: Vec3[] = [];
            for (let s = 0; s <= SPHERE_SEGMENTS; s++) {
              const ang = (Math.PI * s) / SPHERE_SEGMENTS - Math.PI / 2;
              const r = Math.cos(ang);
              pts.push({ x: r * Math.cos(lon), y: Math.sin(ang), z: r * Math.sin(lon) });
            }
            drawPolyline(pts, 0.9);
          }

          // 2. Hover Guides (concentric 0.5 / 1.0 rings + X/Y/Z axes + bottom scale ruler)
          if (st.hovered) {
            ctx.strokeStyle = 'rgba(45, 226, 230, 0.14)';
            ctx.lineWidth = 1;
            for (const gr of [0.5, 1.0]) {
              ctx.beginPath();
              ctx.arc(cx, cy, radius * gr, 0, Math.PI * 2);
              ctx.stroke();
            }
            ctx.font = '10px "JetBrains Mono", monospace';
            ctx.fillStyle = 'rgba(45, 226, 230, 0.45)';
            ctx.strokeStyle = 'rgba(45, 226, 230, 0.28)';
            for (const [axis, label] of [
              [{ x: 1, y: 0, z: 0 }, 'X'],
              [{ x: 0, y: 1, z: 0 }, 'Y'],
              [{ x: 0, y: 0, z: 1 }, 'Z'],
            ] as [Vec3, string][]) {
              const rot = rotate3(axis, yaw, pitch);
              const ep = project3(w, h, cx, cy, radius, rot);
              if (!ep) continue;
              ctx.beginPath();
              ctx.moveTo(cx, cy);
              ctx.lineTo(ep.x, ep.y);
              ctx.stroke();
              ctx.fillText(label, ep.x + 4, ep.y - 2);
            }
            const rulerY = h - 14;
            ctx.strokeStyle = 'rgba(45, 226, 230, 0.18)';
            ctx.beginPath();
            ctx.moveTo(cx - radius, rulerY);
            ctx.lineTo(cx + radius, rulerY);
            ctx.stroke();
            for (const [frac, lbl] of [
              [0.5, '0.5'],
              [1.0, '1.0'],
            ] as [number, string][]) {
              const rx = cx + radius * frac;
              ctx.beginPath();
              ctx.moveTo(rx, rulerY - 3);
              ctx.lineTo(rx, rulerY + 3);
              ctx.stroke();
              ctx.fillText(lbl, rx - 8, rulerY - 6);
            }
          }

          // 3. Bioluminescent Origin Pulse
          ctx.fillStyle = '#2de2e6';
          ctx.beginPath();
          ctx.arc(cx, cy, 2.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = 'rgba(45, 226, 230, 0.28)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.arc(cx, cy, 6 + Math.sin(now * 0.004) * 1.4, 0, Math.PI * 2);
          ctx.stroke();

          // 4. Independent Generation Trajectories (Cyan -> Coral/Amber by surprisal & radius)
          const cyanRgb: [number, number, number] = [45, 226, 230];
          const hotRgb: [number, number, number] = [251, 146, 60];
          const thinkRgb: [number, number, number] = [56, 189, 248];
          let bestDist = 13.0;
          let foundHit: HoverHit | null = null;

          const pathCount = st.paths.length;
          for (let pi = 0; pi < pathCount; pi++) {
            const path = st.paths[pi];
            const recencyRank = Math.max(0, pathCount - (pi + 1));
            const ageSec = (now - path.createdAtMs) / 1000;
            const vib = pathVibrancy(recencyRank, ageSec);

            let prev: Vec3 = { x: 0, y: 0, z: 0 };
            for (let i = 0; i < path.trace.length; i++) {
              const pt = path.trace[i];
              const age = (i + 1) / Math.max(1, path.trace.length);
              const from = rotate3(prev, yaw, pitch);
              const to = rotate3(pt.position, yaw, pitch);
              prev = pt.position;
              const fp = project3(w, h, cx, cy, radius, from);
              const tp = project3(w, h, cx, cy, radius, to);
              if (!fp || !tp) continue;

              const normRad = Math.max(0, Math.min(1, pt.radius / 1.35));
              const heat = Math.max(normRad, Math.min(1, pt.novelty) * 0.55);
              const baseCol = pt.channel === 'thinking' ? thinkRgb : cyanRgb;
              const alpha = Math.max(0.05, Math.min(1, (0.32 + 0.68 * age) * vib));
              const depthBoost = Math.max(0.45, Math.min(1, (to.z + 1.5) / 3.0));

              ctx.strokeStyle = blendRgba(baseCol, hotRgb, heat, alpha * depthBoost);
              ctx.lineWidth = (1.1 + 1.75 * pt.emphasis) * (0.72 + 0.28 * vib);
              ctx.beginPath();
              ctx.moveTo(fp.x, fp.y);
              ctx.lineTo(tp.x, tp.y);
              ctx.stroke();

              // Bright head beacon on live tip
              if (i === path.trace.length - 1 && pi === pathCount - 1) {
                ctx.fillStyle = blendRgba(cyanRgb, hotRgb, heat, 0.95);
                ctx.beginPath();
                ctx.arc(tp.x, tp.y, 3.2, 0, Math.PI * 2);
                ctx.fill();
              }

              if (st.hovered) {
                const d = Math.hypot(st.pointerX - tp.x, st.pointerY - tp.y);
                if (d < bestDist) {
                  bestDist = d;
                  foundHit = {
                    screenX: tp.x,
                    screenY: tp.y,
                    point: pt,
                    index: i,
                    generationId: path.generationId,
                    source: path.source,
                    outcome: path.outcome,
                  };
                }
              }
            }
          }

          // Hover marker or Scrub Inspector marker
          if (foundHit) {
            ctx.fillStyle = '#fb923c';
            ctx.beginPath();
            ctx.arc(foundHit.screenX, foundHit.screenY, 3.4, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = 'rgba(251, 146, 60, 0.45)';
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.arc(foundHit.screenX, foundHit.screenY, 7.5, 0, Math.PI * 2);
            ctx.stroke();
          }

          if (st.inspectGenId) {
            const p = st.paths.find((x) => x.generationId === st.inspectGenId);
            const pt = p?.trace[Math.min(st.inspectIdx, (p?.trace.length ?? 1) - 1)];
            if (pt) {
              const rot = rotate3(pt.position, yaw, pitch);
              const sp = project3(w, h, cx, cy, radius, rot);
              if (sp) {
                ctx.fillStyle = '#f59e0b';
                ctx.beginPath();
                ctx.arc(sp.x, sp.y, 3.8, 0, Math.PI * 2);
                ctx.fill();
                ctx.strokeStyle = 'rgba(245, 158, 11, 0.6)';
                ctx.lineWidth = 1.4;
                ctx.beginPath();
                ctx.arc(sp.x, sp.y, 8.5, 0, Math.PI * 2);
                ctx.stroke();
              }
            }
          }

          setHoverHit((prevHit) => {
            if (!foundHit && !prevHit) return prevHit;
            if (
              foundHit &&
              prevHit &&
              foundHit.generationId === prevHit.generationId &&
              foundHit.index === prevHit.index
            ) {
              return prevHit;
            }
            return foundHit;
          });
        }
      }
      rafId = window.requestAnimationFrame(draw);
    };
    rafId = window.requestAnimationFrame(draw);
    return () => window.cancelAnimationFrame(rafId);
  }, [height]);

  const activeInspectPath = stateRef.current.paths.find((p) => p.generationId === inspectGenId);
  const inspectedPt = activeInspectPath?.trace[Math.min(inspectIdx, Math.max(0, activeInspectPath.trace.length - 1))];

  return (
    <div className="deck-panel rounded-xl overflow-hidden flex flex-col">
      {/* Header strip */}
      <div className="px-3.5 py-2.5 border-b border-cyan-400/15 flex items-center justify-between gap-2 flex-wrap">
        <div className="flex items-center gap-2">
          <Compass className="w-4 h-4 text-cyan-400" />
          <span className="text-xs font-semibold tracking-wider uppercase text-cyan-200">
            Surprisal &amp; Latent Sphere
          </span>
          <span
            className={`text-[10px] mono-num px-1.5 py-0.5 rounded border ${
              stats.realTap
                ? 'border-emerald-400/40 bg-emerald-500/15 text-emerald-300'
                : 'border-cyan-400/25 bg-cyan-500/10 text-cyan-300'
            }`}
          >
            {stats.realTap ? 'TAP-2304D LIVE' : 'PONDERER WALK'}
          </span>
        </div>

        <div className="flex items-center gap-1.5 text-[11px]">
          <button
            onClick={handleDemoPulse}
            title="Preview 3D trajectory pulse"
            className="px-2 py-1 rounded-md border border-cyan-400/25 bg-cyan-500/10 hover:bg-cyan-500/20 text-cyan-200 flex items-center gap-1 cursor-pointer transition"
          >
            <Play className="w-3 h-3" /> Demo
          </button>
          <button
            onClick={handleResetView}
            title="Reset camera (or double-click sphere)"
            className="p-1.5 rounded-md border border-slate-700/70 bg-slate-900/60 hover:border-cyan-400/40 text-slate-300 cursor-pointer transition"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={handleClear}
            title="Clear retained trajectories"
            className="p-1.5 rounded-md border border-slate-700/70 bg-slate-900/60 hover:border-rose-400/40 text-slate-300 hover:text-rose-300 cursor-pointer transition"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Interactive 3D Canvas */}
      <div
        ref={containerRef}
        className="relative w-full select-none"
        style={{ height }}
        onPointerDown={(e) => {
          const st = stateRef.current;
          st.dragging = true;
          st.lastMouseX = e.clientX;
          st.lastMouseY = e.clientY;
          st.rotVelX = 0;
          st.rotVelY = 0;
          st.autoResumeAt = performance.now() + 5000;
          e.currentTarget.setPointerCapture(e.pointerId);
        }}
        onPointerMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const st = stateRef.current;
          st.hovered = true;
          st.pointerX = e.clientX - rect.left;
          st.pointerY = e.clientY - rect.top;
          if (st.dragging) {
            const dx = e.clientX - st.lastMouseX;
            const dy = e.clientY - st.lastMouseY;
            st.lastMouseX = e.clientX;
            st.lastMouseY = e.clientY;
            st.yawOffset += dx * 0.011;
            st.pitchOffset = Math.max(-1.1, Math.min(1.1, st.pitchOffset + dy * 0.009));
            st.rotVelX = dx * 0.0014;
            st.rotVelY = dy * 0.0014;
            st.autoResumeAt = performance.now() + 5000;
          }
        }}
        onPointerUp={() => {
          stateRef.current.dragging = false;
        }}
        onPointerLeave={() => {
          stateRef.current.hovered = false;
          stateRef.current.dragging = false;
          setHoverHit(null);
        }}
        onDoubleClick={handleResetView}
        onWheel={(e) => {
          e.preventDefault();
          const factor = Math.max(0.78, Math.min(1.22, 1 - e.deltaY * 0.0012));
          stateRef.current.targetZoom = Math.max(0.55, Math.min(2.8, stateRef.current.targetZoom * factor));
        }}
      >
        <canvas ref={canvasRef} className="w-full h-full block cursor-grab active:cursor-grabbing" />

        {/* Live HUD corner overlay */}
        <div className="pointer-events-none absolute top-2.5 left-3 flex flex-col gap-1 text-[10px] mono-num text-slate-400">
          <div className="flex items-center gap-1.5">
            <span>
              PATHS <span className="text-cyan-300">{stats.paths}</span> · PTS{' '}
              <span className="text-cyan-300">{stats.points}</span>
            </span>
            {latestTap?.lens_active && (
              <span className="px-1.5 py-0.2 rounded border border-cyan-400/35 bg-cyan-500/15 text-cyan-200 text-[9px]">
                CAUSAL FISHER BASIS
              </span>
            )}
          </div>
          <div>
            NOVELTY <span className="text-amber-300">{stats.novelty.toFixed(3)}</span> · ΔH{' '}
            <span className="text-cyan-300">{stats.latentVel.toFixed(3)}</span>
            {latestTap?.lens_active && (
              <>
                {' '}· ΔKL <span className="text-amber-300">{(latestTap.fisher_surprisal ?? 0).toFixed(2)}</span>
                {' '}· D<span className="text-emerald-300">{latestTap.converge_depth ?? 3}</span>
              </>
            )}
          </div>
        </div>

        <div className="pointer-events-none absolute bottom-2 right-3 text-[10px] mono-num text-slate-500">
          drag orbit · scroll zoom · dbl-click reset
        </div>

        {/* Floating Token Hover Inspector */}
        {hoverHit && (
          <div
            className="pointer-events-none absolute z-20 px-2.5 py-2 rounded-lg border border-amber-400/40 bg-[#07101c]/95 shadow-xl text-[11px] mono-num leading-snug backdrop-blur"
            style={{
              left: Math.min(Math.max(8, hoverHit.screenX + 12), (containerRef.current?.clientWidth ?? 300) - 190),
              top: Math.max(8, hoverHit.screenY - 78),
            }}
          >
            <div className="text-amber-300 font-semibold">
              Token: {JSON.stringify(hoverHit.point.token)}
            </div>
            <div className="text-slate-400">
              #{hoverHit.index + 1} · {hoverHit.point.channel} · {hoverHit.source}
            </div>
            <div className="text-cyan-200 mt-0.5">
              novelty {hoverHit.point.novelty.toFixed(3)} · radius {hoverHit.point.radius.toFixed(3)}
            </div>
            <div className="text-slate-300">
              Δlatent {hoverHit.point.latentVelocity.toFixed(3)} · drift {hoverHit.point.loopDrift.toFixed(3)}
            </div>
          </div>
        )}
      </div>

      {/* Controls Footer (faithful to Ponderer's Retention / Orbit / Inspect controls!) */}
      <div className="px-3.5 py-2.5 border-t border-cyan-400/12 bg-[#060d18]/90 text-[11px] flex flex-col gap-2">
        <div className="flex items-center justify-between flex-wrap gap-2">
          <div className="flex items-center gap-1.5">
            <span className="text-slate-400">Retain:</span>
            <button
              onClick={() => setRetentionMode('until_human')}
              className={`px-2 py-0.5 rounded border cursor-pointer transition ${
                retentionMode === 'until_human'
                  ? 'border-cyan-400/50 bg-cyan-500/15 text-cyan-200'
                  : 'border-slate-700/70 text-slate-400 hover:text-slate-200'
              }`}
            >
              until I type
            </button>
            <button
              onClick={() => setRetentionMode('manual')}
              className={`px-2 py-0.5 rounded border cursor-pointer transition ${
                retentionMode === 'manual'
                  ? 'border-cyan-400/50 bg-cyan-500/15 text-cyan-200'
                  : 'border-slate-700/70 text-slate-400 hover:text-slate-200'
              }`}
            >
              manual
            </button>
          </div>

          <div className="flex items-center gap-2">
            {!compact && (
              <button
                onClick={() => setSteerMode((m) => (m === 'hybrid_tap' ? 'ponderer_walk' : 'hybrid_tap'))}
                className="px-2 py-0.5 rounded border border-slate-700/80 bg-slate-900/60 hover:border-cyan-400/40 text-slate-300 flex items-center gap-1 cursor-pointer"
                title="Switch between real --tap-socket 2304D latent direction vs pure Ponderer hashed walk"
              >
                <Sparkles className="w-3 h-3 text-cyan-400" />
                {steerMode === 'hybrid_tap' ? 'Hybrid Tap' : 'Lexical Walk'}
              </button>
            )}
            <label className="flex items-center gap-1.5 text-slate-300 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={orbitWhileGen}
                onChange={(e) => setOrbitWhileGen(e.target.checked)}
                className="accent-cyan-400"
              />
              Orbit
            </label>
            <button
              onClick={() => setInspectOpen((v) => !v)}
              className={`px-2 py-0.5 rounded border flex items-center gap-1 cursor-pointer ${
                inspectOpen
                  ? 'border-amber-400/50 bg-amber-500/15 text-amber-200'
                  : 'border-slate-700/80 text-slate-400 hover:text-slate-200'
              }`}
            >
              <Eye className="w-3 h-3" /> Inspect
            </button>
          </div>
        </div>

        {inspectOpen && (
          <div className="pt-2 border-t border-slate-800/80 flex flex-col gap-1.5">
            <div className="flex items-center gap-2">
              <select
                value={inspectGenId}
                onChange={(e) => {
                  setInspectGenId(e.target.value);
                  setInspectIdx(0);
                }}
                className="bg-slate-950 border border-slate-700 rounded px-2 py-1 text-[11px] mono-num text-slate-200 flex-1"
              >
                <option value="">Latest live tip</option>
                {stateRef.current.paths.map((p) => (
                  <option key={p.generationId} value={p.generationId}>
                    {p.generationId.slice(0, 10)} · {p.source} ({p.trace.length} pts)
                  </option>
                ))}
              </select>
              {inspectedPt && (
                <span className="mono-num text-amber-300 text-[11px] truncate max-w-[140px]">
                  {JSON.stringify(inspectedPt.token)}
                </span>
              )}
            </div>
            {activeInspectPath && activeInspectPath.trace.length > 1 && (
              <input
                type="range"
                min={0}
                max={activeInspectPath.trace.length - 1}
                value={Math.min(inspectIdx, activeInspectPath.trace.length - 1)}
                onChange={(e) => setInspectIdx(Number(e.target.value))}
                className="w-full accent-amber-400"
              />
            )}
          </div>
        )}
      </div>
    </div>
  );
};
