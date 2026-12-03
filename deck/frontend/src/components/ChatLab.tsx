import React, { useEffect, useRef, useState } from 'react';
import {
  Brain,
  ChevronDown,
  ChevronRight,
  Copy,
  Check,
  ImagePlus,
  Send,
  Sparkles,
  Square,
  Trash2,
  X,
} from 'lucide-react';
import type { DeckStatus, TapFrame, TokenStreamEvent } from '../types';
import { SurprisalSphere } from './SurprisalSphere';

interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  reasoning?: string;
  imageDataUrl?: string;
  stats?: {
    ttft_ms: number;
    total_s: number;
    tokens: number;
    tok_s: number;
    spec_ratio: number;
  };
}

interface ChatLabProps {
  status: DeckStatus | null;
  latestTokenEvent: TokenStreamEvent | null;
  latestTap: TapFrame | null;
  onGoToEngine: () => void;
}

const QUICK_TESTS = [
  {
    label: 'Zero-Prompt vz',
    system: 'You are a concise Linux and homelab systems assistant. When asked for a shell command, reply with the exact command directly in a ```bash code block.',
    effort: 'none' as const,
    thinking: false,
    prompt: 'I just SSHed into a fresh machine and need cold-start orientation (hostname, hardware, GPUs, listening ports, recent files). What single command should I run?',
  },
  {
    label: 'Hard AIME Math',
    system: 'You are a precise competition mathematician. Think carefully, verify your arithmetic, and put only the final integer inside \\boxed{...}.',
    effort: 'low' as const,
    thinking: true,
    prompt: 'Find the smallest positive integer N that leaves remainder 4 when divided by 7, remainder 9 when divided by 11, and remainder 6 when divided by 13. Put only the final integer inside \\boxed{...}.',
  },
  {
    label: '3D Lenia Python',
    system: 'You are a principal Python engineer. Write clean, fast, bug-free Python inside a single ```python code block.',
    effort: 'none' as const,
    thinking: false,
    prompt: 'Write a Python function `make_3d_shell_kernel(radius: int, mu: float, sigma: float)` building a normalized (2*radius+1)^3 3D Lenia Gaussian shell kernel. Output only a ```python code block.',
  },
  {
    label: 'Zero-Slop Prose',
    system: 'You are a sharp human essayist and fiction writer. Write vivid, concrete, unsentimental prose with natural rhythm and zero clichés.',
    effort: 'none' as const,
    thinking: false,
    prompt: 'Write a 120-word scene about stepping into a quiet home server closet at 2 AM to debug a failing drive. Plain flowing prose, concrete sensory details, varied sentence lengths, no lists or headings.',
  },
];

// Lightweight code-block-aware message renderer
const RichText: React.FC<{ text: string }> = ({ text }) => {
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);
  const parts = text.split(/(```[\s\S]*?```)/g);
  return (
    <div className="space-y-2.5 text-[13.5px] leading-relaxed text-slate-100 whitespace-pre-wrap break-words">
      {parts.map((part, idx) => {
        if (part.startsWith('```') && part.endsWith('```')) {
          const inner = part.slice(3, -3);
          const nl = inner.indexOf('\n');
          const lang = nl >= 0 ? inner.slice(0, nl).trim() : '';
          const code = nl >= 0 ? inner.slice(nl + 1) : inner;
          return (
            <div
              key={idx}
              className="rounded-lg border border-cyan-400/20 bg-[#040911] overflow-hidden my-1.5"
            >
              <div className="px-3 py-1 bg-[#0a1424] border-b border-slate-800/80 flex items-center justify-between text-[10px] mono-num text-slate-400">
                <span>{lang || 'code'}</span>
                <button
                  onClick={() => {
                    navigator.clipboard.writeText(code);
                    setCopiedIdx(idx);
                    setTimeout(() => setCopiedIdx(null), 1500);
                  }}
                  className="flex items-center gap-1 hover:text-cyan-300 cursor-pointer"
                >
                  {copiedIdx === idx ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                  {copiedIdx === idx ? 'Copied' : 'Copy'}
                </button>
              </div>
              <pre className="p-3 overflow-x-auto text-[12px] mono-num text-cyan-100/95 leading-snug">
                <code>{code}</code>
              </pre>
            </div>
          );
        }
        return part ? <span key={idx}>{part}</span> : null;
      })}
    </div>
  );
};

export const ChatLab: React.FC<ChatLabProps> = ({
  status,
  latestTokenEvent,
  latestTap,
  onGoToEngine,
}) => {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [systemPrompt, setSystemPrompt] = useState('');
  const [effort, setEffort] = useState<'none' | 'minimal' | 'low' | 'medium' | 'high'>('low');
  const [enableThinking, setEnableThinking] = useState(true);
  const [temperature, setTemperature] = useState(0.6);
  const [maxTokens, setMaxTokens] = useState(1024);
  const [imageDataUrl, setImageDataUrl] = useState<string | null>(null);
  const [streaming, setStreaming] = useState(false);
  const [loadingModel, setLoadingModel] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showSphere, setShowSphere] = useState(true);
  const [humanNonce, setHumanNonce] = useState(0);
  const [openReasoning, setOpenReasoning] = useState<Record<string, boolean>>({});

  const abortRef = useRef<AbortController | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' });
  }, [messages]);

  const sendMessage = async (
    overridePrompt?: string,
    overrideOpts?: { system?: string; effort?: typeof effort; thinking?: boolean }
  ) => {
    const text = (overridePrompt ?? input).trim();
    if (!text || streaming) return;
    setError(null);
    setHumanNonce((n) => n + 1);

    const sys = overrideOpts?.system ?? systemPrompt;
    const eff = overrideOpts?.effort ?? effort;
    const thk = overrideOpts?.thinking ?? enableThinking;

    const userMsg: ChatMessage = {
      id: `u_${Date.now()}`,
      role: 'user',
      content: text,
      imageDataUrl: imageDataUrl ?? undefined,
    };
    const asstId = `a_${Date.now() + 1}`;
    const asstMsg: ChatMessage = { id: asstId, role: 'assistant', content: '', reasoning: '' };

    const nextHistory = [...messages, userMsg];
    setMessages([...nextHistory, asstMsg]);
    if (!overridePrompt) setInput('');
    const attachedImg = imageDataUrl;
    setImageDataUrl(null);
    setStreaming(true);

    const apiMessages: any[] = [];
    if (sys.trim()) {
      apiMessages.push({ role: 'system', content: sys.trim() });
    }
    for (const m of nextHistory) {
      if (m.role === 'user' && m.imageDataUrl) {
        apiMessages.push({
          role: 'user',
          content: [
            { type: 'image_url', image_url: { url: m.imageDataUrl } },
            { type: 'text', text: m.content },
          ],
        });
      } else {
        apiMessages.push({ role: m.role, content: m.content });
      }
    }

    const ctrl = new AbortController();
    abortRef.current = ctrl;

    try {
      const resp = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: ctrl.signal,
        body: JSON.stringify({
          model: status?.serve.models?.[0] || 'inkling-2-mini',
          messages: apiMessages,
          temperature,
          max_tokens: maxTokens,
          enable_thinking: thk,
          reasoning_effort: thk ? eff : 'none',
          _deck_source: 'operator_chat',
        }),
      });
      if (!resp.ok || !resp.body) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() ?? '';
        for (const raw of lines) {
          const line = raw.trim();
          if (!line.startsWith('data: ')) continue;
          const payload = line.slice(6).trim();
          if (payload === '[DONE]') continue;
          try {
            const obj = JSON.parse(payload);
            if (obj.deck_error) {
              setError(obj.deck_error);
              continue;
            }
            if (obj.deck_stats) {
              setMessages((prev) =>
                prev.map((m) => (m.id === asstId ? { ...m, stats: obj.deck_stats } : m))
              );
              continue;
            }
            const delta = obj.choices?.[0]?.delta;
            if (!delta) continue;
            const rDelta = delta.reasoning_content || '';
            const cDelta = delta.content || '';
            if (rDelta || cDelta) {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === asstId
                    ? {
                        ...m,
                        reasoning: (m.reasoning || '') + rDelta,
                        content: m.content + cDelta,
                      }
                    : m
                )
              );
            }
          } catch {
            // ignore partial SSE chunks
          }
        }
      }
    } catch (e: any) {
      if (e?.name !== 'AbortError') {
        setError(e?.message || String(e));
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
      if (attachedImg) setImageDataUrl(null);
    }
  };

  const healthy = status?.serve.healthy ?? false;
  const loaded = status?.serve.loaded ?? healthy;
  const serveState = status?.serve.state ?? (healthy ? (loaded ? 'loaded' : 'unloaded') : 'offline');

  const handleLoadModel = async () => {
    setLoadingModel(true);
    setError(null);
    try {
      const r = await fetch('/api/serve/load', { method: 'POST' });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || 'Failed to load model');
    } catch (e: any) {
      setError(e?.message || String(e));
    } finally {
      setLoadingModel(false);
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 h-[calc(100vh-88px)] min-h-[600px]">
      {/* Left/Main Chat Column */}
      <div
        className={`${
          showSphere ? 'lg:col-span-8' : 'lg:col-span-12'
        } deck-panel rounded-xl flex flex-col overflow-hidden`}
      >
        {/* Chat Controls Header */}
        <div className="px-4 py-2.5 border-b border-cyan-400/15 flex items-center justify-between flex-wrap gap-2 bg-[#070f1c]/80">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-xs font-semibold uppercase tracking-wider text-cyan-200">
              Chat &amp; Thinking Lab
            </span>
            <div className="flex items-center gap-1 bg-slate-950/90 border border-slate-800 rounded-md p-0.5 text-[11px] mono-num">
              {(['none', 'minimal', 'low', 'medium', 'high'] as const).map((eff) => (
                <button
                  key={eff}
                  onClick={() => {
                    setEffort(eff);
                    setEnableThinking(eff !== 'none');
                  }}
                  className={`px-2 py-0.5 rounded cursor-pointer transition ${
                    (enableThinking ? effort : 'none') === eff
                      ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-400/40'
                      : 'text-slate-400 hover:text-slate-200 border border-transparent'
                  }`}
                >
                  {eff}
                </button>
              ))}
            </div>
            <label className="text-[11px] mono-num text-slate-400 flex items-center gap-1.5">
              T={temperature.toFixed(1)}
              <input
                type="range"
                min={0}
                max={1.2}
                step={0.1}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="w-16 accent-cyan-400"
              />
            </label>
            <label className="text-[11px] mono-num text-slate-400 flex items-center gap-1">
              max
              <input
                type="number"
                min={64}
                max={16384}
                step={128}
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
                className="w-16 bg-slate-950 border border-slate-800 rounded px-1.5 py-0.5 text-slate-200"
              />
            </label>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              onClick={() => setShowSphere((v) => !v)}
              className={`px-2.5 py-1 rounded-md border text-[11px] cursor-pointer transition ${
                showSphere
                  ? 'border-cyan-400/40 bg-cyan-500/15 text-cyan-200'
                  : 'border-slate-700 text-slate-400 hover:text-slate-200'
              }`}
            >
              {showSphere ? 'Hide Sphere' : 'Show Sphere'}
            </button>
            <button
              onClick={() => setMessages([])}
              className="p-1.5 rounded-md border border-slate-800 text-slate-400 hover:text-rose-300 hover:border-rose-400/40 cursor-pointer"
              title="Clear conversation"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Optional System Prompt Bar */}
        <div className="px-4 py-1.5 border-b border-slate-800/70 bg-[#050b13]/70 flex items-center gap-2">
          <span className="text-[10px] mono-num uppercase text-slate-500 shrink-0">SYS</span>
          <input
            type="text"
            value={systemPrompt}
            onChange={(e) => setSystemPrompt(e.target.value)}
            placeholder="Optional system prompt (leave empty to test zero-prompt internalized skills like `vz`!)"
            className="w-full bg-transparent text-xs text-slate-300 placeholder:text-slate-600 focus:outline-none"
          />
        </div>

        {/* Engine Offline / Unloaded Banner */}
        {!healthy && (
          <div className="mx-4 mt-3 px-3.5 py-2.5 rounded-lg border border-amber-400/35 bg-amber-500/10 flex items-center justify-between gap-3 text-xs">
            <span className="text-amber-200">
              `ingine-serve` is not reachable at <code className="mono-num">{status?.serve.url}</code> yet. Boot it from the Engine Deck tab to start chatting!
            </span>
            <button
              onClick={onGoToEngine}
              className="px-2.5 py-1 rounded-md bg-amber-500/20 border border-amber-400/50 text-amber-100 hover:bg-amber-500/30 shrink-0 cursor-pointer"
            >
              Open Engine Deck
            </button>
          </div>
        )}
        {healthy && !loaded && (
          <div className="mx-4 mt-3 px-3.5 py-2.5 rounded-lg border border-sky-400/35 bg-sky-500/10 flex items-center justify-between gap-3 text-xs">
            <span className="text-sky-200">
              {serveState === 'loading' || loadingModel
                ? 'Loading model weights onto GPU...'
                : 'Server is running unloaded (0 B GPU VRAM). Load the model on demand to start generating.'}
            </span>
            <button
              onClick={handleLoadModel}
              disabled={loadingModel || serveState === 'loading'}
              className="px-2.5 py-1 rounded-md bg-emerald-500/20 border border-emerald-400/50 text-emerald-100 hover:bg-emerald-500/30 disabled:opacity-50 shrink-0 cursor-pointer"
            >
              {loadingModel || serveState === 'loading' ? 'Loading...' : 'Load Model'}
            </button>
          </div>
        )}

        {/* Messages Stream */}
        <div ref={scrollRef} className="flex-1 overflow-y-auto px-4 py-4 space-y-4">
          {messages.length === 0 && (
            <div className="h-full flex flex-col items-center justify-center text-center max-w-xl mx-auto gap-4">
              <div className="w-12 h-12 rounded-2xl border border-cyan-400/30 bg-cyan-500/10 flex items-center justify-center">
                <Sparkles className="w-6 h-6 text-cyan-300" />
              </div>
              <div>
                <h2 className="text-base font-semibold text-white">Squidling Interactive Lab</h2>
                <p className="text-xs text-slate-400 mt-1">
                  Test your evolved 4-pillar overlay live — watch every token steer the 3D Surprisal &amp; Latent Sphere via <code className="text-cyan-300">--tap-socket</code>.
                </p>
              </div>
              <div className="grid grid-cols-2 gap-2 w-full">
                {QUICK_TESTS.map((qt) => (
                  <button
                    key={qt.label}
                    onClick={() => {
                      setSystemPrompt(qt.system);
                      setEffort(qt.effort);
                      setEnableThinking(qt.thinking);
                      sendMessage(qt.prompt, {
                        system: qt.system,
                        effort: qt.effort,
                        thinking: qt.thinking,
                      });
                    }}
                    className="deck-card hover:border-cyan-400/45 rounded-lg p-3 text-left transition cursor-pointer group"
                  >
                    <div className="text-xs font-semibold text-cyan-200 group-hover:text-cyan-100">
                      {qt.label}
                    </div>
                    <div className="text-[11px] text-slate-400 line-clamp-2 mt-0.5">{qt.prompt}</div>
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((m) => (
            <div
              key={m.id}
              className={`flex flex-col ${m.role === 'user' ? 'items-end' : 'items-start'}`}
            >
              <div
                className={`max-w-[88%] rounded-xl px-4 py-3 ${
                  m.role === 'user'
                    ? 'bg-cyan-500/14 border border-cyan-400/30 text-slate-100'
                    : 'deck-card text-slate-100 w-full'
                }`}
              >
                {m.imageDataUrl && (
                  <img
                    src={m.imageDataUrl}
                    alt="attached"
                    className="max-h-48 rounded-lg mb-2 border border-slate-700"
                  />
                )}
                {m.role === 'assistant' && m.reasoning && (
                  <div className="mb-2.5 rounded-lg border border-sky-400/20 bg-sky-950/25 overflow-hidden">
                    <button
                      onClick={() =>
                        setOpenReasoning((prev) => ({ ...prev, [m.id]: !(prev[m.id] ?? true) }))
                      }
                      className="w-full px-3 py-1.5 flex items-center justify-between text-[11px] mono-num text-sky-300 hover:bg-sky-500/10 cursor-pointer"
                    >
                      <span className="flex items-center gap-1.5">
                        <Brain className="w-3.5 h-3.5" />
                        Thinking Trace ({m.reasoning.length} chars)
                      </span>
                      {(openReasoning[m.id] ?? true) ? (
                        <ChevronDown className="w-3.5 h-3.5" />
                      ) : (
                        <ChevronRight className="w-3.5 h-3.5" />
                      )}
                    </button>
                    {(openReasoning[m.id] ?? true) && (
                      <div className="px-3 py-2 border-t border-sky-400/15 text-[12px] mono-num text-sky-100/80 whitespace-pre-wrap max-h-64 overflow-y-auto">
                        {m.reasoning}
                      </div>
                    )}
                  </div>
                )}

                {m.content ? (
                  <RichText text={m.content} />
                ) : m.role === 'assistant' && streaming ? (
                  <span className="text-xs mono-num text-cyan-400 animate-pulse">generating...</span>
                ) : null}

                {m.stats && (
                  <div className="mt-2.5 pt-2 border-t border-slate-800/80 flex items-center gap-3 text-[10px] mono-num text-slate-400">
                    <span>
                      TTFT <span className="text-cyan-300">{m.stats.ttft_ms}ms</span>
                    </span>
                    <span>
                      SPEED <span className="text-emerald-300">{m.stats.tok_s} tok/s</span>
                    </span>
                    <span>
                      TOKENS <span className="text-slate-200">{m.stats.tokens}</span>
                    </span>
                    {m.stats.spec_ratio > 0 && (
                      <span>
                        SPEC <span className="text-amber-300">{m.stats.spec_ratio.toFixed(2)} tok/v</span>
                      </span>
                    )}
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>

        {error && (
          <div className="mx-4 mb-2 px-3 py-2 rounded-lg border border-rose-500/40 bg-rose-500/10 text-xs text-rose-200 flex items-center justify-between">
            <span>{error}</span>
            <button onClick={() => setError(null)} className="cursor-pointer">
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        {/* Composer */}
        <div className="p-3 border-t border-cyan-400/15 bg-[#060d18]/90">
          {imageDataUrl && (
            <div className="mb-2 inline-flex items-center gap-2 px-2 py-1 rounded border border-cyan-400/30 bg-cyan-500/10 text-xs">
              <img src={imageDataUrl} alt="preview" className="h-8 w-8 rounded object-cover" />
              <span className="text-cyan-200">Vision image attached</span>
              <button onClick={() => setImageDataUrl(null)} className="text-slate-400 hover:text-white cursor-pointer">
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}
          <div className="flex items-end gap-2">
            <input
              ref={fileRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (!file) return;
                const reader = new FileReader();
                reader.onload = () => setImageDataUrl(String(reader.result || ''));
                reader.readAsDataURL(file);
                e.target.value = '';
              }}
            />
            <button
              onClick={() => fileRef.current?.click()}
              title="Attach image for vision tower"
              className="p-2.5 rounded-lg border border-slate-700/80 bg-slate-900/70 hover:border-cyan-400/40 text-slate-300 hover:text-cyan-200 cursor-pointer"
            >
              <ImagePlus className="w-4 h-4" />
            </button>
            <textarea
              rows={2}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  sendMessage();
                }
              }}
              placeholder="Ask Squidling anything (Enter to send, Shift+Enter for newline)..."
              className="flex-1 resize-none rounded-lg border border-slate-700/80 bg-[#050b13] px-3 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-cyan-400/50"
            />
            {streaming ? (
              <button
                onClick={() => abortRef.current?.abort()}
                className="px-4 py-2.5 rounded-lg bg-rose-500/20 border border-rose-400/50 text-rose-200 hover:bg-rose-500/30 text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
              >
                <Square className="w-3.5 h-3.5" /> Stop
              </button>
            ) : (
              <button
                onClick={() => sendMessage()}
                disabled={!input.trim()}
                className="px-4 py-2.5 rounded-lg bg-cyan-500/20 border border-cyan-400/50 text-cyan-100 hover:bg-cyan-500/30 disabled:opacity-40 text-xs font-semibold flex items-center gap-1.5 cursor-pointer transition"
              >
                <Send className="w-3.5 h-3.5" /> Send
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Docked Live Ponderer-Style 3D Surprisal & Latent Sphere */}
      {showSphere && (
        <div className="lg:col-span-4 flex flex-col gap-3 overflow-y-auto pr-0.5">
          <SurprisalSphere
            latestTokenEvent={latestTokenEvent}
            latestTap={latestTap}
            humanInteractionNonce={humanNonce}
            height={315}
            compact
          />
          {/* Live Tap Mini Readout */}
          <div className="deck-panel rounded-xl p-3.5 text-xs flex flex-col gap-2">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-300">
                Active Model Config
              </span>
              <span className="mono-num text-[10px] text-cyan-300">
                {status?.serve.config.loop_passes ?? 3}-PASS · {status?.serve.config.kv_mode?.toUpperCase()}
              </span>
            </div>
            <div className="text-[11px] mono-num text-slate-400 truncate">
              Overlay:{' '}
              <span className="text-emerald-300">
                {status?.serve.config.es_weights
                  ? status.serve.config.es_weights.split('/').slice(-2).join('/')
                  : 'None (Base Inkling-2-Mini)'}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-2 pt-1 text-center mono-num">
              <div className="deck-card rounded-md p-2">
                <div className="text-[10px] text-slate-500">LOOP DRIFT</div>
                <div className="text-xs text-cyan-300 font-semibold">
                  {(latestTap?.loop_drift ?? 0).toFixed(3)}
                </div>
              </div>
              <div className="deck-card rounded-md p-2">
                <div className="text-[10px] text-slate-500">SPEC AVG</div>
                <div className="text-xs text-amber-300 font-semibold">
                  {(latestTap?.spec_ratio ?? 0).toFixed(2)}×
                </div>
              </div>
              <div className="deck-card rounded-md p-2">
                <div className="text-[10px] text-slate-500">DECODE</div>
                <div className="text-xs text-emerald-300 font-semibold">
                  {(latestTap?.tok_s ?? 0).toFixed(0)} t/s
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
