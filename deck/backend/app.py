"""Squidling Control Deck — FastAPI + WebSocket backend & static SPA server."""
from __future__ import annotations

import asyncio
import json
import math
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from gpu_telemetry import estimate_vram_gb, query_gpus
from overlay_store import list_overlays, list_skills
from process_manager import ProcessManager, build_presets
from tap_listener import TapListener

BACKEND_DIR = Path(__file__).resolve().parent
DECK_DIR = BACKEND_DIR.parent
REPO_DIR = DECK_DIR.parent
FRONTEND_DIST = DECK_DIR / "frontend" / "dist"

pm = ProcessManager(REPO_DIR)
tap_listener = TapListener("/tmp/squidling-taps.sock")

# Broadcast queue for live chat token metrics (feeds Ponderer-style 3D Surprisal Sphere!)
_token_subs: set[asyncio.Queue[dict[str, Any]]] = set()


def _broadcast_token_event(ev: dict[str, Any]) -> None:
    dead = []
    for q in _token_subs:
        try:
            if q.full():
                q.get_nowait()
            q.put_nowait(ev)
        except Exception:
            dead.append(q)
    for q in dead:
        _token_subs.discard(q)


class TokenNoveltyTracker:
    """Ported from Ponderer's TokenNoveltyTracker: computes lexical novelty & bigram surprisal per token."""

    _SPLIT_RE = re.compile(r"\s+|\w+|[^\w\s]")

    def __init__(self) -> None:
        self.total = 0
        self.counts: dict[str, int] = {}
        self.bigrams: dict[tuple[str, str], int] = {}
        self.prev: str | None = None

    def score_fragment(self, text: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for tok in self._SPLIT_RE.findall(text):
            if not tok:
                continue
            norm = tok.strip().lower()
            if not norm:
                continue
            self.total += 1
            c = self.counts.get(norm, 0)
            self.counts[norm] = c + 1
            unigram_nov = 1.0 / math.sqrt(1.0 + c)

            if self.prev is not None:
                bg = (self.prev, norm)
                bc = self.bigrams.get(bg, 0)
                self.bigrams[bg] = bc + 1
                bigram_nov = 1.0 / math.sqrt(1.0 + bc)
            else:
                bigram_nov = 0.85
            self.prev = norm

            # Punctuation/short function tokens have lower novelty than content/code symbols
            length_boost = min(0.25, max(0.0, (len(norm) - 3) * 0.035))
            novelty = max(0.08, min(1.35, 0.45 * unigram_nov + 0.55 * bigram_nov + length_boost))
            out.append({"text": tok, "novelty": round(novelty, 4)})
        return out


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await tap_listener.start()
    yield
    await pm.serve.stop()
    await pm.rsi.stop()
    await tap_listener.stop()


app = FastAPI(title="Squidling Control Deck", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    gpus, health = await asyncio.gather(query_gpus(), pm.check_serve_health())
    cmd, env = pm.build_serve_cmd(pm.serve_config)
    vram = estimate_vram_gb(pm.serve_config)
    return {
        "repo_dir": str(REPO_DIR),
        "gpus": gpus,
        "serve": {
            "managed_running": pm.serve.running,
            "pid": pm.serve.proc.pid if pm.serve.proc and pm.serve.running else None,
            "started_at": pm.serve.started_at,
            "exit_code": pm.serve.exit_code,
            "healthy": health["healthy"],
            "loaded": health["loaded"],
            "state": health["state"],
            "url": health["url"],
            "models": health["models"],
            "config": pm.serve_config,
            "vram_estimate": vram,
            "cli_preview": (" ".join(f"{k}={v}" for k, v in env.items() if v) + " " + " ".join(cmd)).strip(),
        },
        "rsi": {
            "running": pm.rsi.running,
            "pid": pm.rsi.proc.pid if pm.rsi.proc and pm.rsi.running else None,
            "started_at": pm.rsi.started_at,
            "exit_code": pm.rsi.exit_code,
            "config": pm.rsi_config,
            "metrics": pm.read_rsi_metrics(),
        },
        "tap": tap_listener.latest_frame,
    }


@app.get("/api/presets")
async def api_presets() -> list[dict[str, Any]]:
    return build_presets(REPO_DIR)


@app.post("/api/estimate-vram")
async def api_estimate_vram(cfg: dict[str, Any]) -> dict[str, Any]:
    cmd, env = pm.build_serve_cmd({**pm.serve_config, **cfg})
    return {
        "vram_estimate": estimate_vram_gb(cfg),
        "cli_preview": (" ".join(f"{k}={v}" for k, v in env.items() if v) + " " + " ".join(cmd)).strip(),
    }


@app.post("/api/serve/start")
async def api_serve_start(cfg: dict[str, Any]) -> dict[str, Any]:
    try:
        return await pm.start_serve(cfg)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/serve/stop")
async def api_serve_stop() -> dict[str, Any]:
    return await pm.stop_serve()


@app.post("/api/serve/load")
async def api_serve_load() -> dict[str, Any]:
    url = f"{pm.serve_url()}/v1/load"
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=5.0, read=300.0, write=10.0, pool=5.0)) as client:
            r = await client.post(url)
            if r.status_code != 200:
                raise HTTPException(status_code=r.status_code, detail=r.text)
            return r.json()
    except HTTPException:
        raise
    except httpx.ConnectError:
        raise HTTPException(status_code=503, detail="ingine-serve is offline.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/serve/unload")
async def api_serve_unload(body: dict[str, Any] | None = None) -> dict[str, Any]:
    url = f"{pm.serve_url()}/v1/unload"
    payload = {"force": bool(body.get("force", False))} if body else {}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=5.0)) as client:
            r = await client.post(url, json=payload)
            if r.status_code != 200:
                raise HTTPException(status_code=r.status_code, detail=r.text)
            return r.json()
    except HTTPException:
        raise
    except httpx.ConnectError:
        raise HTTPException(status_code=503, detail="ingine-serve is offline.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/serve/logs")
async def api_serve_logs() -> list[dict[str, Any]]:
    return list(pm.serve.logs)


@app.get("/api/overlays")
async def api_overlays() -> list[dict[str, Any]]:
    return list_overlays(REPO_DIR)


@app.get("/api/skills")
async def api_skills() -> list[dict[str, Any]]:
    return list_skills(REPO_DIR)


@app.post("/api/rsi/start")
async def api_rsi_start(cfg: dict[str, Any]) -> dict[str, Any]:
    try:
        return await pm.start_rsi(cfg)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/rsi/stop")
async def api_rsi_stop() -> dict[str, Any]:
    return await pm.stop_rsi()


@app.get("/api/rsi/logs")
async def api_rsi_logs() -> list[dict[str, Any]]:
    return list(pm.rsi.logs)


# ── Live Affect & Concept Neuron Steering Lab ──────────────────────────────────────────────────────

def _load_steering_profiles() -> list[dict[str, Any]]:
    sdir = REPO_DIR / "steering"
    if not sdir.exists():
        return []
    out: list[dict[str, Any]] = []
    for jp in sorted(sdir.glob("*.json")):
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
            sf = Path(data.get("safetensors_path", ""))
            if not sf.exists():
                sf = jp.with_suffix(".safetensors")
            if not sf.exists():
                continue
            data["safetensors_path"] = str(sf)
            data["rel_path"] = str(sf.relative_to(REPO_DIR)) if sf.is_relative_to(REPO_DIR) else str(sf)
            data["file_kb"] = round(sf.stat().st_size / 1024.0, 1)
            out.append(data)
        except Exception:
            continue
    return out


@app.get("/api/lens/info")
async def api_lens_info() -> dict[str, Any]:
    if not tap_listener.lens.loaded:
        tap_listener.lens.try_load()
    return {
        "loaded": tap_listener.lens.loaded,
        "meta": tap_listener.lens.meta if tap_listener.lens.loaded else None,
    }


@app.get("/api/steering/list")
async def api_steering_list() -> list[dict[str, Any]]:
    return _load_steering_profiles()


@app.get("/api/steering/active")
async def api_steering_active() -> dict[str, Any]:
    url = f"{pm.serve_url()}/v1/steering"
    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            r = await client.get(url)
            if r.status_code == 200:
                return r.json()
    except Exception:
        pass
    return {"active": False, "layers": [], "offline": True}


@app.post("/api/steering/apply")
async def api_steering_apply(body: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if body.get("clear"):
        payload["clear"] = True
    else:
        layers = []
        for lay in body.get("layers", []):
            p = str(lay.get("path", "")).strip()
            if not p:
                continue
            pp = Path(p)
            resolved = str(pp if pp.is_absolute() else (REPO_DIR / pp))
            layers.append({
                "path": resolved,
                "strength": float(lay.get("strength", 0.0)),
                "mode": str(lay.get("mode", "both")),
                "top_k": int(lay.get("top_k", 512)),
                "visit_min": int(lay.get("visit_min", 0)),
                "visit_max": int(lay.get("visit_max", 71)),
            })
        payload["layers"] = layers
    url = f"{pm.serve_url()}/v1/steering"
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.post(url, json=payload)
            if r.status_code != 200:
                raise HTTPException(status_code=r.status_code, detail=r.text)
            res = r.json()
            res["apply_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return res
    except HTTPException:
        raise
    except httpx.ConnectError:
        raise HTTPException(status_code=503, detail="ingine-serve is offline. Start it in Engine Deck to steer live.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/steering/probe")
async def api_steering_probe(body: dict[str, Any]) -> dict[str, Any]:
    """Runs an instant live -strength / neutral / +strength (+ optional sparse neurons) A/B comparison on ingine-serve."""
    prompt = str(body.get("prompt", "")).strip()
    path = str(body.get("path", "")).strip()
    strength = abs(float(body.get("strength", 1.0)))
    mode = str(body.get("mode", "both"))
    top_k = int(body.get("top_k", 512))
    max_tokens = max(24, min(256, int(body.get("max_tokens", 120))))
    if not prompt or not path:
        raise HTTPException(status_code=400, detail="prompt and path are required")
    pp = Path(path)
    resolved = str(pp if pp.is_absolute() else (REPO_DIR / pp))
    steer_url = f"{pm.serve_url()}/v1/steering"
    chat_url = f"{pm.serve_url()}/v1/chat/completions"

    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=5.0)) as client:
        # Save current active steering mix to restore after probe
        prev_cfg: dict[str, Any] = {"clear": True}
        try:
            r_prev = await client.get(steer_url)
            if r_prev.status_code == 200:
                pj = r_prev.json()
                prev_cfg = {"layers": pj.get("layers", [])} if pj.get("layers") else {"clear": True}
        except httpx.ConnectError:
            raise HTTPException(status_code=503, detail="ingine-serve is offline. Start the engine first.")

        results: dict[str, Any] = {}
        conds = [
            ("less", {"layers": [{"path": resolved, "strength": -strength, "mode": mode, "top_k": top_k}]}),
            ("neutral", {"clear": True}),
            ("more", {"layers": [{"path": resolved, "strength": strength, "mode": mode, "top_k": top_k}]}),
            ("neurons", {"layers": [{"path": resolved, "strength": strength, "mode": "neurons", "top_k": top_k}]}),
        ]
        try:
            for cname, spayload in conds:
                t0 = time.perf_counter()
                sr = await client.post(steer_url, json=spayload)
                if sr.status_code != 200:
                    raise HTTPException(status_code=sr.status_code, detail=sr.text)
                cr = await client.post(
                    chat_url,
                    json={
                        "model": "Inkling-2-Mini",
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                        "max_tokens": max_tokens,
                        "stream": False,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                if cr.status_code != 200:
                    raise HTTPException(status_code=cr.status_code, detail=cr.text)
                cj = cr.json()
                txt = (cj.get("choices") or [{}])[0].get("message", {}).get("content", "").strip()
                results[cname] = {"text": txt, "ms": round((time.perf_counter() - t0) * 1000.0, 1)}
        finally:
            try:
                await client.post(steer_url, json=prev_cfg)
            except Exception:
                pass
    return {"prompt": prompt, "strength": strength, "mode": mode, "top_k": top_k, "results": results}


@app.post("/api/steering/discover")
async def api_steering_discover(cfg: dict[str, Any]) -> dict[str, Any]:
    try:
        return await pm.start_affect_discovery(cfg)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/chat/stream")
async def api_chat_stream(request: Request):
    """Proxies SSE streaming chat completions to ingine-serve while emitting live Surprisal Sphere telemetry."""
    body = await request.json()
    body["stream"] = True
    body.setdefault("stream_options", {"include_usage": True})
    gen_id = uuid.uuid4().hex[:12]
    source = str(body.pop("_deck_source", "operator_chat"))
    url = f"{pm.serve_url()}/v1/chat/completions"

    async def event_gen():
        tracker = TokenNoveltyTracker()
        t0 = time.perf_counter()
        first_tok_t: float | None = None
        tok_count = 0
        _broadcast_token_event({"kind": "started", "generation_id": gen_id, "source": source, "ts": time.time()})
        outcome = "completed"
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(connect=5.0, read=None, write=30.0, pool=5.0)) as client:
                async with client.stream("POST", url, json=body) as resp:
                    if resp.status_code != 200:
                        err_text = (await resp.aread()).decode("utf-8", errors="replace")
                        outcome = "failed"
                        yield f"data: {json.dumps({'deck_error': f'HTTP {resp.status_code}: {err_text}'})}\n\n"
                        return
                    async for raw_line in resp.aiter_lines():
                        if not raw_line:
                            continue
                        if raw_line.startswith("data: "):
                            payload = raw_line[6:].strip()
                            if payload == "[DONE]":
                                dt_total = max(1e-4, time.perf_counter() - t0)
                                ttft_ms = round((first_tok_t - t0) * 1000.0, 1) if first_tok_t else 0.0
                                decode_s = max(1e-4, time.perf_counter() - (first_tok_t or t0))
                                tok_s = round(tok_count / decode_s, 1) if tok_count > 1 else 0.0
                                meta = {
                                    "deck_stats": {
                                        "generation_id": gen_id,
                                        "ttft_ms": ttft_ms,
                                        "total_s": round(dt_total, 2),
                                        "tokens": tok_count,
                                        "tok_s": tok_s,
                                        "spec_ratio": tap_listener.latest_frame.get("spec_ratio", 0.0),
                                    }
                                }
                                yield f"data: {json.dumps(meta)}\n\n"
                                yield "data: [DONE]\n\n"
                                continue
                            try:
                                obj = json.loads(payload)
                                choices = obj.get("choices") or []
                                if choices:
                                    delta = choices[0].get("delta") or {}
                                    piece = delta.get("reasoning_content") or delta.get("content") or ""
                                    channel = "thinking" if delta.get("reasoning_content") else "content"
                                    if piece:
                                        if first_tok_t is None:
                                            first_tok_t = time.perf_counter()
                                        tok_count += 1
                                        samples = tracker.score_fragment(piece)
                                        tap_f = tap_listener.latest_frame
                                        if samples:
                                            for sm in samples:
                                                sm["channel"] = channel
                                                if tap_f.get("connected") and tap_f.get("phase") == "decode":
                                                    sm["latent_dir"] = tap_f.get("latent_dir")
                                                    sm["latent_velocity"] = tap_f.get("latent_velocity")
                                                    sm["loop_drift"] = tap_f.get("loop_drift")
                                                    sm["fisher_surprisal"] = tap_f.get("fisher_surprisal", 0.0)
                                                    sm["converge_depth"] = tap_f.get("converge_depth", 3)
                                                    sm["spec_accepted"] = tap_f.get("spec_accepted", 0)
                                                    sm["spec_width"] = tap_f.get("spec_width", 0)
                                            _broadcast_token_event(
                                                {
                                                    "kind": "samples",
                                                    "generation_id": gen_id,
                                                    "source": source,
                                                    "samples": samples,
                                                }
                                            )
                            except Exception:
                                pass
                            yield f"{raw_line}\n\n"
        except httpx.ConnectError:
            outcome = "failed"
            yield f"data: {json.dumps({'deck_error': f'Cannot connect to ingine-serve at {pm.serve_url()}. Start the engine in the Engine Deck tab first.'})}\n\n"
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except Exception as e:
            outcome = "failed"
            yield f"data: {json.dumps({'deck_error': str(e)})}\n\n"
        finally:
            _broadcast_token_event(
                {"kind": "finished", "generation_id": gen_id, "source": source, "outcome": outcome, "ts": time.time()}
            )

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket) -> None:
    """Unified real-time stream: Tap Scope frames (~30 Hz), Surprisal Sphere token samples, and GPU stats (1.5s)."""
    await ws.accept()
    tap_q = tap_listener.subscribe()
    tok_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
    _token_subs.add(tok_q)

    async def send_gpu_loop() -> None:
        while True:
            gpus, health = await asyncio.gather(query_gpus(), pm.check_serve_health())
            await ws.send_json(
                {
                    "type": "status",
                    "gpus": gpus,
                    "serve_running": pm.serve.running,
                    "serve_healthy": health["healthy"],
                    "serve_loaded": health["loaded"],
                    "serve_state": health["state"],
                    "rsi_running": pm.rsi.running,
                    "rsi_metrics": pm.read_rsi_metrics() if pm.rsi.running else None,
                    "tap_packets": tap_listener.packets_total,
                }
            )
            await asyncio.sleep(1.5)

    async def send_tap_loop() -> None:
        while True:
            frame = await tap_q.get()
            await ws.send_json({"type": "tap", "frame": frame})

    async def send_tok_loop() -> None:
        while True:
            ev = await tok_q.get()
            await ws.send_json({"type": "token", "event": ev})

    tasks = [
        asyncio.create_task(send_gpu_loop()),
        asyncio.create_task(send_tap_loop()),
        asyncio.create_task(send_tok_loop()),
    ]
    try:
        while True:
            await ws.receive_text()
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        for t in tasks:
            t.cancel()
        tap_listener.unsubscribe(tap_q)
        _token_subs.discard(tok_q)


@app.websocket("/ws/logs/{target}")
async def ws_logs(ws: WebSocket, target: str) -> None:
    await ws.accept()
    mp = pm.serve if target == "serve" else pm.rsi
    # Replay recent buffer
    for ev in list(mp.logs)[-200:]:
        await ws.send_json(ev)
    q = mp.subscribe()
    try:
        while True:
            ev = await q.get()
            await ws.send_json(ev)
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        mp.unsubscribe(q)


# Serve built frontend SPA when available
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    async def spa_fallback(full_path: str):
        if full_path.startswith("api/") or full_path.startswith("ws/"):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
else:

    @app.get("/")
    async def dev_hint() -> JSONResponse:
        return JSONResponse(
            {
                "service": "Squidling Control Deck Backend",
                "hint": "Build frontend with `cd deck/frontend && npm install && npm run build` or run `./squidling-deck`.",
            }
        )
