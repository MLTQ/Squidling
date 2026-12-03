"""AF_UNIX SOCK_DGRAM listener for `ingine-serve --tap-socket` live 4-depth residual taps.

Decodes TapHeaderV1 (40 bytes, magic 0x50415449 "ITAP") + bf16 [4, 2304] activations into:
  - Per-depth RMS norms (Depth 0..3)
  - Cross-depth cosine convergence (cos(d0,d1), cos(d1,d2), cos(d2,d3))
  - Live 4-depth KL-optimal Loop Lens token predictions + convergence depth (when lenses/inkling2-lens.npz is present)
  - Causal Fisher 3D basis projection (top-3 causal filters) + exact Fisher KL surprisal (nats)
  - Top-32 causal Fisher component activations + per-component readability nu
  - Live DSpark speculative acceptance rate & decode tok/s
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import socket
import struct
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_LENS_NPZ = REPO_DIR / "lenses" / "inkling2-lens.npz"
DEFAULT_LENS_JSON = REPO_DIR / "lenses" / "inkling2-lens.json"
DEPTH_LABELS = ["D0 · L5", "D1 · L11·p1", "D2 · L17·p2", "D3 · Out"]

TAP_MAGIC = 0x50415449  # "ITAP"
HEADER_FMT = "<IHHHHHiiHHHQ"  # 4 + 2*5 + 4*2 + 2*3 + 8 = 40 bytes? Wait: check exact TapHeaderV1!
# TapHeaderV1:
# uint32 magic (4)
# uint16 version (2), phase (2), num_taps (2), hidden_dim (2) -> 4*2 = 8 (offset 12)
# uint32 seq (4) (offset 16)
# int32 token_id (4), pos (4) (offset 24)
# uint16 spec_accepted (2), spec_width (2), reserved (2) -> 3*2 = 6 (offset 30)
# padding? Wait: uint64 timestamp_us is 8-byte aligned -> 2 bytes padding at 30..32 -> total 40 bytes!
HEADER_STRUCT = struct.Struct("<IHHHHIiiHHH2xQ")
assert HEADER_STRUCT.size == 40

PHASE_NAMES = {0: "prefill", 1: "decode", 2: "idle"}


def _build_projection_basis(hidden_dim: int = 2304) -> np.ndarray:
    """Deterministic orthonormal 3 x H projection matrix for real-time 3D latent trajectories."""
    rng = np.random.default_rng(20261127)
    raw = rng.standard_normal((3, hidden_dim)).astype(np.float32)
    q, _ = np.linalg.qr(raw.T)
    return q[:, :3].T.copy()  # [3, H]


def _bf16_bytes_to_f32(buf: memoryview) -> np.ndarray:
    u16 = np.frombuffer(buf, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


class LensRuntime:
    """Pure-NumPy real-time 4-depth KL Loop Lens + Causal Fisher evaluator (~2 ms CPU / frame)."""

    def __init__(self, npz_path: Path = DEFAULT_LENS_NPZ, json_path: Path = DEFAULT_LENS_JSON) -> None:
        self.npz_path = npz_path
        self.json_path = json_path
        self.loaded = False
        self.hidden_dim = 2304
        self.softcap = 30.0
        self.J: np.ndarray | None = None          # [3, H, H] fp32
        self.b: np.ndarray | None = None          # [3, H] fp32
        self.mu3: np.ndarray | None = None        # [H] fp32
        self.filt32: np.ndarray | None = None     # [32, H] fp32
        self.lam32: np.ndarray | None = None      # [32] fp32
        self.sqrt_lam32: np.ndarray | None = None # [32] fp32
        self.nu: np.ndarray | None = None         # [4, 32] fp32
        self.spectrum_nu: list[float] = []
        self.fisher_u: np.ndarray | None = None   # [64, H] fp32
        self.top_ids: np.ndarray | None = None    # [V_top] int32
        self.W_top: np.ndarray | None = None      # [H, V_scan] fp32
        self.Q3: np.ndarray | None = None         # [3, H] orthonormal causal basis for shared 3D word space
        self.cloud_scale: float = 1.0
        self.top_tokens: list[str] = []
        self.meta: dict[str, Any] = {}
        self.try_load()

    def try_load(self) -> bool:
        if not self.npz_path.exists() or not self.json_path.exists():
            return False
        try:
            z = np.load(self.npz_path)
            meta_full = json.loads(self.json_path.read_text(encoding="utf-8"))
            self.J = np.ascontiguousarray(z["J"], dtype=np.float32)
            self.b = np.ascontiguousarray(z["b"], dtype=np.float32)
            self.mu3 = np.ascontiguousarray(z["mu3"], dtype=np.float32)
            self.filt32 = np.ascontiguousarray(z["filt32"], dtype=np.float32)
            self.lam32 = np.ascontiguousarray(z["lam32"], dtype=np.float32)
            self.sqrt_lam32 = np.sqrt(np.maximum(self.lam32, 0.0)).astype(np.float32)
            self.nu = np.ascontiguousarray(z["nu"], dtype=np.float32)
            # Mean readability across the 3 early/loop depths (D0, D1, D2) for bar coloring
            self.spectrum_nu = [round(float(v), 3) for v in np.mean(self.nu[:3], axis=0)]
            self.fisher_u = np.ascontiguousarray(z["fisher_u"], dtype=np.float32)
            v_scan = min(4096, int(z["top_ids"].shape[0]))
            self.top_ids = np.ascontiguousarray(z["top_ids"][:v_scan], dtype=np.int32)
            self.W_top = np.ascontiguousarray(z["W_top"][:v_scan].T, dtype=np.float32)  # [H, V_scan]
            self.softcap = float(z["softcap"][0]) if "softcap" in z else 30.0
            self.hidden_dim = int(self.mu3.shape[0])
            self.top_tokens = list(meta_full.get("top_tokens", []))[:v_scan]
            self.meta = {k: v for k, v in meta_full.items() if k != "top_tokens"}

            # Build orthonormal 3 x H semantic basis (QR on top-3 causal Fisher filters) + ~135 word anchors
            q3, _ = np.linalg.qr(self.filt32[:3].T)
            self.Q3 = np.ascontiguousarray(q3[:, :3].T, dtype=np.float32)  # [3, H]
            w_cal = self.W_top[:, :min(512, v_scan)]  # [H, n_cal]
            w_norms = np.maximum(np.linalg.norm(w_cal, axis=0), 1e-8)
            p_cal = self.Q3 @ (w_cal / w_norms[None, :])
            mean_r = float(np.mean(np.linalg.norm(p_cal, axis=0)))
            self.cloud_scale = float(0.58 / max(mean_r, 1e-4))
            self.meta["word_anchors"] = self._build_word_anchors()
            self.loaded = True
            return True
        except Exception:
            self.loaded = False
            return False

    def _project_unit_q3(self, vec: np.ndarray) -> list[float]:
        assert self.Q3 is not None
        n = float(np.linalg.norm(vec)) + 1e-8
        p = (self.Q3 @ (vec / n)) * self.cloud_scale
        r = float(np.linalg.norm(p))
        if r > 0.94:
            p = p * (0.94 / r)
        return [round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)]

    def _build_word_anchors(self) -> list[dict[str, Any]]:
        assert self.W_top is not None and self.top_ids is not None
        v_lim = min(2400, self.W_top.shape[1])
        step = max(1, v_lim // 420)
        anchors: list[dict[str, Any]] = []
        seen: set[str] = set()
        for v in range(0, v_lim, step):
            if len(anchors) >= 135:
                break
            if v >= len(self.top_tokens):
                break
            s = self.top_tokens[v].strip()
            if len(s) < 2 or len(s) > 12 or s in seen:
                continue
            if not all(33 <= ord(ch) < 127 for ch in s):
                continue
            seen.add(s)
            has_alpha = any(ch.isalpha() for ch in s)
            has_digit = any(ch.isdigit() for ch in s)
            grp = 3 if has_digit else (0 if not has_alpha else (2 if s[0].isupper() else 1))
            xyz = self._project_unit_q3(self.W_top[:, v])
            anchors.append({"id": int(self.top_ids[v]), "tok": s, "x": xyz[0], "y": xyz[1], "z": xyz[2], "group": grp})
        return anchors

    def project_causal_3d(self, d3: np.ndarray) -> list[float]:
        assert self.filt32 is not None and self.mu3 is not None
        x = d3 - self.mu3
        proj = self.filt32[:3] @ x
        n = float(np.linalg.norm(proj))
        if n > 1e-6:
            proj = proj / n
        else:
            proj = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        return [round(float(proj[0]), 4), round(float(proj[1]), 4), round(float(proj[2]), 4)]

    def fisher_kl_step(self, d3: np.ndarray, prev_d3: np.ndarray | None) -> float:
        if prev_d3 is None or self.fisher_u is None:
            return 0.0
        u = self.fisher_u @ (d3 - prev_d3)
        return round(float(0.5 * np.dot(u, u)), 4)

    def causal_spectrum(self, d3: np.ndarray) -> list[float]:
        assert self.filt32 is not None and self.mu3 is not None and self.sqrt_lam32 is not None
        c = np.abs(self.filt32 @ (d3 - self.mu3)) * self.sqrt_lam32
        peak = max(float(np.max(c)), 0.15)
        return [round(float(min(1.0, v / peak)), 3) for v in c]

    def decode_4_depths(self, arr: np.ndarray) -> tuple[list[dict[str, Any]], int, list[list[float]], list[float], list[dict[str, Any]], list[float]]:
        assert (
            self.J is not None
            and self.b is not None
            and self.W_top is not None
            and self.top_ids is not None
            and self.filt32 is not None
            and self.mu3 is not None
        )
        # Map D0, D1, D2 -> predicted D3 space via KL-optimal affine lenses; D3 is exact final norm
        H4 = np.empty((4, self.hidden_dim), dtype=np.float32)
        for d in range(3):
            H4[d] = self.J[d] @ arr[d] + self.b[d]
        H4[3] = arr[3]

        raw = H4 @ self.W_top  # [4, V_scan]
        sc = self.softcap
        logits = sc * np.tanh(raw / sc)
        # Stable softmax over compact top-V head
        logits -= np.max(logits, axis=1, keepdims=True)
        ex = np.exp(logits)
        probs = ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-12)
        # Entropy (nats)
        ent = -np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=1)

        preds: list[dict[str, Any]] = []
        top1_ids: list[int] = []
        top1_rows: list[int] = []
        cand_rows: list[int] = []
        k = 3
        n_tok = len(self.top_tokens)
        for d in range(4):
            row = probs[d]
            idx = np.argpartition(row, -k)[-k:]
            idx = idx[np.argsort(row[idx])[::-1]]
            top1_rows.append(int(idx[0]))
            top1_ids.append(int(self.top_ids[idx[0]]))
            items = []
            for j in idx:
                jj = int(j)
                if jj not in cand_rows:
                    cand_rows.append(jj)
                tid = int(self.top_ids[jj])
                tstr = self.top_tokens[jj] if jj < n_tok else f"#{tid}"
                items.append({"id": tid, "tok": tstr, "p": round(float(row[jj]), 4)})
            preds.append(
                {
                    "depth": d,
                    "label": DEPTH_LABELS[d],
                    "entropy": round(float(ent[d]), 2),
                    "top": items,
                }
            )

        # Top-5 competing candidates across D0..D3 for the Logit Race view
        race = []
        for ridx in cand_rows:
            tid = int(self.top_ids[ridx])
            tstr = self.top_tokens[ridx] if ridx < n_tok else f"#{tid}"
            ps = [round(float(probs[d, ridx]), 4) for d in range(4)]
            race.append({"id": tid, "tok": tstr, "probs": ps, "_mx": max(ps)})
        race.sort(key=lambda x: x["_mx"], reverse=True)
        race = [{"id": r["id"], "tok": r["tok"], "probs": r["probs"]} for r in race[:5]]

        # Shared 3D Embedded Word Space coords for D0..D3 & winning word anchor
        depth_pos = [self._project_unit_q3(H4[d]) for d in range(4)]
        target_pos = self._project_unit_q3(self.W_top[:, top1_rows[3]])

        # 16D normalized causal signature for Poincaré geodesic similarity arcs
        s16 = self.filt32[:16] @ (H4[3] - self.mu3)
        sn = float(np.linalg.norm(s16)) + 1e-8
        sig16 = [round(float(v / sn), 3) for v in s16]

        target_id = top1_ids[3]
        converge_depth = 3
        for d in range(4):
            if top1_ids[d] == target_id:
                converge_depth = d
                break
        return preds, converge_depth, depth_pos, target_pos, race, sig16


class TapListener:
    def __init__(self, socket_path: str = "/tmp/squidling-taps.sock") -> None:
        self.socket_path = socket_path
        self._sock: socket.socket | None = None
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._basis: dict[int, np.ndarray] = {2304: _build_projection_basis(2304)}
        self.lens = LensRuntime()
        self._prev_final: np.ndarray | None = None
        self._prev_d3_raw: np.ndarray | None = None
        self._last_lens_decode = 0.0
        self._last_depth_preds: list[dict[str, Any]] = []
        self._last_converge_depth: int = 3
        self._last_depth_pos: list[list[float]] = []
        self._last_target_pos: list[float] = [0.0, 0.0, 0.0]
        self._last_race: list[dict[str, Any]] = []
        self._last_sig16: list[float] = []
        self._decode_times: deque[tuple[float, int]] = deque(maxlen=64)
        self._spec_hist: deque[tuple[int, int]] = deque(maxlen=48)
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._last_broadcast = 0.0
        self.packets_total = 0
        self.latest_frame: dict[str, Any] = {
            "connected": False,
            "phase": "idle",
            "seq": 0,
            "token_id": -1,
            "pos": 0,
            "spec_accepted": 0,
            "spec_width": 0,
            "spec_ratio": 0.0,
            "tok_s": 0.0,
            "depth_rms": [0.0, 0.0, 0.0, 0.0],
            "depth_cos": [1.0, 1.0, 1.0],
            "loop_drift": 0.0,
            "latent_velocity": 0.0,
            "latent_dir": [0.0, 0.0, 1.0],
            "spectrum": [0.0] * 32,
            "lens_active": self.lens.loaded,
            "fisher_surprisal": 0.0,
            "converge_depth": 3,
            "depth_preds": [],
            "spectrum_nu": self.lens.spectrum_nu,
            "ts": 0.0,
        }

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        p = Path(self.socket_path)
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        sock.setblocking(False)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        except OSError:
            pass
        sock.bind(self.socket_path)
        try:
            os.chmod(self.socket_path, 0o666)
        except OSError:
            pass
        self._sock = sock
        self._task = asyncio.create_task(self._loop(), name="tap-listener")

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        p = Path(self.socket_path)
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass

    def _emit(self, frame: dict[str, Any]) -> None:
        self.latest_frame = frame
        dead: list[asyncio.Queue[dict[str, Any]]] = []
        for q in self._subscribers:
            try:
                if q.full():
                    q.get_nowait()
                q.put_nowait(frame)
            except Exception:
                dead.append(q)
        for q in dead:
            self._subscribers.discard(q)

    def _decode_packet(self, data: bytes) -> dict[str, Any] | None:
        if len(data) < HEADER_STRUCT.size:
            return None
        (
            magic,
            version,
            phase_i,
            num_taps,
            hidden_dim,
            seq,
            token_id,
            pos,
            spec_accepted,
            spec_width,
            _reserved,
            ts_us,
        ) = HEADER_STRUCT.unpack_from(data, 0)
        if magic != TAP_MAGIC or version != 1:
            return None

        now = time.monotonic()
        self.packets_total += 1
        phase = PHASE_NAMES.get(phase_i, "idle")

        if phase == "idle" or num_taps == 0 or hidden_dim == 0:
            self._prev_final = None
            self._prev_d3_raw = None
            return {
                **self.latest_frame,
                "connected": True,
                "phase": "idle",
                "seq": seq,
                "token_id": -1,
                "pos": pos,
                "spec_accepted": 0,
                "spec_width": 0,
                "tok_s": 0.0,
                "lens_active": self.lens.loaded,
                "ts": now,
                "ts_us": ts_us,
            }

        expected = HEADER_STRUCT.size + num_taps * hidden_dim * 2
        if len(data) < expected:
            return None

        arr = _bf16_bytes_to_f32(memoryview(data)[HEADER_STRUCT.size:expected]).reshape(num_taps, hidden_dim)
        # Replace any non-finite values safely
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

        norms = np.linalg.norm(arr, axis=1)
        rms = (norms / math.sqrt(hidden_dim)).tolist()
        while len(rms) < 4:
            rms.append(0.0)

        # Pairwise cross-depth cosine similarity (measures how much loop passes refine representation)
        unit = arr / np.maximum(norms[:, None], 1e-6)
        depth_cos = []
        for i in range(min(3, num_taps - 1)):
            depth_cos.append(round(float(np.dot(unit[i], unit[i + 1])), 4))
        while len(depth_cos) < 3:
            depth_cos.append(1.0)
        loop_drift = round(max(0.0, 1.0 - float(np.dot(unit[0], unit[-1]))), 4)

        # Latent velocity between consecutive tokens (cosine jump + exact Fisher KL surprisal when Lens loaded)
        final_u = unit[-1]
        if self._prev_final is not None and self._prev_final.shape == final_u.shape:
            cos_prev = float(np.dot(final_u, self._prev_final))
            latent_vel = round(max(0.0, min(1.5, 1.0 - cos_prev)), 4)
        else:
            latent_vel = 0.35
        self._prev_final = final_u.copy()

        # Use fitted Causal Fisher Lens when available and matching shape [4, H]
        use_lens = self.lens.loaded and num_taps >= 4 and hidden_dim == self.lens.hidden_dim
        fisher_surprisal = 0.0
        depth_preds = self._last_depth_preds
        converge_depth = self._last_converge_depth
        depth_pos = self._last_depth_pos
        target_pos = self._last_target_pos
        race = self._last_race
        sig16 = self._last_sig16
        spectrum_nu: list[float] = self.lens.spectrum_nu if use_lens else []

        if use_lens:
            d3 = arr[3]
            latent_dir = self.lens.project_causal_3d(d3)
            fisher_surprisal = self.lens.fisher_kl_step(d3, self._prev_d3_raw)
            self._prev_d3_raw = d3.copy()
            spectrum = self.lens.causal_spectrum(d3)
            # Decode all 4 depths through KL-optimal Loop Lens + top-4k head at ~18 Hz (~12 ms CPU)
            if (now - self._last_lens_decode) >= 0.055 or not self._last_depth_preds:
                self._last_lens_decode = now
                depth_preds, converge_depth, depth_pos, target_pos, race, sig16 = self.lens.decode_4_depths(arr)
                self._last_depth_preds = depth_preds
                self._last_converge_depth = converge_depth
                self._last_depth_pos = depth_pos
                self._last_target_pos = target_pos
                self._last_race = race
                self._last_sig16 = sig16
        else:
            self._prev_d3_raw = None
            basis = self._basis.get(hidden_dim)
            if basis is None:
                basis = _build_projection_basis(hidden_dim)
                self._basis[hidden_dim] = basis
            proj = basis @ final_u
            pnorm = float(np.linalg.norm(proj))
            if pnorm > 1e-6:
                proj = proj / pnorm
            latent_dir = [round(float(proj[0]), 4), round(float(proj[1]), 4), round(float(proj[2]), 4)]

            bands = 32
            trim = (hidden_dim // bands) * bands
            banded = arr[-1, :trim].reshape(bands, -1)
            spec_vals = np.sqrt(np.mean(banded * banded, axis=1))
            peak = float(np.max(spec_vals)) + 1e-6
            spectrum = [round(float(v / peak), 3) for v in spec_vals]

        # Decode throughput & speculative acceptance tracking
        tok_s = self.latest_frame.get("tok_s", 0.0)
        if phase == "decode":
            step_toks = max(1, spec_accepted) if spec_width > 0 else 1
            self._decode_times.append((now, step_toks))
            if len(self._decode_times) >= 2:
                dt = self._decode_times[-1][0] - self._decode_times[0][0]
                if dt > 0.02:
                    tot = sum(t for _, t in list(self._decode_times)[1:])
                    tok_s = round(tot / dt, 1)
            if spec_width > 0:
                self._spec_hist.append((spec_accepted, spec_width))

        spec_ratio = 0.0
        if self._spec_hist:
            acc_sum = sum(a for a, _ in self._spec_hist)
            spec_ratio = round(acc_sum / len(self._spec_hist), 2)

        return {
            "connected": True,
            "phase": phase,
            "seq": seq,
            "token_id": token_id,
            "pos": pos,
            "spec_accepted": spec_accepted,
            "spec_width": spec_width,
            "spec_ratio": spec_ratio,
            "tok_s": tok_s,
            "depth_rms": [round(float(v), 4) for v in rms[:4]],
            "depth_cos": depth_cos,
            "loop_drift": loop_drift,
            "latent_velocity": latent_vel,
            "latent_dir": latent_dir,
            "spectrum": spectrum,
            "lens_active": use_lens,
            "fisher_surprisal": fisher_surprisal,
            "converge_depth": converge_depth,
            "depth_preds": depth_preds,
            "depth_pos": depth_pos,
            "target_pos": target_pos,
            "race": race,
            "sig16": sig16,
            "spectrum_nu": spectrum_nu,
            "ts": now,
            "ts_us": ts_us,
        }

    async def _loop(self) -> None:
        loop = asyncio.get_running_loop()
        assert self._sock is not None
        while self._running:
            try:
                data = await loop.sock_recv(self._sock, 65536)
            except asyncio.CancelledError:
                break
            except OSError:
                await asyncio.sleep(0.05)
                continue
            # Drain any backlog to stay real-time while keeping the latest packet
            latest_data = data
            while True:
                try:
                    latest_data = self._sock.recv(65536)
                except BlockingIOError:
                    break
                except OSError:
                    break
            frame = self._decode_packet(latest_data)
            if frame is not None:
                now = time.monotonic()
                # Always deliver Idle immediately; throttle high-rate decode frames to ~30 Hz
                if frame["phase"] == "idle" or (now - self._last_broadcast) >= 0.032:
                    self._last_broadcast = now
                    self._emit(frame)
