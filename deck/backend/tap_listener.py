"""AF_UNIX SOCK_DGRAM listener for `ingine-serve --tap-socket` live 4-depth residual taps.

Decodes TapHeaderV1 (40 bytes, magic 0x50415449 "ITAP") + bf16 [4, 2304] activations into:
  - Per-depth RMS norms (Depth 0..3)
  - Cross-depth cosine convergence (cos(d0,d1), cos(d1,d2), cos(d2,d3), cos(d0,d3))
  - Orthogonal 3D latent projection (x, y, z) + latent surprisal/velocity for the 3D Surprisal Sphere
  - 32-band activation spectral fingerprint for the bioluminescent oscilloscope
  - Live DSpark speculative acceptance rate & decode tok/s
"""
from __future__ import annotations

import asyncio
import math
import os
import socket
import struct
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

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


class TapListener:
    def __init__(self, socket_path: str = "/tmp/squidling-taps.sock") -> None:
        self.socket_path = socket_path
        self._sock: socket.socket | None = None
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._basis: dict[int, np.ndarray] = {2304: _build_projection_basis(2304)}
        self._prev_final: np.ndarray | None = None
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

        # Latent velocity between consecutive tokens (real representation-space surprisal!)
        final_u = unit[-1]
        if self._prev_final is not None and self._prev_final.shape == final_u.shape:
            cos_prev = float(np.dot(final_u, self._prev_final))
            latent_vel = round(max(0.0, min(1.5, 1.0 - cos_prev)), 4)
        else:
            latent_vel = 0.35
        self._prev_final = final_u.copy()

        # Orthogonal 3D direction in latent space
        basis = self._basis.get(hidden_dim)
        if basis is None:
            basis = _build_projection_basis(hidden_dim)
            self._basis[hidden_dim] = basis
        proj = basis @ final_u
        pnorm = float(np.linalg.norm(proj))
        if pnorm > 1e-6:
            proj = proj / pnorm
        latent_dir = [round(float(proj[0]), 4), round(float(proj[1]), 4), round(float(proj[2]), 4)]

        # 32-band activation energy fingerprint across final hidden vector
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
