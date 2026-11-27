"""Multi-GPU telemetry (nvidia-smi) and Squidling VRAM budget estimator."""
from __future__ import annotations

import asyncio
import shutil
import subprocess
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class GpuInfo:
    index: int
    name: str
    pci_bus_id: str
    vram_used_mib: int
    vram_total_mib: int
    vram_free_mib: int
    util_pct: int
    temp_c: int
    power_w: float
    power_limit_w: float


def query_gpus_sync() -> list[dict[str, Any]]:
    """Query local NVIDIA GPUs in PCI_BUS_ID order matching CUDA_DEVICE_ORDER=PCI_BUS_ID."""
    if not shutil.which("nvidia-smi"):
        return []
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,pci.bus_id,memory.used,memory.total,memory.free,utilization.gpu,temperature.gpu,power.draw,power.limit",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=2.5)
        if proc.returncode != 0:
            return []
        gpus: list[dict[str, Any]] = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 10:
                continue

            def _int(s: str) -> int:
                try:
                    return int(float(s))
                except ValueError:
                    return 0

            def _flt(s: str) -> float:
                try:
                    return round(float(s), 1)
                except ValueError:
                    return 0.0

            gpus.append(
                asdict(
                    GpuInfo(
                        index=_int(parts[0]),
                        name=parts[1],
                        pci_bus_id=parts[2],
                        vram_used_mib=_int(parts[3]),
                        vram_total_mib=_int(parts[4]),
                        vram_free_mib=_int(parts[5]),
                        util_pct=_int(parts[6]),
                        temp_c=_int(parts[7]),
                        power_w=_flt(parts[8]),
                        power_limit_w=_flt(parts[9]),
                    )
                )
            )
        return gpus
    except Exception:
        return []


async def query_gpus() -> list[dict[str, Any]]:
    return await asyncio.to_thread(query_gpus_sync)


def estimate_vram_gb(cfg: dict[str, Any]) -> dict[str, Any]:
    """Estimate primary & sidecar GPU VRAM footprint in GB from measured Squidling profiles."""
    # Base Inkling-2-Mini weights + runtime buffers on RTX 4090 with --dense-fp8
    primary = 18.85 if cfg.get("dense_fp8", True) else 20.40
    if cfg.get("embed_cpu", True):
        primary -= 0.93
    fp4 = max(0, min(4, int(cfg.get("experts_fp4", 4))))
    primary -= 0.478 * fp4
    chunk = int(cfg.get("prefill_chunk", 1024))
    if chunk <= 1024:
        primary -= 0.75
    elif chunk <= 2048:
        primary -= 0.35
    draft_ctx = int(cfg.get("draft_ctx", 8192))
    if cfg.get("spec", True):
        if draft_ctx <= 8192:
            primary -= 0.24
    else:
        primary -= 1.20
    if cfg.get("no_vision", False):
        primary -= 0.60

    loop_passes = max(3, min(5, int(cfg.get("loop_passes", 3))))
    max_ctx = max(4096, int(cfg.get("max_ctx", 131072)))
    kv_mode = str(cfg.get("kv_mode", "loopdelta"))
    sidecar = bool(cfg.get("kv_sidecar", False)) and loop_passes == 3

    # Full-attention KV KiB/token across 8 visits (3-pass) + extra loop passes
    extra_visits = (loop_passes - 3) * 2
    if kv_mode == "loopdelta":
        kib_per_tok = 6.375 + extra_visits * 0.5625  # 2-bit LD2 deltas on extra passes
    elif kv_mode == "tq4":
        kib_per_tok = 8.25 + extra_visits * 1.03125
    elif kv_mode == "fp8":
        kib_per_tok = 16.0 + extra_visits * 2.0
    else:
        kib_per_tok = 32.0 + extra_visits * 4.0

    kv_gb = (max_ctx * kib_per_tok) / (1024.0 * 1024.0)
    if sidecar:
        sidecar_gb = round(kv_gb + 0.18, 2)
        primary_kv_gb = 0.0
    else:
        sidecar_gb = 0.0
        primary_kv_gb = kv_gb
        primary += primary_kv_gb

    # Extra graph/activation headroom for 4-pass or 5-pass
    primary += (loop_passes - 3) * 0.12

    return {
        "primary_gb": round(primary, 2),
        "primary_kv_gb": round(primary_kv_gb, 2),
        "sidecar_gb": sidecar_gb,
        "kv_kib_per_tok": round(kib_per_tok, 3),
        "sidecar_active": sidecar,
    }
