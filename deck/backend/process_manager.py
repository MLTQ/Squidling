"""Managed subprocess orchestration for `ingine-serve` and `squidling-es` / Hybrid RSI jobs."""
from __future__ import annotations

import asyncio
import json
import os
import shlex
import signal
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import httpx


DEFAULT_SERVE_CONFIG: dict[str, Any] = {
    "model_dir": "models/Inkling-2-Mini",
    "ablation": "models/Inkling-2-Mini/inkling-2-mini-abliterated.safetensors",
    "es_weights": "es_runs/overnight_rsi_v2/squidling_overnight_best.safetensors",
    "host": "127.0.0.1",
    "port": 8003,
    "loop_passes": 3,
    "kv_mode": "loopdelta",  # loopdelta | tq4 | fp8 | bf16
    "kv_sidecar": False,
    "dense_fp8": True,
    "embed_cpu": True,
    "experts_fp4": 4,
    "prefill_chunk": 1024,
    "draft_ctx": 8192,
    "max_ctx": 131072,
    "spec": True,
    "no_vision": False,
    "start_unloaded": False,
    "auto_load": False,
    "tap_socket": "/tmp/squidling-taps.sock",
    "cuda_visible_devices": "1",
    "extra_args": "",
}


def build_presets(repo_dir: Path) -> list[dict[str, Any]]:
    best_overlay = "es_runs/overnight_rsi_v2/squidling_overnight_best.safetensors"
    if not (repo_dir / best_overlay).exists():
        best_overlay = ""
    return [
        {
            "id": "evolved_3p_4090",
            "name": "Evolved 3-Pass (Single 4090)",
            "badge": "196–269 tok/s",
            "description": "Overnight 4-pillar Hybrid RSI overlay on single RTX 4090 with LoopDelta-TQ, 128K ctx, DSpark spec, and live Neural Tap Scope.",
            "config": {
                **DEFAULT_SERVE_CONFIG,
                "es_weights": best_overlay,
                "loop_passes": 3,
                "kv_mode": "loopdelta",
                "kv_sidecar": False,
                "max_ctx": 131072,
                "no_vision": False,
                "cuda_visible_devices": "1",
            },
        },
        {
            "id": "evolved_4p_deep",
            "name": "Deep-Loop 4-Pass + Sidecar",
            "badge": "4-Pass · 512K Sidecar",
            "description": "Extra mid-stack recurrent pass (L6..17 × 4, 10 full visits) with 2-bit LoopDelta-TQ hosted on secondary GPU (0 B full KV on 4090).",
            "config": {
                **DEFAULT_SERVE_CONFIG,
                "es_weights": best_overlay,
                "loop_passes": 4,
                "kv_mode": "loopdelta",
                "kv_sidecar": True,
                "max_ctx": 524288,
                "no_vision": False,
                "cuda_visible_devices": "",
            },
        },
        {
            "id": "slim_512k_sidecar",
            "name": "Slim + 512K Sidecar (Dual GPU)",
            "badge": "512K · 16.9 GB",
            "description": "Co-resident dual-GPU mode: 0 B full KV on 4090, 3.19 GiB LoopDelta-TQ on secondary GPU, leaving VRAM free for TTS/STT.",
            "config": {
                **DEFAULT_SERVE_CONFIG,
                "es_weights": best_overlay,
                "loop_passes": 3,
                "kv_mode": "loopdelta",
                "kv_sidecar": True,
                "max_ctx": 524288,
                "no_vision": True,
                "cuda_visible_devices": "",
            },
        },
        {
            "id": "sidecar_1m",
            "name": "1M Context Sidecar (Dual GPU)",
            "badge": "1,048,576 tok",
            "description": "Full 1M-token LoopDelta-TQ split-attention KV hosted on secondary GPU over zero-copy PCIe atomic doorbell.",
            "config": {
                **DEFAULT_SERVE_CONFIG,
                "es_weights": best_overlay,
                "loop_passes": 3,
                "kv_mode": "loopdelta",
                "kv_sidecar": True,
                "max_ctx": 1048576,
                "no_vision": True,
                "cuda_visible_devices": "",
            },
        },
        {
            "id": "base_3p_clean",
            "name": "Base Inkling-2-Mini (No Overlay)",
            "badge": "Baseline",
            "description": "Clean abliterated Inkling-2-Mini without ES/RSI overlay for A/B comparison against evolved checkpoints.",
            "config": {
                **DEFAULT_SERVE_CONFIG,
                "es_weights": "",
                "loop_passes": 3,
                "kv_mode": "loopdelta",
                "kv_sidecar": False,
                "max_ctx": 131072,
                "no_vision": False,
                "cuda_visible_devices": "1",
            },
        },
    ]


class ManagedProcess:
    def __init__(self, name: str, max_lines: int = 800) -> None:
        self.name = name
        self.proc: asyncio.subprocess.Process | None = None
        self.logs: deque[dict[str, Any]] = deque(maxlen=max_lines)
        self._subs: set[asyncio.Queue[dict[str, Any]]] = set()
        self._reader_task: asyncio.Task[None] | None = None
        self.started_at: float | None = None
        self.exited_at: float | None = None
        self.exit_code: int | None = None
        self.command: list[str] = []
        self.env_preview: dict[str, str] = {}

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subs.discard(q)

    def push_line(self, stream: str, text: str) -> None:
        ev = {"ts": round(time.time(), 3), "stream": stream, "line": text}
        self.logs.append(ev)
        dead = []
        for q in self._subs:
            try:
                if q.full():
                    q.get_nowait()
                q.put_nowait(ev)
            except Exception:
                dead.append(q)
        for q in dead:
            self._subs.discard(q)

    async def start(self, cmd: list[str], *, cwd: Path, env_overrides: dict[str, str] | None = None) -> None:
        if self.running:
            await self.stop()
        self.logs.clear()
        self.command = list(cmd)
        self.env_preview = dict(env_overrides or {})
        env = os.environ.copy()
        if env_overrides:
            for k, v in env_overrides.items():
                if v == "":
                    env.pop(k, None)
                else:
                    env[k] = v
        self.exit_code = None
        self.exited_at = None
        self.started_at = time.time()
        self.push_line("meta", f"$ {self.pretty_command()}")
        self.proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(cwd),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        self._reader_task = asyncio.create_task(self._pump_output(), name=f"log-{self.name}")

    def pretty_command(self) -> str:
        prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in self.env_preview.items() if v)
        body = " ".join(shlex.quote(a) for a in self.command)
        return f"{prefix} {body}".strip()

    async def _pump_output(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        try:
            while True:
                raw = await self.proc.stdout.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                self.push_line("out", line)
        except asyncio.CancelledError:
            pass
        finally:
            rc = await self.proc.wait()
            self.exit_code = rc
            self.exited_at = time.time()
            self.push_line("meta", f"[{self.name}] exited with code {rc}")

    async def stop(self, timeout: float = 5.0) -> None:
        if not self.proc or self.proc.returncode is not None:
            return
        pid = self.proc.pid
        self.push_line("meta", f"[{self.name}] sending SIGTERM (pid {pid})...")
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(self.proc.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            self.push_line("meta", f"[{self.name}] SIGKILL after {timeout}s timeout")
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(self.proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass
        if self._reader_task:
            try:
                await asyncio.wait_for(self._reader_task, timeout=1.0)
            except Exception:
                self._reader_task.cancel()


class ProcessManager:
    def __init__(self, repo_dir: Path) -> None:
        self.repo_dir = repo_dir
        self.serve = ManagedProcess("ingine-serve")
        self.rsi = ManagedProcess("squidling-rsi")
        self.serve_config: dict[str, Any] = dict(DEFAULT_SERVE_CONFIG)
        if not (repo_dir / self.serve_config["es_weights"]).exists():
            self.serve_config["es_weights"] = ""
        self.rsi_config: dict[str, Any] = {}
        self.rsi_out_dir: Path | None = None

    def _resolve(self, p: str) -> str:
        if not p:
            return ""
        pp = Path(p)
        return str(pp if pp.is_absolute() else (self.repo_dir / pp))

    def build_serve_cmd(self, cfg: dict[str, Any]) -> tuple[list[str], dict[str, str]]:
        binary = self.repo_dir / "native" / "build" / "apps" / "serve" / "ingine-serve"
        cmd = [
            str(binary),
            "--model-dir",
            self._resolve(cfg.get("model_dir", "models/Inkling-2-Mini")),
            "--host",
            str(cfg.get("host", "127.0.0.1")),
            "--port",
            str(int(cfg.get("port", 8003))),
            "--engine",
        ]
        abl = cfg.get("ablation", "")
        if abl:
            cmd += ["--ablation", self._resolve(abl)]
        es_w = cfg.get("es_weights", "")
        if es_w:
            cmd += ["--es-weights", self._resolve(es_w)]
        lp = max(3, min(5, int(cfg.get("loop_passes", 3))))
        cmd += ["--loop-passes", str(lp)]
        if cfg.get("dense_fp8", True):
            cmd.append("--dense-fp8")
        kv_mode = str(cfg.get("kv_mode", "loopdelta"))
        if kv_mode == "loopdelta":
            cmd.append("--kv-loopdelta")
        elif kv_mode == "tq4":
            cmd.append("--kv-tq4")
        elif kv_mode == "fp8":
            cmd.append("--kv-fp8")
        if cfg.get("kv_sidecar", False):
            cmd.append("--kv-sidecar")
        if cfg.get("embed_cpu", True):
            cmd.append("--embed-cpu")
        fp4 = max(0, min(4, int(cfg.get("experts_fp4", 4))))
        if fp4 > 0:
            cmd += ["--experts-fp4", str(fp4)]
        cmd += ["--prefill-chunk", str(int(cfg.get("prefill_chunk", 1024)))]
        cmd += ["--draft-ctx", str(int(cfg.get("draft_ctx", 8192)))]
        cmd += ["--max-ctx", str(int(cfg.get("max_ctx", 131072)))]
        if cfg.get("spec", True):
            cmd.append("--spec")
        if cfg.get("no_vision", False):
            cmd.append("--no-vision")
        if cfg.get("start_unloaded", False):
            cmd.append("--start-unloaded")
        if cfg.get("auto_load", False):
            cmd.append("--auto-load")
        tap_sock = str(cfg.get("tap_socket", "/tmp/squidling-taps.sock")).strip()
        if tap_sock:
            cmd += ["--tap-socket", tap_sock]
        extra = str(cfg.get("extra_args", "")).strip()
        if extra:
            cmd += shlex.split(extra)

        env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
        cvd = str(cfg.get("cuda_visible_devices", "")).strip()
        if cfg.get("kv_sidecar", False):
            env["CUDA_VISIBLE_DEVICES"] = ""
        elif cvd != "":
            env["CUDA_VISIBLE_DEVICES"] = cvd
        return cmd, env

    def serve_url(self) -> str:
        host = self.serve_config.get("host", "127.0.0.1")
        if host == "0.0.0.0":
            host = "127.0.0.1"
        port = int(self.serve_config.get("port", 8003))
        return f"http://{host}:{port}"

    async def check_serve_health(self) -> dict[str, Any]:
        url = self.serve_url()
        try:
            async with httpx.AsyncClient(timeout=1.2) as client:
                r = await client.get(f"{url}/health")
                ok = r.status_code == 200
                loaded = False
                state = "offline"
                models: list[str] = []
                if ok:
                    try:
                        hj = r.json()
                        loaded = bool(hj.get("loaded", True))
                        state = str(hj.get("state", "loaded" if loaded else "unloaded"))
                    except Exception:
                        loaded = True
                        state = "loaded"
                    try:
                        mr = await client.get(f"{url}/v1/models")
                        if mr.status_code == 200:
                            models = [m.get("id", "") for m in mr.json().get("data", [])]
                    except Exception:
                        pass
                return {"healthy": ok, "loaded": loaded, "state": state, "url": url, "models": models}
        except Exception:
            return {"healthy": False, "loaded": False, "state": "offline", "url": url, "models": []}

    async def start_serve(self, cfg: dict[str, Any]) -> dict[str, Any]:
        if self.rsi.running:
            raise RuntimeError("Stop the running RSI training job before starting ingine-serve on the same GPU.")
        merged = {**DEFAULT_SERVE_CONFIG, **cfg}
        self.serve_config = merged
        cmd, env = self.build_serve_cmd(merged)
        await self.serve.start(cmd, cwd=self.repo_dir, env_overrides=env)
        return {"ok": True, "pid": self.serve.proc.pid if self.serve.proc else None, "command": self.serve.pretty_command()}

    async def stop_serve(self) -> dict[str, Any]:
        await self.serve.stop()
        return {"ok": True}

    async def start_rsi(self, cfg: dict[str, Any]) -> dict[str, Any]:
        if self.serve.running:
            raise RuntimeError("Stop ingine-serve first so the GPU has full VRAM for RSI evolution.")
        mode = str(cfg.get("mode", "overnight_rsi"))
        run_name = str(cfg.get("run_name", f"deck_rsi_{int(time.time())}")).strip() or f"deck_rsi_{int(time.time())}"
        # Sanitize run_name to prevent path traversal
        safe_name = "".join(c for c in run_name if c.isalnum() or c in "-_")
        out_dir = self.repo_dir / "es_runs" / safe_name
        out_dir.mkdir(parents=True, exist_ok=True)
        self.rsi_out_dir = out_dir
        self.rsi_config = {**cfg, "run_name": safe_name, "out_dir": str(out_dir)}

        py = sys.executable
        if mode == "tool_es":
            script = self.repo_dir / "tools" / "es" / "train_es.py"
            cmd = [
                py,
                str(script),
                "--task",
                "tool",
                "--skill",
                self._resolve(cfg.get("skill", "tools/es/skills/vizier.json")),
                "--out-dir",
                str(out_dir),
                "--es-targets",
                str(cfg.get("es_targets", "routers,gates")),
                "--es-mode",
                "eggroll",
                "--es-rank",
                "1",
                "--gens",
                str(int(cfg.get("rsi_gens", 6))),
                "--pairs",
                str(int(cfg.get("es_pairs", 6))),
                "--max-kl",
                str(float(cfg.get("max_kl", 0.13))),
                "--cuda-visible-devices",
                str(cfg.get("cuda_visible_devices", "1")),
            ]
        else:
            script = self.repo_dir / "tools" / "es" / "overnight_rsi.py"
            cmd = [
                py,
                str(script),
                "--out-dir",
                str(out_dir),
                "--skill",
                self._resolve(cfg.get("skill", "tools/es/skills/vizier.json")),
                "--eval-math-n",
                str(int(cfg.get("eval_math_n", 16))),
                "--train-math-n",
                str(int(cfg.get("train_math_n", 32))),
                "--rsi-gens",
                str(int(cfg.get("rsi_gens", 4))),
                "--es-gens-per-rsi",
                str(int(cfg.get("es_gens_per_rsi", 3))),
                "--es-pairs",
                str(int(cfg.get("es_pairs", 6))),
                "--max-kl",
                str(float(cfg.get("max_kl", 0.13))),
                "--cuda-visible-devices",
                str(cfg.get("cuda_visible_devices", "1")),
            ]
            skill_md = str(cfg.get("skill_md", "")).strip()
            if skill_md:
                cmd += ["--skill-md", self._resolve(skill_md)]

        await self.rsi.start(cmd, cwd=self.repo_dir, env_overrides={"PYTHONUNBUFFERED": "1"})
        return {"ok": True, "pid": self.rsi.proc.pid if self.rsi.proc else None, "out_dir": str(out_dir), "command": self.rsi.pretty_command()}

    async def stop_rsi(self) -> dict[str, Any]:
        await self.rsi.stop()
        return {"ok": True}

    async def start_affect_discovery(self, cfg: dict[str, Any]) -> dict[str, Any]:
        if self.serve.running:
            raise RuntimeError("Stop ingine-serve first so GPU VRAM is free for Affect Neuron Discovery.")
        if self.rsi.running:
            raise RuntimeError("A background GPU job (RSI / Affect Discovery) is already running.")
        script = self.repo_dir / "tools" / "es" / "affect_lab.py"
        cmd = [
            sys.executable,
            str(script),
            "--out-dir",
            str(self.repo_dir / "steering"),
            "--cuda-visible-devices",
            str(cfg.get("cuda_visible_devices", self.serve_config.get("cuda_visible_devices", "1") or "1")),
            "--loop-passes",
            str(max(3, min(5, int(cfg.get("loop_passes", 3))))),
        ]
        custom_label = str(cfg.get("custom_label", "")).strip()
        if custom_label:
            cmd += ["--custom-label", custom_label]
            custom_desc = str(cfg.get("custom_description", "")).strip()
            if custom_desc:
                cmd += ["--custom-description", custom_desc]
        else:
            concepts = str(cfg.get("concepts", "curiosity,melodramatic,contentment,concise,warmth")).strip()
            cmd += ["--concepts", concepts]
        es_w = str(cfg.get("es_weights", self.serve_config.get("es_weights", ""))).strip()
        if es_w:
            cmd += ["--es-weights", self._resolve(es_w)]
        self.rsi_config = {"mode": "affect_discovery", **cfg}
        self.rsi_out_dir = self.repo_dir / "steering"
        await self.rsi.start(cmd, cwd=self.repo_dir, env_overrides={"PYTHONUNBUFFERED": "1"})
        return {
            "ok": True,
            "pid": self.rsi.proc.pid if self.rsi.proc else None,
            "command": self.rsi.pretty_command(),
        }

    def read_rsi_metrics(self) -> list[dict[str, Any]]:
        if not self.rsi_out_dir:
            return []
        for fn in ("overnight_log.jsonl", "es_log.jsonl"):
            p = self.rsi_out_dir / fn
            if p.exists():
                out = []
                try:
                    for line in p.read_text(encoding="utf-8").splitlines():
                        line = line.strip()
                        if line:
                            out.append(json.loads(line))
                except Exception:
                    pass
                return out
        return []
