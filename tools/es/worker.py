"""Persistent JSON-lines client for the native `squidling-es` GPU worker."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


class SquidlingEsWorker:
    """Drives a long-lived `squidling-es` subprocess over stdin/stdout JSON lines."""

    def __init__(
        self,
        binary: str | Path,
        model_dir: str | Path,
        *,
        ablation: str | Path | None = None,
        es_weights: str | Path | None = None,
        es_targets: str = "routers,gates,wo",
        es_mode: str = "eggroll",
        es_rank: int = 8,
        loop_passes: int = 3,
        max_ctx: int = 4096,
        prefill_chunk: int = 1024,
        draft_ctx: int = 4096,
        dense_fp8: bool = True,
        kv_loopdelta: bool = True,
        kv_sidecar: bool = False,
        embed_cpu: bool = True,
        experts_fp4: int = 4,
        spec: bool = True,
        spec_tree: bool = False,
        spec_threshold: float = 0.65,
        cuda_visible_devices: str | None = None,
    ) -> None:
        cmd = [
            str(binary),
            "--model-dir", str(model_dir),
            "--es-targets", es_targets,
            "--es-mode", es_mode,
            "--es-rank", str(es_rank),
            "--loop-passes", str(loop_passes),
            "--max-ctx", str(max_ctx),
            "--prefill-chunk", str(prefill_chunk),
            "--draft-ctx", str(draft_ctx),
            "--experts-fp4", str(experts_fp4),
        ]
        if ablation:
            cmd += ["--ablation", str(ablation)]
        if es_weights:
            cmd += ["--es-weights", str(es_weights)]
        if dense_fp8:
            cmd.append("--dense-fp8")
        else:
            cmd.append("--no-dense-fp8")
        if kv_loopdelta:
            cmd.append("--kv-loopdelta")
        if kv_sidecar:
            cmd.append("--kv-sidecar")
        if embed_cpu:
            cmd.append("--embed-cpu")
        if spec:
            cmd.append("--spec")
            if spec_tree:
                cmd.append("--spec-tree")
            cmd += ["--spec-threshold", str(spec_threshold)]

        env = os.environ.copy()
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
            env=env,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            rc = self.proc.wait()
            raise RuntimeError(f"squidling-es exited early with code {rc}")
        self.ready_info = json.loads(ready_line)
        if not self.ready_info.get("ok"):
            raise RuntimeError(f"squidling-es failed to start: {self.ready_info}")

    def _call(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            rc = self.proc.poll()
            raise RuntimeError(f"squidling-es terminated unexpectedly (code {rc})")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"squidling-es error on {payload.get('cmd')}: {resp.get('error')}")
        return resp

    def info(self) -> dict[str, Any]:
        return self._call({"cmd": "info"})

    def perturb(self, seed: int, sigma: float, sign: float) -> float:
        return float(self._call({"cmd": "perturb", "seed": int(seed), "sigma": float(sigma), "sign": float(sign)})["ms"])

    def restore_clean(self) -> float:
        return self.perturb(0, 0.0, 0.0)

    def generate(
        self,
        prompts: list[str],
        *,
        system: str = "",
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        effort: str = "none",
        enable_thinking: bool = False,
        seed: int = 42,
    ) -> dict[str, Any]:
        return self._call({
            "cmd": "generate",
            "prompts": prompts,
            "system": system,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "effort": effort,
            "enable_thinking": bool(enable_thinking),
            "seed": int(seed),
        })

    def score_nll(
        self,
        items: list[dict[str, Any]],
        *,
        system: str = "",
        effort: str = "none",
        enable_thinking: bool = False,
    ) -> dict[str, Any]:
        return self._call({
            "cmd": "score_nll",
            "items": items,
            "system": system,
            "effort": effort,
            "enable_thinking": bool(enable_thinking),
        })

    def anchor_set(
        self,
        prompts: list[str],
        *,
        system: str = "",
        effort: str = "none",
        enable_thinking: bool = False,
    ) -> int:
        resp = self._call({
            "cmd": "anchor_set",
            "prompts": prompts,
            "system": system,
            "effort": effort,
            "enable_thinking": bool(enable_thinking),
        })
        return int(resp["anchor_rows"])

    def anchor_kl(self) -> float:
        return float(self._call({"cmd": "anchor_kl"})["kl"])

    def update(self, updates: list[tuple[int, float]]) -> tuple[float, float]:
        payload = [{"seed": int(s), "weight": float(w)} for s, w in updates if w != 0.0]
        if not payload:
            self.restore_clean()
            return 0.0, 0.0
        resp = self._call({"cmd": "update", "updates": payload})
        return float(resp["delta_l2"]), float(resp["ms"])

    def save(self, path: str | Path) -> None:
        self._call({"cmd": "save", "path": str(path)})

    def load(self, path: str | Path) -> None:
        self._call({"cmd": "load", "path": str(path)})

    def snapshot_ram(self) -> None:
        self._call({"cmd": "snapshot_ram"})

    def restore_ram(self) -> None:
        self._call({"cmd": "restore_ram"})

    def fit_unembed_skill(
        self,
        items: list[dict[str, Any]],
        anchors: list[str],
        *,
        skill_tokens: list[str] | None = None,
        system: str = "",
        effort: str = "none",
        enable_thinking: bool = False,
        steps: int = 120,
        lr: float = 0.02,
        kl_beta: float = 4.0,
        l2_reg: float = 0.02,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "cmd": "fit_unembed_skill",
            "items": items,
            "anchors": anchors,
            "system": system,
            "effort": effort,
            "enable_thinking": bool(enable_thinking),
            "steps": int(steps),
            "lr": float(lr),
            "kl_beta": float(kl_beta),
            "l2_reg": float(l2_reg),
        }
        if skill_tokens:
            payload["skill_tokens"] = skill_tokens
        return self._call(payload)

    def set_loop_passes(self, passes: int) -> int:
        return int(self._call({"cmd": "set_loop_passes", "passes": int(passes)})["loop_passes"])

    def fp_solve_loop(
        self,
        prompts: list[str],
        *,
        system: str = "",
        effort: str = "none",
        enable_thinking: bool = False,
        lam_keep: float = 4.0,
        ridge_frac: float = 0.06,
        max_rel: float = 0.25,
        layer_lo: int = 6,
        layer_hi: int = 18,
    ) -> dict[str, Any]:
        return self._call({
            "cmd": "fp_solve_loop",
            "prompts": prompts,
            "system": system,
            "effort": effort,
            "enable_thinking": bool(enable_thinking),
            "lam_keep": float(lam_keep),
            "ridge_frac": float(ridge_frac),
            "max_rel": float(max_rel),
            "layer_lo": int(layer_lo),
            "layer_hi": int(layer_hi),
        })

    def fp_distill_context(
        self,
        items: list[dict[str, Any]],
        teacher_system: str,
        student_system: str,
        keep_prompts: list[str],
        *,
        effort: str = "none",
        enable_thinking: bool = False,
        lam_keep: float = 6.0,
        ridge_frac: float = 0.08,
        max_rel: float = 0.18,
        layer_lo: int = 6,
        layer_hi: int = 24,
    ) -> dict[str, Any]:
        return self._call({
            "cmd": "fp_distill_context",
            "items": items,
            "teacher_system": teacher_system,
            "student_system": student_system,
            "keep_prompts": keep_prompts,
            "effort": effort,
            "enable_thinking": bool(enable_thinking),
            "lam_keep": float(lam_keep),
            "ridge_frac": float(ridge_frac),
            "max_rel": float(max_rel),
            "layer_lo": int(layer_lo),
            "layer_hi": int(layer_hi),
        })

    def fp_distill_pass4_to_3(
        self,
        items: list[dict[str, Any]],
        keep_prompts: list[str],
        *,
        system: str = "",
        effort: str = "none",
        enable_thinking: bool = False,
        lam_keep: float = 6.0,
        ridge_frac: float = 0.08,
        max_rel: float = 0.15,
        layer_lo: int = 6,
        layer_hi: int = 24,
    ) -> dict[str, Any]:
        return self._call({
            "cmd": "fp_distill_pass4_to_3",
            "items": items,
            "keep_prompts": keep_prompts,
            "system": system,
            "effort": effort,
            "enable_thinking": bool(enable_thinking),
            "lam_keep": float(lam_keep),
            "ridge_frac": float(ridge_frac),
            "max_rel": float(max_rel),
            "layer_lo": int(layer_lo),
            "layer_hi": int(layer_hi),
        })

    def capture_visits(
        self,
        items: list[dict[str, Any]],
        out_bin: str | Path,
        *,
        system: str = "",
        effort: str = "none",
        enable_thinking: bool = False,
    ) -> dict[str, Any]:
        return self._call({
            "cmd": "capture_visits",
            "items": items,
            "out_bin": str(out_bin),
            "system": system,
            "effort": effort,
            "enable_thinking": bool(enable_thinking),
        })

    def set_steering(self, layers: list[dict[str, Any]] | None = None, *, clear: bool = False) -> dict[str, Any]:
        return self._call({
            "cmd": "set_steering",
            "clear": bool(clear),
            "layers": layers or [],
        })

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self._call({"cmd": "quit"})
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def __enter__(self) -> "SquidlingEsWorker":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
