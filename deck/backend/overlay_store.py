"""Overlay (.safetensors) and Skill (.json / SKILL.md) discovery for Squidling Control Deck."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any


def read_safetensors_summary(path: Path) -> dict[str, Any]:
    """Read safetensors header without loading tensor weights into memory."""
    try:
        with open(path, "rb") as f:
            hdr_len_bytes = f.read(8)
            if len(hdr_len_bytes) < 8:
                return {}
            hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
            if hdr_len > 16 * 1024 * 1024:
                return {}
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        dense_tensors = 0
        total_params = 0
        sparse_unembed_rows = 0
        groups: set[str] = set()
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            shape = meta.get("shape", [])
            n = 1
            for d in shape:
                n *= int(d)
            if k == "es.unembed.row_ids":
                sparse_unembed_rows = n
                groups.add("unembed")
            elif k == "es.unembed.rows":
                continue
            else:
                dense_tensors += 1
                total_params += n
                if ".router" in k:
                    groups.add("routers")
                elif "gate" in k or "message_queries" in k:
                    groups.add("gates")
                elif ".wo" in k:
                    groups.add("wo")
                elif ".wproj" in k:
                    groups.add("wproj")
        return {
            "dense_tensors": dense_tensors,
            "total_params": total_params,
            "sparse_unembed_rows": sparse_unembed_rows,
            "target_groups": sorted(groups),
        }
    except Exception:
        return {}


def _load_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_jsonl_safe(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
    except Exception:
        pass
    return out


def list_overlays(repo_dir: Path) -> list[dict[str, Any]]:
    es_runs = repo_dir / "es_runs"
    if not es_runs.exists():
        return []
    items: list[dict[str, Any]] = []
    for sf in sorted(es_runs.rglob("*.safetensors"), key=lambda p: p.stat().st_mtime, reverse=True):
        if sf.name.startswith("_tmp"):
            continue
        run_dir = sf.parent
        rel_path = str(sf.relative_to(repo_dir))
        stat = sf.stat()
        summary = read_safetensors_summary(sf)
        report = (
            _load_json_safe(run_dir / "overnight_report.json")
            or _load_json_safe(run_dir / "rsi_report.json")
            or _load_json_safe(run_dir / "report.json")
        )
        history = _load_jsonl_safe(run_dir / "overnight_log.jsonl") or _load_jsonl_safe(run_dir / "es_log.jsonl")

        is_best = "best" in sf.stem or "evolved" in sf.stem
        items.append(
            {
                "id": rel_path,
                "name": f"{run_dir.name}/{sf.name}",
                "run_name": run_dir.name,
                "filename": sf.name,
                "path": str(sf),
                "rel_path": rel_path,
                "size_mb": round(stat.st_size / (1024 * 1024), 1),
                "mtime": stat.st_mtime,
                "is_best": is_best,
                **summary,
                "report": report,
                "history": history,
            }
        )
    return items


def list_skills(repo_dir: Path) -> list[dict[str, Any]]:
    skills_dir = repo_dir / "tools" / "es" / "skills"
    out: list[dict[str, Any]] = []
    if skills_dir.exists():
        for jf in sorted(skills_dir.glob("*.json")):
            data = _load_json_safe(jf)
            if not data:
                continue
            out.append(
                {
                    "id": jf.stem,
                    "name": data.get("name", jf.stem),
                    "binary": data.get("binary", ""),
                    "description": data.get("description", ""),
                    "path": str(jf),
                    "rel_path": str(jf.relative_to(repo_dir)),
                    "skill_tokens": data.get("skill_tokens", []),
                    "num_distill_traces": len(data.get("distill_traces", [])),
                    "num_train_scenarios": len(data.get("train_scenarios", [])),
                    "num_eval_scenarios": len(data.get("eval_scenarios", [])),
                }
            )
    return out
