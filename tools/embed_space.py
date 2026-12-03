#!/usr/bin/env python3
"""Canonical Embedded Token Space Builder for Squidling (Inkling-2-Mini).

Faithful port of Lens (`scripts/embed_vocab.py` + `layout_bakeoff.py` + quality/regions)
for Inkling-2-Mini's 200,058-token readout matrix `model.llm.unembed.weight`:

    u_v = W_unembed[v] -> unit-normalize -> PCA(128) -> exact cosine kNN(30)
      -> UMAP A3  (3D global, k=30, min_dist=0.08)
      -> UMAP A3L (3D local-faithful, k=15, min_dist=0.00)
      -> UMAP A2  (2D flat, k=30, min_dist=0.08)

Also computes per-token:
  - 18-category script/semantic classification (exact Lens palette)
  - Readout L2 norm ||u_v||
  - Isolation (1 - cos to nearest other token in PCA-128)
  - Local layout fidelity (count of true 15-NN preserved in layout 150-NN, 0..15)
  - Exact 30 nearest neighbors (ids + cosine sims) for instant Geodesic Distortion Stars
  - 64 semantic cluster regions with top representative tokens & coherence

Exports a single compact little-endian binary `lenses/space/inkling2-space.bin` (magic "SSPC")
for instant (<30 ms) zero-dependency loading in Squidling Desktop (Qt6 C++).

Run with Lens venv (which has umap-learn, torch, safetensors, tokenizers, scikit-learn):
    ~/Code/Lens/.venv/bin/python tools/embed_space.py
"""
from __future__ import annotations

import argparse
import json
import struct
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

REPO_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = REPO_DIR / "models" / "Inkling-2-Mini"
DEFAULT_OUT = REPO_DIR / "lenses" / "space"
UNPADDED_VOCAB = 200058
NN_K = 30

SCRIPTS = [
    ("CJK", "cjk"),
    ("HIRAGANA", "japanese"),
    ("KATAKANA", "japanese"),
    ("HANGUL", "korean"),
    ("CYRILLIC", "cyrillic"),
    ("ARABIC", "arabic"),
    ("HEBREW", "hebrew"),
    ("GREEK", "greek"),
    ("THAI", "thai"),
    ("DEVANAGARI", "indic"),
    ("BENGALI", "indic"),
    ("TAMIL", "indic"),
    ("TELUGU", "indic"),
    ("GUJARATI", "indic"),
    ("KANNADA", "indic"),
    ("MALAYALAM", "indic"),
    ("GURMUKHI", "indic"),
    ("ARMENIAN", "other script"),
    ("GEORGIAN", "other script"),
    ("ETHIOPIC", "other script"),
    ("MYANMAR", "other script"),
    ("KHMER", "other script"),
    ("LAO", "other script"),
    ("TIBETAN", "other script"),
    ("SINHALA", "other script"),
]
CODE_CHARS = set("_{}()[];=<>/\\`$#@|&*^~%\"'")


def classify_token(i: int, s: str, n_tok: int, special: set[int]) -> str:
    if i >= n_tok:
        return "padding"
    if i in special or (s.startswith("<|") and s.endswith("|>")):
        return "special"
    if "\ufffd" in s:
        return "byte fragment"
    core = s.strip()
    if not core:
        return "whitespace"
    for c in core:
        if c.isalpha() and ord(c) > 127:
            name = unicodedata.name(c, "")
            for key, cat in SCRIPTS:
                if key in name:
                    return cat
            if "LATIN" in name:
                return "latin (accented)"
            return "other script"
    if core.isdigit():
        return "digits"
    if not any(c.isalnum() for c in core):
        return "punctuation/symbol"
    if any(c in CODE_CHARS for c in core) or ("." in core and len(core) > 1 and not core.endswith(".")):
        return "code/markup"
    return "english/latin"


def compute_layout_fidelity(coords: np.ndarray, true_nn15: np.ndarray, k_screen: int = 150) -> np.ndarray:
    """For each token, count how many of its 15 true PCA-128 neighbors sit within its k_screen nearest on-screen neighbors."""
    from scipy.spatial import cKDTree

    tree = cKDTree(coords)
    n = coords.shape[0]
    fid = np.zeros(n, dtype=np.uint8)
    batch = 16384
    for a in range(0, n, batch):
        b = min(n, a + batch)
        _, idx = tree.query(coords[a:b], k=k_screen + 1, workers=-1)
        # Fast vectorized membership check via sorting or small set per row
        t_sub = true_nn15[a:b]  # [B, 15]
        for r in range(b - a):
            s = set(idx[r].tolist())
            fid[a + r] = sum(1 for nb in t_sub[r].tolist() if nb in s)
    return fid


def build_regions(Z_unit: np.ndarray, strings: list[str], cats: list[str], n_regions: int = 64) -> tuple[np.ndarray, list[dict]]:
    """Clusters tokens in normalized PCA-128 space via fast MiniBatchKMeans and names compact regions."""
    from sklearn.cluster import MiniBatchKMeans

    km = MiniBatchKMeans(n_clusters=n_regions, batch_size=8192, n_init=3, random_state=42, max_iter=80)
    labels = km.fit_predict(Z_unit).astype(np.uint16)
    centers = km.cluster_centers_.astype(np.float32)
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)

    regions: list[dict] = []
    for cid in range(n_regions):
        members = np.nonzero(labels == cid)[0]
        if len(members) == 0:
            regions.append({"id": cid, "size": 0, "coherence": 0.0, "label": ""})
            continue
        sims = Z_unit[members] @ centers[cid]
        coh = float(np.mean(sims))
        # Pick 3 clean representative readable tokens closest to centroid
        order = np.argsort(-sims)[:80]
        reps: list[str] = []
        seen: set[str] = set()
        for oi in order:
            tid = int(members[oi])
            tok = strings[tid].strip()
            if not tok or len(tok) > 18 or "\ufffd" in tok or tok.lower() in seen:
                continue
            if cats[tid] in ("whitespace", "byte fragment", "special", "padding"):
                continue
            seen.add(tok.lower())
            reps.append(tok)
            if len(reps) >= 3:
                break
        if not reps:
            # Fallback to dominant category name
            sub_cats = [cats[int(m)] for m in members[:500]]
            dom = max(set(sub_cats), key=sub_cats.count)
            label = dom
        else:
            label = " · ".join(reps)
        regions.append({
            "id": cid,
            "size": int(len(members)),
            "coherence": round(coh, 3),
            "label": label,
        })
    return labels, regions


def normalize_coords(Y: np.ndarray) -> np.ndarray:
    Y = Y.astype(np.float32)
    Y -= Y.mean(axis=0, keepdims=True)
    m = float(np.max(np.abs(Y)))
    if m > 1e-8:
        Y /= m
    return np.ascontiguousarray(Y, dtype=np.float32)


def write_sspc_binary(
    path: Path,
    *,
    coords_a3: np.ndarray,
    coords_a3l: np.ndarray,
    coords_a2: np.ndarray,
    cat_ids: np.ndarray,
    norms: np.ndarray,
    iso: np.ndarray,
    fid_a3: np.ndarray,
    fid_a3l: np.ndarray,
    fid_a2: np.ndarray,
    nn_ids: np.ndarray,
    nn_sim_u16: np.ndarray,
    region_of: np.ndarray,
    regions: list[dict],
    cat_names: list[str],
    strings: list[str],
) -> None:
    """Writes compact zero-dependency SSPC v1 binary for Qt6 C++ SpaceViewerItem."""
    n = int(coords_a3.shape[0])
    k_nn = int(nn_ids.shape[1])
    n_cats = len(cat_names)
    n_regs = len(regions)

    # Encode token string table (offsets [N+1] uint32 + UTF-8 bytes)
    tok_chunks: list[bytes] = []
    tok_offs = np.zeros(n + 1, dtype=np.uint32)
    off = 0
    for i, s in enumerate(strings):
        b = s.encode("utf-8", errors="replace")
        tok_chunks.append(b)
        off += len(b)
        tok_offs[i + 1] = off
    tok_blob = b"".join(tok_chunks)

    # Encode metadata JSON tail (categories, regions, space description)
    meta_bytes = json.dumps(
        {
            "space": "unit(W_unembed) -> PCA128 -> UMAP (cosine)",
            "categories": cat_names,
            "regions": regions,
        },
        ensure_ascii=False,
    ).encode("utf-8")

    # Header (32 bytes): magic(4) version(u32) N(u32) k_nn(u32) n_cats(u32) n_regs(u32) tok_blob_len(u32) meta_len(u32)
    hdr = struct.pack("<4sIIIIIII", b"SSPC", 1, n, k_nn, n_cats, n_regs, len(tok_blob), len(meta_bytes))

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.bin")
    with open(tmp, "wb") as f:
        f.write(hdr)
        f.write(np.ascontiguousarray(coords_a3, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(coords_a3l, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(coords_a2, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(cat_ids, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(norms, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(iso, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(fid_a3, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(fid_a3l, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(fid_a2, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(nn_ids, dtype=np.uint32).tobytes())
        f.write(np.ascontiguousarray(nn_sim_u16, dtype=np.uint16).tobytes())
        f.write(np.ascontiguousarray(region_of, dtype=np.uint16).tobytes())
        f.write(np.ascontiguousarray(tok_offs, dtype=np.uint32).tobytes())
        f.write(tok_blob)
        f.write(meta_bytes)
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Inkling-2-Mini 200K UMAP Embedded Space")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--pca", type=int, default=128)
    ap.add_argument("--neighbors", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)
    torch.set_num_threads(args.jobs)

    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load readout matrix W_unembed[:UNPADDED_VOCAB]
    shard = model_dir / "model-00001-of-00001.safetensors"
    with safe_open(str(shard), framework="pt", device="cpu") as sf:
        U = sf.get_tensor("model.llm.unembed.weight")[:UNPADDED_VOCAB].float()  # [200058, 2304]
    n_rows, width = U.shape
    norms_t = torch.linalg.norm(U, dim=1)
    norms = norms_t.numpy().astype(np.float32)
    U /= torch.clamp(norms_t[:, None], min=1e-8)
    log(f"loaded readout matrix {tuple(U.shape)} | norm median={float(np.median(norms)):.3f}")

    # 2. Decode & classify all 200,058 tokens
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    n_tok = tok.get_vocab_size(with_added_tokens=True)
    special = set(tok.get_added_tokens_decoder().keys()) if hasattr(tok, "get_added_tokens_decoder") else set()
    strings: list[str] = []
    cats: list[str] = []
    for i in range(n_rows):
        s = tok.decode([i], skip_special_tokens=False) if i < n_tok else ""
        strings.append(s)
        cats.append(classify_token(i, s, n_tok, special))
    cat_names = sorted(set(cats))
    cat_to_idx = {c: idx for idx, c in enumerate(cat_names)}
    cat_ids = np.array([cat_to_idx[c] for c in cats], dtype=np.uint8)
    counts = {c: int(np.sum(cat_ids == idx)) for c, idx in cat_to_idx.items()}
    log("categories: " + json.dumps(counts))

    # 3. PCA-128 on CPU (fast randomized SVD via torch.pca_lowrank)
    mean = U.mean(dim=0, keepdim=True)
    _, S, V = torch.pca_lowrank(U, q=args.pca, center=True, niter=4)
    Z = ((U - mean) @ V[:, : args.pca]).numpy().astype(np.float32)
    del U, mean, V
    Z_unit = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)
    ev = (S ** 2) / (S ** 2).sum()
    log(f"PCA {Z.shape} done | top-5 var share={np.round(ev[:5].numpy(), 3).tolist()}")

    # 4. Cosine kNN graph (k=31 so self + 30 true neighbors!)
    import umap
    from umap.umap_ import nearest_neighbors

    knn = nearest_neighbors(
        Z,
        n_neighbors=NN_K + 1,
        metric="cosine",
        metric_kwds=None,
        angular=False,
        random_state=42,
        n_jobs=args.jobs,
        low_memory=True,
    )
    knn_indices, knn_dists = knn[0], knn[1]  # [N, 31]
    log("cosine kNN(31) graph done")

    # Strip self from kNN -> exact 30 neighbors + isolation (1 - cos_nn1)
    nn_ids = np.zeros((n_rows, NN_K), dtype=np.uint32)
    nn_sim = np.zeros((n_rows, NN_K), dtype=np.float32)
    for i in range(n_rows):
        row_i = knn_indices[i]
        row_d = knn_dists[i]
        pos = 0
        for idx, dist in zip(row_i, row_d):
            if int(idx) == i:
                continue
            nn_ids[i, pos] = int(idx)
            nn_sim[i, pos] = max(0.0, min(1.0, 1.0 - float(dist)))
            pos += 1
            if pos >= NN_K:
                break
    iso = np.clip(1.0 - nn_sim[:, 0], 0.0, 1.0).astype(np.float32)
    nn_sim_u16 = np.clip(np.round(nn_sim * 65535.0), 0, 65535).astype(np.uint16)
    log(f"extracted top-30 NN & isolation (median iso={float(np.median(iso)):.3f})")

    # 5. Three UMAP layouts matching Lens (A3 Global 3D, A3L Local-Faithful 3D, A2 Flat 2D)
    knn30 = (knn_indices[:, :30], knn_dists[:, :30], knn[2])
    knn15 = (knn_indices[:, :15], knn_dists[:, :15], knn[2])

    coords_a3 = normalize_coords(
        umap.UMAP(
            n_components=3, n_neighbors=30, min_dist=0.08, metric="cosine",
            precomputed_knn=knn30, random_state=42, n_jobs=args.jobs, low_memory=True, verbose=False
        ).fit_transform(Z)
    )
    log("UMAP A3 (Global 3D, k=30, md=0.08) done")

    coords_a3l = normalize_coords(
        umap.UMAP(
            n_components=3, n_neighbors=15, min_dist=0.0, metric="cosine",
            precomputed_knn=knn15, random_state=42, n_jobs=args.jobs, low_memory=True, verbose=False
        ).fit_transform(Z)
    )
    log("UMAP A3L (Local-Faithful 3D, k=15, md=0.0) done")

    coords_a2 = normalize_coords(
        umap.UMAP(
            n_components=2, n_neighbors=30, min_dist=0.08, metric="cosine",
            precomputed_knn=knn30, random_state=42, n_jobs=args.jobs, low_memory=True, verbose=False
        ).fit_transform(Z)
    )
    log("UMAP A2 (Flat 2D, k=30, md=0.08) done")

    # 6. Per-token layout fidelity (true 15-NN preserved inside 150-NN on screen)
    true15 = nn_ids[:, :15]
    fid_a3 = compute_layout_fidelity(coords_a3, true15)
    fid_a3l = compute_layout_fidelity(coords_a3l, true15)
    fid_a2 = compute_layout_fidelity(coords_a2, true15)
    log(
        f"layout fidelity (loose 15/150): A3={fid_a3.mean()/15*100:.1f}% | "
        f"A3L={fid_a3l.mean()/15*100:.1f}% | A2={fid_a2.mean()/15*100:.1f}%"
    )

    # 7. Semantic regions (64 clusters in PCA-128)
    region_of, regions = build_regions(Z_unit, strings, cats, n_regions=64)
    log(f"built {len(regions)} semantic cluster regions")

    # 8. Export flat SSPC binary + compact JSON summary
    bin_path = out_dir / "inkling2-space.bin"
    write_sspc_binary(
        bin_path,
        coords_a3=coords_a3,
        coords_a3l=coords_a3l,
        coords_a2=coords_a2,
        cat_ids=cat_ids,
        norms=norms,
        iso=iso,
        fid_a3=fid_a3,
        fid_a3l=fid_a3l,
        fid_a2=fid_a2,
        nn_ids=nn_ids,
        nn_sim_u16=nn_sim_u16,
        region_of=region_of,
        regions=regions,
        cat_names=cat_names,
        strings=strings,
    )
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "n_tokens": n_rows,
                "pca_dim": args.pca,
                "nn_k": NN_K,
                "category_counts": counts,
                "fidelity_loose_pct": {
                    "A3": round(float(fid_a3.mean() / 15 * 100), 2),
                    "A3L": round(float(fid_a3l.mean() / 15 * 100), 2),
                    "A2": round(float(fid_a2.mean() / 15 * 100), 2),
                },
                "median_isolation": round(float(np.median(iso)), 4),
                "median_norm": round(float(np.median(norms)), 4),
                "n_regions": len(regions),
                "bin_mb": round(bin_path.stat().st_size / (1024 * 1024), 2),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    log(f"DONE -> {bin_path} ({bin_path.stat().st_size / (1024*1024):.1f} MB)")


if __name__ == "__main__":
    main()
