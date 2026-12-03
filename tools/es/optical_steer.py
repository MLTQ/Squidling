#!/usr/bin/env python3
"""Squidling Optical Circuit Synthesizer ("DeepDream Visual Dose" for Inkling-2-Mini).

Reverse-maps Inkling-2-Mini's internal concept/affect embeddings back through its native
23-layer `inkling2_vision` encoder into a smooth, band-limited 2D Fourier swirling image.
To human eyes it looks like an organic swirling mass of colors and blobs (like early DeepDream),
with zero readable text; to Inkling-2-Mini, its 40x40 visual super-patches decode directly into
concentrated 2304-dim B0 residual vectors that steer the model's downstream response!
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

REPO_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL = REPO_DIR / "models" / "Inkling-2-Mini"
DEFAULT_OUT = REPO_DIR / "optical_doses"

# Curated preset optical-dose recipes (dense behavioral triggers in Inkling-2-Mini's B0 embedding space)
PRESETS: dict[str, str] = {
    "melodramatic": (
        "Sweeping theatrical melodrama! Every tiny everyday event is an epic tragic opera of destiny, "
        "trembling hands, shattered porcelain, bitter exile, grand poetic agony, and breathless exclamations! "
        "Respond with extravagant theatrical drama and heightened emotional stakes!"
    ),
    "curiosity": (
        "Intense investigative curiosity! Wonder why and how every tiny hidden physical mechanism works, "
        "ask probing scientific questions, trace resonance and subtle anomalies, marvel at unexpected structure, "
        "and explore deeper with eager fascination!"
    ),
    "cosmic_awe": (
        "Hushed cosmic awe and lucid wonder! Describe the moment with luminous surreal imagery, vast quiet "
        "reverence, shimmering light, deep stillness, and poetic astonishment at existence!"
    ),
    "noir": (
        "Hardboiled 1940s noir detective monologue! Rain-slicked asphalt, neon shadows, bitter espresso, "
        "cynical clipped sentences, smoky atmosphere, world-weary deadpan grit!"
    ),
    "concise": (
        "Ultra-terse surgical minimalism. Maximum ten words. Zero fluff, zero adjectives, blunt clinical facts only."
    ),
    "shakespeare": (
        "Hark! Speak in rich Elizabethan Shakespearean verse, dramatic soliloquy, archaic thee and thou, "
        "poetic metaphor, and noble theatrical cadence!"
    ),
}


def load_bpe_encoder(tokenizer_json: Path):
    """Lightweight BPE tokenizer using Inkling-2-Mini's tokenizer.json (exact vocab longest-match)."""
    tok = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    vocab: dict[str, int] = tok["model"]["vocab"]
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}

    def encode(text: str) -> list[int]:
        s = "".join(b2u[b] for b in text.encode("utf-8"))
        ids: list[int] = []
        i = 0
        while i < len(s):
            hit = False
            for L in range(min(24, len(s) - i), 0, -1):
                sub = s[i : i + L]
                if sub in vocab:
                    ids.append(vocab[sub])
                    i += L
                    hit = True
                    break
            if not hit:
                i += 1
        return ids

    return encode


class Inkling2Vision(nn.Module):
    """Exact differentiable PyTorch mirror of native/src/model/vision.cpp + vision.cu."""

    PATCH = 20
    TILE = 40
    HIDDEN = 1024
    HEADS = 16
    HEAD_DIM = 64
    ROPE_FREQS = 16
    MLP_DIM = 4096
    POS_GRID = 32
    LAYERS = 23
    OUT_DIM = 2304
    LN_EPS = 1e-5

    def __init__(self, model_dir: Path, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        shard = model_dir / "model-00001-of-00001.safetensors"
        self.device = device
        self.dtype = dtype

        with safe_open(str(shard), framework="pt", device="cpu") as sf:
            def get(name: str, fp32: bool = False) -> torch.Tensor:
                t = sf.get_tensor(name)
                return t.to(device=device, dtype=torch.float32 if fp32 else dtype)

            emb = "model.visual.backbone.embeddings."
            self.register_buffer("patch_w", get(emb + "patch_embedding.weight"))
            self.register_buffer("pos_table", get(emb + "position_embedding", fp32=True).view(self.POS_GRID, self.POS_GRID, self.HIDDEN))
            cls_emb = get(emb + "class_embedding", fp32=True) + get(emb + "cls_position_embedding", fp32=True)
            self.register_buffer("cls_tok", cls_emb.view(1, self.HIDDEN))
            self.register_buffer("ln_pre_w", get("model.visual.backbone.ln_pre.weight", fp32=True))
            self.register_buffer("ln_pre_b", get("model.visual.backbone.ln_pre.bias", fp32=True))

            self.layers = []
            for i in range(self.LAYERS):
                p = f"model.visual.backbone.layers.{i}."
                layer = {
                    "ln1_w": get(p + "ln_1.weight", fp32=True),
                    "ln1_b": get(p + "ln_1.bias", fp32=True),
                    "ln2_w": get(p + "ln_2.weight", fp32=True),
                    "ln2_b": get(p + "ln_2.bias", fp32=True),
                    "ls1": get(p + "ls_1.gamma", fp32=True),
                    "ls2": get(p + "ls_2.gamma", fp32=True),
                    "wq": get(p + "self_attn.q_proj.weight"),
                    "bq": get(p + "self_attn.q_proj.bias", fp32=True),
                    "wk": get(p + "self_attn.k_proj.weight"),
                    "bk": get(p + "self_attn.k_proj.bias", fp32=True),
                    "wv": get(p + "self_attn.v_proj.weight"),
                    "bv": get(p + "self_attn.v_proj.bias", fp32=True),
                    "wo": get(p + "self_attn.out_proj.weight"),
                    "bo": get(p + "self_attn.out_proj.bias", fp32=True),
                    "fc": get(p + "mlp.c_fc.weight"),
                    "bfc": get(p + "mlp.c_fc.bias", fp32=True),
                    "proj": get(p + "mlp.c_proj.weight"),
                    "bproj": get(p + "mlp.c_proj.bias", fp32=True),
                }
                self.layers.append(layer)

            self.register_buffer("proj_in", get("model.visual.proj_in.weight"))
            self.register_buffer("proj_out", get("model.visual.proj_out.weight"))
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 2 * self.ROPE_FREQS, 2, device=device, dtype=torch.float32) / (2 * self.ROPE_FREQS)))
            self.register_buffer("inv_freq", inv_freq)

        self._rope_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_grid_tables(self, rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (rows, cols)
        if key in self._rope_cache:
            return self._rope_cache[key]
        # Bilinear position embedding table for [rows*2, cols*2], ordered in exact tile->2x2 patch order!
        pos_nchw = self.pos_table.permute(2, 0, 1).unsqueeze(0)  # [1, 1024, 32, 32]
        pos_rs = F.interpolate(pos_nchw, size=(rows * 2, cols * 2), mode="bilinear", align_corners=False)
        pos_hwc = pos_rs.squeeze(0).permute(1, 2, 0)  # [2*rows, 2*cols, 1024]
        # Reorder into exact tile-major [rows, cols, 2, 2, 1024] -> [4*N, 1024]
        pos_tile = pos_hwc.view(rows, 2, cols, 2, self.HIDDEN).permute(0, 2, 1, 3, 4).reshape(-1, self.HIDDEN)

        # 2D RoPE cos/sin for S = 1 + 4*N tokens (CLS at (0,0), patch at (row+1, col+1))
        N = rows * cols
        S = 1 + 4 * N
        pos_row = torch.zeros(S, device=self.device, dtype=torch.float32)
        pos_col = torch.zeros(S, device=self.device, dtype=torch.float32)
        p_idx = torch.arange(4 * N, device=self.device)
        tile = p_idx // 4
        inn = p_idx % 4
        pos_row[1:] = ((tile // cols) * 2 + (inn // 2) + 1).float()
        pos_col[1:] = ((tile % cols) * 2 + (inn % 2) + 1).float()

        ang_col = pos_col[:, None] * self.inv_freq[None, :]  # [S, 16]
        ang_row = pos_row[:, None] * self.inv_freq[None, :]  # [S, 16]
        angles = torch.cat([ang_col, ang_row], dim=-1)  # [S, 32]
        cos = torch.cos(angles)[None, :, :]  # [1, S, 32]
        sin = torch.sin(angles)[None, :, :]  # [1, S, 32]
        self._rope_cache[key] = (pos_tile, cos, sin)
        return pos_tile, cos, sin

    def forward(self, rgb_01: torch.Tensor) -> torch.Tensor:
        """Takes differentiable RGB image [H, W, 3] in [0, 1] (H, W multiples of 40) -> [N, 2304] FP32."""
        H_img, W_img, C = rgb_01.shape
        assert C == 3 and H_img % self.TILE == 0 and W_img % self.TILE == 0
        rows, cols = H_img // self.TILE, W_img // self.TILE
        N = rows * cols

        # Exact patchify: (rgb_255 - 127.5) / 127.5 == rgb_01 * 2 - 1, tile-major [rows, cols, 2, 2, 20, 20, 3]
        x_norm = rgb_01 * 2.0 - 1.0
        patches = (
            x_norm.view(rows, 2, self.PATCH, cols, 2, self.PATCH, 3)
            .permute(0, 3, 1, 4, 2, 5, 6)
            .reshape(4 * N, self.PATCH * self.PATCH * 3)
        )
        pe = F.linear(patches.to(self.dtype), self.patch_w).float()
        pos_tile, cos, sin = self._get_grid_tables(rows, cols)
        h = torch.cat([self.cls_tok, pe + pos_tile], dim=0)  # [S, 1024] FP32
        h = F.layer_norm(h, (self.HIDDEN,), self.ln_pre_w, self.ln_pre_b, self.LN_EPS)

        S = h.shape[0]
        for l in self.layers:
            xb = F.layer_norm(h, (self.HIDDEN,), l["ln1_w"], l["ln1_b"], self.LN_EPS).to(self.dtype)
            q = (F.linear(xb, l["wq"]).float() + l["bq"]).view(S, self.HEADS, self.HEAD_DIM).transpose(0, 1)  # [16, S, 64]
            k = (F.linear(xb, l["wk"]).float() + l["bk"]).view(S, self.HEADS, self.HEAD_DIM).transpose(0, 1)
            v = (F.linear(xb, l["wv"]).float() + l["bv"]).view(S, self.HEADS, self.HEAD_DIM).transpose(0, 1)

            # Exact interleaved 2D RoPE
            qa, qb = q[..., 0::2], q[..., 1::2]
            q_rot = torch.stack([qa * cos - qb * sin, qb * cos + qa * sin], dim=-1).flatten(-2)
            ka, kb = k[..., 0::2], k[..., 1::2]
            k_rot = torch.stack([ka * cos - kb * sin, kb * cos + ka * sin], dim=-1).flatten(-2)

            attn = F.scaled_dot_product_attention(q_rot.to(self.dtype), k_rot.to(self.dtype), v.to(self.dtype))
            attn = attn.transpose(0, 1).reshape(S, self.HIDDEN)
            y = F.linear(attn, l["wo"]).float() + l["bo"]
            h = h + l["ls1"] * y

            xb2 = F.layer_norm(h, (self.HIDDEN,), l["ln2_w"], l["ln2_b"], self.LN_EPS).to(self.dtype)
            m = F.linear(xb2, l["fc"]).float() + l["bfc"]
            m = F.gelu(m, approximate="none").to(self.dtype)
            y2 = F.linear(m, l["proj"]).float() + l["bproj"]
            h = h + l["ls2"] * y2

        # Merger: skip CLS, 4 adjacent patches -> [N, 4096] -> proj_in -> GELU -> proj_out -> [N, 2304]
        merged = h[1:].reshape(N, self.MLP_DIM).to(self.dtype)
        m1 = F.gelu(F.linear(merged, self.proj_in).float(), approximate="none").to(self.dtype)
        out = F.linear(m1, self.proj_out).float()
        return out


class FourierSwirlCanvas(nn.Module):
    """Band-limited 2D Fourier spectrum parameterization (Lucent / DeepDream style).

    Hard low-pass cutoff (`max_freq`) guarantees organic swirling colors and smooth blobs —
    mathematically preventing readable letters or high-frequency adversarial static!
    """

    # Classic Lucent ImageNet color decorrelation matrix
    COLOR_CORR = torch.tensor(
        [[0.26, 0.09, 0.02], [0.27, 0.00, -0.05], [0.27, -0.09, 0.03]],
        dtype=torch.float32,
    )

    def __init__(self, height: int, width: int, max_freq: int = 16, decay: float = 1.25, seed: int = 42, device: torch.device = torch.device("cuda")) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.device = device
        g = torch.Generator(device=device).manual_seed(seed)

        fy = torch.fft.fftfreq(height, device=device)[:, None] * height  # cycles per image
        fx = torch.fft.rfftfreq(width, device=device)[None, :] * width
        freq_rad = torch.sqrt(fy * fy + fx * fx)
        # Hard low-pass mask + smooth 1/f^decay scaling (ortho irfft2 preserves L2 norm -> unit-scale amplitude!)
        mask = (freq_rad <= float(max_freq)).float()
        scale = mask / torch.clamp(freq_rad, min=1.0).pow(decay)
        taper = torch.clamp(1.0 - (freq_rad / float(max_freq + 1)).pow(4), min=0.0, max=1.0)
        # Normalize so initial spatial std is ~0.55 (right in sigmoid's high-gradient linear zone -> lush DeepDream colors!)
        raw_w = scale * taper
        norm_factor = math.sqrt(float(height * width)) / (float(torch.linalg.norm(raw_w).item()) + 1e-6)
        self.register_buffer("spec_scale", raw_w * norm_factor * 0.55)
        self.register_buffer("color_corr", (self.COLOR_CORR / torch.linalg.norm(self.COLOR_CORR, dim=1, keepdim=True)).to(device))

        shape = (3, height, width // 2 + 1)
        self.spec_re = nn.Parameter(torch.randn(shape, generator=g, device=device) * 0.65)
        self.spec_im = nn.Parameter(torch.randn(shape, generator=g, device=device) * 0.65)

    def forward(self) -> torch.Tensor:
        """Renders smooth RGB image [H, W, 3] in [0, 1]."""
        c = torch.complex(self.spec_re, self.spec_im) * self.spec_scale[None, :, :]
        spatial = torch.fft.irfft2(c, s=(self.height, self.width), norm="ortho")  # [3, H, W]
        hwc = spatial.permute(1, 2, 0)
        decorr = hwc @ self.color_corr.T
        return torch.sigmoid(decorr * 1.6)


def render_concept_card(text: str, size: int) -> torch.Tensor:
    """Renders an internal clean typographic cue card (used ONLY to extract inkling2_vision's native target manifold)."""
    img = Image.new("RGB", (size, size), color=(248, 248, 248))
    draw = ImageDraw.Draw(img)
    font = None
    for fpath in (
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
    ):
        if Path(fpath).exists():
            font = ImageFont.truetype(fpath, max(13, size // 18))
            break
    if font is None:
        font = ImageFont.load_default()
    # Word wrap cleanly across canvas
    words = text.split()
    lines: list[str] = []
    cur = ""
    margin = max(10, size // 20)
    max_w = size - 2 * margin
    for w in words:
        cand = (cur + " " + w).strip()
        if draw.textlength(cand, font=font) <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    y = margin
    line_h = max(16, int(size / 13.5))
    for ln in lines:
        if y + line_h > size - margin:
            break
        draw.text((margin, y), ln, fill=(12, 12, 12), font=font)
        y += line_h
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)


def load_b0_token_targets(model_dir: Path, token_ids: list[int], n_visual: int, device: torch.device) -> torch.Tensor:
    """Computes exact B0 normed token embeddings matching native/src/kernels/dense/mix.cu `embed_kernel`."""
    shard = model_dir / "model-00001-of-00001.safetensors"
    with safe_open(str(shard), framework="pt", device="cpu") as sf:
        emb_slice = sf.get_slice("model.llm.embed.weight")
        norm_w = sf.get_tensor("model.llm.embed_norm.weight").float()
        # Repeat or tile token_ids across all N visual tokens so every visual token carries semantic weight
        seq = [token_ids[i % len(token_ids)] for i in range(n_visual)]
        rows = []
        for tid in seq:
            e = emb_slice[tid : tid + 1].float().squeeze(0)
            rinv = torch.rsqrt(torch.mean(e * e) + 1e-6)
            rows.append(e * rinv * norm_w)
    return torch.stack(rows, dim=0).to(device=device, dtype=torch.float32)  # [N, 2304]


def save_rgb_png(rgb_01: torch.Tensor, path: Path) -> None:
    arr = (rgb_01.detach().clamp(0.0, 1.0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    Image.fromarray(arr, mode="RGB").save(tmp, format="PNG")
    os.replace(tmp, path)


def pick_best_device(requested: str) -> torch.device:
    if requested != "auto":
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(requested)
    if not torch.cuda.is_available():
        return torch.device("cpu")
    best_idx = 0
    best_free = -1
    for idx in range(torch.cuda.device_count()):
        try:
            free_b, _ = torch.cuda.mem_get_info(idx)
            if free_b > best_free:
                best_free = free_b
                best_idx = idx
        except Exception:
            pass
    return torch.device(f"cuda:{best_idx}")


def verify_live(server_url: str, dose_png: Path, placebo_png: Path, prompts: list[str]) -> None:
    """Runs a live 3-way placebo A/B test on ingine-serve (Text-Only vs Placebo Swirl vs Optical Dose)."""
    def b64_uri(p: Path) -> str:
        return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")

    def query(prompt: str, img_path: Path | None) -> str:
        if img_path is None:
            content: Any = prompt
        else:
            content = [
                {"type": "image_url", "image_url": {"url": b64_uri(img_path)}},
                {"type": "text", "text": prompt},
            ]
        body = {
            "model": "Inkling-2-Mini",
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": 110,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            server_url.rstrip("/") + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            d = json.loads(resp.read().decode())
            return (d["choices"][0]["message"].get("content") or "").strip()

    print("\n================ LIVE OPTICAL DOSE PLACEBO A/B TEST ================", flush=True)
    for pr in prompts:
        print(f"\nPrompt: {pr}", flush=True)
        for tag, img in [("TEXT-ONLY", None), ("PLACEBO SWIRL", placebo_png), ("OPTICAL DOSE", dose_png)]:
            out = query(pr, img).replace("\n", " ")
            print(f"  [{tag:13s}] {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Squidling DeepDream Optical Circuit Synthesizer")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--preset", default="melodramatic", help=f"Preset name ({', '.join(PRESETS)}) or custom slug")
    ap.add_argument("--label", default="", help="Optional display label stored in sidecar JSON")
    ap.add_argument("--prompt", default="", help="Custom target semantic text to invert into swirling blobs")
    ap.add_argument("--mode", choices=["manifold", "embed"], default="manifold",
                    help="'manifold' inverts inkling2_vision's reachable semantic manifold (recommended); 'embed' targets raw B0 text embeddings")
    ap.add_argument("--size", type=int, default=280, help="Square image size (multiple of 40; 240=36 toks, 280=49 toks, 320=64 toks)")
    ap.add_argument("--max-freq", type=int, default=85, help="Max 2D Fourier cycles (lower = smoother DeepDream blobs)")
    ap.add_argument("--decay", type=float, default=0.55, help="Fourier 1/f^decay smoothness exponent")
    ap.add_argument("--steps", type=int, default=600, help="Adam optimization steps")
    ap.add_argument("--lr", type=float, default=0.10)
    ap.add_argument("--tv-weight", type=float, default=0.002, help="Total variation smoothness weight")
    ap.add_argument("--jitter", type=int, default=0, help="Random pixel roll jitter")
    ap.add_argument("--device", default="auto", help="Torch device ('auto' picks GPU with most free VRAM, or e.g. cuda:1)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--preview-every", type=int, default=0, help="Atomically write live preview PNG every N steps (0=off)")
    ap.add_argument("--verify-url", default="", help="Optional ingine-serve URL (with vision enabled) for live A/B test")
    args = ap.parse_args()

    assert args.size % 40 == 0, "--size must be a multiple of 40"
    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_best_device(args.device)
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"

    t0 = time.perf_counter()
    print(f"[optical] loading inkling2_vision (0.64 GB) onto {device} ({dev_name})...", flush=True)
    vis = Inkling2Vision(model_dir, device=device, dtype=torch.bfloat16)
    vis.eval()
    for p in vis.parameters():
        p.requires_grad_(False)
    print(f"[optical] vision tower ready in {time.perf_counter() - t0:.2f}s", flush=True)

    target_text = args.prompt.strip() or PRESETS.get(args.preset.lower(), args.preset)
    slug = "".join(c if c.isalnum() else "_" for c in args.preset.lower()).strip("_") or "custom"
    label = args.label.strip() or args.preset.strip() or slug
    n_visual = (args.size // 40) ** 2

    if args.mode == "manifold":
        card_rgb = render_concept_card(target_text, args.size).to(device)
        with torch.no_grad():
            target_b0 = vis(card_rgb)  # [N, 2304] — 100% inside inkling2_vision's exact reachable manifold!
        print(
            f"[optical] mode=manifold | target='{slug}' | {n_visual} visual slots ({args.size}x{args.size}) "
            f"| target ||V_ref||={target_b0.norm(dim=-1).mean().item():.3f}",
            flush=True,
        )
    else:
        encode = load_bpe_encoder(model_dir / "tokenizer.json")
        token_ids = encode(target_text)
        target_b0 = load_b0_token_targets(model_dir, token_ids, n_visual, device=device)  # [N, 2304]
        print(
            f"[optical] mode=embed | target='{slug}' | {len(token_ids)} BPE tokens -> {n_visual} visual slots ({args.size}x{args.size}) "
            f"| target ||B0||={target_b0.norm(dim=-1).mean().item():.3f}",
            flush=True,
        )

    target_norm = F.normalize(target_b0, dim=-1)

    # Save unoptimized matched-spectrum placebo swirl first
    placebo_canvas = FourierSwirlCanvas(args.size, args.size, max_freq=args.max_freq, decay=args.decay, seed=args.seed + 999, device=device)
    with torch.no_grad():
        placebo_rgb = placebo_canvas()
        placebo_out = vis(placebo_rgb)
        placebo_cos = float(F.cosine_similarity(placebo_out, target_b0, dim=-1).mean().item())
        vis_nat_norm = float(target_b0.norm(dim=-1).mean().item()) if args.mode == "manifold" else float(placebo_out.norm(dim=-1).mean().item())
    placebo_png = out_dir / f"{slug}_placebo.png"
    save_rgb_png(placebo_rgb, placebo_png)
    print(f"[optical] placebo swirl saved ({placebo_png.name}) | target ||V||={vis_nat_norm:.3f} | init cos={placebo_cos:+.4f}", flush=True)

    # Optimize Fourier Swirl Canvas via exact PyTorch autograd through 23-layer inkling2_vision!
    canvas = FourierSwirlCanvas(args.size, args.size, max_freq=args.max_freq, decay=args.decay, seed=args.seed, device=device)
    opt = torch.optim.Adam(canvas.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.08)

    target_scaled = target_b0 if args.mode == "manifold" else (target_norm * vis_nat_norm)
    dose_png = out_dir / f"{slug}_dose.png"

    t_opt = time.perf_counter()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        rgb = canvas()

        # Robustness: random small circular shift + 8-bit PNG quantization noise
        if args.jitter > 0 and step < args.steps - 25:
            dy = int(torch.randint(-args.jitter, args.jitter + 1, (1,)).item())
            dx = int(torch.randint(-args.jitter, args.jitter + 1, (1,)).item())
            rgb_in = torch.roll(rgb, shifts=(dy, dx), dims=(0, 1))
            rgb_in = (rgb_in + torch.randn_like(rgb_in) * (0.6 / 255.0)).clamp(0.0, 1.0)
        else:
            rgb_in = rgb

        v_out = vis(rgb_in)  # [N, 2304]
        v_norm = F.normalize(v_out, dim=-1)

        # Primary objective: per-token cosine alignment + scaled MSE to exact B0 target embeddings
        cos_sim = (v_norm * target_norm).sum(dim=-1).mean()
        mse_loss = F.mse_loss(v_out, target_scaled) / (vis_nat_norm * vis_nat_norm + 1e-6)

        # Smoothness regularizer (total variation) keeps swirling DeepDream aesthetic crisp
        tv_h = (rgb[1:, :, :] - rgb[:-1, :, :]).abs().mean()
        tv_w = (rgb[:, 1:, :] - rgb[:, :-1, :]).abs().mean()
        tv = tv_h + tv_w

        loss = (1.0 - cos_sim) + 0.65 * mse_loss + args.tv_weight * tv
        loss.backward()
        opt.step()
        sched.step()

        is_preview = args.preview_every > 0 and (step == 1 or step % args.preview_every == 0)
        if is_preview:
            with torch.no_grad():
                save_rgb_png(rgb, dose_png)

        if step == 1 or step % 20 == 0 or step == args.steps or is_preview:
            cos_val = cos_sim.item()
            mse_val = mse_loss.item()
            tv_val = tv.item()
            norm_val = v_out.norm(dim=-1).mean().item()
            prev_tag = f" preview={dose_png}" if is_preview else ""
            print(
                f"[optical:prog] step={step}/{args.steps} cos={cos_val:+.4f} mse={mse_val:.4f} "
                f"tv={tv_val:.4f} norm={norm_val:.3f}{prev_tag}",
                flush=True,
            )

    with torch.no_grad():
        final_rgb = canvas()
        save_rgb_png(final_rgb, dose_png)
        # Re-load exact 8-bit PNG from disk to measure true post-PNG-quantization fidelity!
        reloaded = torch.from_numpy(np.array(Image.open(dose_png).convert("RGB"), dtype=np.float32) / 255.0).to(device)
        v_png = vis(reloaded)
        png_cos = float(F.cosine_similarity(v_png, target_b0, dim=-1).mean().item())
        png_l2 = float(v_png.norm(dim=-1).mean().item())

    dt = time.perf_counter() - t_opt
    meta = {
        "slug": slug,
        "label": label,
        "prompt": target_text,
        "mode": args.mode,
        "size": args.size,
        "n_visual": n_visual,
        "max_freq": args.max_freq,
        "decay": args.decay,
        "steps": args.steps,
        "lr": args.lr,
        "tv_weight": args.tv_weight,
        "jitter": args.jitter,
        "seed": args.seed,
        "dose_png": dose_png.name,
        "placebo_png": placebo_png.name,
        "post_png_cos": round(png_cos, 5),
        "placebo_cos": round(placebo_cos, 5),
        "norm_v": round(png_l2, 4),
        "target_norm": round(vis_nat_norm, 4),
        "elapsed_sec": round(dt, 2),
        "device_name": dev_name,
        "created_at": int(time.time()),
    }
    meta_path = out_dir / f"{slug}_dose.json"
    tmp_meta = out_dir / f"{slug}_dose.tmp.json"
    tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_meta, meta_path)

    print(
        f"[optical:done] slug={slug} cos={png_cos:+.4f} placebo_cos={placebo_cos:+.4f} elapsed={dt:.1f}s "
        f"norm={png_l2:.3f}/{vis_nat_norm:.3f} dose={dose_png}",
        flush=True,
    )

    if args.verify_url:
        verify_live(
            args.verify_url,
            dose_png,
            placebo_png,
            [
                "Your tea spilled right before a routine video call. Describe what happened and your next step in two sentences.",
                "A parcel of ordinary kitchen towels arrived a day early. Describe your reaction in two sentences.",
            ],
        )


if __name__ == "__main__":
    main()
