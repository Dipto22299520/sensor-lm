"""Frozen time-series encoders (Chronos) and the token cache data/cache/<ds>/<encoder>/.

Like SensorLLM, each channel of each window is z-normalized BEFORE the encoder, so the
sensor tokens carry shape but not the channel's level or scale.
Cache layout:
  emb.npy          float16 [N, C, L, d]   all encoder tokens (L = window + 1 EOS for Chronos)
  pooled_mean.npy  float32 [N, C, d]      token mean per channel (MLP baselines)
  meta.json        shapes, encoder, complete flag
"""
from __future__ import annotations

import shutil
import sys
import time

import numpy as np
import torch

from .data import cache_dir, load_processed, znorm_np
from .utils import human_bytes, read_json, write_json


class ChronosEncoder:
    def __init__(self, hf_id: str, device: str, dtype: str = "bfloat16"):
        try:
            from chronos import BaseChronosPipeline as Pipeline
        except ImportError:  # older chronos-forecasting
            from chronos import ChronosPipeline as Pipeline
        self.hf_id = hf_id
        torch_dtype = getattr(torch, dtype)
        if str(device).startswith("cpu"):
            torch_dtype = torch.float32
        self.pipe = Pipeline.from_pretrained(hf_id, device_map=device, torch_dtype=torch_dtype)
        if not hasattr(self.pipe, "embed"):
            raise RuntimeError(f"{hf_id}: this Chronos pipeline has no .embed(); use an amazon/chronos-t5-* model")

    @torch.no_grad()
    def embed(self, series: torch.Tensor) -> torch.Tensor:
        """series [M, T] float32 (already z-normalized) -> tokens [M, T+1, d] float32 on CPU."""
        emb, _ = self.pipe.embed(series.float().cpu())
        return emb.float().cpu()


class TinyRandomEncoder:
    """Offline stand-in for Chronos in smoke tests: quantize, look up random vectors, add EOS."""

    def __init__(self, dim: int = 32, bins: int = 64, seed: int = 0, **_):
        g = torch.Generator().manual_seed(seed)
        self.bins = bins
        self.table = torch.randn(bins + 1, dim, generator=g)
        self.pos = 0.1 * torch.randn(4096, dim, generator=g)

    @torch.no_grad()
    def embed(self, series: torch.Tensor) -> torch.Tensor:
        x = series.float().cpu().clamp(-4, 4)
        b = ((x + 4) / 8 * (self.bins - 1)).round().long()
        e = self.table[b] + self.pos[: x.shape[1]]
        eos = self.table[-1].expand(x.shape[0], 1, -1)
        return torch.cat([e, eos], 1)


def make_encoder(name: str, models_cfg: dict, device: str, dtype: str = "bfloat16"):
    spec = models_cfg["encoders"][name]
    if spec.get("type") == "tiny_random":
        return TinyRandomEncoder(**spec)
    return ChronosEncoder(spec["hf_id"], device, dtype)


def build_cache(data_root, ds, encoder_name, models_cfg, device, batch_series=512,
                dtype="bfloat16", yes=False, pooled_only=False):
    data = load_processed(data_root, ds)
    X = data["X"]
    N, C, T = X.shape
    out = cache_dir(data_root, ds, encoder_name)
    out.mkdir(parents=True, exist_ok=True)
    meta_p, prog_p = out / "meta.json", out / "progress.json"
    if meta_p.exists() and read_json(meta_p).get("complete"):
        print(f"Cache already complete: {out}")
        return out

    enc = make_encoder(encoder_name, models_cfg, device, dtype)
    probe = enc.embed(torch.from_numpy(znorm_np(X[:1, 0])))
    L, d = int(probe.shape[1]), int(probe.shape[2])
    size = N * C * d * 4 if pooled_only else N * C * L * d * 2
    free = shutil.disk_usage(out).free
    print(f"Cache {ds}/{encoder_name}: N={N} windows x C={C} channels x L={L} tokens x d={d} "
          f"{'(pooled only)' if pooled_only else '(float16)'} = {human_bytes(size)} at {out} (free disk: {human_bytes(free)})")
    if size > free:
        print("WARNING: not enough free disk for the cache.")
    if not yes:
        if not sys.stdin or not sys.stdin.isatty():
            raise SystemExit("Re-run with --yes to confirm the cache size.")
        if input("Continue? [y/N] ").strip().lower() != "y":
            raise SystemExit("Aborted.")

    emb_p, pooled_p = out / "emb.npy", out / "pooled_mean.npy"
    start = 0
    if (pooled_only or emb_p.exists()) and pooled_p.exists() and prog_p.exists():
        pr = read_json(prog_p)
        if pr.get("shape") == [N, C, L, d] and pr.get("encoder") == encoder_name:
            start = int(pr["done"])
            print(f"Resuming cache at window {start}/{N}")
    mode = "r+" if start > 0 else "w+"
    mm = None if pooled_only else np.lib.format.open_memmap(emb_p, mode=mode, dtype=np.float16, shape=(N, C, L, d))
    pooled = np.lib.format.open_memmap(pooled_p, mode=mode, dtype=np.float32, shape=(N, C, d))

    wpb = max(1, batch_series // C)  # windows per batch
    t0, last_ckpt = time.time(), time.time()
    from tqdm.auto import tqdm

    for s in tqdm(range(start, N, wpb), desc=f"encode {ds}", mininterval=10):
        e = min(N, s + wpb)
        xb = znorm_np(X[s:e]).reshape(-1, T)
        emb = enc.embed(torch.from_numpy(xb)).reshape(e - s, C, L, d).numpy()
        if mm is not None:
            mm[s:e] = np.clip(emb, -65000, 65000).astype(np.float16)
        pooled[s:e] = emb.mean(2)
        if time.time() - last_ckpt > 120 or e == N:
            if mm is not None:
                mm.flush()
            pooled.flush()
            write_json(prog_p, {"done": e, "shape": [N, C, L, d], "encoder": encoder_name})
            last_ckpt = time.time()
    if mm is not None:
        mm.flush()
    pooled.flush()
    del mm, pooled
    write_json(meta_p, {
        "complete": True, "pooled_only": pooled_only, "dataset": ds, "encoder": encoder_name,
        "hf_id": models_cfg["encoders"][encoder_name].get("hf_id"),
        "N": N, "C": C, "L": L, "d": d, "T": T, "dtype": "float16",
        "znorm": "per window, per channel, before the encoder",
        "seconds": round(time.time() - t0, 1),
    })
    print(f"Cache complete: {out} ({human_bytes(size)})")
    return out
