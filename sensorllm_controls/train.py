"""Stage 1 (sensor-language alignment), stage 2 (classification) and the MLP baselines.

Checkpoint selection always uses the VALIDATION subjects (held-out training subjects);
the test split is evaluated once, with the selected checkpoint.
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import CONDITIONS, public_cfg
from .data import (TokenStore, cache_info, load_processed, make_splits, require_full_cache,
                   window_stats, znorm_torch)
from .encoders import make_encoder
from .llm import load_llm
from .metrics import classification_metrics
from .model import MLP, SensorLLM, count_trainable, trainable_state
from .prompts import TokenCache, assemble, render_parts, stage1_parts, stage2_parts
from .trends import describe_trend
from .utils import (Timer, append_jsonl, read_json, set_seed, torch_load, torch_save_atomic,
                    write_json)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


# ----------------------------------------------------------------------------- data


class ClsData(Dataset):
    """Stage-2 samples: (parts, encoder tokens or raw window, label)."""

    def __init__(self, idx, data, stats, meta, use_sensor, stats_mode, store=None, online=False,
                 shuffle_seed=0):
        self.idx = np.asarray(idx)
        self.X, self.y = data["X"], data["y"]
        self.mean, self.std = stats
        self.meta, self.use_sensor, self.stats_mode = meta, use_sensor, stats_mode
        self.store, self.online = store, online
        self.src = {int(j): int(j) for j in self.idx}
        if stats_mode == "shuffled":  # stats of another window of the same split
            perm = np.random.default_rng(shuffle_seed).permutation(self.idx)
            self.src = {int(j): int(k) for j, k in zip(self.idx, perm)}

    def __len__(self):
        return len(self.idx)

    def parts(self, j):
        k = self.src[j]
        stats = None if self.stats_mode == "none" else (self.mean[k], self.std[k])
        return stage2_parts(self.meta, self.use_sensor, stats)

    def __getitem__(self, i):
        j = int(self.idx[i])
        item = {"y": int(self.y[j]), "index": j, "parts": self.parts(j)}
        if self.use_sensor:
            if self.online:
                item["raw"] = torch.from_numpy(np.ascontiguousarray(self.X[j]))
            else:
                item["tokens"] = torch.from_numpy(np.array(self.store.arr[j], order="C", copy=True))
        return item


class TrendData(Dataset):
    """Stage-1 samples: one channel of one window + its trend description.

    Training: a fresh random channel per window each epoch. Validation: fixed channel.
    """

    def __init__(self, idx, data, meta, store=None, online=False, fixed=False, seed=0,
                 max_segments=6):
        self.idx = np.asarray(idx)
        self.X = data["X"]
        self.meta, self.store, self.online = meta, store, online
        self.fixed, self.seed, self.epoch = fixed, seed, 0
        self.max_segments = max_segments
        self.C = self.X.shape[1]

    def set_epoch(self, e):
        self.epoch = e

    def __len__(self):
        return len(self.idx)

    def channel(self, j):
        if self.fixed:
            return j % self.C
        return int(np.random.default_rng([self.seed, self.epoch, j]).integers(self.C))

    def parts(self, j):
        c = self.channel(j)
        ch = self.meta["channels"][c]
        text = describe_trend(self.X[j, c], self.meta["fs"], ch["desc"], self.max_segments)
        return stage1_parts(self.meta, c, text)

    def __getitem__(self, i):
        j = int(self.idx[i])
        c = self.channel(j)
        item = {"y": 0, "index": j, "parts": self.parts(j)}
        if self.online:
            item["raw"] = torch.from_numpy(np.ascontiguousarray(self.X[j, c:c + 1]))
        else:
            item["tokens"] = torch.from_numpy(np.array(self.store.arr[j, c:c + 1], order="C", copy=True))
        return item


class Collator:
    def __init__(self, tok, L, max_answer_tokens=None):
        self.tc = TokenCache(tok)
        self.L = L
        self.max_answer_tokens = max_answer_tokens

    def __call__(self, items):
        out = assemble([it["parts"] for it in items], self.tc, self.L, self.max_answer_tokens)
        out["y"] = torch.tensor([it["y"] for it in items], dtype=torch.long)
        out["index"] = torch.tensor([it["index"] for it in items], dtype=torch.long)
        if "tokens" in items[0]:
            out["tokens"] = torch.stack([it["tokens"] for it in items])
        if "raw" in items[0]:
            out["raw"] = torch.stack([it["raw"] for it in items])
        return out


class TokenGetter:
    """Encoder tokens for a batch: from the cache, or computed online by the frozen encoder."""

    def __init__(self, encoder=None):
        self.encoder = encoder

    def __call__(self, b, device):
        if "tokens" in b:
            return b["tokens"].to(device, non_blocking=True)
        if "raw" in b:
            raw = b["raw"].float()
            B, C, T = raw.shape
            emb = self.encoder.embed(znorm_torch(raw).reshape(B * C, T))
            return emb.reshape(B, C, emb.shape[1], emb.shape[2]).to(device, torch.float16)
        return None


def to_device(b, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) and k not in ("tokens", "raw") else v)
            for k, v in b.items()}


def make_loader(ds, batch_size, collate, shuffle, num_workers, seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available(), generator=g,
                      persistent_workers=False)


# ----------------------------------------------------------------------------- shared setup


def _ds_cfg(cfg, ds):
    return cfg["datasets_cfg"][ds]


def _online(hp, ds) -> bool:
    """online_encoder: true / false, or a list of datasets that run the encoder on the fly."""
    oe = hp.get("online_encoder", False)
    return ds in oe if isinstance(oe, (list, tuple)) else bool(oe)


def _token_source(cfg, ds, hp, device, need):
    """(TokenStore or None, TokenGetter, L, d)."""
    if not need:
        return None, TokenGetter(), 0, 0
    if _online(hp, ds):
        enc = make_encoder(cfg["encoder"], cfg["models_cfg"], device, cfg.get("encoder_dtype", "bfloat16"))
        data = load_processed(cfg["data_root"], ds)
        from .data import znorm_np

        probe = enc.embed(torch.from_numpy(znorm_np(data["X"][:1, 0])))
        return None, TokenGetter(enc), int(probe.shape[1]), int(probe.shape[2])
    d, meta = cache_info(cfg["data_root"], ds, cfg["encoder"])
    require_full_cache(d, meta, ds)
    store = TokenStore(d / "emb.npy", preload=bool(hp.get("preload_cache")))
    return store, TokenGetter(), int(meta["L"]), int(meta["d"])


def _subsample(idx, n, seed):
    idx = np.asarray(idx)
    if n and len(idx) > n:
        idx = np.sort(np.random.default_rng(seed).choice(idx, n, replace=False))
    return idx


def _versions():
    import transformers

    return {"torch": torch.__version__, "transformers": transformers.__version__}


# ----------------------------------------------------------------------------- training loop


def train_loop(model, train_ds, collate, hp, out_dir, device, step_fn, val_fn, seed, tag):
    """Epoch loop with grad accumulation, cosine schedule, val-based selection and resume.

    step_fn(model, batch) -> loss; val_fn(model) -> (score, info), higher is better.
    resume.pt is written after every epoch, so a disconnected job continues from there.
    """
    from transformers import get_cosine_schedule_with_warmup

    out_dir = Path(out_dir)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=hp["weight_decay"])
    n_batches = math.ceil(len(train_ds) / hp["batch_size"])
    steps_per_epoch = math.ceil(n_batches / hp["grad_accum"])
    total = steps_per_epoch * hp["epochs"]
    sched = get_cosine_schedule_with_warmup(opt, int(hp["warmup_ratio"] * total), max(1, total))
    state = {"epoch": 0, "best_score": None, "best_epoch": -1, "history": [], "global_step": 0}
    best = None
    resume = out_dir / "resume.pt"
    if resume.exists():
        ck = torch_load(resume)
        model.load_state_dict(ck["trainable"], strict=False)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state, best = ck["state"], ck["best"]
        print(f"[{tag}] resumed after epoch {state['epoch']}")
    log_p = out_dir / "train_log.jsonl"
    for epoch in range(state["epoch"], hp["epochs"]):
        if hasattr(train_ds, "set_epoch"):
            train_ds.set_epoch(epoch)
        loader = make_loader(train_ds, hp["batch_size"], collate, True, hp["num_workers"],
                             seed=seed * 1000 + epoch)
        model.train()
        t0, run_loss, n_loss = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, b in enumerate(loader):
            b = to_device(b, device)
            loss = step_fn(model, b)
            (loss / hp["grad_accum"]).backward()
            run_loss += float(loss.detach())
            n_loss += 1
            if (i + 1) % hp["grad_accum"] == 0 or i + 1 == n_batches:
                torch.nn.utils.clip_grad_norm_(params, hp["max_grad_norm"])
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                state["global_step"] += 1
                if state["global_step"] % hp["log_every"] == 0:
                    el = time.time() - t0
                    eta = el / (i + 1) * (n_batches - i - 1)
                    msg = {"tag": tag, "epoch": epoch, "step": state["global_step"], "loss": run_loss / n_loss,
                           "lr": sched.get_last_lr()[0], "batch": f"{i + 1}/{n_batches}",
                           "epoch_eta_min": round(eta / 60, 1)}
                    print(msg, flush=True)
                    append_jsonl(log_p, msg)
                    run_loss, n_loss = 0.0, 0
        score, info = val_fn(model)
        improved = state["best_score"] is None or score > state["best_score"]
        if improved:
            best = trainable_state(model)
            state["best_score"], state["best_epoch"] = float(score), epoch
        rec = {"tag": tag, "epoch": epoch, "val_score": float(score), **info, "improved": improved,
               "epoch_minutes": round((time.time() - t0) / 60, 2)}
        state["history"].append(rec)
        state["epoch"] = epoch + 1
        print(rec, flush=True)
        append_jsonl(log_p, rec)
        torch_save_atomic({"trainable": trainable_state(model), "opt": opt.state_dict(),
                           "sched": sched.state_dict(), "state": state, "best": best}, resume)
    if best is not None:
        model.load_state_dict(best, strict=False)
    return state


@torch.no_grad()
def predict(model, loader, device, getter):
    model.eval()
    logits, ys, idx = [], [], []
    for b in loader:
        tokens = getter(b, device)
        bd = to_device(b, device)
        logits.append(model.classify(bd, tokens).float().cpu())
        ys.append(b["y"])
        idx.append(b["index"])
    return torch.cat(logits).numpy(), torch.cat(ys).numpy(), torch.cat(idx).numpy()


# ----------------------------------------------------------------------------- stage 1


def stage1_path(cfg, ds, llm, init, seed) -> Path:
    return Path(cfg.get("stage1_out_dir") or cfg["out_dir"]) / ds / llm / "stage1" / init / f"seed{seed}"


def run_stage1(job, cfg, device):
    hp = cfg["stage1"]
    out = Path(job.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    timer = Timer()
    set_seed(job.seed)
    data = load_processed(cfg["data_root"], job.ds)
    meta = data["meta"]
    splits = make_splits(data["subject"], _ds_cfg(cfg, job.ds))
    splits["train"] = _subsample(splits["train"], hp.get("max_train_windows"), job.seed)  # debug only
    store, getter, L, d = _token_source(cfg, job.ds, hp, device, need=True)
    online = _online(hp, job.ds)
    llm, tok = load_llm(job.llm, cfg["models_cfg"], job.init, job.seed, device, cfg["llm_dtype"])
    set_seed(job.seed)
    model = SensorLLM(llm, tok, d, meta, n_classes=None, use_sensor=True).to(device)
    if hp["gradient_checkpointing"]:
        model.enable_gradient_checkpointing()
    train_ds = TrendData(splits["train"], data, meta, store, online, fixed=False, seed=job.seed,
                         max_segments=hp["max_trend_segments"])
    val_ds = TrendData(_subsample(splits["val"], hp["eval_max_samples"], job.seed), data, meta, store, online,
                       fixed=True, seed=job.seed, max_segments=hp["max_trend_segments"])
    coll = Collator(tok, L, hp["max_answer_tokens"])
    val_loader = make_loader(val_ds, hp["eval_batch_size"], coll, False, hp["num_workers"])

    def step(m, b):
        return m.lm_loss(b, getter(b, device))

    @torch.no_grad()
    def val_fn(m):
        m.eval()
        tot, n = 0.0, 0
        for b in val_loader:
            tokens = getter(b, device)
            bd = to_device(b, device)
            tot += float(m.lm_loss(bd, tokens)) * len(b["y"])
            n += len(b["y"])
        loss = tot / max(1, n)
        return -loss, {"val_lm_loss": loss}

    print(f"[stage1 {job.id}] train windows={len(train_ds)} val={len(val_ds)} L={L} d={d} "
          f"trainable={count_trainable(model):,}", flush=True)
    state = train_loop(model, train_ds, coll, hp, out, device, step, val_fn, job.seed, f"stage1 {job.id}")
    sd = {k: v for k, v in trainable_state(model).items() if k.startswith(("align.", "markers"))}
    torch_save_atomic(sd, out / "stage1.pt")
    example = render_parts(val_ds.parts(int(val_ds.idx[0])), meta, L)
    write_json(out / "done.json", {
        "job": job.id, "best_val_lm_loss": -state["best_score"], "best_epoch": state["best_epoch"],
        "history": state["history"], "example_input": example, "minutes": round(timer.elapsed() / 60, 2),
        "config": cfg["stage1"], "versions": _versions(),
    })
    (out / "resume.pt").unlink(missing_ok=True)
    print(f"[stage1 {job.id}] done: val LM loss {-state['best_score']:.4f}")


# ----------------------------------------------------------------------------- stage 2


def build_stage2_model(job, cfg, device, data, L, d):
    cond = CONDITIONS[job.cond]
    hp = cfg["stage2"]
    meta = data["meta"]
    llm, tok = load_llm(job.llm, cfg["models_cfg"], cond["llm_init"], job.seed, device, cfg["llm_dtype"])
    set_seed(job.seed)
    model = SensorLLM(llm, tok, d, meta, n_classes=len(meta["label_names"]),
                      use_sensor=cond["sensor"], pool=hp["pool"], head_norm=hp.get("head_norm", True))
    if cond.get("stage1"):
        p = stage1_path(cfg, job.ds, job.llm, cond["llm_init"], job.seed) / "stage1.pt"
        if not p.exists():
            raise FileNotFoundError(f"stage-1 checkpoint missing: {p}")
        missing = model.load_state_dict(torch_load(p), strict=False)
        bad = [k for k in missing.missing_keys if k.startswith(("align.", "markers"))]
        if bad or missing.unexpected_keys:
            raise RuntimeError(f"stage-1 checkpoint mismatch: missing={bad} unexpected={missing.unexpected_keys}")
    if hp["train_llm"] == "lora":
        lc = hp["lora"]
        model.apply_lora(lc["r"], lc["alpha"], lc["dropout"], lc["target_modules"])
    elif hp["train_llm"] != "frozen":
        raise ValueError("stage2.train_llm must be 'frozen' or 'lora'")
    return model.to(device), tok


def run_stage2(job, cfg, device):
    cond = CONDITIONS[job.cond]
    hp = cfg["stage2"]
    out = Path(job.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    timer = Timer()
    set_seed(job.seed)
    data = load_processed(cfg["data_root"], job.ds)
    meta = data["meta"]
    splits = make_splits(data["subject"], _ds_cfg(cfg, job.ds))
    splits["train"] = _subsample(splits["train"], hp.get("max_train_windows"), job.seed)  # debug only
    stats = window_stats(data["X"])
    store, getter, L, d = _token_source(cfg, job.ds, hp, device, need=cond["sensor"])
    online = _online(hp, job.ds)
    model, tok = build_stage2_model(job, cfg, device, data, L, d)
    if hp["gradient_checkpointing"]:
        model.enable_gradient_checkpointing()

    def mk(split):
        return ClsData(splits[split], data, stats, meta, cond["sensor"], cond["stats"], store, online,
                       shuffle_seed=job.seed + {"train": 0, "val": 1, "test": 2}[split])

    train_ds, val_ds, test_ds = mk("train"), mk("val"), mk("test")
    coll = Collator(tok, L)
    val_loader = make_loader(val_ds, hp["eval_batch_size"], coll, False, hp["num_workers"])
    test_loader = make_loader(test_ds, hp["eval_batch_size"], coll, False, hp["num_workers"])
    names = meta["label_names"]

    def step(m, b):
        return F.cross_entropy(m.classify(b, getter(b, device)), b["y"])

    def val_fn(m):
        lg, y, _ = predict(m, val_loader, device, getter)
        met = classification_metrics(y, lg.argmax(1), names)
        return met["macro_f1"], {"val_macro_f1": met["macro_f1"], "val_accuracy": met["accuracy"]}

    n_tr = count_trainable(model)
    print(f"[{job.id}] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} L={L} d={d} "
          f"trainable={n_tr:,}", flush=True)
    state = train_loop(model, train_ds, coll, hp, out, device, step, val_fn, job.seed, job.id)

    lg, y, idx = predict(model, test_loader, device, getter)
    pred = lg.argmax(1)
    met = classification_metrics(y, pred, names)
    np.savez_compressed(out / "preds.npz", y_true=y, y_pred=pred, logits=lg.astype(np.float16),
                        subject=data["subject"][idx], index=idx)
    torch_save_atomic(trainable_state(model), out / "trainable.pt")
    write_json(out / "metrics.json", {
        "job": job.id, "dataset": job.ds, "llm": job.llm, "condition": job.cond, "seed": job.seed,
        **met,
        "val_macro_f1": state["best_score"], "best_epoch": state["best_epoch"], "history": state["history"],
        "n_train": len(train_ds), "n_val": len(val_ds), "n_test": len(test_ds),
        "trainable_params": n_tr, "tokens_per_channel": L, "encoder_dim": d,
        "example_input": render_parts(test_ds.parts(int(test_ds.idx[0])), meta, L),
        "minutes": round(timer.elapsed() / 60, 2),
        "config": public_cfg(cfg), "condition_spec": cond, "versions": _versions(),
    })
    (out / "resume.pt").unlink(missing_ok=True)
    print(f"[{job.id}] TEST macro-F1 {met['macro_f1']:.2f}  acc {met['accuracy']:.2f}  "
          f"(val {state['best_score']:.2f} @ epoch {state['best_epoch']})", flush=True)


# ----------------------------------------------------------------------------- MLP baselines


def mlp_features(cfg, ds, cond, data):
    feats = []
    if cond["sensor"]:
        d, _ = cache_info(cfg["data_root"], ds, cfg["encoder"])
        pooled = np.load(d / "pooled_mean.npy")
        feats.append(pooled.reshape(len(pooled), -1))
    if cond["stats"] == "real":
        mean, std = window_stats(data["X"])
        feats.append(np.concatenate([mean, std], 1))
    return np.concatenate(feats, 1).astype(np.float32)


def mlp_inputs(cfg, ds, cond, data, splits):
    """Features standardized on the training subjects, and the number of Mean/StdDev columns (the last ones)."""
    Xf = mlp_features(cfg, ds, cond, data)
    mu = Xf[splits["train"]].mean(0)
    sd = Xf[splits["train"]].std(0) + 1e-6
    return (Xf - mu) / sd, (2 * data["X"].shape[1] if cond["stats"] == "real" else 0)


def fit_mlp(Xf, n_stats, y, splits, names, hp, seed, device):
    """Train one MLP with early stopping on validation macro-F1. The test split is only touched by evaluate("test")."""
    set_seed(seed)
    scale = hp.get("stats_scale", 1.0)  # weight of the few Mean/StdDev columns next to thousands of token features
    if n_stats and scale != 1.0:
        Xf = Xf.copy()
        Xf[:, -n_stats:] *= scale
    T = {k: (torch.from_numpy(Xf[v]).to(device), torch.from_numpy(y[v]).to(device)) for k, v in splits.items()}
    model = MLP(Xf.shape[1], hp["hidden"], len(names), hp["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    g = torch.Generator(device="cpu").manual_seed(seed)

    @torch.no_grad()
    def evaluate(split):
        model.eval()
        x, t = T[split]
        lg = torch.cat([model(x[i:i + 4096]) for i in range(0, len(x), 4096)])
        return lg.float().cpu().numpy(), t.cpu().numpy()

    best, best_f1, best_ep, bad, hist = None, -1.0, -1, 0, []
    xtr, ytr = T["train"]
    for ep in range(hp["epochs"]):
        model.train()
        perm = torch.randperm(len(xtr), generator=g).to(device)
        for i in range(0, len(xtr), hp["batch_size"]):
            bi = perm[i:i + hp["batch_size"]]
            loss = F.cross_entropy(model(xtr[bi]), ytr[bi])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        lg, t = evaluate("val")
        f1 = classification_metrics(t, lg.argmax(1), names)["macro_f1"]
        hist.append({"epoch": ep, "val_macro_f1": f1})
        if f1 > best_f1:
            best_f1, best_ep, bad = f1, ep, 0
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= hp["patience"]:
                break
    model.load_state_dict(best)
    return model, evaluate, best_f1, best_ep, hist


def run_mlp(job, cfg, device):
    cond = CONDITIONS[job.cond]
    hp = cfg["mlp"]
    out = Path(job.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    timer = Timer()
    data = load_processed(cfg["data_root"], job.ds)
    names = data["meta"]["label_names"]
    splits = make_splits(data["subject"], _ds_cfg(cfg, job.ds))
    Xf, n_stats = mlp_inputs(cfg, job.ds, cond, data, splits)
    model, evaluate, best_f1, best_ep, hist = fit_mlp(Xf, n_stats, data["y"], splits, names, hp, job.seed, device)
    lg, t = evaluate("test")
    pred = lg.argmax(1)
    met = classification_metrics(t, pred, names)
    idx = splits["test"]
    np.savez_compressed(out / "preds.npz", y_true=t, y_pred=pred, logits=lg.astype(np.float16),
                        subject=data["subject"][idx], index=idx)
    n_params = sum(p.numel() for p in model.parameters())
    write_json(out / "metrics.json", {
        "job": job.id, "dataset": job.ds, "llm": job.llm, "condition": job.cond, "seed": job.seed,
        **met,
        "val_macro_f1": best_f1, "best_epoch": best_ep, "history": hist[-50:],
        "n_train": len(splits["train"]), "n_val": len(splits["val"]), "n_test": len(idx),
        "trainable_params": n_params, "n_features": int(Xf.shape[1]),
        "example_input": f"{Xf.shape[1]} features: "
                         + ("mean-pooled encoder tokens per channel" if cond["sensor"] else "")
                         + (" + " if cond["sensor"] and cond["stats"] == "real" else "")
                         + ("per-channel Mean/StdDev" if cond["stats"] == "real" else ""),
        "minutes": round(timer.elapsed() / 60, 2),
        "config": public_cfg(cfg), "condition_spec": cond, "versions": _versions(),
    })
    print(f"[{job.id}] TEST macro-F1 {met['macro_f1']:.2f}  acc {met['accuracy']:.2f}  "
          f"(val {best_f1:.2f} @ epoch {best_ep}, {n_params:,} params)", flush=True)
