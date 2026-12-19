"""Raw dataset files -> fixed-length windows: data/processed/<ds>/windows.npz + meta.json."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from .data import processed_dir
from .utils import write_json


def _label_map(ds_cfg):
    ids = [int(a) for a, _ in ds_cfg["labels"]]
    names = [str(n) for _, n in ds_cfg["labels"]]
    return {orig: k for k, orig in enumerate(ids)}, names, ids


def windows_from_stream(X: np.ndarray, lab: np.ndarray, window: int, stride: int, valid: set):
    """Slide windows inside each run of one constant label (windows never cross a label change).

    X: [T, C], lab: [T]. Returns lists of [C, window] arrays and original label ids.
    """
    xs, ys = [], []
    if len(lab) == 0:
        return xs, ys
    change = np.flatnonzero(np.diff(lab)) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(lab)]
    for s, e in zip(starts, ends):
        lbl = int(lab[s])
        if lbl not in valid:
            continue
        for w in range(s, e - window + 1, stride):
            xs.append(X[w:w + window].T)
            ys.append(lbl)
    return xs, ys


def _read_table(path):
    import pandas as pd

    return pd.read_csv(path, sep=r"\s+", header=None, engine="c")


def prepare_uci(cfg, raw_dir: Path):
    lmap, _, _ = _label_map(cfg)
    Xs, ys, ss = [], [], []
    test_subj_files = set()
    for split in ("train", "test"):
        base = raw_dir / split
        if not base.exists():
            raise FileNotFoundError(f"{base} not found (expected the extracted 'UCI HAR Dataset' folder at {raw_dir})")
        chans = []
        for ch in cfg["channels"]:
            p = base / "Inertial Signals" / f"{ch['file']}_{split}.txt"
            chans.append(_read_table(p).values.astype(np.float32))
        X = np.stack(chans, 1)  # [n, C, 128]
        y = _read_table(base / f"y_{split}.txt").values[:, 0].astype(int)
        s = _read_table(base / f"subject_{split}.txt").values[:, 0].astype(int)
        if split == "test":
            test_subj_files = set(np.unique(s).tolist())
        Xs.append(X)
        ys.append(np.array([lmap[v] for v in y]))
        ss.append(s)
    if set(cfg["test_subjects"]) != test_subj_files:
        print(f"WARNING: datasets.yaml test_subjects {sorted(cfg['test_subjects'])} differ from the "
              f"official UCI test files {sorted(test_subj_files)}")
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss)


def _windows_from_subject_streams(cfg, streams):
    """streams: iterable of (subject, X [T, C], labels [T])."""
    lmap, _, _ = _label_map(cfg)
    valid = set(lmap)
    Xs, ys, ss = [], [], []
    for subj, X, lab in streams:
        xs, yl = windows_from_stream(X, lab, cfg["window"], cfg["stride"], valid)
        if not xs:
            print(f"WARNING: subject {subj}: no windows")
            continue
        Xs.append(np.stack(xs).astype(np.float32))
        ys.append(np.array([lmap[v] for v in yl]))
        ss.append(np.full(len(xs), subj))
        print(f"  subject {subj}: {len(xs)} windows")
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss)


def prepare_mhealth(cfg, raw_dir: Path):
    cols = [ch["col"] for ch in cfg["channels"]]

    def streams():
        for subj in cfg["subjects"]:
            p = raw_dir / f"mHealth_subject{subj}.log"
            if not p.exists():
                raise FileNotFoundError(f"{p} not found")
            A = _read_table(p).values
            yield subj, A[:, cols].astype(np.float32), A[:, cfg["label_col"]].astype(int)

    return _windows_from_subject_streams(cfg, streams())


def prepare_pamap2(cfg, raw_dir: Path):
    cols = [ch["col"] for ch in cfg["channels"]]
    ds = int(cfg.get("downsample", 1))
    excl = set(cfg.get("exclude_subjects", []))

    def streams():
        for subj in cfg["subjects"]:
            if subj in excl:
                continue
            p = raw_dir / "Protocol" / f"subject{subj}.dat"
            if not p.exists():
                raise FileNotFoundError(f"{p} not found")
            df = _read_table(p)
            lab = df[cfg["label_col"]].values.astype(int)
            X = df[cols].interpolate(limit_direction="both").fillna(0.0).values.astype(np.float32)
            if ds > 1:
                X, lab = X[::ds], lab[::ds]
            yield subj, X, lab

    return _windows_from_subject_streams(cfg, streams())


def prepare_fake(cfg):
    """Small synthetic dataset: class = gravity direction + oscillation. For smoke tests only."""
    rng = np.random.default_rng(0)
    fs, win = cfg["fs"], cfg["window"]
    proto = {  # gravity vector, oscillation frequency (Hz), amplitude
        0: ([0.0, 0.0, 1.0], 0.0, 0.0),
        1: ([0.0, 0.1, 1.0], 1.5, 0.3),
        2: ([0.1, 0.1, 1.0], 2.8, 0.8),
        3: ([1.0, 0.0, 0.1], 0.0, 0.0),
    }
    lab_ids = [int(a) for a, _ in cfg["labels"]]

    def streams():
        for subj in cfg["subjects"]:
            gain = 1 + 0.1 * rng.standard_normal()
            Xp, lp = [], []
            for lid in lab_ids:
                g, f, a = proto[lid % 4]
                n = 6 * win
                t = np.arange(n) / fs
                phase = rng.uniform(0, 2 * np.pi, size=3)
                sig = np.stack([g[c] + a * np.sin(2 * np.pi * f * t + phase[c]) for c in range(3)], 1)
                sig = gain * sig + 0.05 * rng.standard_normal(sig.shape)
                Xp.append(sig.astype(np.float32))
                lp.append(np.full(n, lid))
            yield subj, np.concatenate(Xp), np.concatenate(lp)

    return _windows_from_subject_streams(cfg, streams())


PREPARERS = {"uci": prepare_uci, "mhealth": prepare_mhealth, "pamap2": prepare_pamap2}


def prepare_dataset(ds: str, ds_cfg: dict, data_root="data", raw_dir=None) -> Path:
    print(f"Preparing {ds} ...")
    if ds_cfg.get("synthetic"):
        X, y, s = prepare_fake(ds_cfg)
    else:
        if ds not in PREPARERS:
            raise KeyError(f"no preparer for dataset '{ds}' (have: {sorted(PREPARERS)})")
        X, y, s = PREPARERS[ds](ds_cfg, Path(raw_dir or ds_cfg["raw_dir"]))
    if not np.isfinite(X).all():
        raise ValueError("non-finite values in windows")
    _, names, ids = _label_map(ds_cfg)
    fs = ds_cfg["fs"] / int(ds_cfg.get("downsample", 1))
    meta = {
        "dataset": ds,
        "description": ds_cfg["description"],
        "fs": fs,
        "window": int(X.shape[-1]),
        "channels": [{"name": c["name"], "desc": c["desc"]} for c in ds_cfg["channels"]],
        "label_names": names,
        "label_ids": ids,
        "n_windows": int(len(y)),
        "windows_per_subject": {int(k): int(v) for k, v in sorted(Counter(s.tolist()).items())},
        "windows_per_class": {names[k]: int(v) for k, v in sorted(Counter(y.tolist()).items())},
        "assumed": ds_cfg.get("assumed", []),
    }
    out = processed_dir(data_root, ds)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "windows.npz", X=X.astype(np.float32), y=y.astype(np.int64), subject=s.astype(np.int64))
    write_json(out / "meta.json", meta)
    print(f"Saved {len(y)} windows, X shape {X.shape} -> {out}")
    print(f"Windows per class: {meta['windows_per_class']}")
    for split, subj in (("test", ds_cfg["test_subjects"]), ("val", ds_cfg.get("val_subjects", []))):
        n = int(np.isin(s, subj).sum())
        print(f"{split} subjects {subj}: {n} windows")
    if meta["assumed"]:
        print(f"ASSUMED fields to check against the paper appendix: {meta['assumed']}")
    return out
