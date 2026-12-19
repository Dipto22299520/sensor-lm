"""Layer probes: what does each LLM layer know about the activity, beyond Chronos and the numbers?

Loads a finished stage-2 run, extracts the last-token hidden state of every layer for
train (subsampled) / val / test windows, and fits a logistic-regression probe per layer
(regularization chosen on val, reported on test). Baseline probes use the same protocol on
(a) the Mean/StdDev features, (b) mean-pooled Chronos tokens, (c) both. Finally the best
layer (by val) is concatenated with (c) to measure what the LLM adds on top.

Usage:
  python scripts/layer_probe.py configs/matrix_main.yaml --run uci/llama-3b/sensorllm/seed0 --device cuda
Writes probes.json and probes.md into the run folder.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _s in (sys.stdout, sys.stderr):  # UTF-8 output on any console
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

import numpy as np  # noqa: E402
import torch  # noqa: E402

from sensorllm_controls.config import CONDITIONS, load_matrix  # noqa: E402
from sensorllm_controls.data import load_processed, make_splits, window_stats  # noqa: E402
from sensorllm_controls.jobs import expand_jobs, normalize_device  # noqa: E402
from sensorllm_controls.metrics import classification_metrics  # noqa: E402
from sensorllm_controls.train import (ClsData, Collator, _online, _subsample, _token_source,  # noqa: E402
                                      build_stage2_model, make_loader, mlp_features, to_device)
from sensorllm_controls.utils import torch_load, write_json  # noqa: E402


def probe(Xtr, ytr, Xva, yva, Xte, yte, names, Cs=(0.01, 0.1, 1.0)):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    best = None
    for C in Cs:
        clf = LogisticRegression(C=C, max_iter=500)
        clf.fit(Xtr, ytr)
        f1 = classification_metrics(yva, clf.predict(Xva), names)["macro_f1"]
        if best is None or f1 > best[0]:
            best = (f1, C, clf)
    f1v, C, clf = best
    return {"val_f1": f1v, "test_f1": classification_metrics(yte, clf.predict(Xte), names)["macro_f1"], "C": C}


@torch.no_grad()
def extract(model, loader, device, getter):
    model.eval()
    feats, ys, idx = [], [], []
    for b in loader:
        tokens = getter(b, device)
        bd = to_device(b, device)
        feats.append(model.layer_features(bd, tokens).float().cpu().half())
        ys.append(b["y"])
        idx.append(b["index"])
    return torch.cat(feats).numpy(), torch.cat(ys).numpy(), torch.cat(idx).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--run", required=True, help="job id, e.g. uci/llama-3b/sensorllm/seed0")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-train", type=int, default=3000, help="train windows used to fit probes")
    ap.add_argument("--every", type=int, default=1, help="probe every k-th layer")
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()

    cfg = load_matrix(a.config)
    device = normalize_device(a.device)
    ds, llm, cond, seed = a.run.split("/")[0], a.run.split("/")[1], a.run.split("/")[2], int(a.run.split("/")[3][4:])
    if CONDITIONS[cond]["kind"] != "llm":
        raise SystemExit("probes need an LLM run")
    job = {j.id: j for j in expand_jobs(cfg, [ds], [llm], [seed], [cond])}[a.run]
    run_dir = Path(job.out_dir)
    if not (run_dir / "trainable.pt").exists():
        raise SystemExit(f"{run_dir / 'trainable.pt'} not found: finish the run first")

    spec = CONDITIONS[cond]
    hp = dict(cfg["stage2"], preload_cache=False)
    data = load_processed(cfg["data_root"], ds)
    meta = data["meta"]
    names = meta["label_names"]
    splits = make_splits(data["subject"], cfg["datasets_cfg"][ds])
    stats = window_stats(data["X"])
    store, getter, L, d = _token_source(cfg, ds, hp, device, need=spec["sensor"])
    model, tok = build_stage2_model(job, cfg, device, data, L, d)
    model.load_state_dict(torch_load(run_dir / "trainable.pt"), strict=False)
    coll = Collator(tok, L)
    sets = {"train": _subsample(splits["train"], a.max_train, seed), "val": splits["val"], "test": splits["test"]}
    F, Y, I = {}, {}, {}
    for k, idx in sets.items():
        dset = ClsData(idx, data, stats, meta, spec["sensor"], spec["stats"], store, _online(hp, ds),
                       shuffle_seed=seed + {"train": 0, "val": 1, "test": 2}[k])
        F[k], Y[k], I[k] = extract(model, make_loader(dset, a.batch_size, coll, False, 0), device, getter)
        print(f"extracted {k}: {F[k].shape}", flush=True)
    del model
    torch.cuda.empty_cache()

    n_layers = F["train"].shape[1]
    res = {"run": a.run, "layers": {}, "baselines": {}}
    for layer in range(0, n_layers, a.every):
        r = probe(*(x for k in ("train", "val", "test") for x in (F[k][:, layer].astype(np.float32), Y[k])), names)
        res["layers"][layer] = r
        print(f"layer {layer:2d}: val {r['val_f1']:.1f}  test {r['test_f1']:.1f}", flush=True)

    def base_feats(stats_on, sensor_on):
        c = dict(sensor=sensor_on, stats="real" if stats_on else "none")
        X = mlp_features(cfg, ds, c, data)
        return {k: X[I[k]] for k in I}

    have_cache = (Path(cfg["data_root"]) / "cache" / ds / cfg["encoder"] / "pooled_mean.npy").exists()
    combos = [("stats", True, False)] + ([("chronos", False, True), ("chronos+stats", True, True)] if have_cache else [])
    for nm, st, se in combos:
        Bf = base_feats(st, se)
        res["baselines"][nm] = probe(Bf["train"], Y["train"], Bf["val"], Y["val"], Bf["test"], Y["test"], names)
        print(f"{nm:14s}: val {res['baselines'][nm]['val_f1']:.1f}  test {res['baselines'][nm]['test_f1']:.1f}")
    best_layer = max(res["layers"], key=lambda k: res["layers"][k]["val_f1"])
    res["best_layer"] = best_layer
    if have_cache:
        Bf = base_feats(True, True)
        cat = {k: np.concatenate([Bf[k], F[k][:, best_layer].astype(np.float32)], 1) for k in I}
        res["baselines"][f"chronos+stats+layer{best_layer}"] = probe(
            cat["train"], Y["train"], cat["val"], Y["val"], cat["test"], Y["test"], names)

    write_json(run_dir / "probes.json", res)
    md = [f"# Layer probes: {a.run}", "", "| Features | Val F1 | Test F1 | C |", "|---|---|---|---|"]
    for layer, r in res["layers"].items():
        md.append(f"| layer {layer}{' (best val)' if layer == best_layer else ''} | {r['val_f1']:.1f} | "
                  f"{r['test_f1']:.1f} | {r['C']} |")
    for nm, r in res["baselines"].items():
        md.append(f"| {nm} | {r['val_f1']:.1f} | {r['test_f1']:.1f} | {r['C']} |")
    (run_dir / "probes.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nWrote {run_dir / 'probes.json'} and {run_dir / 'probes.md'}")


if __name__ == "__main__":
    main()
