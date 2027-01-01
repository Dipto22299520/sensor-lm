"""Tune the no-LLM MLP baselines fairly: settings are picked on the VALIDATION subjects only.

Every setting in the grid is trained with the tuning seeds; the one with the best mean validation
macro-F1 wins. Only the winner is then evaluated on the test subjects, once per seed. Results go to
<out_dir>/<dataset>/_nollm/<condition>/seed*/, so analyze.py compares them with the LLM runs.

Usage:
  python scripts/tune_mlp.py configs/matrix_long.yaml --datasets uci --seeds 0 1 2 3 4 --device cuda
Also writes <out_dir>/mlp_tuning_<dataset>.md and .json.
"""
import argparse
import copy
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _s in (sys.stdout, sys.stderr):  # UTF-8 output on any console
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

import numpy as np  # noqa: E402

from sensorllm_controls.config import CONDITIONS, load_matrix  # noqa: E402
from sensorllm_controls.data import load_processed, make_splits  # noqa: E402
from sensorllm_controls.jobs import expand_jobs, normalize_device  # noqa: E402
from sensorllm_controls.train import _ds_cfg, fit_mlp, mlp_inputs, run_mlp  # noqa: E402
from sensorllm_controls.utils import read_json, write_json  # noqa: E402

GRID = {
    "hidden": [[512, 512], [256], [1024]],
    "dropout": [0.1, 0.5],
    "lr": [1.0e-3, 3.0e-4],
    "weight_decay": [1.0e-4, 1.0e-2],
}
STATS_SCALE = [1.0, 4.0, 16.0]  # only when Mean/StdDev sit next to the encoder features
MLP_CONDS = [c for c, v in CONDITIONS.items() if v["kind"] == "mlp"]


def settings(cond):
    grid = dict(GRID)
    if CONDITIONS[cond]["sensor"] and CONDITIONS[cond]["stats"] == "real":
        grid["stats_scale"] = STATS_SCALE
    return [dict(zip(grid, v)) for v in itertools.product(*grid.values())]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--only", nargs="+", default=MLP_CONDS, choices=MLP_CONDS)
    ap.add_argument("--tune-seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--seeds", nargs="+", type=int, help="final seeds (default: those in the config)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, help="debug only: try the first N settings")
    a = ap.parse_args()
    cfg = load_matrix(a.config)
    device = normalize_device(a.device)
    for ds in a.datasets or cfg["datasets"]:
        data = load_processed(cfg["data_root"], ds)
        names = data["meta"]["label_names"]
        splits = make_splits(data["subject"], _ds_cfg(cfg, ds))
        L = [f"# MLP tuning: {ds}", "",
             f"Encoder `{cfg['encoder']}`. Settings picked by mean validation macro-F1 over seeds {a.tune_seeds}; "
             "only the picked setting was evaluated on test.", "",
             "| Condition | Settings tried | Default val F1 | Picked val F1 | Test F1 (mean ± SD) | Picked setting |",
             "|---|---|---|---|---|---|"]
        log = {}
        for cond in a.only:
            Xf, n_stats = mlp_inputs(cfg, ds, CONDITIONS[cond], data, splits)
            rows = []
            grid = settings(cond)[:a.limit]
            for i, s in enumerate(grid):
                hp = {**cfg["mlp"], **s}
                val = [fit_mlp(Xf, n_stats, data["y"], splits, names, hp, seed, device)[2] for seed in a.tune_seeds]
                rows.append({"setting": s, "val_f1": val, "val_mean": float(np.mean(val))})
                print(f"[{ds}/{cond}] {i + 1}/{len(grid)} val {np.mean(val):.2f}  {s}", flush=True)
            best = max(rows, key=lambda r: r["val_mean"])
            c2 = copy.deepcopy(cfg)
            c2["mlp"].update(best["setting"])
            jobs = expand_jobs(c2, [ds], None, a.seeds, [cond])
            test = []
            for job in jobs:
                run_mlp(job, c2, device)
                test.append(read_json(Path(job.out_dir) / "metrics.json")["macro_f1"])
            sd = f" ± {np.std(test, ddof=1):.1f}" if len(test) > 1 else ""
            # the first grid entry is the default setting of the config
            L.append(f"| `{cond}` | {len(rows)} | {rows[0]['val_mean']:.1f} | {best['val_mean']:.1f} | "
                     f"{np.mean(test):.1f}{sd} | `{best['setting']}` |")
            log[cond] = {"picked": best, "test_f1": test, "tried": rows}
        out = Path(cfg["out_dir"])
        write_json(out / f"mlp_tuning_{ds}.json", log)
        (out / f"mlp_tuning_{ds}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n" + "\n".join(L))


if __name__ == "__main__":
    main()
