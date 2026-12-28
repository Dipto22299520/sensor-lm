"""Collect finished runs and write <out_dir>/report.md and <out_dir>/results.csv.

Usage: python scripts/analyze.py configs/matrix_main.yaml [--n-boot 2000]

Significance: for every condition vs the reference (default `sensorllm`), with matched seeds:
  - paired bootstrap of the macro-F1 difference over test subjects (95% CI, two-sided p);
    with fewer than 5 test subjects it resamples windows instead (CIs too narrow), and
  - a paired t-test across seeds (needs >= 2 seeds; low power with 3).
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _s in (sys.stdout, sys.stderr):  # UTF-8 output on any console
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

import numpy as np  # noqa: E402

from sensorllm_controls.config import CONDITIONS, load_matrix  # noqa: E402
from sensorllm_controls.jobs import expand_jobs, job_done  # noqa: E402
from sensorllm_controls.metrics import paired_bootstrap  # noqa: E402
from sensorllm_controls.utils import read_json  # noqa: E402

KEY = ["no_smry", "smry_only", "llm_random", "llm_random_no_smry", "no_stage1", "stats_shuffled", "chronos_mlp_stats"]


def fmt(vals):
    if not vals:
        return "–"
    if len(vals) == 1:
        return f"{vals[0]:.1f}"
    return f"{np.mean(vals):.1f} ± {np.std(vals, ddof=1):.1f}"


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "–"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def load_preds(run):
    z = np.load(Path(run["_dir"]) / "preds.npz")
    order = np.argsort(z["index"])
    return {k: z[k][order] for k in ("y_true", "y_pred", "subject", "index")}


def compare(runs_a, runs_b, K, n_boot):
    """runs_*: {seed: run}. Returns dict with delta, CI, p values, n seeds."""
    seeds = sorted(set(runs_a) & set(runs_b))
    if not seeds:
        return None
    pairs, fa, fb = [], [], []
    for s in seeds:
        pa, pb = load_preds(runs_a[s]), load_preds(runs_b[s])
        if not np.array_equal(pa["index"], pb["index"]):
            return {"error": "test windows differ"}
        pairs.append((pa["y_true"], pa["y_pred"], pb["y_pred"], pa["subject"]))
        fa.append(runs_a[s]["macro_f1"])
        fb.append(runs_b[s]["macro_f1"])
    res = paired_bootstrap(pairs, K, n_boot=n_boot)
    res["n_seeds"] = len(seeds)
    res["p_t"] = None
    if len(seeds) >= 2:
        from scipy.stats import ttest_rel

        d = np.array(fa) - np.array(fb)
        if np.allclose(d, d[0]):
            res["p_t"] = None
        else:
            res["p_t"] = float(ttest_rel(fa, fb).pvalue)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    cfg = load_matrix(a.config)
    out = Path(cfg["out_dir"])
    ref = cfg["reference"]

    runs = defaultdict(dict)  # (ds, llm, cond) -> {seed: metrics}
    for p in sorted(out.glob("*/*/*/seed*/metrics.json")):
        m = read_json(p)
        m["_dir"] = str(p.parent)
        runs[(m["dataset"], m["llm"], m["condition"])][int(m["seed"])] = m
    if not runs:
        raise SystemExit(f"No finished runs under {out}")

    order = list(cfg["conditions"]) + [c for c in CONDITIONS if c not in cfg["conditions"]]
    datasets = [d for d in dict.fromkeys(list(cfg["datasets"]) + sorted({k[0] for k in runs}))
                if any(k[0] == d for k in runs)]
    L = [f"# Report: {cfg['name']}", "",
         f"Config: `{Path(cfg['_path']).name}` · encoder `{cfg['encoder']}` · reference condition `{ref}` · "
         f"macro-F1 and accuracy in %, mean ± SD over seeds.", "",
         "Δ = condition − reference (macro-F1 points, mean over matched seeds). CI and p (boot) come from a "
         "paired bootstrap over test **subjects** (over **windows** when a dataset has fewer than 5 test "
         "subjects: those CIs are too narrow); p (t) is a paired t-test over seeds.", ""]
    csv_rows = []

    for ds in datasets:
        meta = read_json(Path(cfg["data_root"]) / "processed" / ds / "meta.json") \
            if (Path(cfg["data_root"]) / "processed" / ds / "meta.json").exists() else None
        llms = sorted({k[1] for k in runs if k[0] == ds and k[1] != "_nollm"}) or ["_nollm"]
        any_run = next(iter(next(v for k, v in runs.items() if k[0] == ds).values()))
        names = list(any_run["per_class_f1"].keys())
        K = len(names)
        L += [f"## {ds}", ""]
        for llm in llms:
            def get(cond):
                kind = CONDITIONS.get(cond, {}).get("kind")
                return runs.get((ds, "_nollm" if kind == "mlp" else llm, cond), {})

            refr = get(ref)
            L += [f"### {ds} · {llm if llm != '_nollm' else 'no LLM'}", "",
                  "| Condition | What changes | Macro-F1 | Accuracy | Seeds | Δ vs " + ref +
                  " | 95% CI | p (boot) | p (t) |",
                  "|---|---|---|---|---|---|---|---|---|"]
            key_lines = []
            for cond in order:
                r = get(cond)
                if not r:
                    continue
                f1 = [r[s]["macro_f1"] for s in sorted(r)]
                acc = [r[s]["accuracy"] for s in sorted(r)]
                dcol = ["–", "–", "–", "–"]
                if cond != ref and refr:
                    c = compare(r, refr, K, a.n_boot)
                    if c and "error" not in c:
                        dcol = [f"{c['delta']:+.1f}", f"[{c['ci_low']:+.1f}, {c['ci_high']:+.1f}]",
                                fmt_p(c["p"]), fmt_p(c["p_t"])]
                        if cond in KEY:
                            key_lines.append(f"- `{cond}` − `{ref}`: **{c['delta']:+.1f}** macro-F1 "
                                             f"(95% CI {c['ci_low']:+.1f} to {c['ci_high']:+.1f}, "
                                             f"{c['n_seeds']} seed(s), {c['n_subjects']} test subjects, bootstrap over {c['method']})")
                    elif c:
                        dcol[0] = c["error"]
                L.append(f"| `{cond}` | {CONDITIONS.get(cond, {}).get('help', '')} | {fmt(f1)} | {fmt(acc)} | "
                         f"{len(f1)} | " + " | ".join(dcol) + " |")
            L.append("")
            if key_lines:
                L += ["Key comparisons:", ""] + key_lines + [""]

            # per-class F1
            L += [f"Per-class F1 ({ds} · {llm if llm != '_nollm' else 'no LLM'}):", "",
                  "| Condition | " + " | ".join(names) + " |", "|---|" + "---|" * K]
            for cond in order:
                r = get(cond)
                if not r:
                    continue
                cells = []
                for n in names:
                    v = [r[s]["per_class_f1"][n] for s in r if r[s]["per_class_f1"][n] is not None]
                    cells.append(f"{np.mean(v):.1f}" if v else "–")
                L.append(f"| `{cond}` | " + " | ".join(cells) + " |")
            L.append("")

        ex = None
        for k, v in runs.items():
            if k[0] == ds and k[2] == ref:
                ex = v[min(v)]["example_input"]
                break
        if ex:
            L += [f"Example `{ref}` input ({ds}, first test window):", "", "```", ex.strip(), "```", ""]
        assumed = cfg["datasets_cfg"].get(ds, {}).get("assumed", [])
        if assumed:
            L += [f"**ASSUMED fields for {ds}** (check against the paper appendix): {', '.join(assumed)}", ""]
        if meta:
            L += [f"Data: {meta['n_windows']} windows, {len(meta['channels'])} channels, window "
                  f"{meta['window']} samples at {meta['fs']:g} Hz.", ""]

    # run details
    L += ["## Runs", "", "| Run | Test F1 | Acc | Val F1 | Best epoch | Minutes | Trainable params |",
          "|---|---|---|---|---|---|---|"]
    for key in sorted(runs):
        for s in sorted(runs[key]):
            m = runs[key][s]
            L.append(f"| `{m['job']}` | {m['macro_f1']:.2f} | {m['accuracy']:.2f} | {m['val_macro_f1']:.2f} | "
                     f"{m['best_epoch']} | {m['minutes']:.1f} | {m['trainable_params']:,} |")
            csv_rows.append({"job": m["job"], "dataset": m["dataset"], "llm": m["llm"],
                             "condition": m["condition"], "seed": s, "macro_f1": m["macro_f1"],
                             "accuracy": m["accuracy"], "val_macro_f1": m["val_macro_f1"],
                             "best_epoch": m["best_epoch"], "minutes": m["minutes"],
                             "trainable_params": m["trainable_params"]})
    L.append("")

    # missing / failed
    expected = [j for j in expand_jobs(cfg) if j.kind != "stage1"]
    missing = [j.id for j in expected if not job_done(j)]
    log_dir = out / "_logs"
    errs = []
    if log_dir.exists():
        done_ids = {m["job"] for v in runs.values() for m in v.values()}
        for p in sorted(log_dir.glob("*.err")) + sorted(log_dir.glob("*.failed")):
            jid = p.stem.replace("__", "/")
            if jid not in done_ids:
                errs.append(p.name)
    L += ["## Status", "",
          f"{sum(len(v) for v in runs.values())} finished runs. "
          f"{len(missing)} of {len(expected)} jobs in the full config are not finished yet.", ""]
    if errs:
        L += ["Failed jobs (logs in `_logs/`): " + ", ".join(f"`{e}`" for e in errs), ""]

    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print("\n".join(L))
    print(f"\nWrote {out / 'report.md'} and {out / 'results.csv'}")


if __name__ == "__main__":
    main()
