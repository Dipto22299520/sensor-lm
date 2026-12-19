"""End-to-end smoke test: synthetic data, tiny random encoder + LLM, offline, a few minutes.

Exercises prepare -> cache -> every condition (stage 1, stage 2, MLP) -> resume/skip ->
analyze -> layer probes. Smoke-test numbers mean nothing.

Usage: python scripts/smoke_test.py [--device cuda] [--parallel]
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for _s in (sys.stdout, sys.stderr):  # UTF-8 output on any console
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
CFG = "configs/matrix_smoke.yaml"


def run(args):
    print("\n$ " + " ".join(args), flush=True)
    r = subprocess.run([sys.executable] + args, cwd=REPO)
    if r.returncode != 0:
        raise SystemExit(f"SMOKE TEST FAILED at: {' '.join(args)}")


def main():
    import torch

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--parallel", action="store_true", help="also test multi-GPU mode with --gpus 0")
    a = ap.parse_args()
    shutil.rmtree(REPO / "runs" / "smoke", ignore_errors=True)
    data = "runs/smoke/data"
    run(["scripts/prepare_data.py", "--dataset", "fake", "--data-root", data])
    run(["scripts/cache_embeddings.py", "--dataset", "fake", "--encoder", "tiny-random", "--data-root", data,
         "--yes", "--device", a.device])
    if a.parallel:
        run(["scripts/run_matrix.py", CFG, "--seeds", "0", "--only", "sensorllm", "stats_only", "--gpus", "0"])
    run(["scripts/run_matrix.py", CFG, "--device", a.device])
    run(["scripts/run_matrix.py", CFG, "--device", a.device])  # everything must be skipped now
    run(["scripts/analyze.py", CFG, "--n-boot", "200"])
    run(["scripts/layer_probe.py", CFG, "--run", "fake/tiny/sensorllm/seed0", "--device", a.device,
         "--max-train", "200"])
    report = (REPO / "runs" / "smoke" / "report.md").read_text(encoding="utf-8")
    for c in ("sensorllm", "no_smry", "smry_only", "llm_random", "no_stage1", "stats_shuffled",
              "chronos_mlp", "chronos_mlp_stats", "stats_only"):
        assert f"`{c}`" in report, f"{c} missing from report"
    print("\nSMOKE TEST PASSED (numbers from synthetic data and tiny random models mean nothing)")


if __name__ == "__main__":
    main()
