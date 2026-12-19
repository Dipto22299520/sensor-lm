"""Run one job of a matrix (used by run_matrix.py in multi-GPU mode; also handy for debugging).

Usage: python scripts/run_job.py configs/matrix_main.yaml --job uci/llama-3b/sensorllm/seed0 --device cuda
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

from sensorllm_controls.config import CONDITIONS, load_matrix  # noqa: E402
from sensorllm_controls.jobs import expand_jobs, job_done, run_job  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--job", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true", help="run even if already finished")
    a = ap.parse_args()
    cfg = load_matrix(a.config)
    parts = a.job.split("/")
    ds, llm, seed = parts[0], parts[1], int(parts[-1].replace("seed", ""))
    cond = parts[2]
    only = [c for c, v in CONDITIONS.items() if v["kind"] == "llm"] if cond == "stage1" else [cond]
    jobs = {j.id: j for j in expand_jobs(cfg, datasets=[ds], llms=None if llm == "_nollm" else [llm],
                                          seeds=[seed], only=only)}
    if a.job not in jobs:
        raise SystemExit(f"job {a.job} not found")
    job = jobs[a.job]
    if job_done(job) and not a.force:
        print(f"already done: {job.id}")
        return
    for d in job.deps:
        if not job_done(jobs[d]):
            raise SystemExit(f"dependency not finished: {d}")
    run_job(job, cfg, a.device)


if __name__ == "__main__":
    main()
