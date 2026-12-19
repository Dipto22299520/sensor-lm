"""Run a matrix of jobs. Finished jobs are skipped, so re-run the same command after a disconnect.

Single GPU (in-process, output on screen; errors also saved to <out_dir>/_logs/<job>.err):
  python scripts/run_matrix.py configs/matrix_main.yaml --datasets uci --seeds 0 \
      --only sensorllm no_smry smry_only llm_random --device cuda

Several GPUs (one job per GPU in parallel, logs in <out_dir>/_logs/<job>.log):
  python scripts/run_matrix.py configs/matrix_main.yaml --gpus 0,1,2,3
"""
import argparse
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for _s in (sys.stdout, sys.stderr):  # UTF-8 output on any console
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
sys.path.insert(0, str(REPO))

from sensorllm_controls.config import load_matrix  # noqa: E402
from sensorllm_controls.jobs import expand_jobs, job_done, run_job  # noqa: E402
from sensorllm_controls.utils import safe_id  # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--llms", nargs="+")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--only", nargs="+", help="conditions to run (default: all in the config)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpus", default=None, help="comma-separated GPU ids for parallel mode, e.g. 0,1")
    ap.add_argument("--dry-run", action="store_true", help="list the jobs and exit")
    ap.add_argument("--stop-on-error", action="store_true")
    return ap.parse_args()


def run_sequential(jobs, cfg, device, log_dir, stop_on_error):
    failed, ok = set(), []
    by_id = {j.id: j for j in jobs}
    for job in jobs:
        if job_done(job):
            continue
        bad = [d for d in job.deps if d in failed or (d in by_id and not job_done(by_id[d]))]
        if bad:
            print(f"SKIP {job.id}: dependency not finished: {bad}")
            failed.add(job.id)
            continue
        print(f"\n===== RUN {job.id} =====", flush=True)
        t0 = time.time()
        try:
            run_job(job, cfg, device)
            ok.append(job.id)
            print(f"===== DONE {job.id} ({(time.time() - t0) / 60:.1f} min) =====", flush=True)
        except KeyboardInterrupt:
            raise
        except Exception:  # noqa: BLE001
            tb = traceback.format_exc()
            print(tb, flush=True)
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / f"{safe_id(job.id)}.err").write_text(f"{job.id}\n\n{tb}", encoding="utf-8")
            print(f"===== FAILED {job.id} (traceback saved to {log_dir / (safe_id(job.id) + '.err')}) =====")
            failed.add(job.id)
            if stop_on_error:
                break
    return ok, failed


def run_parallel(jobs, cfg_path, gpus, log_dir):
    log_dir.mkdir(parents=True, exist_ok=True)
    by_id = {j.id: j for j in jobs}
    pending = [j for j in jobs if not job_done(j)]
    running, free, failed, ok = {}, list(gpus), set(), []
    while pending or running:
        for g, (job, proc, fh) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            fh.close()
            del running[g]
            free.append(g)
            if rc == 0 and job_done(job):
                ok.append(job.id)
                print(f"DONE   {job.id} (gpu {g})", flush=True)
            else:
                failed.add(job.id)
                (log_dir / f"{safe_id(job.id)}.failed").write_text(f"exit code {rc}\n", encoding="utf-8")
                print(f"FAILED {job.id} (gpu {g}, exit {rc}) -> {log_dir / (safe_id(job.id) + '.log')}", flush=True)
        for job in list(pending):
            if any(d in failed for d in job.deps):
                pending.remove(job)
                failed.add(job.id)
                print(f"SKIP   {job.id}: a dependency failed", flush=True)
                continue
            if not free:
                break
            if all(job_done(by_id[d]) for d in job.deps if d in by_id):
                g = free.pop(0)
                fh = open(log_dir / f"{safe_id(job.id)}.log", "w", encoding="utf-8")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1")
                cmd = [sys.executable, str(REPO / "scripts" / "run_job.py"), cfg_path, "--job", job.id,
                       "--device", "cuda"]
                proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
                running[g] = (job, proc, fh)
                pending.remove(job)
                print(f"START  {job.id} (gpu {g})", flush=True)
        time.sleep(5)
    return ok, failed


def main():
    a = parse()
    cfg = load_matrix(a.config)
    jobs = expand_jobs(cfg, a.datasets, a.llms, a.seeds, a.only)
    out = Path(cfg["out_dir"])
    log_dir = out / "_logs"
    done = [j for j in jobs if job_done(j)]
    print(f"{len(jobs)} jobs ({len(done)} already done) -> {out}")
    for j in jobs:
        print(f"  [{'done' if job_done(j) else 'todo'}] {j.id}")
    if a.dry_run:
        return
    t0 = time.time()
    if a.gpus:
        ok, failed = run_parallel(jobs, cfg["_path"], [g.strip() for g in a.gpus.split(",")], log_dir)
    else:
        ok, failed = run_sequential(jobs, cfg, a.device, log_dir, a.stop_on_error)
    print(f"\nFinished in {(time.time() - t0) / 60:.1f} min: {len(ok)} ran, {len(failed)} failed/skipped.")
    if failed:
        print("Failed/skipped:\n  " + "\n  ".join(sorted(failed)))
        print(f"Send the newest file in {log_dir} (or the error text above).")
        sys.exit(1)
    print(f"Next: python scripts/analyze.py {a.config}")


if __name__ == "__main__":
    main()
