"""Expand a matrix config into jobs (with stage-1 dependencies) and run one job."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import CONDITIONS


@dataclass
class Job:
    id: str
    kind: str            # "stage1" | "llm" | "mlp"
    ds: str
    llm: str             # "_nollm" for MLP baselines
    cond: str
    seed: int
    init: str            # "pretrained" | "random" | "" (MLP)
    out_dir: str
    deps: list = field(default_factory=list)

    def as_dict(self):
        return asdict(self)


def validate(cfg, datasets, llms, conds):
    bad = [c for c in conds if c not in CONDITIONS]
    if bad:
        raise SystemExit(f"Unknown condition(s) {bad}. Available: {', '.join(CONDITIONS)}")
    bad = [d for d in datasets if d not in cfg["datasets_cfg"]]
    if bad:
        raise SystemExit(f"Unknown dataset(s) {bad}. Available: {', '.join(cfg['datasets_cfg'])}")
    bad = [m for m in llms if m not in cfg["models_cfg"]["llms"]]
    if bad:
        raise SystemExit(f"Unknown LLM(s) {bad}. Available: {', '.join(cfg['models_cfg']['llms'])}")


def expand_jobs(cfg, datasets=None, llms=None, seeds=None, only=None) -> list:
    datasets = list(datasets or cfg["datasets"])
    llms = list(llms or cfg["llms"])
    seeds = list(cfg["seeds"] if seeds is None else seeds)
    conds = list(only or cfg["conditions"])
    validate(cfg, datasets, llms, conds)
    out = Path(cfg["out_dir"])
    s1_out = Path(cfg.get("stage1_out_dir") or cfg["out_dir"])  # reuse another matrix's stage 1
    jobs = {}
    for ds in datasets:
        for seed in seeds:
            for cond in conds:
                c = CONDITIONS[cond]
                if c["kind"] == "mlp":
                    jid = f"{ds}/_nollm/{cond}/seed{seed}"
                    jobs.setdefault(jid, Job(jid, "mlp", ds, "_nollm", cond, seed, "", str(out / jid)))
                    continue
                for llm in llms:
                    deps = []
                    if c["stage1"]:
                        sid = f"{ds}/{llm}/stage1/{c['llm_init']}/seed{seed}"
                        jobs.setdefault(sid, Job(sid, "stage1", ds, llm, "stage1", seed, c["llm_init"],
                                                 str(s1_out / sid)))
                        deps = [sid]
                    jid = f"{ds}/{llm}/{cond}/seed{seed}"
                    jobs.setdefault(jid, Job(jid, "llm", ds, llm, cond, seed, c["llm_init"], str(out / jid), deps))
    return list(jobs.values())


def job_done(job: Job) -> bool:
    marker = "done.json" if job.kind == "stage1" else "metrics.json"
    return (Path(job.out_dir) / marker).exists()


def normalize_device(device: str) -> str:
    import torch

    if device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda given but no GPU is visible (Colab: Runtime > Change runtime type).")
        return f"cuda:{torch.cuda.current_device()}"
    return device


def run_job(job: Job, cfg: dict, device: str) -> None:
    import gc

    import torch

    from . import train

    device = normalize_device(device)
    try:
        if job.kind == "stage1":
            train.run_stage1(job, cfg, device)
        elif job.kind == "llm":
            train.run_stage2(job, cfg, device)
        elif job.kind == "mlp":
            train.run_mlp(job, cfg, device)
        else:
            raise ValueError(job.kind)
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
