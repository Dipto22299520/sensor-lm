"""Config loading (matrix files, dataset and model registries) and the condition table."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Conditions. Every LLM condition except `llm_random_no_smry` changes exactly ONE
# thing relative to `sensorllm`; every condition uses the same frozen encoder tokens, the same
# subject splits and the same training loop.
#   sensor:   feed the Chronos sensor tokens
#   stats:    "real" = per-channel Mean/StdDev of this window, "none", or
#             "shuffled" = Mean/StdDev of another window of the same split
#   llm_init: "pretrained" or "random" (same architecture, random weights)
#   stage1:   run stage-1 sensor-language alignment before stage 2
# ---------------------------------------------------------------------------
CONDITIONS = {
    "sensorllm": dict(kind="llm", sensor=True, stats="real", llm_init="pretrained", stage1=True,
                      help="Full pipeline: sensor tokens + Mean/StdDev text, pretrained LLM, stage 1 + stage 2"),
    "no_smry": dict(kind="llm", sensor=True, stats="none", llm_init="pretrained", stage1=True,
                    help="Remove the Mean/StdDev text"),
    "smry_only": dict(kind="llm", sensor=False, stats="real", llm_init="pretrained", stage1=False,
                      help="Only the Mean/StdDev text, no sensor tokens"),
    "llm_random": dict(kind="llm", sensor=True, stats="real", llm_init="random", stage1=True,
                       help="Same LLM architecture, random weights"),
    # Two changes vs sensorllm; its one-change partners are no_smry (weights) and llm_random (text).
    "llm_random_no_smry": dict(kind="llm", sensor=True, stats="none", llm_init="random", stage1=True,
                               help="Random LLM weights and no Mean/StdDev text"),
    "no_stage1": dict(kind="llm", sensor=True, stats="real", llm_init="pretrained", stage1=False,
                      help="Skip stage-1 alignment"),
    "stats_shuffled": dict(kind="llm", sensor=True, stats="shuffled", llm_init="pretrained", stage1=True,
                           help="Mean/StdDev text taken from another window of the same split"),
    # No-LLM baselines on the same frozen tokens (mean-pooled per channel).
    "chronos_mlp": dict(kind="mlp", sensor=True, stats="none", help="Chronos tokens (mean-pooled) + MLP"),
    "chronos_mlp_stats": dict(kind="mlp", sensor=True, stats="real", help="Chronos + Mean/StdDev features + MLP"),
    "stats_only": dict(kind="mlp", sensor=False, stats="real", help="Mean/StdDev features only + MLP"),
}

DEFAULTS = {
    "name": "main",
    "out_dir": "runs/main",
    "stage1_out_dir": None,  # None = out_dir; set to reuse stage-1 checkpoints of another matrix
    "data_root": "data",
    "datasets_file": "configs/datasets.yaml",
    "models_file": "configs/models.yaml",
    "encoder": "chronos-large",
    "datasets": ["uci"],
    "llms": ["llama-3b"],
    "seeds": [0],
    "conditions": ["sensorllm"],
    "reference": "sensorllm",
    "llm_dtype": "bfloat16",
    "encoder_dtype": "bfloat16",
    "stage1": {
        "epochs": 2,
        "batch_size": 8,
        "grad_accum": 4,
        "lr": 1.0e-3,
        "weight_decay": 0.0,
        "warmup_ratio": 0.03,
        "max_grad_norm": 1.0,
        "max_answer_tokens": 160,
        "max_trend_segments": 6,
        "eval_max_samples": 512,
        "eval_batch_size": 16,
        "gradient_checkpointing": True,
        "online_encoder": False,
        "preload_cache": False,
        "num_workers": 2,
        "log_every": 20,
        "max_train_windows": None,  # debug only: subsample training windows
    },
    "stage2": {
        "epochs": 3,
        "batch_size": 4,
        "grad_accum": 8,
        "lr": 5.0e-4,
        "weight_decay": 0.0,
        "warmup_ratio": 0.03,
        "max_grad_norm": 1.0,
        "pool": "last",
        "head_norm": True,
        "train_llm": "frozen",
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05,
                 "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
        "eval_batch_size": 8,
        "gradient_checkpointing": True,
        "online_encoder": False,
        "preload_cache": False,
        "num_workers": 2,
        "log_every": 20,
        "max_train_windows": None,  # debug only: subsample training windows
    },
    "mlp": {
        "hidden": [512, 512],
        "dropout": 0.1,
        "epochs": 200,
        "batch_size": 256,
        "lr": 1.0e-3,
        "weight_decay": 1.0e-4,
        "patience": 20,
    },
}


def deep_update(base: dict, upd: dict) -> dict:
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_yaml(path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve(path) -> Path:
    """A relative path is read from the current directory, else from the repo root."""
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    return REPO / p


def load_datasets_cfg(path="configs/datasets.yaml") -> dict:
    return load_yaml(resolve(path))


def load_models_cfg(path="configs/models.yaml") -> dict:
    return load_yaml(resolve(path))


def load_matrix(path) -> dict:
    cfg = deep_update(copy.deepcopy(DEFAULTS), load_yaml(resolve(path)))
    cfg["_path"] = str(resolve(path))
    cfg["datasets_cfg"] = load_datasets_cfg(cfg["datasets_file"])
    cfg["models_cfg"] = load_models_cfg(cfg["models_file"])
    return cfg


def public_cfg(cfg: dict) -> dict:
    """The config without the attached registries (for metrics.json)."""
    return {k: v for k, v in cfg.items() if k not in ("datasets_cfg", "models_cfg")}
