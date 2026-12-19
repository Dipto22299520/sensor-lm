"""Encode every window/channel with the frozen encoder and cache the tokens.

Usage: python scripts/cache_embeddings.py --dataset uci --encoder chronos-large --yes
The cache is resumable: re-run the same command after a disconnect.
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

import torch  # noqa: E402

from sensorllm_controls.config import load_models_cfg  # noqa: E402
from sensorllm_controls.encoders import build_cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--encoder", default="chronos-large")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=512, help="series (window x channel) per encoder call")
    ap.add_argument("--dtype", default="bfloat16", help="encoder compute dtype on GPU")
    ap.add_argument("--models-file", default="configs/models.yaml")
    ap.add_argument("--yes", action="store_true", help="confirm the cache size without asking")
    ap.add_argument("--pooled-only", action="store_true",
                    help="store only the pooled features (MLP baselines); use with online_encoder for big datasets")
    a = ap.parse_args()
    build_cache(a.data_root, a.dataset, a.encoder, load_models_cfg(a.models_file), a.device,
                a.batch_size, a.dtype, a.yes, a.pooled_only)


if __name__ == "__main__":
    main()
