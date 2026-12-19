"""Raw files -> windows. Usage: python scripts/prepare_data.py --dataset uci"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _s in (sys.stdout, sys.stderr):  # UTF-8 output on any console
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

from sensorllm_controls.config import load_datasets_cfg  # noqa: E402
from sensorllm_controls.prepare import prepare_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, nargs="+")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--raw-dir", default=None, help="override raw_dir from datasets.yaml (one dataset only)")
    ap.add_argument("--datasets-file", default="configs/datasets.yaml")
    a = ap.parse_args()
    cfgs = load_datasets_cfg(a.datasets_file)
    for ds in a.dataset:
        if ds not in cfgs:
            raise SystemExit(f"unknown dataset {ds}; available: {', '.join(cfgs)}")
        prepare_dataset(ds, cfgs[ds], a.data_root, a.raw_dir)


if __name__ == "__main__":
    main()
