# sensorllm-controls

Controlled experiments for one question: **in SensorLLM (Li et al., EMNLP 2025), does the LLM
actually drive activity-recognition accuracy, or do the sensor encoder and the per-channel
Mean/StdDev numbers do most of the work?** The study plan, deadlines and rules are in
[plan.md](plan.md). Read it first.

Every condition uses the same frozen Chronos tokens, the same subject splits and the same
training loop. Each condition changes exactly one thing.

| Condition | What changes (vs `sensorllm`) |
|---|---|
| `sensorllm` | Full pipeline: sensor tokens + Mean/StdDev text, pretrained LLM, stage 1 + stage 2 |
| `no_smry` | Remove the Mean/StdDev text |
| `smry_only` | Only the Mean/StdDev text, no sensor tokens |
| `llm_random` | Same LLM architecture, random weights |
| `llm_random_no_smry` | Random weights and no Mean/StdDev text (compare with `no_smry`) |
| `no_stage1` | Skip stage-1 alignment |
| `stats_shuffled` | Mean/StdDev text from another window of the same split (not in the default list) |
| `chronos_mlp` | No LLM: mean-pooled Chronos tokens + MLP |
| `chronos_mlp_stats` | No LLM: Chronos + Mean/StdDev + MLP |
| `stats_only` | No LLM: Mean/StdDev only + MLP |

Checkpoints are always picked on **validation subjects** (held-out training subjects), never on test.

---

## Run on Colab

Use an L4 (24 GB) for 1B/3B models on UCI and MHealth. Use the A100 40GB or RTX Pro 6000 for 8B and PAMAP2.

**Hugging Face token:** add it in Colab's Secrets panel (key icon) as `HF_TOKEN` and allow
notebook access. Cell 1 passes it to the scripts. Never write the token in a cell, file or commit.
Gated models need access requests (real name + BRAC University): `meta-llama/Llama-3.2-3B` now;
`meta-llama/Llama-3.2-1B` and `meta-llama/Meta-Llama-3-8B` for the size sweep.
Chronos and Qwen are not gated. If Llama access is not ready, set `llms: [qwen-3b]` in
`configs/matrix_main.yaml`.

```python
# 1. GPU, Drive, HF token (re-run this cell after every restart)
!nvidia-smi
import os
from google.colab import drive, userdata
drive.mount('/content/drive')
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")   # reads the secret; never paste the token itself
!mkdir -p /content/drive/MyDrive/sensorllm/runs
```

```python
# 2. Code on Colab's local disk (fast); results on Drive (survive disconnects)
%cd /content
!git clone https://github.com/Dipto22299520/sensor-lm sensorllm-controls || (cd sensorllm-controls && git pull)
%cd /content/sensorllm-controls
!pip install -q -r requirements.txt
!rm -rf runs && ln -s /content/drive/MyDrive/sensorllm/runs runs
```

If pip changed `transformers`, restart the session (Runtime > Restart session), then re-run
cell 1 and the `%cd` lines of cell 2.

```python
# 3. Check model access (expects 3072)
from transformers import AutoConfig
print(AutoConfig.from_pretrained("meta-llama/Llama-3.2-3B").hidden_size)
```

```python
# 4a. FIRST session only: get UCI-HAR, prepare, cache, save the cache to Drive
!mkdir -p data/raw && cd data/raw && \
  wget -q -O uci.zip "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip" && \
  unzip -q -o uci.zip && unzip -q -o "UCI HAR Dataset.zip" && mv "UCI HAR Dataset" UCI_HAR_Dataset
# (if the link has changed, download from https://archive.ics.uci.edu/dataset/240)
!python scripts/prepare_data.py --dataset uci
!python scripts/cache_embeddings.py --dataset uci --encoder chronos-large --yes
!tar -cf /content/drive/MyDrive/sensorllm/uci_cache.tar data/processed/uci data/cache/uci
```

```python
# 4b. LATER sessions: restore the cache instead of rebuilding it
!tar -xf /content/drive/MyDrive/sensorllm/uci_cache.tar -C /content/sensorllm-controls
```

```python
# 5. The decisive run (finished jobs are skipped: after a disconnect, just re-run this cell)
!python scripts/run_matrix.py configs/matrix_main.yaml --datasets uci --seeds 0 \
    --only sensorllm no_smry smry_only llm_random --device cuda
!python scripts/analyze.py configs/matrix_main.yaml
```

Send `runs/main/report.md` when done. If a job fails, send the error text, or the newest
file in `runs/main/_logs/`.

### MHealth and PAMAP2

```python
# MHealth (15 channels): cache is ~21 GB with chronos-large
!mkdir -p data/raw && cd data/raw && wget -q -O mhealth.zip "https://archive.ics.uci.edu/static/public/319/mhealth+dataset.zip" && unzip -q -o mhealth.zip
!ls data/raw/MHEALTHDATASET | head -3        # expect mHealth_subject1.log ...
!python scripts/prepare_data.py --dataset mhealth
!python scripts/cache_embeddings.py --dataset mhealth --encoder chronos-large --yes
!tar -cf /content/drive/MyDrive/sensorllm/mhealth_cache.tar data/processed/mhealth data/cache/mhealth
```

```python
# PAMAP2 (27 channels): a full token cache would be ~100 GB, so PAMAP2 runs Chronos on the
# fly (online_encoder: [pamap2] in matrix_main.yaml) and caches only the pooled features.
!mkdir -p data/raw && cd data/raw && wget -q -O pamap2.zip "https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip" && unzip -q -o pamap2.zip && unzip -q -o PAMAP2_Dataset.zip
!ls data/raw/PAMAP2_Dataset/Protocol | head -3   # expect subject101.dat ...
!python scripts/prepare_data.py --dataset pamap2
!python scripts/cache_embeddings.py --dataset pamap2 --encoder chronos-large --yes --pooled-only
```

Then run with `--datasets mhealth` / `--datasets pamap2` (or drop `--datasets` to run all three).

---

## Commands

| Step | Command |
|---|---|
| Prepare windows | `python scripts/prepare_data.py --dataset uci` (also `mhealth`, `pamap2`) |
| Cache encoder tokens | `python scripts/cache_embeddings.py --dataset uci --encoder chronos-large --yes` (resumable) |
| Run a matrix | `python scripts/run_matrix.py configs/matrix_main.yaml [--datasets ...] [--llms ...] [--seeds ...] [--only ...]` |
| List jobs only | add `--dry-run` |
| Several GPUs | add `--gpus 0,1,2,3` (one job per GPU; logs in `runs/main/_logs/`) |
| One job | `python scripts/run_job.py configs/matrix_main.yaml --job uci/llama-3b/sensorllm/seed0` |
| Report | `python scripts/analyze.py configs/matrix_main.yaml` -> `runs/main/report.md`, `results.csv` |
| Tuned MLP baselines | `python scripts/tune_mlp.py configs/matrix_long.yaml --datasets uci --seeds 0 1 2 3 4` (picked on validation only) |
| Layer probes | `python scripts/layer_probe.py configs/matrix_main.yaml --run uci/llama-3b/sensorllm/seed0` |
| Smoke test | `python scripts/smoke_test.py` (offline, tiny random models, ~1 min; its numbers mean nothing) |

**Size sweep and Qwen:** add LLMs on the command line, e.g.
`--llms llama-1b llama-8b qwen-3b`. Results land next to the others and `analyze.py` reports
every LLM it finds. Model keys are in `configs/models.yaml`.

**Full study (plan.md, Section 3):** all conditions on UCI + MHealth, 3 seeds:
`python scripts/run_matrix.py configs/matrix_main.yaml --datasets uci mhealth`.

## Outputs

```
runs/main/
  report.md, results.csv                      <- from analyze.py
  _logs/                                      <- errors (.err) and multi-GPU logs (.log)
  uci/llama-3b/stage1/pretrained/seed0/       <- stage-1 alignment, shared by conditions
  uci/llama-3b/sensorllm/seed0/
    metrics.json     test macro-F1, accuracy, per-class F1, confusion, val F1, example_input, config
    preds.npz        test predictions (used for significance tests)
    trainable.pt     selected checkpoint (alignment MLP, markers, head; used by layer probes)
    train_log.jsonl  loss / lr / validation per epoch
  uci/_nollm/chronos_mlp/seed0/                <- MLP baselines (no LLM)
```

Check one input: `example_input` in `runs/main/uci/<llm>/sensorllm/seed0/metrics.json` should show
sensor tokens for 6 channels, then "Statistics for each channel" with Mean/StdDev lines, then a question.

## Tips

- **Out of GPU memory:** in `configs/matrix_main.yaml` halve `batch_size` and double `grad_accum`
  (`stage1` and/or `stage2`). The effective batch stays the same.
- **Faster training with High-RAM:** `preload_cache: true` under `stage2` loads the cache into RAM
  (UCI ~16 GB). Otherwise leave it.
- **Disconnects:** jobs save `resume.pt` after every epoch and continue from there; finished jobs are
  skipped. The encoder cache also resumes.
- **Timing:** each job prints an epoch ETA. Time the first job before planning the rest.
- **`max_train_windows`** (stage1/stage2) subsamples training data for debugging only. Never use it for
  reported numbers.

## What to check before the full runs

- The **ASSUMED** fields in `configs/datasets.yaml` (UCI signal choice, test subjects, windows/strides,
  PAMAP2 downsampling) against the paper's appendix. `report.md` lists them too.
- Hyperparameters marked **OURS** in `configs/matrix_main.yaml` are this study's choices (the paper's
  values are not known). They are the same for every condition.
- Do not change conditions, splits or hyperparameters (except batch size for memory) without telling
  Dipto. Note any change: file, old value, new value.

## Implementation notes

- Each channel of each window is z-normalized before Chronos (as in SensorLLM), so the tokens lose level
  and scale. The Mean/StdDev text is computed on the raw window.
- Stage 1 trains the alignment MLP and per-channel start/end marker embeddings (LLM frozen) with an LM
  loss on rule-based trend descriptions (one random channel per window per epoch). Stage 2 trains the
  alignment MLP, markers and a LayerNorm + linear head on the last token (LLM frozen; `train_llm: lora`
  is supported).
- The head has a LayerNorm because a pretrained LLM's final hidden states have very large norms. A plain
  linear head would start the pretrained conditions (only) with huge logits.
- Significance in `report.md`: paired bootstrap over test subjects (over windows when a dataset has
  fewer than 5 test subjects; those CIs are too narrow) and a paired t-test over seeds.
