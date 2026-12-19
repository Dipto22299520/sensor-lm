# Does the LLM Do the Work? A SensorLLM Study for ICML 2027

We test one question: **in SensorLLM (Li et al., EMNLP 2025), does the LLM actually
drive activity-recognition accuracy?** Or do the sensor encoder and some simple
numbers do most of the work?

The study is designed so **either answer is publishable**:
- The LLM adds little → a clear negative finding, in the style of Tan et al. (2024),
  "Are Language Models Actually Useful for Time Series Forecasting?"
- The LLM helps → we show *where* and *when* (channels, model size, transfer).

Code: https://github.com/Dipto22299520/sensor-lm (cloned as `sensorllm-controls`; see its
README). Every condition uses the same frozen
encoder tokens, the same subject splits and the same training loop. Each one
changes one thing.

---

## 1. Why we think the LLM may not matter

**What we found in the official code:**
- SensorLLM z-normalizes each channel before the Chronos encoder, so the sensor
  tokens lose each channel's level and scale.
- The stage-2 input then adds each channel's **Mean and StdDev as text**.
- For activity recognition, these two numbers are very strong (gravity direction
  tells sitting from lying). So the LLM may be reading the numbers, not the sensors.
- The public code has no validation split, so the best checkpoint was probably
  picked on the test set. We pick on held-out training subjects.

**Our first real result (UCI-HAR, 3 seeds, macro-F1):**

| Model | Macro-F1 |
|---|---|
| Chronos + MLP | 89.9 ± 0.6 |
| **Chronos + MLP + Mean/StdDev** | **94.1 ± 0.2** |
| Mean/StdDev only | 78.0 ± 0.9 |
| *SensorLLM-8B (paper)* | *91.2* |
| *Attend, best baseline (paper)* | *93.2* |

A 3.4M-parameter MLP with the same numbers beats the paper's SensorLLM. The gain
is mostly in the still postures (Sit, Stand, Lay). **This is not a claim yet**: it
compares two different pipelines. We need our own SensorLLM run (Section 2).

---

## 2. Next step: the decisive run

Four conditions on UCI, seed 0:

| Condition | What it tells us |
|---|---|
| `sensorllm` | Full pipeline, our version. Compare to 94.1. |
| `no_smry` | Remove the Mean/StdDev text. Big drop → the LLM leaned on the text. |
| `smry_only` | Only the text, no sensor tokens. Close to `sensorllm` → sensor tokens add little. |
| `llm_random` | Same LLM shape, random weights. Close to `sensorllm` → pretraining adds little. |

```bash
python scripts/run_matrix.py configs/matrix_main.yaml --datasets uci --seeds 0 \
    --only sensorllm no_smry smry_only llm_random --device cuda
python scripts/analyze.py configs/matrix_main.yaml
```

Send `runs/main/report.md` when done. If it fails, send the newest file in
`runs/main/_logs/` (multi-GPU mode) or the error text.

**Deadline for this run: December 27.** It decides whether we go for ICML.

---

## 3. ICML 2027 plan

Official dates (https://icml.cc/Conferences/2027/Dates):
- **Abstract + final author list: January 14, 2027 (AoE).** Authors cannot be added after.
- **Full paper: January 22, 2027 (AoE).** 8 pages + unlimited appendix, double-blind.

| When | Work |
|---|---|
| Dec 20–27 | Decisive run (Section 2). Then all conditions on UCI + MHealth, 3 seeds. **Go/no-go on Dec 27.** |
| Dec 28 – Jan 3 | PAMAP2, size sweep (Llama 1B/3B/8B), Qwen family, layer probes |
| Jan 4–10 | Second LLM-sensor method if time allows (e.g., LLaSA), cross-dataset tests, start writing |
| Jan 14 | Abstract and author list on OpenReview |
| Jan 14–22 | Finish paper, figures, appendix, anonymized code |

What ICML reviewers will expect:
1. More than one model: at least a second LLM family (Qwen is ready in the code).
2. Full controls on 3 datasets (6, 15 and 27 channels), 3 seeds, significance tests.
3. A "why": layer probes showing what the LLM adds beyond Chronos and the numbers.

If the decisive run is not done by Dec 27, ICML is not realistic. We then switch
to ACL Rolling Review. The same paper cannot be under review at both at once.

---

## 4. Running on Colab (L4, 24 GB)

The L4 is enough for 1B/3B runs on UCI and MHealth. Run 8B and PAMAP2 on the
A100 40GB or RTX Pro 6000.

**Hugging Face token:** add it in Colab's Secrets panel (key icon) as `HF_TOKEN`
and allow notebook access. Cell 1 passes it to the scripts. Never write the token in a cell or in code.

**Model access needed (request on each model page, use real name + BRAC University):**
- `meta-llama/Llama-3.2-3B` (now), `meta-llama/Llama-3.2-1B` and
  `meta-llama/Meta-Llama-3-8B` (size sweep).
- Not gated: Chronos (`amazon/chronos-t5-*`) and Qwen (`Qwen/Qwen2.5-*`).
- If Llama access is not ready, set `llms: [qwen-3b]` in `configs/matrix_main.yaml`.

**Cells:**

```python
# 1. GPU + Drive + HF token (re-run after every restart)
!nvidia-smi
import os
from google.colab import drive, userdata
drive.mount('/content/drive')
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")   # reads the secret; never paste the token itself
!mkdir -p /content/drive/MyDrive/sensorllm/runs
```

```python
# 2. Code (keep code and data on Colab's local disk, NOT on Drive: Drive reads are slow)
%cd /content
!git clone https://github.com/Dipto22299520/sensor-lm sensorllm-controls || (cd sensorllm-controls && git pull)
%cd /content/sensorllm-controls
!pip install -q -r requirements.txt
# runs/ lives on Drive, so nothing is lost when Colab disconnects
!rm -rf runs && ln -s /content/drive/MyDrive/sensorllm/runs runs
```

```python
# 3. Check model access (expects 3072)
from transformers import AutoConfig
print(AutoConfig.from_pretrained("meta-llama/Llama-3.2-3B").hidden_size)
```

```python
# 4a. FIRST session only: get UCI-HAR, prepare, cache, save cache to Drive
!mkdir -p data/raw && cd data/raw && \
  wget -q -O uci.zip "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip" && \
  unzip -q uci.zip && unzip -q "UCI HAR Dataset.zip" && mv "UCI HAR Dataset" UCI_HAR_Dataset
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
# 5. Run (finished jobs are skipped, so just re-run this cell after a disconnect)
!python scripts/run_matrix.py configs/matrix_main.yaml --datasets uci --seeds 0 \
    --only sensorllm no_smry smry_only llm_random --device cuda
!python scripts/analyze.py configs/matrix_main.yaml
```

**Tips:**
- Out of GPU memory: in `configs/matrix_main.yaml`, halve `batch_size` and double
  `grad_accum` (for `stage1` and/or `stage2`). The effective batch stays the same.
- The UCI cache is about 16 GB. With High-RAM, add `preload_cache: true` under
  `stage2` for faster training. Otherwise leave it.
- Time the first job before planning the rest. We have not measured runs on an L4.
- Check one input: open `runs/main/uci/<llm>/sensorllm/seed0/metrics.json` and read
  `example_input`. It should show sensor tokens for 6 channels, then
  "Statistics for each channel" with Mean/StdDev lines, then a question.

---

## 5. Rules

- **One project.** Results come only from `sensorllm-controls`. The `sensorllm-icml`
  ("SensorLLM++") repo does not use a real LLM or Chronos in its experiments, and can
  fall back to synthetic data. Do not report numbers from it.
- **Smoke-test numbers mean nothing.** They come from tiny random models on fake data.
- **Do not change** conditions, splits or hyperparameters (except batch size for
  memory) without telling Dipto. Note any change: file, old value, new value.
- **Check the ASSUMED fields** in `configs/datasets.yaml` against the paper's appendix
  (test subjects, strides, UCI signal choice) before the full runs.
- **Never share the HF token** in chats, code, notebooks or commits.

---

## 6. Who does what

| Person | Role |
|---|---|
| Junior (runs) | Runs experiments, sends `report.md` and logs after each step |
| Dipto (coordinator) | Codebase, analysis, keeps the plan on track, writes with the team |
| Supervisor | Approves framing and the go/no-go on Dec 27, reviews the draft |

## Reference

Li, Z., Deldari, S., Chen, L., Xue, H., Salim, F. D. *SensorLLM: Aligning Large
Language Models with Motion Sensors for Human Activity Recognition.* EMNLP 2025, pp. 354–379.