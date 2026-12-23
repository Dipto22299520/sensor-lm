# Report: main

Config: `matrix_main.yaml` · encoder `chronos-large` · reference condition `sensorllm` · macro-F1 and accuracy in %, mean ± SD over seeds.

Δ = condition − reference (macro-F1 points, mean over matched seeds). CI and p (boot) come from a paired bootstrap over test **subjects** (over **windows** when a dataset has fewer than 5 test subjects: those CIs are too narrow); p (t) is a paired t-test over seeds.

## uci

### uci · llama-3b

| Condition | What changes | Macro-F1 | Accuracy | Seeds | Δ vs sensorllm | 95% CI | p (boot) | p (t) |
|---|---|---|---|---|---|---|---|---|
| `sensorllm` | Full pipeline: sensor tokens + Mean/StdDev text, pretrained LLM, stage 1 + stage 2 | 90.2 ± 0.4 | 89.9 ± 0.4 | 3 | – | – | – | – |
| `no_smry` | Remove the Mean/StdDev text | 89.0 ± 0.3 | 88.5 ± 0.3 | 3 | -1.2 | [-3.7, +1.5] | 0.364 | 0.099 |
| `smry_only` | Only the Mean/StdDev text, no sensor tokens | 43.7 ± 7.0 | 51.3 ± 5.7 | 3 | -46.4 | [-48.3, -44.6] | <0.001 | 0.008 |
| `llm_random` | Same LLM architecture, random weights | 88.6 ± 0.8 | 88.2 ± 0.8 | 3 | -1.6 | [-3.8, +0.9] | 0.193 | 0.110 |
| `no_stage1` | Skip stage-1 alignment | 79.0 ± 13.0 | 79.9 ± 11.1 | 3 | -11.2 | [-11.9, -10.2] | <0.001 | 0.279 |
| `chronos_mlp` | Chronos tokens (mean-pooled) + MLP | 89.2 ± 0.5 | 88.8 ± 0.5 | 3 | -1.0 | [-3.3, +1.4] | 0.399 | 0.187 |
| `chronos_mlp_stats` | Chronos + Mean/StdDev features + MLP | 90.7 ± 0.0 | 90.5 ± 0.1 | 3 | +0.5 | [-1.9, +3.0] | 0.619 | 0.143 |
| `stats_only` | Mean/StdDev features only + MLP | 79.4 ± 0.6 | 80.0 ± 0.6 | 3 | -10.8 | [-17.1, -5.1] | <0.001 | <0.001 |

Key comparisons:

- `no_smry` − `sensorllm`: **-1.2** macro-F1 (95% CI -3.7 to +1.5, 3 seed(s), 9 test subjects, bootstrap over subjects)
- `smry_only` − `sensorllm`: **-46.4** macro-F1 (95% CI -48.3 to -44.6, 3 seed(s), 9 test subjects, bootstrap over subjects)
- `llm_random` − `sensorllm`: **-1.6** macro-F1 (95% CI -3.8 to +0.9, 3 seed(s), 9 test subjects, bootstrap over subjects)
- `no_stage1` − `sensorllm`: **-11.2** macro-F1 (95% CI -11.9 to -10.2, 3 seed(s), 9 test subjects, bootstrap over subjects)
- `chronos_mlp_stats` − `sensorllm`: **+0.5** macro-F1 (95% CI -1.9 to +3.0, 3 seed(s), 9 test subjects, bootstrap over subjects)

Per-class F1 (uci · llama-3b):

| Condition | walking | walking upstairs | walking downstairs | sitting | standing | lying |
|---|---|---|---|---|---|---|
| `sensorllm` | 95.7 | 93.9 | 96.4 | 79.9 | 86.1 | 89.0 |
| `no_smry` | 97.8 | 97.3 | 97.4 | 74.6 | 81.8 | 84.9 |
| `smry_only` | 28.2 | 50.8 | 3.3 | 42.2 | 58.7 | 79.2 |
| `llm_random` | 96.8 | 95.6 | 96.7 | 74.4 | 81.6 | 86.2 |
| `no_stage1` | 92.5 | 90.8 | 87.1 | 49.4 | 73.3 | 80.8 |
| `chronos_mlp` | 94.8 | 94.2 | 96.6 | 78.2 | 83.4 | 87.7 |
| `chronos_mlp_stats` | 95.6 | 94.9 | 97.0 | 80.4 | 84.7 | 91.7 |
| `stats_only` | 72.1 | 68.8 | 70.1 | 82.2 | 85.8 | 97.4 |

Example `sensorllm` input (uci, first test window):

```
The following motion sensor data come from a smartphone worn on the waist (accelerometer in g, gyroscope in rad/s), sampled at 50 Hz for 2.56 seconds.
x-axis accelerometer: <acc_x_start>[129 sensor tokens]<acc_x_end>
y-axis accelerometer: <acc_y_start>[129 sensor tokens]<acc_y_end>
z-axis accelerometer: <acc_z_start>[129 sensor tokens]<acc_z_end>
x-axis gyroscope: <gyro_x_start>[129 sensor tokens]<gyro_x_end>
y-axis gyroscope: <gyro_y_start>[129 sensor tokens]<gyro_y_end>
z-axis gyroscope: <gyro_z_start>[129 sensor tokens]<gyro_z_end>
Statistics for each channel:
x-axis accelerometer: Mean=0.994, StdDev=0.020
y-axis accelerometer: Mean=-0.268, StdDev=0.010
z-axis accelerometer: Mean=0.139, StdDev=0.020
x-axis gyroscope: Mean=0.152, StdDev=0.103
y-axis gyroscope: Mean=-0.008, StdDev=0.142
z-axis gyroscope: Mean=0.046, StdDev=0.031
Question: Which activity is the person performing? Options: walking, walking upstairs, walking downstairs, sitting, standing, lying.
Answer:
```

**ASSUMED fields for uci** (check against the paper appendix): channels (total_acc vs body_acc), test_subjects (official split)

Data: 10299 windows, 6 channels, window 128 samples at 50 Hz.

## Runs

| Run | Test F1 | Acc | Val F1 | Best epoch | Minutes | Trainable params |
|---|---|---|---|---|---|---|
| `uci/_nollm/chronos_mlp/seed0` | 89.53 | 89.18 | 91.66 | 18 | 0.1 | 3,411,974 |
| `uci/_nollm/chronos_mlp/seed1` | 88.56 | 88.23 | 91.66 | 13 | 0.0 | 3,411,974 |
| `uci/_nollm/chronos_mlp/seed2` | 89.37 | 89.07 | 90.91 | 13 | 0.0 | 3,411,974 |
| `uci/_nollm/chronos_mlp_stats/seed0` | 90.74 | 90.46 | 92.52 | 26 | 0.1 | 3,418,118 |
| `uci/_nollm/chronos_mlp_stats/seed1` | 90.75 | 90.50 | 92.47 | 25 | 0.1 | 3,418,118 |
| `uci/_nollm/chronos_mlp_stats/seed2` | 90.67 | 90.40 | 93.00 | 83 | 0.1 | 3,418,118 |
| `uci/_nollm/stats_only/seed0` | 78.99 | 79.54 | 85.63 | 18 | 0.0 | 272,390 |
| `uci/_nollm/stats_only/seed1` | 80.09 | 80.66 | 85.92 | 8 | 0.0 | 272,390 |
| `uci/_nollm/stats_only/seed2` | 79.11 | 79.67 | 85.65 | 21 | 0.0 | 272,390 |
| `uci/llama-3b/llm_random/seed0` | 88.60 | 88.16 | 88.30 | 2 | 92.5 | 12,650,502 |
| `uci/llama-3b/llm_random/seed1` | 87.75 | 87.44 | 88.35 | 2 | 92.2 | 12,650,502 |
| `uci/llama-3b/llm_random/seed2` | 89.30 | 88.97 | 87.24 | 2 | 92.3 | 12,650,502 |
| `uci/llama-3b/no_smry/seed0` | 89.32 | 88.87 | 89.16 | 2 | 79.0 | 12,650,502 |
| `uci/llama-3b/no_smry/seed1` | 88.71 | 88.26 | 86.63 | 2 | 78.5 | 12,650,502 |
| `uci/llama-3b/no_smry/seed2` | 88.87 | 88.46 | 88.67 | 2 | 78.7 | 12,650,502 |
| `uci/llama-3b/no_stage1/seed0` | 88.32 | 88.29 | 86.19 | 2 | 92.8 | 12,650,502 |
| `uci/llama-3b/no_stage1/seed1` | 84.58 | 84.22 | 84.24 | 2 | 92.7 | 12,650,502 |
| `uci/llama-3b/no_stage1/seed2` | 64.11 | 67.32 | 65.67 | 2 | 92.5 | 12,650,502 |
| `uci/llama-3b/sensorllm/seed0` | 89.76 | 89.51 | 91.36 | 2 | 93.4 | 12,650,502 |
| `uci/llama-3b/sensorllm/seed1` | 90.55 | 90.30 | 90.50 | 2 | 92.3 | 12,650,502 |
| `uci/llama-3b/sensorllm/seed2` | 90.22 | 89.92 | 88.61 | 2 | 92.5 | 12,650,502 |
| `uci/llama-3b/smry_only/seed0` | 51.82 | 57.89 | 51.74 | 2 | 6.8 | 24,582 |
| `uci/llama-3b/smry_only/seed1` | 38.98 | 48.35 | 37.10 | 2 | 6.7 | 24,582 |
| `uci/llama-3b/smry_only/seed2` | 40.38 | 47.61 | 40.27 | 1 | 6.8 | 24,582 |

## Status

24 finished runs. 48 of 72 jobs in the full config are not finished yet.
