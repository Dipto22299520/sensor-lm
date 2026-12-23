# Report: main

Config: `matrix_main.yaml` · encoder `chronos-large` · reference condition `sensorllm` · macro-F1 and accuracy in %, mean ± SD over seeds.

Δ = condition − reference (macro-F1 points, mean over matched seeds). CI and p (boot) come from a paired bootstrap over test **subjects** (over **windows** when a dataset has fewer than 5 test subjects: those CIs are too narrow); p (t) is a paired t-test over seeds.

## uci

### uci · llama-3b

| Condition | What changes | Macro-F1 | Accuracy | Seeds | Δ vs sensorllm | 95% CI | p (boot) | p (t) |
|---|---|---|---|---|---|---|---|---|
| `sensorllm` | Full pipeline: sensor tokens + Mean/StdDev text, pretrained LLM, stage 1 + stage 2 | 90.2 ± 0.6 | 89.9 ± 0.6 | 2 | – | – | – | – |
| `no_smry` | Remove the Mean/StdDev text | 89.0 ± 0.4 | 88.6 ± 0.4 | 2 | -1.1 | [-3.2, +1.1] | 0.290 | 0.352 |
| `smry_only` | Only the Mean/StdDev text, no sensor tokens | 45.4 ± 9.1 | 53.1 ± 6.7 | 2 | -44.8 | [-47.1, -42.3] | <0.001 | 0.096 |
| `llm_random` | Same LLM architecture, random weights | 88.2 ± 0.6 | 87.8 ± 0.5 | 2 | -2.0 | [-3.6, +0.1] | 0.057 | 0.250 |
| `no_stage1` | Skip stage-1 alignment | 88.3 | 88.3 | 1 | -1.4 | [-5.6, +2.3] | 0.507 | – |
| `chronos_mlp` | Chronos tokens (mean-pooled) + MLP | 89.5 | 89.2 | 1 | -0.2 | [-2.6, +2.6] | 0.835 | – |
| `chronos_mlp_stats` | Chronos + Mean/StdDev features + MLP | 90.7 | 90.5 | 1 | +1.0 | [-2.2, +3.8] | 0.481 | – |
| `stats_only` | Mean/StdDev features only + MLP | 79.0 | 79.5 | 1 | -10.8 | [-18.0, -4.2] | 0.001 | – |

Key comparisons:

- `no_smry` − `sensorllm`: **-1.1** macro-F1 (95% CI -3.2 to +1.1, 2 seed(s), 9 test subjects, bootstrap over subjects)
- `smry_only` − `sensorllm`: **-44.8** macro-F1 (95% CI -47.1 to -42.3, 2 seed(s), 9 test subjects, bootstrap over subjects)
- `llm_random` − `sensorllm`: **-2.0** macro-F1 (95% CI -3.6 to +0.1, 2 seed(s), 9 test subjects, bootstrap over subjects)
- `no_stage1` − `sensorllm`: **-1.4** macro-F1 (95% CI -5.6 to +2.3, 1 seed(s), 9 test subjects, bootstrap over subjects)
- `chronos_mlp_stats` − `sensorllm`: **+1.0** macro-F1 (95% CI -2.2 to +3.8, 1 seed(s), 9 test subjects, bootstrap over subjects)

Per-class F1 (uci · llama-3b):

| Condition | walking | walking upstairs | walking downstairs | sitting | standing | lying |
|---|---|---|---|---|---|---|
| `sensorllm` | 95.4 | 93.9 | 96.5 | 80.4 | 88.3 | 86.4 |
| `no_smry` | 97.5 | 97.1 | 97.2 | 75.3 | 81.5 | 85.5 |
| `smry_only` | 42.3 | 49.6 | 0.0 | 38.4 | 63.2 | 78.8 |
| `llm_random` | 96.7 | 95.2 | 96.4 | 74.0 | 81.3 | 85.4 |
| `no_stage1` | 94.0 | 92.8 | 89.8 | 74.6 | 83.4 | 95.3 |
| `chronos_mlp` | 96.1 | 95.2 | 96.6 | 78.5 | 82.7 | 88.2 |
| `chronos_mlp_stats` | 93.5 | 93.0 | 97.5 | 82.6 | 85.7 | 92.1 |
| `stats_only` | 69.5 | 68.8 | 69.1 | 82.9 | 86.1 | 97.4 |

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
| `uci/_nollm/chronos_mlp_stats/seed0` | 90.74 | 90.46 | 92.52 | 26 | 0.1 | 3,418,118 |
| `uci/_nollm/stats_only/seed0` | 78.99 | 79.54 | 85.63 | 18 | 0.0 | 272,390 |
| `uci/llama-3b/llm_random/seed0` | 88.60 | 88.16 | 88.30 | 2 | 92.5 | 12,650,502 |
| `uci/llama-3b/llm_random/seed1` | 87.75 | 87.44 | 88.35 | 2 | 92.2 | 12,650,502 |
| `uci/llama-3b/no_smry/seed0` | 89.32 | 88.87 | 89.16 | 2 | 79.0 | 12,650,502 |
| `uci/llama-3b/no_smry/seed1` | 88.71 | 88.26 | 86.63 | 2 | 78.5 | 12,650,502 |
| `uci/llama-3b/no_stage1/seed0` | 88.32 | 88.29 | 86.19 | 2 | 92.8 | 12,650,502 |
| `uci/llama-3b/sensorllm/seed0` | 89.76 | 89.51 | 91.36 | 2 | 93.4 | 12,650,502 |
| `uci/llama-3b/sensorllm/seed1` | 90.55 | 90.30 | 90.50 | 2 | 92.3 | 12,650,502 |
| `uci/llama-3b/smry_only/seed0` | 51.82 | 57.89 | 51.74 | 2 | 6.8 | 24,582 |
| `uci/llama-3b/smry_only/seed1` | 38.98 | 48.35 | 37.10 | 2 | 6.7 | 24,582 |

## Status

12 finished runs. 60 of 72 jobs in the full config are not finished yet.
