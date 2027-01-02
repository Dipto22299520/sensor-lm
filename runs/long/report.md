# Report: long

Config: `matrix_long.yaml` · encoder `chronos-large` · reference condition `sensorllm` · macro-F1 and accuracy in %, mean ± SD over seeds.

Δ = condition − reference (macro-F1 points, mean over matched seeds). CI and p (boot) come from a paired bootstrap over test **subjects** (over **windows** when a dataset has fewer than 5 test subjects: those CIs are too narrow); p (t) is a paired t-test over seeds.

## uci

### uci · llama-3b

| Condition | What changes | Macro-F1 | Accuracy | Seeds | Δ vs sensorllm | 95% CI | p (boot) | p (t) |
|---|---|---|---|---|---|---|---|---|
| `sensorllm` | Full pipeline: sensor tokens + Mean/StdDev text, pretrained LLM, stage 1 + stage 2 | 92.9 ± 2.5 | 92.7 ± 2.5 | 5 | – | – | – | – |
| `no_smry` | Remove the Mean/StdDev text | 89.4 ± 0.7 | 89.0 ± 0.7 | 3 | -2.9 | [-4.4, -1.4] | <0.001 | 0.192 |
| `llm_random` | Same LLM architecture, random weights | 91.2 ± 0.6 | 91.0 ± 0.7 | 4 | -1.3 | [-2.5, -0.2] | 0.017 | 0.444 |
| `llm_random_no_smry` | Random LLM weights and no Mean/StdDev text | 89.3 ± 0.8 | 89.0 ± 0.8 | 3 | -3.0 | [-4.1, -1.8] | <0.001 | 0.327 |
| `chronos_mlp` | Chronos tokens (mean-pooled) + MLP | 90.6 ± 0.4 | 90.3 ± 0.4 | 5 | -2.3 | [-4.0, -0.7] | 0.003 | 0.113 |
| `chronos_mlp_stats` | Chronos + Mean/StdDev features + MLP | 94.9 ± 0.1 | 94.8 ± 0.1 | 5 | +2.0 | [+0.9, +3.1] | <0.001 | 0.161 |
| `stats_only` | Mean/StdDev features only + MLP | 79.6 ± 0.2 | 80.2 ± 0.2 | 5 | -13.3 | [-20.0, -7.3] | <0.001 | <0.001 |

Key comparisons:

- `no_smry` − `sensorllm`: **-2.9** macro-F1 (95% CI -4.4 to -1.4, 3 seed(s), 9 test subjects, bootstrap over subjects)
- `llm_random` − `sensorllm`: **-1.3** macro-F1 (95% CI -2.5 to -0.2, 4 seed(s), 9 test subjects, bootstrap over subjects)
- `llm_random_no_smry` − `sensorllm`: **-3.0** macro-F1 (95% CI -4.1 to -1.8, 3 seed(s), 9 test subjects, bootstrap over subjects)
- `chronos_mlp_stats` − `sensorllm`: **+2.0** macro-F1 (95% CI +0.9 to +3.1, 5 seed(s), 9 test subjects, bootstrap over subjects)

Per-class F1 (uci · llama-3b):

| Condition | walking | walking upstairs | walking downstairs | sitting | standing | lying |
|---|---|---|---|---|---|---|
| `sensorllm` | 97.3 | 96.6 | 97.9 | 84.6 | 87.2 | 94.1 |
| `no_smry` | 96.9 | 96.2 | 97.0 | 77.1 | 84.1 | 85.2 |
| `llm_random` | 97.3 | 96.4 | 97.5 | 80.1 | 88.2 | 87.9 |
| `llm_random_no_smry` | 97.7 | 97.2 | 97.5 | 75.2 | 81.9 | 86.6 |
| `chronos_mlp` | 96.9 | 96.3 | 97.6 | 79.3 | 84.8 | 88.8 |
| `chronos_mlp_stats` | 97.9 | 97.8 | 98.3 | 88.7 | 89.1 | 97.8 |
| `stats_only` | 71.9 | 68.8 | 70.5 | 83.1 | 86.2 | 97.3 |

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
| `uci/_nollm/chronos_mlp/seed0` | 91.06 | 90.77 | 92.51 | 48 | 0.1 | 3,411,974 |
| `uci/_nollm/chronos_mlp/seed1` | 90.83 | 90.50 | 92.63 | 58 | 0.1 | 3,411,974 |
| `uci/_nollm/chronos_mlp/seed2` | 90.74 | 90.36 | 91.96 | 23 | 0.0 | 3,411,974 |
| `uci/_nollm/chronos_mlp/seed3` | 90.04 | 89.75 | 91.78 | 28 | 0.1 | 3,411,974 |
| `uci/_nollm/chronos_mlp/seed4` | 90.36 | 90.09 | 91.82 | 28 | 0.1 | 3,411,974 |
| `uci/_nollm/chronos_mlp_stats/seed0` | 94.83 | 94.67 | 97.34 | 20 | 0.0 | 1,577,734 |
| `uci/_nollm/chronos_mlp_stats/seed1` | 95.03 | 94.88 | 97.33 | 49 | 0.1 | 1,577,734 |
| `uci/_nollm/chronos_mlp_stats/seed2` | 95.03 | 94.88 | 97.22 | 44 | 0.1 | 1,577,734 |
| `uci/_nollm/chronos_mlp_stats/seed3` | 94.84 | 94.67 | 97.39 | 42 | 0.1 | 1,577,734 |
| `uci/_nollm/chronos_mlp_stats/seed4` | 94.85 | 94.71 | 97.39 | 44 | 0.1 | 1,577,734 |
| `uci/_nollm/stats_only/seed0` | 79.69 | 80.22 | 85.71 | 34 | 0.0 | 4,870 |
| `uci/_nollm/stats_only/seed1` | 79.46 | 80.01 | 86.30 | 42 | 0.0 | 4,870 |
| `uci/_nollm/stats_only/seed2` | 79.55 | 80.12 | 86.88 | 58 | 0.0 | 4,870 |
| `uci/_nollm/stats_only/seed3` | 79.96 | 80.49 | 86.48 | 34 | 0.0 | 4,870 |
| `uci/_nollm/stats_only/seed4` | 79.50 | 80.05 | 85.14 | 31 | 0.0 | 4,870 |
| `uci/llama-3b/llm_random/seed0` | 90.36 | 90.06 | 91.79 | 5 | 239.1 | 12,650,502 |
| `uci/llama-3b/llm_random/seed1` | 91.32 | 91.04 | 91.52 | 7 | 239.1 | 12,650,502 |
| `uci/llama-3b/llm_random/seed2` | 91.53 | 91.28 | 92.37 | 6 | 240.4 | 12,650,502 |
| `uci/llama-3b/llm_random/seed3` | 91.79 | 91.55 | 91.16 | 5 | 237.2 | 12,650,502 |
| `uci/llama-3b/llm_random_no_smry/seed0` | 88.53 | 88.12 | 88.84 | 7 | 203.9 | 12,650,502 |
| `uci/llama-3b/llm_random_no_smry/seed1` | 90.17 | 89.82 | 90.44 | 7 | 203.7 | 12,650,502 |
| `uci/llama-3b/llm_random_no_smry/seed2` | 89.30 | 88.94 | 90.24 | 7 | 204.3 | 12,650,502 |
| `uci/llama-3b/no_smry/seed0` | 89.77 | 89.38 | 91.04 | 5 | 155.3 | 12,650,502 |
| `uci/llama-3b/no_smry/seed1` | 88.66 | 88.19 | 89.83 | 4 | 202.8 | 12,650,502 |
| `uci/llama-3b/no_smry/seed2` | 89.81 | 89.48 | 91.50 | 6 | 204.1 | 12,650,502 |
| `uci/llama-3b/sensorllm/seed0` | 94.70 | 94.64 | 95.64 | 7 | 239.4 | 12,650,502 |
| `uci/llama-3b/sensorllm/seed1` | 88.62 | 88.36 | 90.08 | 6 | 240.0 | 12,650,502 |
| `uci/llama-3b/sensorllm/seed2` | 93.71 | 93.45 | 93.27 | 5 | 244.2 | 12,650,502 |
| `uci/llama-3b/sensorllm/seed3` | 93.13 | 92.91 | 93.08 | 7 | 660.9 | 12,650,502 |
| `uci/llama-3b/sensorllm/seed4` | 94.57 | 94.33 | 93.23 | 7 | 236.4 | 12,650,502 |

## Status

30 finished runs. 0 of 12 jobs in the full config are not finished yet.
