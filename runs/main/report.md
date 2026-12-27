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

## mhealth

### mhealth · llama-3b

| Condition | What changes | Macro-F1 | Accuracy | Seeds | Δ vs sensorllm | 95% CI | p (boot) | p (t) |
|---|---|---|---|---|---|---|---|---|
| `sensorllm` | Full pipeline: sensor tokens + Mean/StdDev text, pretrained LLM, stage 1 + stage 2 | 90.2 ± 8.6 | 89.9 ± 8.6 | 3 | – | – | – | – |
| `no_smry` | Remove the Mean/StdDev text | 86.9 ± 0.6 | 86.2 ± 0.6 | 3 | -3.3 | [-4.4, -2.2] | <0.001 | 0.586 |
| `smry_only` | Only the Mean/StdDev text, no sensor tokens | 25.6 ± 5.8 | 35.5 ± 2.6 | 3 | -64.5 | [-65.8, -63.2] | <0.001 | 0.008 |
| `llm_random` | Same LLM architecture, random weights | 93.3 ± 2.1 | 92.7 ± 2.3 | 3 | +3.1 | [+2.3, +4.0] | <0.001 | 0.511 |
| `no_stage1` | Skip stage-1 alignment | 90.2 ± 2.5 | 90.5 ± 1.8 | 3 | +0.1 | [-1.1, +1.2] | 0.904 | 0.992 |
| `chronos_mlp` | Chronos tokens (mean-pooled) + MLP | 90.0 ± 0.1 | 89.2 ± 0.1 | 3 | -0.1 | [-1.3, +1.1] | 0.836 | 0.984 |
| `chronos_mlp_stats` | Chronos + Mean/StdDev features + MLP | 92.7 ± 0.1 | 92.0 ± 0.1 | 3 | +2.5 | [+1.3, +3.6] | <0.001 | 0.659 |
| `stats_only` | Mean/StdDev features only + MLP | 99.1 ± 0.1 | 99.1 ± 0.1 | 3 | +9.0 | [+8.2, +9.8] | <0.001 | 0.208 |

Key comparisons:

- `no_smry` − `sensorllm`: **-3.3** macro-F1 (95% CI -4.4 to -2.2, 3 seed(s), 2 test subjects, bootstrap over windows)
- `smry_only` − `sensorllm`: **-64.5** macro-F1 (95% CI -65.8 to -63.2, 3 seed(s), 2 test subjects, bootstrap over windows)
- `llm_random` − `sensorllm`: **+3.1** macro-F1 (95% CI +2.3 to +4.0, 3 seed(s), 2 test subjects, bootstrap over windows)
- `no_stage1` − `sensorllm`: **+0.1** macro-F1 (95% CI -1.1 to +1.2, 3 seed(s), 2 test subjects, bootstrap over windows)
- `chronos_mlp_stats` − `sensorllm`: **+2.5** macro-F1 (95% CI +1.3 to +3.6, 3 seed(s), 2 test subjects, bootstrap over windows)

Per-class F1 (mhealth · llama-3b):

| Condition | standing still | sitting and relaxing | lying down | walking | climbing stairs | waist bends forward | frontal elevation of arms | knees bending | cycling | jogging | running | jumping front and back |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `sensorllm` | 73.8 | 59.9 | 65.5 | 99.9 | 96.4 | 98.7 | 99.7 | 95.2 | 100.0 | 96.3 | 96.5 | 100.0 |
| `no_smry` | 61.1 | 40.5 | 49.3 | 100.0 | 99.0 | 98.3 | 100.0 | 97.4 | 100.0 | 98.4 | 98.7 | 99.6 |
| `smry_only` | 6.5 | 27.1 | 56.8 | 28.2 | 22.6 | 33.1 | 4.0 | 5.2 | 60.5 | 35.6 | 27.8 | 0.0 |
| `llm_random` | 75.0 | 65.5 | 80.2 | 100.0 | 100.0 | 99.7 | 100.0 | 99.7 | 100.0 | 99.6 | 99.6 | 100.0 |
| `no_stage1` | 78.6 | 59.2 | 93.2 | 99.9 | 98.0 | 90.1 | 99.1 | 90.1 | 99.9 | 89.8 | 91.7 | 93.1 |
| `chronos_mlp` | 63.8 | 56.0 | 61.7 | 100.0 | 100.0 | 99.5 | 100.0 | 99.6 | 100.0 | 100.0 | 100.0 | 100.0 |
| `chronos_mlp_stats` | 69.4 | 64.7 | 78.6 | 100.0 | 100.0 | 99.7 | 100.0 | 99.7 | 100.0 | 100.0 | 100.0 | 100.0 |
| `stats_only` | 100.0 | 100.0 | 100.0 | 100.0 | 99.3 | 95.6 | 100.0 | 94.8 | 100.0 | 100.0 | 100.0 | 100.0 |

Example `sensorllm` input (mhealth, first test window):

```
The following motion sensor data come from sensors on the chest, left ankle and right lower arm (accelerometer in m/s^2, gyroscope in deg/s), sampled at 50 Hz for 2.00 seconds.
chest x-axis accelerometer: <chest_acc_x_start>[101 sensor tokens]<chest_acc_x_end>
chest y-axis accelerometer: <chest_acc_y_start>[101 sensor tokens]<chest_acc_y_end>
chest z-axis accelerometer: <chest_acc_z_start>[101 sensor tokens]<chest_acc_z_end>
left-ankle x-axis accelerometer: <ankle_acc_x_start>[101 sensor tokens]<ankle_acc_x_end>
left-ankle y-axis accelerometer: <ankle_acc_y_start>[101 sensor tokens]<ankle_acc_y_end>
left-ankle z-axis accelerometer: <ankle_acc_z_start>[101 sensor tokens]<ankle_acc_z_end>
left-ankle x-axis gyroscope: <ankle_gyro_x_start>[101 sensor tokens]<ankle_gyro_x_end>
left-ankle y-axis gyroscope: <ankle_gyro_y_start>[101 sensor tokens]<ankle_gyro_y_end>
left-ankle z-axis gyroscope: <ankle_gyro_z_start>[101 sensor tokens]<ankle_gyro_z_end>
right-arm x-axis accelerometer: <arm_acc_x_start>[101 sensor tokens]<arm_acc_x_end>
right-arm y-axis accelerometer: <arm_acc_y_start>[101 sensor tokens]<arm_acc_y_end>
right-arm z-axis accelerometer: <arm_acc_z_start>[101 sensor tokens]<arm_acc_z_end>
right-arm x-axis gyroscope: <arm_gyro_x_start>[101 sensor tokens]<arm_gyro_x_end>
right-arm y-axis gyroscope: <arm_gyro_y_start>[101 sensor tokens]<arm_gyro_y_end>
right-arm z-axis gyroscope: <arm_gyro_z_start>[101 sensor tokens]<arm_gyro_z_end>
Statistics for each channel:
chest x-axis accelerometer: Mean=-9.599, StdDev=0.137
chest y-axis accelerometer: Mean=-1.858, StdDev=0.121
chest z-axis accelerometer: Mean=-0.074, StdDev=0.144
left-ankle x-axis accelerometer: Mean=0.802, StdDev=0.092
left-ankle y-axis accelerometer: Mean=-9.849, StdDev=0.095
left-ankle z-axis accelerometer: Mean=0.987, StdDev=0.083
left-ankle x-axis gyroscope: Mean=-0.572, StdDev=0.008
left-ankle y-axis gyroscope: Mean=-0.768, StdDev=0.007
left-ankle z-axis gyroscope: Mean=0.354, StdDev=0.007
right-arm x-axis accelerometer: Mean=-2.812, StdDev=0.131
right-arm y-axis accelerometer: Mean=-9.263, StdDev=0.123
right-arm z-axis accelerometer: Mean=1.133, StdDev=0.110
right-arm x-axis gyroscope: Mean=-0.804, StdDev=0.006
right-arm y-axis gyroscope: Mean=-0.703, StdDev=0.008
right-arm z-axis gyroscope: Mean=-0.167, StdDev=0.009
Question: Which activity is the person performing? Options: standing still, sitting and relaxing, lying down, walking, climbing stairs, waist bends forward, frontal elevation of arms, knees bending, cycling, jogging, running, jumping front and back.
Answer:
```

**ASSUMED fields for mhealth** (check against the paper appendix): window, stride, test_subjects

Data: 6684 windows, 15 channels, window 100 samples at 50 Hz.

## Runs

| Run | Test F1 | Acc | Val F1 | Best epoch | Minutes | Trainable params |
|---|---|---|---|---|---|---|
| `mhealth/_nollm/chronos_mlp/seed0` | 90.03 | 89.15 | 90.90 | 6 | 0.0 | 8,133,644 |
| `mhealth/_nollm/chronos_mlp/seed1` | 90.14 | 89.30 | 91.25 | 24 | 0.3 | 8,133,644 |
| `mhealth/_nollm/chronos_mlp/seed2` | 89.98 | 89.15 | 90.58 | 6 | 0.2 | 8,133,644 |
| `mhealth/_nollm/chronos_mlp_stats/seed0` | 92.62 | 91.86 | 93.48 | 31 | 0.0 | 8,149,004 |
| `mhealth/_nollm/chronos_mlp_stats/seed1` | 92.70 | 92.01 | 92.36 | 44 | 0.1 | 8,149,004 |
| `mhealth/_nollm/chronos_mlp_stats/seed2` | 92.72 | 92.01 | 92.94 | 4 | 0.0 | 8,149,004 |
| `mhealth/_nollm/stats_only/seed0` | 99.09 | 99.10 | 94.03 | 29 | 0.0 | 284,684 |
| `mhealth/_nollm/stats_only/seed1` | 99.09 | 99.10 | 95.52 | 61 | 0.0 | 284,684 |
| `mhealth/_nollm/stats_only/seed2` | 99.25 | 99.25 | 92.35 | 10 | 0.0 | 284,684 |
| `mhealth/llama-3b/llm_random/seed0` | 92.29 | 91.71 | 93.41 | 2 | 203.2 | 12,724,236 |
| `mhealth/llama-3b/llm_random/seed1` | 91.83 | 91.11 | 96.22 | 2 | 203.7 | 12,724,236 |
| `mhealth/llama-3b/llm_random/seed2` | 95.71 | 95.40 | 88.02 | 1 | 72.8 | 12,724,236 |
| `mhealth/llama-3b/no_smry/seed0` | 86.86 | 86.66 | 89.48 | 2 | 158.4 | 12,724,236 |
| `mhealth/llama-3b/no_smry/seed1` | 87.42 | 86.36 | 89.60 | 2 | 158.4 | 12,724,236 |
| `mhealth/llama-3b/no_smry/seed2` | 86.27 | 85.46 | 89.20 | 2 | 157.8 | 12,724,236 |
| `mhealth/llama-3b/no_stage1/seed0` | 90.06 | 90.50 | 79.20 | 2 | 203.8 | 12,724,236 |
| `mhealth/llama-3b/no_stage1/seed1` | 92.78 | 92.39 | 87.55 | 2 | 73.8 | 12,724,236 |
| `mhealth/llama-3b/no_stage1/seed2` | 87.84 | 88.70 | 87.11 | 1 | 209.0 | 12,724,236 |
| `mhealth/llama-3b/sensorllm/seed0` | 82.23 | 82.14 | 85.48 | 2 | 204.1 | 12,724,236 |
| `mhealth/llama-3b/sensorllm/seed1` | 89.04 | 88.39 | 83.02 | 2 | 203.3 | 12,724,236 |
| `mhealth/llama-3b/sensorllm/seed2` | 99.22 | 99.17 | 98.41 | 2 | 203.7 | 12,724,236 |
| `mhealth/llama-3b/smry_only/seed0` | 21.39 | 33.61 | 12.54 | 2 | 8.7 | 43,020 |
| `mhealth/llama-3b/smry_only/seed1` | 32.28 | 38.43 | 22.78 | 2 | 8.7 | 43,020 |
| `mhealth/llama-3b/smry_only/seed2` | 23.22 | 34.44 | 17.18 | 2 | 8.7 | 43,020 |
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

48 finished runs. 24 of 72 jobs in the full config are not finished yet.
