# MLP tuning: uci

Encoder `chronos-large`. Settings picked by mean validation macro-F1 over seeds [0, 1, 2]; only the picked setting was evaluated on test.

| Condition | Settings tried | Default val F1 | Picked val F1 | Test F1 (mean ± SD) | Picked setting |
|---|---|---|---|---|---|
| `chronos_mlp` | 24 | 91.4 | 92.4 | 90.6 ± 0.4 | `{'hidden': [512, 512], 'dropout': 0.5, 'lr': 0.001, 'weight_decay': 0.0001}` |
| `chronos_mlp_stats` | 72 | 92.7 | 97.3 | 94.9 ± 0.1 | `{'hidden': [256], 'dropout': 0.5, 'lr': 0.0003, 'weight_decay': 0.01, 'stats_scale': 16.0}` |
| `stats_only` | 24 | 85.7 | 86.3 | 79.6 ± 0.2 | `{'hidden': [256], 'dropout': 0.1, 'lr': 0.001, 'weight_decay': 0.01}` |
