# Stage A Master Summary: Online BabyAI Adaptive-Ours (A-2) & 3-Env Multi-Task MT-Ours (A-3)
Updated: 2026-12-26 18:41:36

## A-2. BabyAI 100% Online Closed-Loop Adaptive-Ours (n=90, Iso-Budget = 410/iter)

| Stage | B0 Baseline STaR (SR / AvgR) | **A-2 Online BabyAI Adaptive-Ours (SR / AvgR)** | Coverage |
| :--- | :---: | :---: | :---: |
| BC (400) | **64.44%** / 60.07% | (same BC) | — |
| Iter 1 | **81.11%** / 76.02% | **80.00%** / 74.31% | 85.6% |
| Iter 2 | **80.00%** / 75.30% | **80.00%** / 74.66% | 91.7% |
| Iter 3 | **87.78%** / 82.49% | **84.44%** / 79.21% | 94.6% |
| Iter 4 | **81.11%** / 76.24% | **82.22%** / 77.60% | 95.1% |

## A-3. Unified 3-Env Multi-Task MT-Ours vs MT-B0 (Iso-Budget = 1,084 rollouts/iter)

| Stage | Method | WebShop SR / AvgR | BabyAI SR / AvgR | TextCraft SR / AvgR | **3-Env Macro SR** | **3-Env Macro AvgR** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| MT-BC | Shared Init (1,600) | 53.0% / 75.9% | 75.6% / 71.0% | 49.0% / 49.0% | **59.19%** | **65.32%** |
| Iter 1 | MT-B0 (Baseline) | 52.5% / 75.6% | 78.9% / 74.0% | 47.0% / 47.0% | **59.46%** | **65.54%** |
| Iter 1 | **MT-Ours (Cross-Env)** | 54.5% / 77.0% | 85.6% / 80.2% | 49.0% / 49.0% | **63.02%** | **68.74%** |
| Iter 2 | MT-B0 (Baseline) | 53.0% / 75.7% | 85.6% / 80.8% | 48.0% / 48.0% | **62.19%** | **68.16%** |
| Iter 2 | **MT-Ours (Cross-Env)** | 55.5% / 77.0% | 88.9% / 83.2% | 49.0% / 49.0% | **64.46%** | **69.73%** |
| Iter 3 | MT-B0 (Baseline) | 53.0% / 75.9% | 88.9% / 83.8% | 48.0% / 48.0% | **63.30%** | **69.24%** |
| Iter 3 | **MT-Ours (Cross-Env)** | 57.5% / 78.8% | 84.4% / 79.5% | 48.0% / 48.0% | **63.31%** | **68.79%** |
| Iter 4 | MT-B0 (Baseline) | 53.5% / 75.5% | 85.6% / 81.0% | 47.0% / 47.0% | **62.02%** | **67.84%** |
| Iter 4 | **MT-Ours (Cross-Env)** | 57.5% / 78.6% | 87.8% / 82.4% | 44.0% / 44.0% | **63.09%** | **68.32%** |
