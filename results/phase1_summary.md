# Phase 1 Iso-Budget 4-Round Ablation Summary (8x Kunlunxin P800)
Updated: 2026-12-25 22:18:46

## 1. WebShop Official AgentEval (n=200, Iso-Budget = 1,000 rollouts/iter)

| Stage | B0 Baseline STaR (SR / AvgR) | A2 Anti-Matthew Replay (SR / AvgR) | **Ours: A2 + Masked SFT+DPO (SR / AvgR)** |
| :--- | :---: | :---: | :---: |
| BC (1k) | **52.50%** / 76.24% | (same BC) | (same BC) |
| Iter 1 | **56.50%** / 78.43% | **60.50%** / 79.64% | **60.00%** / 79.36% |
| Iter 2 | **59.00%** / 79.48% | **59.00%** / 78.01% | **60.00%** / 79.54% |
| Iter 3 | **59.00%** / 79.62% | **59.50%** / 78.85% | **60.00%** / 78.61% |
| Iter 4 | **56.00%** / 78.11% | **59.00%** / 78.15% | **61.00%** / 79.16% |

## 2. BabyAI Official AgentEval (n=90, Iso-Budget = 410 rollouts/iter)

| Stage | B0 Baseline STaR (SR / AvgR) | **Ours: Anti-Matthew + Masked SFT+DPO (SR / AvgR)** |
| :--- | :---: | :---: |
| BC (400) | **64.44%** / 60.07% | (same BC) |
| Iter 1 | **81.11%** / 76.02% | **76.67%** / 71.50% |
| Iter 2 | **80.00%** / 75.30% | **78.89%** / 73.63% |
| Iter 3 | **87.78%** / 82.49% | **80.00%** / 75.17% |
| Iter 4 | **81.11%** / 76.24% | **81.11%** / 76.53% |
