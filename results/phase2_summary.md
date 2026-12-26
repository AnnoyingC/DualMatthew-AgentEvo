# Phase 2 Adaptive Easy-Cap Cross-Env Summary (8x Kunlunxin P800)
Updated: 2026-12-26 04:31:50

## 1. BabyAI Adaptive Gate (Iter 4, reusing 95.85% coverage rollouts, n=90)

| Variant | Official SR / AvgR | Notes |
| :--- | :---: | :--- |
| B0 BabyAI Iter 3 ★ (Peak) | **87.78%** / 82.49% | Baseline Peak |
| B0 BabyAI Iter 4 ↓ (Collapse) | **81.11%** / 76.24% | −6.67 pp drop |
| BabyAI Ours (fixed cap=120) Iter 4 | **81.11%** / 76.53% | Dropped 114 solved mazes |
| **BabyAI Adaptive-A2 (keep all, no DPO) Iter 4** | **81.11%** / 76.19% | All 393 unique solved |
| **BabyAI Adaptive-Ours (keep all + gentle DPO) Iter 4** | **82.22%** / 77.27% | All 393 + β=0.5, λ=0.15 |

## 2. BabyAI Full 4-Round Adaptive Curve (n=90, Iso-Budget = 410 rollouts/iter)

| Stage | B0 Baseline STaR (SR / AvgR) | BabyAI Fixed-Cap (SR / AvgR) | **BabyAI Adaptive Winner (SR / AvgR)** |
| :--- | :---: | :---: | :---: |
| BC (400) | **64.44%** / 60.07% | (same BC) | (same BC) |
| Iter 1 | **81.11%** / 76.02% | **76.67%** / 71.50% | — |
| Iter 2 | **80.00%** / 75.30% | **78.89%** / 73.63% | — |
| Iter 3 | **87.78%** / 82.49% | **80.00%** / 75.17% | — |
| Iter 4 | **81.11%** / 76.24% | **81.11%** / 76.53% | **82.22%** / 77.27% |

## 3. TextCraft Official AgentEval (n=100, Iso-Budget = 174 rollouts/iter)

| Stage | B0 Baseline STaR (SR / AvgR) | **TextCraft Adaptive (SR / AvgR)** | Explore Coverage |
| :--- | :---: | :---: | :---: |
| BC (200) | **31.00%** / 31.00% | (same BC) | — |
| Iter 1 | **36.00%** / 36.00% | **40.00%** / 40.00% | 37.9% |
| Iter 2 | **38.00%** / 38.00% | **38.00%** / 38.00% | 47.7% |
| Iter 3 | **34.00%** / 34.00% | **44.00%** / 44.00% | 54.6% |
| Iter 4 | **37.00%** / 37.00% | **45.00%** / 45.00% | 62.6% |
