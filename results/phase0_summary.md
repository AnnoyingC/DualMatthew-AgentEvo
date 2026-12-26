# Phase 0 Fast Validation Scorecard (WebShop Official Eval n=200, 8x P800)
Updated: 2026-12-25 15:16:42

| Method | Eval SR (%) | Avg Reward (%) | Avg Rounds | Partial Fails | Zero Fails | Backtrack | Env Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B0 BC (1k Uniform) | **52.50** (105/200) | **76.24** | 4.98 | 86 | 9 | 0 | 0 |
| A1 BC (1k Hard-Seeded) | **49.50** (99/200) | **74.71** | 4.95 | 92 | 9 | 0 | 0 |
| B0 Iter 1 (Baseline STaR) | **56.50** (113/200) | **78.43** | 4.98 | 77 | 10 | 0 | 0 |
| B0 Iter 3 ★ (Baseline Peak) | **59.00** (118/200) | **79.62** | 5.02 | 72 | 10 | 0 | 0 |
| B0 Iter 4 ↓ (Baseline Collapse) | **56.00** (112/200) | **78.11** | 4.98 | 78 | 10 | 0 | 0 |
| A2 Iter 1 (Pass@4 + Easy-Cap) | **60.00** (120/199) | **79.14** | 4.99 | 69 | 11 | 0 | 1 |
| Ours Iter 1 (A2 + Masked SFT+DPO) | **54.50** (109/200) | **71.49** | 5.84 | 60 | 31 | 53 | 0 |

## Pass@4 Hard-Example Rescue & DPO Pair Stats (on B0 Iter 1 198 Failures)
- Rescued hard tasks: **95/198 (47.98%)**
- Effective 1k explore pool coverage after 1 round: **80.2% -> 89.7%**
- A2 SFT Pool: `1,000 BC + 300 Easy-Cap + 285 (95x3) Hard Rescues = 1585`
- Ours DPO Pairs: **177** on-policy pairs (`163` partial-reward near-misses + `14` zero-reward)
- Ours SFT+DPO Training: `sft 0.08433 -> 0.10766`, `dpo 0.69314 -> 0.4009`, last-10 DPO acc **99.4%**, margin `+0.4688`, peak HBM `18.67 GB`
