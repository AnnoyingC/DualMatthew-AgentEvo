# AgentGym WebShop B-Tier Reproduction Summary (Llama-2-7B-Chat + LoRA on 8x Kunlun P800)

| Stage | Official Eval (n) | Success Rate (%) | Avg Reward (%) | Avg Rounds | Invalid Action (%) | Max-Round Timeout (%) | Wall Time (min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E0 | 200 | **0.00** (0/200) | **0.42** | 6.47 | 0.00 | 25.50 | 22.5 |
| BC | 200 | **52.50** (105/200) | **76.24** | 4.98 | 0.00 | 0.00 | 8.2 |
| Iter1 | 200 | **56.50** (113/200) | **78.43** | 4.98 | 0.00 | 0.00 | 8.7 |
| Iter2 | 200 | **59.00** (118/200) | **79.48** | 5.01 | 0.00 | 0.00 | 1.9 |
| Iter3 | 200 | **59.00** (118/200) | **79.62** | 5.02 | 0.00 | 0.00 | 7.7 |
| Iter4 | 200 | **56.00** (112/200) | **78.11** | 4.98 | 0.00 | 0.00 | 8.0 |

## Exploration & Filtering Statistics (1,000 Unseen Training Tasks / Iter, T=0.7)

| Iteration | Explored | Success (r=1) | Explore Success (%) | Avg Reward (%) | Merged Train Size | Wall Time (min) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Iter 1 | 1000 | 802 | 80.20 | 88.93 | 1802 | 20.1 |
| Iter 2 | 1000 | 819 | 81.90 | 89.85 | 1819 | 21.4 |
| Iter 3 | 1000 | 828 | 82.80 | 90.28 | 1828 | 22.6 |
| Iter 4 | 1000 | 837 | 83.70 | 90.73 | 1837 | 22.7 |

## 8-Card DDP LoRA SFT Training Statistics

| Stage | Samples | Epochs | LR | Steps | Init Loss | Final Loss | Peak Mem (GB) | Train Time (min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BC | 1000 | 3 | 5.0e-05 | 189 | 0.9849 | 0.0835 | 15.85 | 7.25 |
| Iter1 | 1802 | 1 | 2.0e-05 | 113 | 0.0931 | 0.0581 | 15.80 | 4.44 |
| Iter2 | 1819 | 1 | 2.0e-05 | 114 | 0.0888 | 0.1199 | 15.88 | 4.62 |
| Iter3 | 1828 | 1 | 2.0e-05 | 115 | 0.0481 | 0.0361 | 15.86 | 4.62 |
| Iter4 | 1837 | 1 | 2.0e-05 | 115 | 0.0918 | 0.0953 | 15.85 | 4.71 |
