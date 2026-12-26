#!/usr/bin/env bash
set -euo pipefail
source /data/AC2/AgentGym/env_xpu.sh
PY=/data/AC2/miniconda3/envs/agentgym-xpu/bin/python
TORCHRUN=/data/AC2/miniconda3/envs/agentgym-xpu/bin/torchrun
BASE=/data/AC2/AgentGym

echo "=== [1/3] Fix single env_error in A2 Iter 1 eval (if any) ==="
$PY - << 'PY'
import glob, json, os
ev_dir = "/data/AC2/AgentGym/eval/phase0/a2_iter1"
removed = 0
for sp in sorted(glob.glob(f"{ev_dir}/shards/shard_*.jsonl")):
    lines = open(sp, encoding="utf-8").readlines()
    keep = []
    for l in lines:
        if not l.strip(): continue
        try:
            r = json.loads(l)
            if r.get("finish_reason") == "env_error":
                removed += 1
                print("Removed env_error task:", r.get("item_id"), "from", os.path.basename(sp))
                continue
        except Exception:
            pass
        keep.append(l)
    if len(keep) != len(lines):
        open(sp, "w", encoding="utf-8").writelines(keep)
if removed > 0 and os.path.exists(f"{ev_dir}/summary.json"):
    os.remove(f"{ev_dir}/summary.json")
print("Total env_error lines removed:", removed)
PY

if [ ! -f "${BASE}/eval/phase0/a2_iter1/summary.json" ]; then
  $PY -u "${BASE}/scripts/rollout_env_8xpu.py" \
    --env_type webshop \
    --base_model "${BASE}/models/Llama-2-7b-chat-hf" \
    --adapter_path "${BASE}/runs/phase0/a2_iter1/adapter" \
    --tasks_file "${BASE}/data_manifests/webshop_b/eval_official_200.json" \
    --output_dir "${BASE}/eval/phase0/a2_iter1" \
    --base_port 36001 --num_gpus 8 --procs_per_gpu 3 --num_servers 16 \
    --max_round 10 --max_new_tokens 256 --max_length 4096 --seed 42 \
    --tag phase0_eval_a2_iter1_clean
fi

echo "=== [2/3] Train Ours-v2 Iter 1 (1-epoch DPO: beta=1.0, lam=0.25, max_ep=1.0) ==="
mkdir -p "${BASE}/runs/phase0/ours_v2_iter1"
$TORCHRUN --nproc_per_node=8 --master_port=29631 "${BASE}/scripts/train_lora_sft_dpo_ddp.py" \
  --base_model "${BASE}/models/Llama-2-7b-chat-hf" \
  --init_adapter "${BASE}/runs/webshop_b/bc/adapter" \
  --sft_file "${BASE}/data_manifests/phase0/a2_iter1_sft.json" \
  --dpo_file "${BASE}/data_manifests/phase0/ours_iter1_dpo_pairs.json" \
  --output_dir "${BASE}/runs/phase0/ours_v2_iter1" \
  --epochs 1 --lr 2e-5 --grad_accum 2 --max_len 4096 \
  --dpo_beta 1.0 --dpo_lambda 0.25 --dpo_max_epochs 1.0 \
  --seed 142 --log_every 10

echo "=== [3/3] Eval Ours-v2 Iter 1 on official 200 WebShop tasks ==="
$PY -u "${BASE}/scripts/rollout_env_8xpu.py" \
  --env_type webshop \
  --base_model "${BASE}/models/Llama-2-7b-chat-hf" \
  --adapter_path "${BASE}/runs/phase0/ours_v2_iter1/adapter" \
  --tasks_file "${BASE}/data_manifests/webshop_b/eval_official_200.json" \
  --output_dir "${BASE}/eval/phase0/ours_v2_iter1" \
  --base_port 36001 --num_gpus 8 --procs_per_gpu 3 --num_servers 16 \
  --max_round 10 --max_new_tokens 256 --max_length 4096 --seed 42 \
  --tag phase0_eval_ours_v2_iter1

echo "=== OURS-V2 FAST VERIFICATION COMPLETE ==="
