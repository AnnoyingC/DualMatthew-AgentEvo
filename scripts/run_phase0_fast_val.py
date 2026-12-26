#!/usr/bin/env python3
"""
Phase 0 Fast Validation Pipeline (~55 min on 8x Kunlunxin P800, 8x3=24 workers):
  Step 1: A1 Hard-Seeded 1k BC Gate (prepare -> 8-card DDP 3ep -> 200-task eval)
  Step 2: Pass@4 Hard-Task Rescue Probe on B0 Iter 1 198 failures (792 rollouts, T=0.8)
  Step 3: A2 Anti-Matthew Replay Iter 1 (Easy-Cap 300 + Upweighted Hard Rescues -> 8-card DDP -> 200-task eval)
  Step 4: Ours Iter 1 (A2 + Failure-Aware Length-Normalized Action-Masked SFT+DPO -> 8-card DDP -> 200-task eval)
  Step 5: Generate Phase 0 Fast Validation Scorecard (phase0_summary.md & phase0_summary.json)

Fully idempotent / resumable: every completed step is skipped on restart.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict

BASE_DIR = "/data/AC2/AgentGym"
BASE_MODEL = f"{BASE_DIR}/models/Llama-2-7b-chat-hf"
B0_BC_FILE = f"{BASE_DIR}/data_manifests/webshop_b/bc_train_1000.json"
B0_BC_ADAPTER = f"{BASE_DIR}/runs/webshop_b/bc/adapter"
B0_ITER1_ROLLOUT = f"{BASE_DIR}/rollouts/webshop_b/iter_1/trajectories.jsonl"
EVAL_OFFICIAL_200 = f"{BASE_DIR}/data_manifests/webshop_b/eval_official_200.json"

DATA_DIR = f"{BASE_DIR}/data_manifests/phase0"
RUNS_DIR = f"{BASE_DIR}/runs/phase0"
ROLLOUT_DIR = f"{BASE_DIR}/rollouts/phase0"
EVAL_DIR = f"{BASE_DIR}/eval/phase0"

PY = "/data/AC2/miniconda3/envs/agentgym-xpu/bin/python"
TORCHRUN = "/data/AC2/miniconda3/envs/agentgym-xpu/bin/torchrun"


def run_cmd(cmd, desc):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print("\n" + "=" * 78, flush=True)
    print(f">>> [{ts}] {desc}", flush=True)
    print(">>> CMD:", " ".join(cmd), flush=True)
    print("=" * 78, flush=True)
    t0 = time.time()
    rc = subprocess.run(cmd).returncode
    dt = (time.time() - t0) / 60.0
    if rc != 0:
        print(f"!!! [{desc}] FAILED with exit code {rc} after {dt:.2f} min", flush=True)
        sys.exit(rc)
    print(f"<<< [{desc}] FINISHED in {dt:.2f} min", flush=True)


def run_sft_ddp(train_file, output_dir, init_adapter, epochs, lr, seed, num_gpus=8, port=29611):
    done_marker = os.path.join(output_dir, "train_summary.json")
    adapter_cfg = os.path.join(output_dir, "adapter", "adapter_config.json")
    if os.path.exists(done_marker) and os.path.exists(adapter_cfg):
        print(f"[SKIP] Training already done: {output_dir}", flush=True)
        return
    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        TORCHRUN, "--nproc_per_node", str(num_gpus), "--master_port", str(port),
        f"{BASE_DIR}/scripts/train_lora_ddp.py",
        "--base_model", BASE_MODEL,
        "--train_file", train_file,
        "--output_dir", output_dir,
        "--epochs", str(epochs),
        "--lr", str(lr),
        "--grad_accum", "2",
        "--max_len", "4096",
        "--seed", str(seed),
        "--log_every", "10",
    ]
    if init_adapter:
        cmd += ["--init_adapter", init_adapter]
    run_cmd(cmd, f"8-Card DDP LoRA SFT ({os.path.basename(output_dir)}, ep={epochs}, lr={lr})")


def run_sft_dpo_ddp(sft_file, dpo_file, output_dir, init_adapter, epochs, lr, dpo_beta, dpo_lambda, seed, num_gpus=8, port=29621):
    done_marker = os.path.join(output_dir, "train_summary.json")
    adapter_cfg = os.path.join(output_dir, "adapter", "adapter_config.json")
    if os.path.exists(done_marker) and os.path.exists(adapter_cfg):
        print(f"[SKIP] SFT+DPO training already done: {output_dir}", flush=True)
        return
    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        TORCHRUN, "--nproc_per_node", str(num_gpus), "--master_port", str(port),
        f"{BASE_DIR}/scripts/train_lora_sft_dpo_ddp.py",
        "--base_model", BASE_MODEL,
        "--init_adapter", init_adapter,
        "--sft_file", sft_file,
        "--dpo_file", dpo_file,
        "--output_dir", output_dir,
        "--epochs", str(epochs),
        "--lr", str(lr),
        "--grad_accum", "2",
        "--max_len", "4096",
        "--dpo_beta", str(dpo_beta),
        "--dpo_lambda", str(dpo_lambda),
        "--seed", str(seed),
        "--log_every", "10",
    ]
    run_cmd(cmd, f"8-Card DDP SFT+DPO ({os.path.basename(output_dir)}, beta={dpo_beta}, lam={dpo_lambda})")


def run_rollout(adapter_path, tasks_file, output_dir, tag, num_gpus=8, procs_per_gpu=3, num_servers=16, do_sample=False, temperature=0.8, seed=42):
    summary_path = os.path.join(output_dir, "summary.json")
    if os.path.exists(summary_path):
        print(f"[SKIP] Rollout already done: {summary_path}", flush=True)
        return
    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        PY, "-u", f"{BASE_DIR}/scripts/rollout_env_8xpu.py",
        "--env_type", "webshop",
        "--base_model", BASE_MODEL,
        "--adapter_path", adapter_path,
        "--tasks_file", tasks_file,
        "--output_dir", output_dir,
        "--base_port", "36001",
        "--num_gpus", str(num_gpus),
        "--procs_per_gpu", str(procs_per_gpu),
        "--num_servers", str(num_servers),
        "--max_round", "10",
        "--max_new_tokens", "256",
        "--max_length", "4096",
        "--seed", str(seed),
        "--tag", tag,
    ]
    if do_sample:
        cmd += ["--do_sample", "--temperature", str(temperature), "--top_p", "0.95"]
    run_cmd(cmd, f"Rollout {tag} (8x{procs_per_gpu}={num_gpus*procs_per_gpu} workers, sample={do_sample})")


def build_pass4_tasks(k=4):
    out_path = os.path.join(DATA_DIR, f"pass{k}_iter1_failed_tasks.json")
    meta_path = os.path.join(DATA_DIR, f"pass{k}_iter1_meta.json")
    if os.path.exists(out_path) and os.path.exists(meta_path):
        return out_path
    rows = [json.loads(l) for l in open(B0_ITER1_ROLLOUT, "r", encoding="utf-8") if l.strip()]
    passed = [r for r in rows if float(r.get("reward", 0.0)) > 0.99]
    failed = [r for r in rows if float(r.get("reward", 0.0)) <= 0.99]

    tasks = []
    for retry_k in range(k):
        for r in failed:
            orig_idx = r["item_id"].split("_")[-1]
            tasks.append({"item_id": f"webshop_k{retry_k}_{orig_idx}"})

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2)
    meta = {
        "source_iter1": B0_ITER1_ROLLOUT,
        "iter1_passed": len(passed),
        "iter1_failed": len(failed),
        "k": k,
        "total_passk_rollouts": len(tasks),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("Built Pass@K tasks:", json.dumps(meta), flush=True)
    return out_path


def build_a2_and_ours_datasets(easy_cap=300, max_neg_per_task=2):
    a2_sft_path = os.path.join(DATA_DIR, "a2_iter1_sft.json")
    dpo_pairs_path = os.path.join(DATA_DIR, "ours_iter1_dpo_pairs.json")
    stats_path = os.path.join(DATA_DIR, "phase0_rescue_stats.json")

    bc_data = json.load(open(B0_BC_FILE, "r", encoding="utf-8"))
    iter1_rows = [json.loads(l) for l in open(B0_ITER1_ROLLOUT, "r", encoding="utf-8") if l.strip()]
    pass4_rows = [json.loads(l) for l in open(os.path.join(ROLLOUT_DIR, "pass4_iter1/trajectories.jsonl"), "r", encoding="utf-8") if l.strip()]

    iter1_easy = [r for r in iter1_rows if float(r.get("reward", 0.0)) > 0.99 and r.get("finish_reason") != "env_error"]
    iter1_fail_by_id = {
        r["item_id"]: r for r in iter1_rows
        if float(r.get("reward", 0.0)) <= 0.99 and r.get("finish_reason") != "env_error"
    }

    by_orig_id = defaultdict(list)
    for r in pass4_rows:
        orig_id = "webshop_" + r["item_id"].split("_")[-1]
        if r.get("finish_reason") != "env_error":
            by_orig_id[orig_id].append(r)

    rescued_pos = []
    dpo_pairs = []
    partial_neg_count = 0
    zero_neg_count = 0

    for orig_id, retries in sorted(by_orig_id.items()):
        wins = [r for r in retries if float(r.get("reward", 0.0)) > 0.99]
        if not wins:
            continue
        wins.sort(key=lambda r: (r.get("rounds", 99), r.get("gen_tokens", 99999)))
        best_win = wins[0]
        rescued_pos.append({
            "item_id": orig_id,
            "conversations": best_win["conversations"],
            "reward": best_win["reward"],
            "source": "pass4_rescued_hard",
        })

        losers = []
        if orig_id in iter1_fail_by_id:
            losers.append(iter1_fail_by_id[orig_id])
        for r in retries:
            if float(r.get("reward", 0.0)) <= 0.99:
                losers.append(r)

        seen_neg = set()
        unique_losers = []
        win_sig = "||".join(m["value"] for m in best_win["conversations"] if m.get("from") == "gpt")
        for l in sorted(losers, key=lambda x: -float(x.get("reward", 0.0))):
            sig = "||".join(m["value"] for m in l["conversations"] if m.get("from") == "gpt")
            if sig and sig != win_sig and sig not in seen_neg:
                seen_neg.add(sig)
                unique_losers.append(l)

        for l in unique_losers[:max_neg_per_task]:
            rr = float(l.get("reward", 0.0))
            if rr > 0.0:
                partial_neg_count += 1
            else:
                zero_neg_count += 1
            dpo_pairs.append({
                "item_id": orig_id,
                "reward_chosen": float(best_win["reward"]),
                "reward_rejected": rr,
                "chosen": {"item_id": orig_id, "conversations": best_win["conversations"]},
                "rejected": {"item_id": orig_id, "conversations": l["conversations"]},
            })

    rng = random.Random(42)
    easy_shuffled = list(iter1_easy)
    rng.shuffle(easy_shuffled)
    easy_kept = [
        {"item_id": r["item_id"], "conversations": r["conversations"], "reward": r["reward"], "source": "iter1_easy_cap"}
        for r in easy_shuffled[:easy_cap]
    ]

    n_rescued = len(rescued_pos)
    hard_mult = max(2, min(4, round(easy_cap / max(1, n_rescued)))) if n_rescued > 0 else 1
    hard_replicated = rescued_pos * hard_mult

    sft_pool = list(bc_data) + easy_kept + hard_replicated
    rng.shuffle(sft_pool)
    rng.shuffle(dpo_pairs)

    with open(a2_sft_path, "w", encoding="utf-8") as f:
        json.dump(sft_pool, f, ensure_ascii=False)
    with open(dpo_pairs_path, "w", encoding="utf-8") as f:
        json.dump(dpo_pairs, f, ensure_ascii=False)

    stats = {
        "iter1_failed_total": len(iter1_fail_by_id),
        "pass4_total_rollouts": len(pass4_rows),
        "pass4_rescued_hard_tasks": n_rescued,
        "pass4_rescue_rate_pct": round(100.0 * n_rescued / max(1, len(iter1_fail_by_id)), 2),
        "effective_pool_coverage_pct": round(100.0 * (len(iter1_easy) + n_rescued) / 1000.0, 2),
        "easy_cap_count": len(easy_kept),
        "hard_mult": hard_mult,
        "hard_replicated_count": len(hard_replicated),
        "a2_total_sft_samples": len(sft_pool),
        "dpo_total_pairs": len(dpo_pairs),
        "dpo_partial_reward_neg_pairs": partial_neg_count,
        "dpo_zero_reward_neg_pairs": zero_neg_count,
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print("\n=== PASS@4 RESCUE & DATASET STATS ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)
    return a2_sft_path, dpo_pairs_path, stats


def write_scorecard():
    os.makedirs(EVAL_DIR, exist_ok=True)

    def load_j(p):
        return json.load(open(p, "r", encoding="utf-8")) if os.path.exists(p) else None

    def eval_extra(eval_dir):
        tp = os.path.join(eval_dir, "trajectories.jsonl")
        if not os.path.exists(tp):
            return {}
        rows = [json.loads(l) for l in open(tp, "r", encoding="utf-8") if l.strip()]
        part = [r["reward"] for r in rows if 0 < float(r.get("reward", 0.0)) <= 0.99]
        zero = sum(1 for r in rows if float(r.get("reward", 0.0)) == 0.0)
        bt = sum(
            1 for r in rows
            if any(
                ("< prev" in m["value"].lower()) or ("back to search" in m["value"].lower())
                for m in r.get("conversations", []) if m.get("from") == "gpt"
            )
        )
        return {"partial_fail": len(part), "zero_fail": zero, "backtrack_tasks": bt}

    rows_meta = [
        ("B0 BC (1k Uniform)", f"{BASE_DIR}/eval/webshop_b/bc"),
        ("A1 BC (1k Hard-Seeded)", f"{EVAL_DIR}/a1_bc"),
        ("B0 Iter 1 (Baseline STaR)", f"{BASE_DIR}/eval/webshop_b/iter_1"),
        ("B0 Iter 3 ★ (Baseline Peak)", f"{BASE_DIR}/eval/webshop_b/iter_3"),
        ("B0 Iter 4 ↓ (Baseline Collapse)", f"{BASE_DIR}/eval/webshop_b/iter_4"),
        ("A2 Iter 1 (Pass@4 + Easy-Cap)", f"{EVAL_DIR}/a2_iter1"),
        ("Ours Iter 1 (A2 + Masked SFT+DPO)", f"{EVAL_DIR}/ours_iter1"),
    ]

    summary_data = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "a1_meta": load_j(os.path.join(DATA_DIR, "a1_hard_bc_meta.json")),
        "rescue_stats": load_j(os.path.join(DATA_DIR, "phase0_rescue_stats.json")),
        "ours_train": load_j(os.path.join(RUNS_DIR, "ours_iter1/train_summary.json")),
        "results": {},
    }

    lines = [
        "# Phase 0 Fast Validation Scorecard (WebShop Official Eval n=200, 8x P800)",
        f"Updated: {summary_data['updated_at']}",
        "",
        "| Method | Eval SR (%) | Avg Reward (%) | Avg Rounds | Partial Fails | Zero Fails | Backtrack | Env Err |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, d in rows_meta:
        s = load_j(os.path.join(d, "summary.json"))
        ex = eval_extra(d)
        if s:
            summary_data["results"][label] = {**s, **ex}
            pf = ex.get("partial_fail", "-")
            zf = ex.get("zero_fail", "-")
            bt = ex.get("backtrack_tasks", "-")
            lines.append(
                f"| {label} | **{s['success_rate_pct']:.2f}** ({s['success_count']}/{s['valid_tasks']}) | "
                f"**{s['avg_reward_pct']:.2f}** | {s['avg_rounds']:.2f} | "
                f"{pf} | {zf} | {bt} | {s['env_error_count']} |"
            )
        else:
            lines.append(f"| {label} | pending | - | - | - | - | - | - |")

    if summary_data["rescue_stats"]:
        rs = summary_data["rescue_stats"]
        lines += [
            "",
            "## Pass@4 Hard-Example Rescue & DPO Pair Stats (on B0 Iter 1 198 Failures)",
            f"- Rescued hard tasks: **{rs['pass4_rescued_hard_tasks']}/{rs['iter1_failed_total']} ({rs['pass4_rescue_rate_pct']}%)**",
            f"- Effective 1k explore pool coverage after 1 round: **80.2% -> {rs['effective_pool_coverage_pct']}%**",
            f"- A2 SFT Pool: `1,000 BC + {rs['easy_cap_count']} Easy-Cap + {rs['hard_replicated_count']} ({rs['pass4_rescued_hard_tasks']}x{rs['hard_mult']}) Hard Rescues = {rs['a2_total_sft_samples']}`",
            f"- Ours DPO Pairs: **{rs['dpo_total_pairs']}** on-policy pairs (`{rs['dpo_partial_reward_neg_pairs']}` partial-reward near-misses + `{rs['dpo_zero_reward_neg_pairs']}` zero-reward)",
        ]

    if summary_data["ours_train"]:
        ot = summary_data["ours_train"]
        dacc = (ot["mean_last10_dpo_acc"] or 0.0) * 100.0
        dmarg = ot["mean_last10_dpo_margin"] or 0.0
        lines += [
            f"- Ours SFT+DPO Training: `sft {ot['initial_sft_loss']} -> {ot['final_sft_loss']}`, `dpo {ot['initial_dpo_loss']} -> {ot['final_dpo_loss']}`, last-10 DPO acc **{dacc:.1f}%**, margin `{dmarg:+.4f}`, peak HBM `{ot['peak_mem_gb']} GB`",
        ]

    md_path = os.path.join(EVAL_DIR, "phase0_summary.md")
    js_path = os.path.join(EVAL_DIR, "phase0_summary.json")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(js_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)
    print(f"[REPORT] Updated {md_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--procs_per_gpu", type=int, default=3)
    parser.add_argument("--dpo_beta", type=float, default=2.0)
    parser.add_argument("--dpo_lambda", type=float, default=0.5)
    parser.add_argument("--easy_cap", type=int, default=300)
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RUNS_DIR, exist_ok=True)
    os.makedirs(ROLLOUT_DIR, exist_ok=True)
    os.makedirs(EVAL_DIR, exist_ok=True)

    t_all = time.time()

    # Step 1: A1 Hard-Seeded 1k BC Gate
    a1_bc_file = os.path.join(DATA_DIR, "a1_hard_bc_1000.json")
    if not os.path.exists(a1_bc_file):
        run_cmd([PY, "-u", f"{BASE_DIR}/scripts/prepare_phase0_a1_bc.py"], "Prepare A1 Hard-Seeded 1k BC")
    run_sft_ddp(a1_bc_file, f"{RUNS_DIR}/a1_bc", init_adapter="", epochs=3, lr=5e-5, seed=42, num_gpus=args.num_gpus, port=29611)
    run_rollout(f"{RUNS_DIR}/a1_bc/adapter", EVAL_OFFICIAL_200, f"{EVAL_DIR}/a1_bc", "phase0_eval_a1_bc", num_gpus=args.num_gpus, procs_per_gpu=args.procs_per_gpu, do_sample=False, seed=42)
    write_scorecard()

    # Step 2: Pass@4 Hard-Task Rescue Probe on B0 Iter 1 198 failures
    pass4_tasks = build_pass4_tasks(k=4)
    run_rollout(B0_BC_ADAPTER, pass4_tasks, f"{ROLLOUT_DIR}/pass4_iter1", "phase0_pass4_iter1", num_gpus=args.num_gpus, procs_per_gpu=args.procs_per_gpu, do_sample=True, temperature=0.8, seed=777)

    # Build A2 & Ours datasets from Pass@4 probe
    a2_sft_path, dpo_pairs_path, _ = build_a2_and_ours_datasets(easy_cap=args.easy_cap, max_neg_per_task=2)
    write_scorecard()

    # Step 3: A2 Anti-Matthew Replay Iter 1 (from exact B0 BC checkpoint)
    run_sft_ddp(a2_sft_path, f"{RUNS_DIR}/a2_iter1", init_adapter=B0_BC_ADAPTER, epochs=1, lr=2e-5, seed=142, num_gpus=args.num_gpus, port=29612)
    run_rollout(f"{RUNS_DIR}/a2_iter1/adapter", EVAL_OFFICIAL_200, f"{EVAL_DIR}/a2_iter1", "phase0_eval_a2_iter1", num_gpus=args.num_gpus, procs_per_gpu=args.procs_per_gpu, do_sample=False, seed=42)
    write_scorecard()

    # Step 4: Ours Iter 1 (A2 + Failure-Aware Length-Normalized Action-Masked SFT+DPO)
    run_sft_dpo_ddp(a2_sft_path, dpo_pairs_path, f"{RUNS_DIR}/ours_iter1", init_adapter=B0_BC_ADAPTER, epochs=1, lr=2e-5, dpo_beta=args.dpo_beta, dpo_lambda=args.dpo_lambda, seed=142, num_gpus=args.num_gpus, port=29621)
    run_rollout(f"{RUNS_DIR}/ours_iter1/adapter", EVAL_OFFICIAL_200, f"{EVAL_DIR}/ours_iter1", "phase0_eval_ours_iter1", num_gpus=args.num_gpus, procs_per_gpu=args.procs_per_gpu, do_sample=False, seed=42)
    write_scorecard()

    print(f"\n=== PHASE 0 FAST VALIDATION COMPLETE in {(time.time()-t_all)/60.0:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
