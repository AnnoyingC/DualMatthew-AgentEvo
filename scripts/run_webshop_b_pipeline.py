import argparse
import json
import os
import subprocess
import sys
import time

ROOT = "/data/AC2/AgentGym"
BASE_MODEL = os.path.join(ROOT, "models", "Llama-2-7b-chat-hf")
SPLITS_DIR = os.path.join(ROOT, "data_manifests", "webshop_b")
RUNS_DIR = os.path.join(ROOT, "runs", "webshop_b")
ROLLOUT_DIR = os.path.join(ROOT, "rollouts", "webshop_b")
EVAL_DIR = os.path.join(ROOT, "eval", "webshop_b")
SCRIPTS_DIR = os.path.join(ROOT, "scripts")

BC_TRAIN_FILE = os.path.join(SPLITS_DIR, "bc_train_1000.json")
EXPLORE_FILE = os.path.join(SPLITS_DIR, "explore_pool_1000.json")
EVAL_FILE = os.path.join(SPLITS_DIR, "eval_official_200.json")


def run_cmd(cmd, desc):
    print(f"\n{'='*72}\n>>> [{time.strftime('%Y-%m-%d %H:%M:%S')}] {desc}\n>>> CMD: {' '.join(cmd)}\n{'='*72}", flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd)
    dt = time.time() - t0
    if rc != 0:
        print(f"ERROR: [{desc}] failed with exit code {rc} after {dt/60:.1f}m", flush=True)
        sys.exit(rc)
    print(f"<<< [{desc}] FINISHED in {dt/60:.2f} min", flush=True)


def update_poster():
    run_cmd([sys.executable, "-u", os.path.join(SCRIPTS_DIR, "make_poster_artifacts.py")], "Update Poster summary & figures")


def eval_stage(tag, adapter_path, out_dir, num_gpus=8, procs_per_gpu=4, num_servers=16, base_port=36001):
    sum_file = os.path.join(out_dir, "summary.json")
    if os.path.exists(sum_file):
        d = json.load(open(sum_file))
        if d.get("total_completed") == d.get("total_expected"):
            print(f"[SKIP] Eval {tag} already complete: succ={d['success_rate_pct']}%, avg_r={d['avg_reward_pct']}%", flush=True)
            return
    cmd = [
        sys.executable, "-u", os.path.join(SCRIPTS_DIR, "rollout_8xpu.py"),
        "--base_model", BASE_MODEL,
        "--adapter_path", adapter_path,
        "--tasks_file", EVAL_FILE,
        "--output_dir", out_dir,
        "--base_port", str(base_port),
        "--num_gpus", str(num_gpus),
        "--procs_per_gpu", str(procs_per_gpu),
        "--num_servers", str(num_servers),
        "--max_round", "10",
        "--max_new_tokens", "256",
        "--max_length", "4096",
        "--seed", "42",
        "--tag", f"eval_{tag}",
    ]
    run_cmd(cmd, f"Official 200-task Eval ({tag}, {num_gpus}x{procs_per_gpu} workers)")
    update_poster()


def explore_stage(iter_idx, adapter_path, out_dir, num_gpus=8, procs_per_gpu=4, num_servers=16, base_port=36001):
    sum_file = os.path.join(out_dir, "summary.json")
    if os.path.exists(sum_file):
        d = json.load(open(sum_file))
        if d.get("total_completed") == d.get("total_expected"):
            print(f"[SKIP] Explore iter_{iter_idx} already complete: succ={d['success_count']}/{d['total_completed']} ({d['success_rate_pct']}%)", flush=True)
            return
    cmd = [
        sys.executable, "-u", os.path.join(SCRIPTS_DIR, "rollout_8xpu.py"),
        "--base_model", BASE_MODEL,
        "--adapter_path", adapter_path,
        "--tasks_file", EXPLORE_FILE,
        "--output_dir", out_dir,
        "--base_port", str(base_port),
        "--num_gpus", str(num_gpus),
        "--procs_per_gpu", str(procs_per_gpu),
        "--num_servers", str(num_servers),
        "--max_round", "10",
        "--max_new_tokens", "256",
        "--max_length", "4096",
        "--do_sample",
        "--temperature", "0.7",
        "--top_p", "0.95",
        "--seed", str(100 * iter_idx + 42),
        "--tag", f"explore_iter_{iter_idx}",
    ]
    run_cmd(cmd, f"AgentSTaR Iter {iter_idx} Exploration (1,000 tasks, T=0.7, {num_gpus}x{procs_per_gpu} workers)")


def filter_and_merge(iter_idx, rollout_dir):
    merged_path = os.path.join(rollout_dir, "train_merged.json")
    filter_sum_path = os.path.join(rollout_dir, "filter_summary.json")
    raw_path = os.path.join(rollout_dir, "trajectories.jsonl")

    with open(BC_TRAIN_FILE, "r", encoding="utf-8") as f:
        bc_data = json.load(f)

    raw_rows = []
    with open(raw_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                raw_rows.append(json.loads(line))

    seen = set()
    kept = []
    for r in raw_rows:
        if r.get("reward", 0.0) > 0.99 and r["item_id"] not in seen:
            seen.add(r["item_id"])
            kept.append({
                "item_id": r["item_id"],
                "conversations": r["conversations"],
            })

    merged = list(bc_data) + kept
    with open(merged_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    fsum = {
        "iteration": iter_idx,
        "raw_explored": len(raw_rows),
        "filtered_success_count": len(kept),
        "filter_pass_rate_pct": round(100.0 * len(kept) / max(1, len(raw_rows)), 2),
        "initial_bc_count": len(bc_data),
        "merged_total": len(merged),
        "merged_file": merged_path,
    }
    with open(filter_sum_path, "w", encoding="utf-8") as f:
        json.dump(fsum, f, indent=2, ensure_ascii=False)
    print(f"[Iter {iter_idx} Filter] " + json.dumps(fsum, indent=2), flush=True)
    return merged_path, len(kept)


def train_stage(tag, train_file, out_dir, init_adapter, epochs, lr, num_gpus=8, port=29520, seed=42):
    adapter_dir = os.path.join(out_dir, "adapter")
    sum_file = os.path.join(out_dir, "train_summary.json")
    if os.path.exists(sum_file) and os.path.exists(os.path.join(adapter_dir, "adapter_model.safetensors")):
        d = json.load(open(sum_file))
        print(f"[SKIP] Train {tag} already complete: final_loss={d['final_loss']}, time={d['elapsed_sec']/60:.1f}m", flush=True)
        return adapter_dir

    env_prefix = []
    cmd = [
        "torchrun",
        f"--nproc_per_node={num_gpus}",
        f"--master_port={port}",
        os.path.join(SCRIPTS_DIR, "train_lora_ddp.py"),
        "--base_model", BASE_MODEL,
        "--init_adapter", init_adapter,
        "--train_file", train_file,
        "--output_dir", out_dir,
        "--epochs", str(epochs),
        "--lr", str(lr),
        "--grad_accum", "2",
        "--max_len", "4096",
        "--lora_r", "16",
        "--lora_alpha", "32",
        "--lora_dropout", "0.05",
        "--seed", str(seed),
    ]
    run_cmd(cmd, f"8-Card DDP LoRA SFT ({tag}, epochs={epochs}, lr={lr})")
    update_poster()
    return adapter_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_iters", type=int, default=4)
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--procs_per_gpu", type=int, default=4)
    parser.add_argument("--num_servers", type=int, default=16)
    parser.add_argument("--base_port", type=int, default=36001)
    args = parser.parse_args()

    t_all = time.time()
    print(f"=== Starting WebShop B-Tier AgentSTaR Pipeline ({args.num_gpus} XPUs x {args.procs_per_gpu} procs, {args.num_iters} iters) ===", flush=True)

    # Stage 0: E0 Base Model Eval
    eval_stage("e0", "", os.path.join(EVAL_DIR, "e0"), args.num_gpus, args.procs_per_gpu, args.num_servers, args.base_port)

    # Stage 1: Initial BC Training (1,000 expert trajs, 3 epochs) -> Initial Agent I
    bc_adapter = train_stage(
        tag="bc",
        train_file=BC_TRAIN_FILE,
        out_dir=os.path.join(RUNS_DIR, "bc"),
        init_adapter="",
        epochs=3,
        lr=5e-5,
        num_gpus=args.num_gpus,
        port=29520,
        seed=42,
    )
    eval_stage("bc", bc_adapter, os.path.join(EVAL_DIR, "bc"), args.num_gpus, args.procs_per_gpu, args.num_servers, args.base_port)

    # Stages 2..5: AgentSTaR Iterations 1..4 (ACL 2025 Sec 5.2)
    prev_adapter = bc_adapter
    for it in range(1, args.num_iters + 1):
        r_dir = os.path.join(ROLLOUT_DIR, f"iter_{it}")
        explore_stage(it, prev_adapter, r_dir, args.num_gpus, args.procs_per_gpu, args.num_servers, args.base_port)
        merged_file, kept_n = filter_and_merge(it, r_dir)
        update_poster()
        if kept_n == 0:
            print(f"WARNING: Iter {it} yielded 0 successful trajectories! Stopping evolution loop per protocol.", flush=True)
            break
        iter_adapter = train_stage(
            tag=f"iter_{it}",
            train_file=merged_file,
            out_dir=os.path.join(RUNS_DIR, f"iter_{it}"),
            init_adapter=bc_adapter,
            epochs=1,
            lr=2e-5,
            num_gpus=args.num_gpus,
            port=29520 + it,
            seed=42 + it,
        )
        eval_stage(f"iter_{it}", iter_adapter, os.path.join(EVAL_DIR, f"iter_{it}"), args.num_gpus, args.procs_per_gpu, args.num_servers, args.base_port)
        prev_adapter = iter_adapter

    update_poster()
    print(f"\n=== ALL B-TIER STAGES COMPLETE in {(time.time()-t_all)/3600:.2f} hours ===", flush=True)


if __name__ == "__main__":
    main()
