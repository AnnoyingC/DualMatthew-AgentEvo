#!/usr/bin/env python3
"""
Unified 8-XPU Multi-Process Rollout Dispatcher (supports webshop, babyai, textcraft).
Features:
  - Cross-shard merge ensures zero lost trajectories across concurrency changes (3->2->1 or dynamic).
  - Live per-card HBM-aware dynamic worker scaling: keeps busy shared cards at 1 worker while
    safely placing 2-3 workers on roomy/idle cards (>=30 GB safety headroom per card, max 16 total).
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time


DISABLE_AUTO_FILE = "/data/AC2/AgentGym/runs/stage_a/DISABLE_AUTO_SLOTS"


def query_xpu_used_gb(num_gpus: int):
    """Return list of (used_gb, total_gb) per XPU from xpu-smi, or None on failure."""
    try:
        out = subprocess.check_output(["xpu-smi"], text=True, timeout=10)
        pairs = re.findall(r"(\d+)MiB\s*/\s*(\d+)MiB", out)
        # Filter out L3-Usage (96MiB) and keep only HBM rows (> 10000MiB)
        hbm = [(int(u) / 1024.0, int(t) / 1024.0) for u, t in pairs if int(t) > 10000]
        if len(hbm) >= num_gpus:
            return hbm[:num_gpus]
    except Exception as e:
        print(f"[AUTO-SLOTS] xpu-smi query failed ({e}); falling back to fixed procs_per_gpu.", flush=True)
    return None


def build_gpu_slots(num_gpus: int, procs_per_gpu: int, num_servers: int):
    """
    Build list of GPU IDs for each worker.
    When procs_per_gpu == 1 and auto-slots is enabled (no DISABLE_AUTO_FILE), dynamically
    assigns 1-3 workers per card based on live xpu-smi HBM headroom:
      - Always >= 30 GB safety margin per card (assuming 17.5 GB/worker)
      - Card with < 3 GB guest usage -> up to 3 workers (~52.5 GB / 96 GB, 43.5 GB free)
      - Card with < 31 GB guest usage -> up to 2 workers (<= 66 GB / 96 GB, >= 30 GB free)
      - Card with >= 31 GB guest usage -> strictly 1 worker (zero added pressure!)
      - Total workers capped at min(16, num_servers) so every worker has its own env port.
    """
    default_slots = [w % num_gpus for w in range(num_gpus * procs_per_gpu)]
    if procs_per_gpu > 1 or os.path.exists(DISABLE_AUTO_FILE):
        return default_slots, None

    hbm = query_xpu_used_gb(num_gpus)
    if not hbm:
        return default_slots, None

    worker_gb = 17.5
    safety_margin_gb = 30.0
    max_total = min(16, num_servers)

    per_gpu = []
    for g, (used_gb, total_gb) in enumerate(hbm):
        free_after_margin = total_gb - used_gb - safety_margin_gb
        if used_gb < 3.0:
            cap = 3
        elif used_gb < 31.0:
            cap = 2
        else:
            cap = 1
        safe_slots = max(1, min(cap, int(free_after_margin // worker_gb)))
        per_gpu.append(safe_slots)

    # Trim round-robin from highest-loaded extra cards if sum exceeds max_total
    while sum(per_gpu) > max_total:
        # Prefer trimming cards with >=2 workers that have highest guest used_gb
        cands = [g for g in range(num_gpus) if per_gpu[g] > 1]
        if not cands:
            break
        worst = max(cands, key=lambda g: (hbm[g][0] + per_gpu[g] * worker_gb, per_gpu[g]))
        per_gpu[worst] -= 1

    # Interleave GPU assignments round-robin so worker IDs spread evenly across cards
    slots = []
    max_s = max(per_gpu)
    for layer in range(max_s):
        for g in range(num_gpus):
            if layer < per_gpu[g]:
                slots.append(g)

    info = {g: {"guest_gb": round(hbm[g][0], 1), "slots": per_gpu[g]} for g in range(num_gpus)}
    return slots, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_type", type=str, required=True, choices=["webshop", "babyai", "textcraft"])
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--adapter_path", type=str, default="")
    parser.add_argument("--tasks_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--base_port", type=int, required=True)
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--procs_per_gpu", type=int, default=3)
    parser.add_argument("--num_servers", type=int, default=16)
    parser.add_argument("--max_round", type=int, default=20)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", type=str, default="rollout")
    args = parser.parse_args()

    gpu_slots, slot_info = build_gpu_slots(args.num_gpus, args.procs_per_gpu, args.num_servers)
    total_workers = len(gpu_slots)
    os.makedirs(args.output_dir, exist_ok=True)
    shards_dir = os.path.join(args.output_dir, "shards")
    os.makedirs(shards_dir, exist_ok=True)

    with open(args.tasks_file, "r", encoding="utf-8") as f:
        all_tasks = json.load(f)
    expected_order = [t["item_id"] for t in all_tasks]

    t0 = time.time()
    procs = []
    log_fhs = []

    if slot_info is not None:
        slot_str = " ".join(f"G{g}:{slot_info[g]['slots']}({slot_info[g]['guest_gb']}G)" for g in range(args.num_gpus))
        print(f"[{args.tag}] [HBM-AUTO-SLOTS] total={total_workers} | {slot_str}", flush=True)

    for w, gpu_id in enumerate(gpu_slots):
        srv_port = args.base_port + (w % args.num_servers)
        shard_out = os.path.join(shards_dir, f"shard_{w}.jsonl")
        shard_log = os.path.join(shards_dir, f"worker_{w}.log")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["TOKENIZERS_PARALLELISM"] = "false"

        cmd = [
            sys.executable, "-u", "/data/AC2/AgentGym/scripts/rollout_env_worker.py",
            "--env_type", args.env_type,
            "--base_model", args.base_model,
            "--adapter_path", args.adapter_path,
            "--tasks_file", args.tasks_file,
            "--output_file", shard_out,
            "--env_server_base", f"http://127.0.0.1:{srv_port}",
            "--worker_id", str(w),
            "--num_workers", str(total_workers),
            "--max_round", str(args.max_round),
            "--max_new_tokens", str(args.max_new_tokens),
            "--max_length", str(args.max_length),
            "--temperature", str(args.temperature),
            "--top_p", str(args.top_p),
            "--seed", str(args.seed),
        ]
        if args.do_sample:
            cmd.append("--do_sample")

        lf = open(shard_log, "a", encoding="utf-8")
        log_fhs.append(lf)
        p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        procs.append((w, gpu_id, p, shard_log))
        time.sleep(0.5)

    print(
        f"[{args.tag}] Launched {total_workers} workers (slots={gpu_slots}, "
        f"env={args.env_type}, ports={args.base_port}..{args.base_port+args.num_servers-1}) for {len(all_tasks)} tasks -> {args.output_dir}",
        flush=True,
    )

    failed = []
    for w, gpu_id, p, shard_log in procs:
        rc = p.wait()
        if rc != 0:
            failed.append((w, gpu_id, rc, shard_log))

    for lf in log_fhs:
        lf.close()

    if failed:
        saw_oom = False
        for w, gpu_id, rc, shard_log in failed:
            print(f"ERROR: [{args.tag}] worker {w} (XPU {gpu_id}) exited {rc}. Tail of {shard_log}:", flush=True)
            with open(shard_log) as f:
                tail = "".join(f.readlines()[-25:])
                print(tail, flush=True)
                if any(k in tail.lower() for k in ("out of memory", "outofmemoryerror", "alloc_failed", "xpu oom")):
                    saw_oom = True
        if saw_oom and slot_info is not None:
            with open(DISABLE_AUTO_FILE, "w") as df:
                df.write("auto-disabled after OOM\n")
            print(f"[AUTO-SLOTS] OOM detected -> wrote {DISABLE_AUTO_FILE}; next retry falls back to strict 8x1.", flush=True)
        sys.exit(1)

    by_id = {}
    for shard_out in sorted(glob.glob(os.path.join(shards_dir, "shard_*.jsonl"))):
        with open(shard_out, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if "item_id" in rec:
                        by_id[rec["item_id"]] = rec
                except Exception:
                    pass

    merged = [by_id[iid] for iid in expected_order if iid in by_id]
    if len(merged) != len(expected_order):
        print(f"ERROR: [{args.tag}] Missing tasks after merge: {len(merged)}/{len(expected_order)}", flush=True)
        sys.exit(1)

    merged_path = os.path.join(args.output_dir, "trajectories.jsonl")
    with open(merged_path, "w", encoding="utf-8") as f:
        for rec in merged:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n = len(merged)
    n_valid = sum(1 for r in merged if r.get("finish_reason") != "env_error")
    n_succ = sum(r["success"] for r in merged)
    avg_reward = sum(r["reward"] for r in merged) / max(1, n)
    avg_rounds = sum(r["rounds"] for r in merged) / max(1, n)
    total_rounds = sum(r["rounds"] for r in merged)
    total_inv = sum(r["invalid_actions"] for r in merged)
    inv_rate = total_inv / max(1, total_rounds)
    n_max_round = sum(1 for r in merged if r.get("finish_reason") == "max_rounds")
    n_max_len = sum(1 for r in merged if r.get("finish_reason") == "max_length")
    n_env_err = sum(1 for r in merged if r.get("finish_reason") == "env_error")
    avg_gen_tok = sum(r.get("gen_tokens", 0) for r in merged) / max(1, n)
    wall_sec = round(time.time() - t0, 2)

    summary = {
        "tag": args.tag,
        "env_type": args.env_type,
        "base_model": args.base_model,
        "adapter_path": args.adapter_path,
        "tasks_file": args.tasks_file,
        "do_sample": args.do_sample,
        "temperature": args.temperature if args.do_sample else 0.0,
        "max_round": args.max_round,
        "num_gpus": args.num_gpus,
        "procs_per_gpu": args.procs_per_gpu,
        "num_workers": total_workers,
        "total_expected": len(expected_order),
        "total_completed": n,
        "valid_tasks": n_valid,
        "success_count": n_succ,
        "success_rate": round(n_succ / max(1, n), 4),
        "success_rate_pct": round(100.0 * n_succ / max(1, n), 2),
        "avg_reward": round(avg_reward, 4),
        "avg_reward_pct": round(100.0 * avg_reward, 2),
        "avg_rounds": round(avg_rounds, 2),
        "invalid_action_rate": round(inv_rate, 4),
        "invalid_action_rate_pct": round(100.0 * inv_rate, 2),
        "max_rounds_rate_pct": round(100.0 * n_max_round / max(1, n), 2),
        "max_length_count": n_max_len,
        "env_error_count": n_env_err,
        "avg_gen_tokens": round(avg_gen_tok, 1),
        "wall_sec": wall_sec,
        "wall_min": round(wall_sec / 60.0, 2),
        "trajectories_path": merged_path,
    }
    sum_path = os.path.join(args.output_dir, "summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[{args.tag}] SUMMARY:\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
