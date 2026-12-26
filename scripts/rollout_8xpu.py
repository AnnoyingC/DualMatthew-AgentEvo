import argparse
import glob
import json
import os
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--adapter_path", type=str, default="")
    parser.add_argument("--tasks_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--base_port", type=int, default=36001)
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--procs_per_gpu", type=int, default=4)
    parser.add_argument("--num_servers", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0, help="Override total workers if >0")
    parser.add_argument("--max_round", type=int, default=10)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", type=str, default="rollout")
    args = parser.parse_args()

    total_workers = args.num_workers if args.num_workers > 0 else (args.num_gpus * args.procs_per_gpu)

    os.makedirs(args.output_dir, exist_ok=True)
    shards_dir = os.path.join(args.output_dir, "shards")
    os.makedirs(shards_dir, exist_ok=True)

    with open(args.tasks_file, "r", encoding="utf-8") as f:
        all_tasks = json.load(f)
    expected_order = [t["item_id"] for t in all_tasks]

    t0 = time.time()
    procs = []
    log_fhs = []

    for w in range(total_workers):
        gpu_id = w % args.num_gpus
        srv_port = args.base_port + (w % args.num_servers)
        shard_out = os.path.join(shards_dir, f"shard_{w}.jsonl")
        shard_log = os.path.join(shards_dir, f"worker_{w}.log")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["TOKENIZERS_PARALLELISM"] = "false"

        cmd = [
            sys.executable, "-u", "/data/AC2/AgentGym/scripts/rollout_worker.py",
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
        f"[{args.tag}] Launched {total_workers} workers ({args.num_gpus} XPUs x {args.procs_per_gpu} procs/XPU, {args.num_servers} WebShop servers) "
        f"for {len(all_tasks)} tasks -> {args.output_dir}",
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
        for w, gpu_id, rc, shard_log in failed:
            print(f"ERROR: worker {w} (XPU {gpu_id}) exited with {rc}. Tail of {shard_log}:", flush=True)
            with open(shard_log) as f:
                print("".join(f.readlines()[-30:]), flush=True)
        sys.exit(1)

    # Merge across ALL shard_*.jsonl files (supports seamless concurrency changes 4->3->2->1)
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
        missing = len(expected_order) - len(merged)
        print(f"ERROR: [{args.tag}] Missing {missing} tasks after merge ({len(merged)}/{len(expected_order)})!", flush=True)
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
