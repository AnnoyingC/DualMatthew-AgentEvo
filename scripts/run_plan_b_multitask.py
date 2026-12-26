#!/usr/bin/env python3
"""
Plan B Overnight Multi-Task AgentSTaR Orchestrator on 8x Kunlunxin P800:
  - Waits cleanly for WebShop B-Tier (iter_4) to finish if still active.
  - Track 1: BabyAI Standalone (E0 -> BC 400 -> 4 iters AgentSTaR on 410 unseen tasks -> Eval 90)
  - Track 2: TextCraft Standalone (E0 -> BC 200 -> 4 iters AgentSTaR on 174 unseen tasks -> Eval 100)
  - Track 3: 3-Env Unified Multi-Task AgentSTaR (WebShop + BabyAI + TextCraft):
      * MT-BC (1,600 mixed expert trajs) -> Eval 390 tasks (200 WS + 90 BA + 100 TC)
      * 4 iters Multi-Task AgentSTaR (Explore 500 WS + 410 BA + 174 TC = 1,084 tasks -> Filter -> Merge -> Retrain from MT-BC -> Eval 390)
  - Fully resumable / idempotent across Watchdog restarts and concurrency step-downs.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

ROOT = "/data/AC2/AgentGym"
BASE_MODEL = os.path.join(ROOT, "models", "Llama-2-7b-chat-hf")
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
MANIFEST_PATH = os.path.join(ROOT, "data_manifests", "plan_b", "plan_b_manifest.json")

RUNS_ROOT = os.path.join(ROOT, "runs", "plan_b")
ROLLOUT_ROOT = os.path.join(ROOT, "rollouts", "plan_b")
EVAL_ROOT = os.path.join(ROOT, "eval", "plan_b")

ENV_CFG = {
    "webshop": {"base_port": 36001, "max_round": 10},
    "babyai": {"base_port": 36101, "max_round": 20},
    "textcraft": {"base_port": 36201, "max_round": 20},
}


def load_json(p):
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def run_cmd(cmd, desc):
    print(f"\n{'='*76}\n>>> [{time.strftime('%Y-%m-%d %H:%M:%S')}] {desc}\n>>> CMD: {' '.join(cmd)}\n{'='*76}", flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd)
    dt = time.time() - t0
    if rc != 0:
        print(f"ERROR: [{desc}] failed with exit code {rc} after {dt/60:.1f}m", flush=True)
        sys.exit(rc)
    print(f"<<< [{desc}] FINISHED in {dt/60:.2f} min", flush=True)


def wait_for_webshop_b():
    ws_done = os.path.join(ROOT, "eval", "webshop_b", "iter_4", "summary.json")
    ws_pid_file = os.path.join(ROOT, "runs", "webshop_b", "pipeline.pid")
    while not os.path.exists(ws_done):
        alive = False
        if os.path.exists(ws_pid_file):
            try:
                pid = int(open(ws_pid_file).read().strip())
                os.kill(pid, 0)
                alive = True
            except Exception:
                alive = False
        if not alive:
            # Wait briefly in case watchdog_b_pipeline is restarting it
            time.sleep(20)
            if os.path.exists(ws_done):
                break
            try:
                pid = int(open(ws_pid_file).read().strip())
                os.kill(pid, 0)
                alive = True
            except Exception:
                alive = False
            if not alive:
                print("[WAIT] WebShop B-tier pipeline not running; proceeding with Plan B.", flush=True)
                break
        print(f"[{time.strftime('%H:%M:%S')}] Waiting for WebShop B-tier iter_4 to complete before starting Plan B...", flush=True)
        time.sleep(60)
    print(f"[{time.strftime('%H:%M:%S')}] WebShop B-tier gate cleared! Starting Plan B Multi-Task Pipeline.", flush=True)


def rollout_stage(env_type, tag, adapter_path, tasks_file, out_dir, num_gpus, procs_per_gpu, num_servers, do_sample=False, seed=42):
    sum_file = os.path.join(out_dir, "summary.json")
    if os.path.exists(sum_file):
        d = load_json(sum_file)
        if d and d.get("total_completed") == d.get("total_expected"):
            print(f"[SKIP] {tag} already complete: SR={d['success_rate_pct']}%, AvgR={d['avg_reward_pct']}%", flush=True)
            return d
    cfg = ENV_CFG[env_type]
    cmd = [
        sys.executable, "-u", os.path.join(SCRIPTS_DIR, "rollout_env_8xpu.py"),
        "--env_type", env_type,
        "--base_model", BASE_MODEL,
        "--adapter_path", adapter_path,
        "--tasks_file", tasks_file,
        "--output_dir", out_dir,
        "--base_port", str(cfg["base_port"]),
        "--num_gpus", str(num_gpus),
        "--procs_per_gpu", str(procs_per_gpu),
        "--num_servers", str(num_servers),
        "--max_round", str(cfg["max_round"]),
        "--max_new_tokens", "256",
        "--max_length", "4096",
        "--seed", str(seed),
        "--tag", tag,
    ]
    if do_sample:
        cmd.extend(["--do_sample", "--temperature", "0.7", "--top_p", "0.95"])
    run_cmd(cmd, f"Rollout {tag} (env={env_type}, {num_gpus}x{procs_per_gpu} workers, sample={do_sample})")
    return load_json(sum_file)


def train_stage(tag, train_file, out_dir, init_adapter, epochs, lr, num_gpus=8, port=29530, seed=42):
    adapter_dir = os.path.join(out_dir, "adapter")
    sum_file = os.path.join(out_dir, "train_summary.json")
    if os.path.exists(sum_file) and os.path.exists(os.path.join(adapter_dir, "adapter_model.safetensors")):
        d = load_json(sum_file)
        print(f"[SKIP] Train {tag} already complete: final_loss={d['final_loss']}, time={d['elapsed_sec']/60:.1f}m", flush=True)
        return adapter_dir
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
    return adapter_dir


def filter_single_env(env_type, iter_idx, bc_file, rollout_dir):
    merged_path = os.path.join(rollout_dir, "train_merged.json")
    fsum_path = os.path.join(rollout_dir, "filter_summary.json")
    raw_path = os.path.join(rollout_dir, "trajectories.jsonl")

    bc_data = load_json(bc_file)
    seen = set()
    kept = []
    raw_n = 0
    with open(raw_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            raw_n += 1
            if r.get("success", 0) == 1 and r["item_id"] not in seen:
                seen.add(r["item_id"])
                kept.append({"item_id": r["item_id"], "conversations": r["conversations"]})

    merged = list(bc_data) + kept
    rng = random.Random(1000 + iter_idx)
    rng.shuffle(merged)
    with open(merged_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    fsum = {
        "env_type": env_type,
        "iteration": iter_idx,
        "raw_explored": raw_n,
        "filtered_success_count": len(kept),
        "filter_pass_rate_pct": round(100.0 * len(kept) / max(1, raw_n), 2),
        "initial_bc_count": len(bc_data),
        "merged_total": len(merged),
        "merged_file": merged_path,
    }
    with open(fsum_path, "w", encoding="utf-8") as f:
        json.dump(fsum, f, indent=2, ensure_ascii=False)
    print(f"[{env_type} Iter {iter_idx} Filter] " + json.dumps(fsum, indent=2), flush=True)
    return merged_path, len(kept)


def filter_multitask(iter_idx, mt_bc_file, rollout_dirs_by_env, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    merged_path = os.path.join(out_dir, "train_merged.json")
    fsum_path = os.path.join(out_dir, "filter_summary.json")
    bc_data = load_json(mt_bc_file)

    kept_all = []
    per_env = {}
    for env_type, r_dir in rollout_dirs_by_env.items():
        raw_path = os.path.join(r_dir, "trajectories.jsonl")
        seen = set()
        kept_e = []
        raw_n = 0
        with open(raw_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                raw_n += 1
                if r.get("success", 0) == 1 and r["item_id"] not in seen:
                    seen.add(r["item_id"])
                    kept_e.append({"item_id": r["item_id"], "conversations": r["conversations"]})
        kept_all.extend(kept_e)
        per_env[env_type] = {
            "raw": raw_n,
            "kept": len(kept_e),
            "pass_rate_pct": round(100.0 * len(kept_e) / max(1, raw_n), 2),
        }

    merged = list(bc_data) + kept_all
    rng = random.Random(2000 + iter_idx)
    rng.shuffle(merged)
    with open(merged_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    fsum = {
        "track": "multitask_3env",
        "iteration": iter_idx,
        "per_env": per_env,
        "total_kept": len(kept_all),
        "initial_bc_count": len(bc_data),
        "merged_total": len(merged),
        "merged_file": merged_path,
    }
    with open(fsum_path, "w", encoding="utf-8") as f:
        json.dump(fsum, f, indent=2, ensure_ascii=False)
    print(f"[MultiTask Iter {iter_idx} Filter] " + json.dumps(fsum, indent=2), flush=True)
    return merged_path, len(kept_all)


def write_plan_b_report():
    os.makedirs(EVAL_ROOT, exist_ok=True)
    lines = [
        "# Plan B Multi-Task AgentSTaR Live Summary (8x Kunlunxin P800)",
        f"Updated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]
    data_out = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "tracks": {}}

    # Track 0 (reference WebShop B-tier) + Track 1 (BabyAI) + Track 2 (TextCraft)
    single_tracks = [
        ("WebShop (Single-Task B-Tier)", os.path.join(ROOT, "eval", "webshop_b")),
        ("BabyAI (Single-Task)", os.path.join(EVAL_ROOT, "babyai")),
        ("TextCraft (Single-Task)", os.path.join(EVAL_ROOT, "textcraft")),
    ]
    for title, base_d in single_tracks:
        rows = []
        for st in ["e0", "bc", "iter_1", "iter_2", "iter_3", "iter_4"]:
            d = load_json(os.path.join(base_d, st, "summary.json"))
            if d:
                rows.append((st, d))
        if rows:
            data_out["tracks"][title] = {st: d for st, d in rows}
            lines += [
                f"## {title}",
                "",
                "| Stage | Completed | Success Rate (%) | Avg Reward (%) | Avg Rounds | Env Errors | Wall (min) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for st, d in rows:
                lines.append(
                    f"| {st} | {d['total_completed']}/{d['total_expected']} | "
                    f"**{d['success_rate_pct']:.2f}** ({d['success_count']}/{d['total_completed']}) | "
                    f"**{d['avg_reward_pct']:.2f}** | {d['avg_rounds']:.2f} | {d['env_error_count']} | {d['wall_min']:.1f} |"
                )
            lines.append("")

    # Track 3: 3-Env Multi-Task AgentSTaR
    mt_stages = ["bc", "iter_1", "iter_2", "iter_3", "iter_4"]
    mt_rows = []
    for st in mt_stages:
        ws = load_json(os.path.join(EVAL_ROOT, "multitask", st, "webshop", "summary.json"))
        ba = load_json(os.path.join(EVAL_ROOT, "multitask", st, "babyai", "summary.json"))
        tc = load_json(os.path.join(EVAL_ROOT, "multitask", st, "textcraft", "summary.json"))
        if ws or ba or tc:
            mt_rows.append((st, ws, ba, tc))
    if mt_rows:
        data_out["tracks"]["MultiTask_3Env"] = {}
        lines += [
            "## Track 3: Unified 3-Env Multi-Task AgentSTaR (WebShop + BabyAI + TextCraft)",
            "",
            "| Stage | WebShop SR / AvgR | BabyAI SR / AvgR | TextCraft SR / AvgR | **3-Env Macro SR** | **3-Env Macro AvgR** |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for st, ws, ba, tc in mt_rows:
            def fmt(d):
                return f"{d['success_rate_pct']:.1f}% / {d['avg_reward_pct']:.1f}%" if d else "-"
            present = [d for d in (ws, ba, tc) if d]
            macro_sr = sum(d["success_rate_pct"] for d in present) / len(present)
            macro_ar = sum(d["avg_reward_pct"] for d in present) / len(present)
            data_out["tracks"]["MultiTask_3Env"][st] = {
                "webshop": ws, "babyai": ba, "textcraft": tc,
                "macro_sr_pct": round(macro_sr, 2), "macro_ar_pct": round(macro_ar, 2),
            }
            lines.append(f"| MT-{st} | {fmt(ws)} | {fmt(ba)} | {fmt(tc)} | **{macro_sr:.2f}%** | **{macro_ar:.2f}%** |")
        lines.append("")

    with open(os.path.join(EVAL_ROOT, "plan_b_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open(os.path.join(EVAL_ROOT, "plan_b_summary.json"), "w", encoding="utf-8") as f:
        json.dump(data_out, f, indent=2, ensure_ascii=False)
    print(f"[REPORT] Updated {os.path.join(EVAL_ROOT, 'plan_b_summary.md')}", flush=True)


def run_single_env_track(env_type, info, num_iters, num_gpus, procs_per_gpu, num_servers, port_base):
    eval_base = os.path.join(EVAL_ROOT, env_type)
    run_base = os.path.join(RUNS_ROOT, env_type)
    roll_base = os.path.join(ROLLOUT_ROOT, env_type)

    # E0
    rollout_stage(env_type, f"{env_type}_eval_e0", "", info["eval_file"], os.path.join(eval_base, "e0"),
                  num_gpus, procs_per_gpu, num_servers, do_sample=False, seed=42)
    write_plan_b_report()

    # BC
    bc_adapter = train_stage(f"{env_type}_bc", info["bc_file"], os.path.join(run_base, "bc"),
                             "", epochs=3, lr=5e-5, num_gpus=num_gpus, port=port_base, seed=42)
    rollout_stage(env_type, f"{env_type}_eval_bc", bc_adapter, info["eval_file"], os.path.join(eval_base, "bc"),
                  num_gpus, procs_per_gpu, num_servers, do_sample=False, seed=42)
    write_plan_b_report()

    # AgentSTaR Iters 1..num_iters
    prev_adapter = bc_adapter
    for it in range(1, num_iters + 1):
        r_dir = os.path.join(roll_base, f"iter_{it}")
        rollout_stage(env_type, f"{env_type}_explore_iter_{it}", prev_adapter, info["explore_file"], r_dir,
                      num_gpus, procs_per_gpu, num_servers, do_sample=True, seed=100 * it + 42)
        merged_file, kept_n = filter_single_env(env_type, it, info["bc_file"], r_dir)
        if kept_n == 0:
            print(f"WARNING: {env_type} Iter {it} yielded 0 successes; stopping track early.", flush=True)
            break
        iter_adapter = train_stage(f"{env_type}_iter_{it}", merged_file, os.path.join(run_base, f"iter_{it}"),
                                   init_adapter=bc_adapter, epochs=1, lr=2e-5, num_gpus=num_gpus,
                                   port=port_base + it, seed=42 + it)
        rollout_stage(env_type, f"{env_type}_eval_iter_{it}", iter_adapter, info["eval_file"],
                      os.path.join(eval_base, f"iter_{it}"), num_gpus, procs_per_gpu, num_servers,
                      do_sample=False, seed=42)
        write_plan_b_report()
        prev_adapter = iter_adapter


def eval_multitask_all(stage_name, adapter_path, eval_files, num_gpus, procs_per_gpu, num_servers):
    for env_type in ["webshop", "babyai", "textcraft"]:
        out_dir = os.path.join(EVAL_ROOT, "multitask", stage_name, env_type)
        rollout_stage(env_type, f"mt_{stage_name}_eval_{env_type}", adapter_path, eval_files[env_type], out_dir,
                      num_gpus, procs_per_gpu, num_servers, do_sample=False, seed=42)
        write_plan_b_report()


def run_multitask_track(mt_info, num_iters, num_gpus, procs_per_gpu, num_servers, port_base):
    run_base = os.path.join(RUNS_ROOT, "multitask")
    roll_base = os.path.join(ROLLOUT_ROOT, "multitask")

    # Multi-Task BC (1,600 mixed trajectories across WebShop + BabyAI + TextCraft)
    mt_bc_adapter = train_stage("mt_bc", mt_info["bc_file"], os.path.join(run_base, "bc"),
                                "", epochs=3, lr=5e-5, num_gpus=num_gpus, port=port_base, seed=42)
    eval_multitask_all("bc", mt_bc_adapter, mt_info["eval_files"], num_gpus, procs_per_gpu, num_servers)

    # Multi-Task AgentSTaR Iters 1..num_iters
    prev_adapter = mt_bc_adapter
    for it in range(1, num_iters + 1):
        roll_dirs = {}
        for env_type in ["webshop", "babyai", "textcraft"]:
            r_dir = os.path.join(roll_base, f"iter_{it}", env_type)
            rollout_stage(env_type, f"mt_iter_{it}_explore_{env_type}", prev_adapter,
                          mt_info["explore_files"][env_type], r_dir,
                          num_gpus, procs_per_gpu, num_servers, do_sample=True, seed=300 * it + 42)
            roll_dirs[env_type] = r_dir

        merged_file, kept_n = filter_multitask(it, mt_info["bc_file"], roll_dirs, os.path.join(roll_base, f"iter_{it}"))
        if kept_n == 0:
            print(f"WARNING: MultiTask Iter {it} yielded 0 successes; stopping early.", flush=True)
            break
        iter_adapter = train_stage(f"mt_iter_{it}", merged_file, os.path.join(run_base, f"iter_{it}"),
                                   init_adapter=mt_bc_adapter, epochs=1, lr=2e-5, num_gpus=num_gpus,
                                   port=port_base + it, seed=142 + it)
        eval_multitask_all(f"iter_{it}", iter_adapter, mt_info["eval_files"], num_gpus, procs_per_gpu, num_servers)
        prev_adapter = iter_adapter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_iters", type=int, default=4)
    parser.add_argument("--mt_iters", type=int, default=4)
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--procs_per_gpu", type=int, default=3)
    parser.add_argument("--num_servers", type=int, default=16)
    parser.add_argument("--no_wait_webshop", action="store_true")
    args = parser.parse_args()

    t_all = time.time()
    if not args.no_wait_webshop:
        wait_for_webshop_b()

    manifest = load_json(MANIFEST_PATH)
    assert manifest is not None, f"Missing manifest: {MANIFEST_PATH}"

    print(f"=== Starting Plan B Multi-Task Pipeline ({args.num_gpus} XPUs x {args.procs_per_gpu} procs, "
          f"single_iters={args.num_iters}, mt_iters={args.mt_iters}) ===", flush=True)

    # Track 1: BabyAI Standalone
    run_single_env_track("babyai", manifest["babyai"], args.num_iters, args.num_gpus, args.procs_per_gpu, args.num_servers, port_base=29540)

    # Track 2: TextCraft Standalone
    run_single_env_track("textcraft", manifest["textcraft"], args.num_iters, args.num_gpus, args.procs_per_gpu, args.num_servers, port_base=29550)

    # Track 3: 3-Env Unified Multi-Task AgentSTaR
    run_multitask_track(manifest["multitask"], args.mt_iters, args.num_gpus, args.procs_per_gpu, args.num_servers, port_base=29560)

    write_plan_b_report()
    print(f"\n=== ALL PLAN B MULTI-TASK STAGES COMPLETE in {(time.time()-t_all)/3600:.2f} hours ===", flush=True)


if __name__ == "__main__":
    main()
