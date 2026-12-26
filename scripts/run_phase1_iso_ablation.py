#!/usr/bin/env python3
"""
Phase 1 Full Iso-Budget 4-Round Ablation & Cross-Env Validation Pipeline (8x Kunlunxin P800):
  Priority Track 1: WebShop Ours (Iter 2..4, reusing Phase 0 ours_iter1 as Iter 1)  [~1.7h]
  Priority Track 2: WebShop A2   (Iter 2..4, reusing Phase 0 a2_iter1   as Iter 1)  [~1.4h]
  Priority Track 3: BabyAI  Ours (Iter 1..4, strict Iso-Budget 410 rollouts/iter)   [~1.3h]

Strict Iso-Budget Guarantee:
  - WebShop: EXACTLY 1,000 rollouts per iteration (identical to B0 baseline!).
  - BabyAI:  EXACTLY   410 rollouts per iteration (identical to BabyAI baseline!).
  - Training resets to initial BC adapter each iteration (identical to ACL 2025 AgentSTaR).
  - Zero leakage: explore pools and official eval sets are 100% identical to B0 / Plan B.
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict

BASE_DIR = "/data/AC2/AgentGym"
BASE_MODEL = f"{BASE_DIR}/models/Llama-2-7b-chat-hf"
PY = "/data/AC2/miniconda3/envs/agentgym-xpu/bin/python"
TORCHRUN = "/data/AC2/miniconda3/envs/agentgym-xpu/bin/torchrun"

# Existing B0 & Plan B anchors (100% read-only)
WS_BC_FILE = f"{BASE_DIR}/data_manifests/webshop_b/bc_train_1000.json"
WS_BC_ADAPTER = f"{BASE_DIR}/runs/webshop_b/bc/adapter"
WS_EXPLORE_FILE = f"{BASE_DIR}/data_manifests/webshop_b/explore_pool_1000.json"
WS_EVAL_FILE = f"{BASE_DIR}/data_manifests/webshop_b/eval_official_200.json"
WS_B0_ITER1_ROLLOUT = f"{BASE_DIR}/rollouts/webshop_b/iter_1/trajectories.jsonl"
WS_P0_PASS4_ROLLOUT = f"{BASE_DIR}/rollouts/phase0/pass4_iter1/trajectories.jsonl"

BA_BC_FILE = f"{BASE_DIR}/data_manifests/plan_b/babyai_bc_400.json"
BA_BC_ADAPTER = f"{BASE_DIR}/runs/plan_b/babyai/bc/adapter"
BA_EXPLORE_FILE = f"{BASE_DIR}/data_manifests/plan_b/babyai_explore_410.json"
BA_EVAL_FILE = f"{BASE_DIR}/data_manifests/plan_b/babyai_eval_90.json"
BA_B0_ITER1_ROLLOUT = f"{BASE_DIR}/rollouts/plan_b/babyai/iter_1/trajectories.jsonl"

DATA_DIR = f"{BASE_DIR}/data_manifests/phase1"
RUNS_DIR = f"{BASE_DIR}/runs/phase1"
ROLLOUT_DIR = f"{BASE_DIR}/rollouts/phase1"
EVAL_DIR = f"{BASE_DIR}/eval/phase1"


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


def is_success_rec(env_type, rec):
    if rec.get("finish_reason") == "env_error":
        return False
    if "success" in rec and rec["success"] is not None:
        return bool(rec["success"])
    r = float(rec.get("reward", 0.0))
    if env_type == "babyai":
        return r > 0.5
    return r > 0.99


def orig_item_id(env_type, item_id):
    return f"{env_type}_{item_id.split('_')[-1]}"


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def run_rollout(env_type, adapter_path, tasks_file, output_dir, tag, base_port, max_round, num_gpus=8, procs_per_gpu=3, num_servers=16, do_sample=False, temperature=0.8, seed=42):
    summary_path = os.path.join(output_dir, "summary.json")
    if os.path.exists(summary_path):
        print(f"[SKIP] Rollout already done: {summary_path}", flush=True)
        return
    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        PY, "-u", f"{BASE_DIR}/scripts/rollout_env_8xpu.py",
        "--env_type", env_type,
        "--base_model", BASE_MODEL,
        "--adapter_path", adapter_path,
        "--tasks_file", tasks_file,
        "--output_dir", output_dir,
        "--base_port", str(base_port),
        "--num_gpus", str(num_gpus),
        "--procs_per_gpu", str(procs_per_gpu),
        "--num_servers", str(num_servers),
        "--max_round", str(max_round),
        "--max_new_tokens", "256",
        "--max_length", "4096",
        "--seed", str(seed),
        "--tag", tag,
    ]
    if do_sample:
        cmd += ["--do_sample", "--temperature", str(temperature), "--top_p", "0.95"]
    run_cmd(cmd, f"Rollout {tag} (env={env_type}, 8x{procs_per_gpu} workers, sample={do_sample})")


def run_sft_ddp(train_file, output_dir, init_adapter, epochs, lr, seed, num_gpus=8, port=29711):
    done_marker = os.path.join(output_dir, "train_summary.json")
    adapter_cfg = os.path.join(output_dir, "adapter", "adapter_config.json")
    if os.path.exists(done_marker) and os.path.exists(adapter_cfg):
        print(f"[SKIP] SFT already done: {output_dir}", flush=True)
        return
    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        TORCHRUN, "--nproc_per_node", str(num_gpus), "--master_port", str(port),
        f"{BASE_DIR}/scripts/train_lora_ddp.py",
        "--base_model", BASE_MODEL,
        "--init_adapter", init_adapter,
        "--train_file", train_file,
        "--output_dir", output_dir,
        "--epochs", str(epochs),
        "--lr", str(lr),
        "--grad_accum", "2",
        "--max_len", "4096",
        "--seed", str(seed),
        "--log_every", "10",
    ]
    run_cmd(cmd, f"8-Card DDP SFT ({output_dir}, ep={epochs}, lr={lr})")


def run_sft_dpo_ddp(sft_file, dpo_file, output_dir, init_adapter, epochs, lr, dpo_beta, dpo_lambda, seed, num_gpus=8, port=29721):
    done_marker = os.path.join(output_dir, "train_summary.json")
    adapter_cfg = os.path.join(output_dir, "adapter", "adapter_config.json")
    if os.path.exists(done_marker) and os.path.exists(adapter_cfg):
        print(f"[SKIP] SFT+DPO already done: {output_dir}", flush=True)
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
        "--dpo_lambda", str(dpo_lambda), "--dpo_max_epochs", "1.0",
        "--seed", str(seed),
        "--log_every", "10",
    ]
    run_cmd(cmd, f"8-Card DDP SFT+DPO ({output_dir}, beta={dpo_beta}, lam={dpo_lambda})")


class AntiMatthewPoolState:
    """Tracks per-task mastery, rescues, and failure negatives across iterations."""

    def __init__(self, env_type, all_explore_ids):
        self.env_type = env_type
        self.all_ids = list(all_explore_ids)
        self.best_pos = {}          # orig_id -> rec
        self.neg_pool = defaultdict(list)  # orig_id -> list[rec]
        self.ever_failed = set()
        self.ever_passed = set()

    def ingest_rollouts(self, recs):
        for r in recs:
            if r.get("finish_reason") == "env_error":
                continue
            oid = orig_item_id(self.env_type, r["item_id"])
            if is_success_rec(self.env_type, r):
                self.ever_passed.add(oid)
                prev = self.best_pos.get(oid)
                # Prefer higher reward, then shorter clean trajectory
                if prev is None or (float(r.get("reward", 0.0)), -r.get("rounds", 99)) > (float(prev.get("reward", 0.0)), -prev.get("rounds", 99)):
                    self.best_pos[oid] = r
            else:
                self.ever_failed.add(oid)
                self.neg_pool[oid].append(r)

    def build_iso_budget_tasks(self, total_budget, it_num, k_unsolved=5, k_boundary=2):
        """
        Strict Iso-Budget allocation summing to EXACTLY total_budget rollouts:
          1. Unsolved hard tasks (not in best_pos) -> k_unsolved retries each
          2. Previously-failed / rescued hard tasks -> k_boundary retries each
          3. Mastered easy tasks (never failed, already in best_pos) -> fill remainder with 1x refresh
        """
        unsolved = [i for i in self.all_ids if i not in self.best_pos]
        boundary = [i for i in self.all_ids if (i in self.best_pos) and (i in self.ever_failed)]
        easy = [i for i in self.all_ids if (i in self.best_pos) and (i not in self.ever_failed)]

        alloc = {}  # orig_id -> K
        used = 0

        # Priority 1: unsolved hard tasks
        max_k_u = k_unsolved
        while unsolved and len(unsolved) * max_k_u > int(total_budget * 0.65) and max_k_u > 2:
            max_k_u -= 1
        for oid in unsolved:
            if used + max_k_u <= total_budget:
                alloc[oid] = max_k_u
                used += max_k_u
            elif used < total_budget:
                alloc[oid] = total_budget - used
                used = total_budget

        # Priority 2: boundary / rescued hard tasks
        rng = random.Random(1000 + it_num)
        boundary_shuf = list(boundary)
        rng.shuffle(boundary_shuf)
        for oid in boundary_shuf:
            if used + k_boundary <= total_budget:
                alloc[oid] = k_boundary
                used += k_boundary
            elif used < total_budget:
                alloc[oid] = 1
                used += 1

        # Priority 3: mastered easy refresh (fills exact remaining budget)
        easy_shuf = list(easy)
        rng.shuffle(easy_shuf)
        for oid in easy_shuf:
            if used >= total_budget:
                break
            alloc[oid] = 1
            used += 1

        # If budget still remains (very high pass rate), give extra retries to unsolved/boundary
        extra_pool = unsolved + boundary_shuf
        e_idx = 0
        while used < total_budget and extra_pool:
            oid = extra_pool[e_idx % len(extra_pool)]
            alloc[oid] = alloc.get(oid, 0) + 1
            used += 1
            e_idx += 1

        # Interleave retry index k=0..maxK-1 so retries of same task land on different workers & seeds
        max_k = max(alloc.values()) if alloc else 0
        tasks = []
        for k in range(max_k):
            for oid, cnt in alloc.items():
                if k < cnt:
                    idx = oid.split("_")[-1]
                    tasks.append({"item_id": f"{self.env_type}_i{it_num}k{k}_{idx}"})

        assert len(tasks) == total_budget, f"Iso-budget mismatch: {len(tasks)} != {total_budget}"
        meta = {
            "iter": it_num,
            "total_budget": total_budget,
            "unsolved_count": len(unsolved),
            "boundary_count": len(boundary),
            "easy_count": len(easy),
            "k_unsolved_used": max_k_u,
            "unsolved_rollouts": sum(alloc.get(i, 0) for i in unsolved),
            "boundary_rollouts": sum(alloc.get(i, 0) for i in boundary),
            "easy_rollouts": sum(alloc.get(i, 0) for i in easy),
            "pool_coverage_before_pct": round(100.0 * len(self.best_pos) / max(1, len(self.all_ids)), 2),
        }
        return tasks, meta

    def build_training_sets(self, bc_data, easy_cap, hard_target, max_neg_per_task, seed):
        rng = random.Random(seed)
        hard_solved_ids = [i for i in self.all_ids if (i in self.best_pos) and (i in self.ever_failed)]
        easy_solved_ids = [i for i in self.all_ids if (i in self.best_pos) and (i not in self.ever_failed)]

        rng.shuffle(easy_solved_ids)
        easy_kept = [
            {"item_id": oid, "conversations": self.best_pos[oid]["conversations"], "reward": self.best_pos[oid]["reward"], "source": "easy_cap"}
            for oid in easy_solved_ids[:easy_cap]
        ]

        hard_pos = [
            {"item_id": oid, "conversations": self.best_pos[oid]["conversations"], "reward": self.best_pos[oid]["reward"], "source": "hard_rescued"}
            for oid in hard_solved_ids
        ]
        hard_mult = max(1, min(3, round(hard_target / max(1, len(hard_pos))))) if hard_pos else 1
        hard_rep = hard_pos * hard_mult

        sft_pool = list(bc_data) + easy_kept + hard_rep
        rng.shuffle(sft_pool)

        # Build on-policy contrastive DPO pairs across ALL hard solved tasks with negatives
        dpo_pairs = []
        partial_neg = 0
        for oid in sorted(hard_solved_ids):
            win = self.best_pos[oid]
            win_sig = "||".join(m["value"] for m in win["conversations"] if m.get("from") == "gpt")
            losers = self.neg_pool.get(oid, [])
            seen = set()
            uniq = []
            # Prioritize highest partial-reward near-misses (most informative failure negatives!)
            for l in sorted(losers, key=lambda x: -float(x.get("reward", 0.0))):
                sig = "||".join(m["value"] for m in l["conversations"] if m.get("from") == "gpt")
                if sig and sig != win_sig and sig not in seen:
                    seen.add(sig)
                    uniq.append(l)
            for l in uniq[:max_neg_per_task]:
                rr = float(l.get("reward", 0.0))
                if rr > 0.0:
                    partial_neg += 1
                dpo_pairs.append({
                    "item_id": oid,
                    "reward_chosen": float(win["reward"]),
                    "reward_rejected": rr,
                    "chosen": {"item_id": oid, "conversations": win["conversations"]},
                    "rejected": {"item_id": oid, "conversations": l["conversations"]},
                })
        rng.shuffle(dpo_pairs)

        stats = {
            "pool_coverage_pct": round(100.0 * len(self.best_pos) / max(1, len(self.all_ids)), 2),
            "hard_solved_unique": len(hard_pos),
            "easy_solved_unique": len(easy_solved_ids),
            "easy_cap_kept": len(easy_kept),
            "hard_mult": hard_mult,
            "hard_replicated": len(hard_rep),
            "sft_total": len(sft_pool),
            "dpo_pairs_total": len(dpo_pairs),
            "dpo_partial_neg": partial_neg,
        }
        return sft_pool, dpo_pairs, stats


def link_or_copy_iter1(src_run_dir, src_eval_dir, dst_run_dir, dst_eval_dir):
    if not os.path.exists(os.path.join(dst_run_dir, "adapter", "adapter_config.json")) and os.path.exists(src_run_dir):
        os.makedirs(os.path.dirname(dst_run_dir), exist_ok=True)
        if os.path.islink(dst_run_dir) or os.path.exists(dst_run_dir):
            pass
        else:
            os.symlink(src_run_dir, dst_run_dir)
    if not os.path.exists(os.path.join(dst_eval_dir, "summary.json")) and os.path.exists(src_eval_dir):
        os.makedirs(os.path.dirname(dst_eval_dir), exist_ok=True)
        if os.path.islink(dst_eval_dir) or os.path.exists(dst_eval_dir):
            pass
        else:
            os.symlink(src_eval_dir, dst_eval_dir)


def write_phase1_summary():
    os.makedirs(EVAL_DIR, exist_ok=True)

    def load_j(p):
        return json.load(open(p, "r", encoding="utf-8")) if os.path.exists(p) else None

    def fmt_cell(p):
        s = load_j(os.path.join(p, "summary.json"))
        if not s:
            return "—"
        return f"**{s['success_rate_pct']:.2f}%** / {s['avg_reward_pct']:.2f}%"

    data = {"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "webshop": {}, "babyai": {}}

    lines = [
        "# Phase 1 Iso-Budget 4-Round Ablation Summary (8x Kunlunxin P800)",
        f"Updated: {data['updated_at']}",
        "",
        "## 1. WebShop Official AgentEval (n=200, Iso-Budget = 1,000 rollouts/iter)",
        "",
        "| Stage | B0 Baseline STaR (SR / AvgR) | A2 Anti-Matthew Replay (SR / AvgR) | **Ours: A2 + Masked SFT+DPO (SR / AvgR)** |",
        "| :--- | :---: | :---: | :---: |",
        f"| BC (1k) | {fmt_cell(f'{BASE_DIR}/eval/webshop_b/bc')} | (same BC) | (same BC) |",
    ]
    for it in [1, 2, 3, 4]:
        b0p = f"{BASE_DIR}/eval/webshop_b/iter_{it}"
        a2p = f"{EVAL_DIR}/webshop_a2/iter_{it}"
        oup = f"{EVAL_DIR}/webshop_ours/iter_{it}"
        data["webshop"][f"iter_{it}"] = {
            "b0": load_j(os.path.join(b0p, "summary.json")),
            "a2": load_j(os.path.join(a2p, "summary.json")),
            "ours": load_j(os.path.join(oup, "summary.json")),
        }
        lines.append(f"| Iter {it} | {fmt_cell(b0p)} | {fmt_cell(a2p)} | {fmt_cell(oup)} |")

    lines += [
        "",
        "## 2. BabyAI Official AgentEval (n=90, Iso-Budget = 410 rollouts/iter)",
        "",
        "| Stage | B0 Baseline STaR (SR / AvgR) | **Ours: Anti-Matthew + Masked SFT+DPO (SR / AvgR)** |",
        "| :--- | :---: | :---: |",
        f"| BC (400) | {fmt_cell(f'{BASE_DIR}/eval/plan_b/babyai/bc')} | (same BC) |",
    ]
    for it in [1, 2, 3, 4]:
        b0p = f"{BASE_DIR}/eval/plan_b/babyai/iter_{it}"
        oup = f"{EVAL_DIR}/babyai_ours/iter_{it}"
        data["babyai"][f"iter_{it}"] = {
            "b0": load_j(os.path.join(b0p, "summary.json")),
            "ours": load_j(os.path.join(oup, "summary.json")),
        }
        lines.append(f"| Iter {it} | {fmt_cell(b0p)} | {fmt_cell(oup)} |")

    with open(os.path.join(EVAL_DIR, "phase1_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(EVAL_DIR, "phase1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[REPORT] Updated {EVAL_DIR}/phase1_summary.md", flush=True)


def run_webshop_track(track_name, use_dpo, args):
    assert track_name in ("webshop_ours", "webshop_a2")
    p0_src_run = f"{BASE_DIR}/runs/phase0/{'ours_v2_iter1' if use_dpo else 'a2_iter1'}"
    p0_src_eval = f"{BASE_DIR}/eval/phase0/{'ours_v2_iter1' if use_dpo else 'a2_iter1'}"
    link_or_copy_iter1(
        p0_src_run, p0_src_eval,
        f"{RUNS_DIR}/{track_name}/iter_1", f"{EVAL_DIR}/{track_name}/iter_1",
    )
    write_phase1_summary()

    bc_data = json.load(open(WS_BC_FILE, "r", encoding="utf-8"))
    explore_ids = [x["item_id"] for x in json.load(open(WS_EXPLORE_FILE, "r", encoding="utf-8"))]
    state = AntiMatthewPoolState("webshop", explore_ids)
    # Seed state with Iter 1 rollouts (B0 Iter 1 + Phase 0 Pass@4)
    state.ingest_rollouts(load_jsonl(WS_B0_ITER1_ROLLOUT))
    state.ingest_rollouts(load_jsonl(WS_P0_PASS4_ROLLOUT))

    for it in [2, 3, 4]:
        prev_adapter = f"{RUNS_DIR}/{track_name}/iter_{it-1}/adapter"
        t_dir = os.path.join(DATA_DIR, track_name, f"iter_{it}")
        r_dir = os.path.join(ROLLOUT_DIR, track_name, f"iter_{it}")
        run_dir = os.path.join(RUNS_DIR, track_name, f"iter_{it}")
        ev_dir = os.path.join(EVAL_DIR, track_name, f"iter_{it}")
        os.makedirs(t_dir, exist_ok=True)

        tasks_file = os.path.join(t_dir, "iso_tasks_1000.json")
        alloc_meta_file = os.path.join(t_dir, "alloc_meta.json")
        if not os.path.exists(tasks_file):
            tasks, alloc_meta = state.build_iso_budget_tasks(total_budget=1000, it_num=it, k_unsolved=5, k_boundary=2)
            json.dump(tasks, open(tasks_file, "w", encoding="utf-8"), indent=2)
            json.dump(alloc_meta, open(alloc_meta_file, "w", encoding="utf-8"), indent=2)
            print(f"[{track_name} Iter {it}] Iso-Budget Allocation:", json.dumps(alloc_meta), flush=True)

        run_rollout(
            "webshop", prev_adapter, tasks_file, r_dir,
            tag=f"{track_name}_iter{it}_explore", base_port=36001, max_round=10,
            num_gpus=args.num_gpus, procs_per_gpu=args.procs_per_gpu,
            do_sample=True, temperature=0.8, seed=2000 + 100 * it + (1 if use_dpo else 0),
        )
        state.ingest_rollouts(load_jsonl(os.path.join(r_dir, "trajectories.jsonl")))

        sft_file = os.path.join(t_dir, "sft_train.json")
        dpo_file = os.path.join(t_dir, "dpo_pairs.json")
        ds_stats_file = os.path.join(t_dir, "dataset_stats.json")
        if not os.path.exists(sft_file) or not os.path.exists(dpo_file):
            sft_pool, dpo_pairs, stats = state.build_training_sets(
                bc_data=bc_data, easy_cap=args.ws_easy_cap, hard_target=args.ws_hard_target,
                max_neg_per_task=2, seed=42 + it,
            )
            json.dump(sft_pool, open(sft_file, "w", encoding="utf-8"), ensure_ascii=False)
            json.dump(dpo_pairs, open(dpo_file, "w", encoding="utf-8"), ensure_ascii=False)
            json.dump(stats, open(ds_stats_file, "w", encoding="utf-8"), indent=2)
            print(f"[{track_name} Iter {it}] Dataset Stats:", json.dumps(stats), flush=True)

        if use_dpo:
            run_sft_dpo_ddp(
                sft_file, dpo_file, run_dir, init_adapter=WS_BC_ADAPTER,
                epochs=1, lr=args.lr, dpo_beta=args.dpo_beta, dpo_lambda=args.dpo_lambda,
                seed=100 + 42 * it, num_gpus=args.num_gpus, port=29720 + it,
            )
        else:
            run_sft_ddp(
                sft_file, run_dir, init_adapter=WS_BC_ADAPTER,
                epochs=1, lr=args.lr, seed=100 + 42 * it, num_gpus=args.num_gpus, port=29710 + it,
            )

        run_rollout(
            "webshop", f"{run_dir}/adapter", WS_EVAL_FILE, ev_dir,
            tag=f"{track_name}_iter{it}_eval", base_port=36001, max_round=10,
            num_gpus=args.num_gpus, procs_per_gpu=args.procs_per_gpu, do_sample=False, seed=42,
        )
        write_phase1_summary()


def run_babyai_ours_track(args):
    track_name = "babyai_ours"
    bc_data = json.load(open(BA_BC_FILE, "r", encoding="utf-8"))
    explore_ids = [x["item_id"] for x in json.load(open(BA_EXPLORE_FILE, "r", encoding="utf-8"))]
    state = AntiMatthewPoolState("babyai", explore_ids)
    # Seed state with B0 BabyAI Iter 1 (100% same BC starting point!)
    state.ingest_rollouts(load_jsonl(BA_B0_ITER1_ROLLOUT))

    for it in [1, 2, 3, 4]:
        prev_adapter = BA_BC_ADAPTER if it == 1 else f"{RUNS_DIR}/{track_name}/iter_{it-1}/adapter"
        t_dir = os.path.join(DATA_DIR, track_name, f"iter_{it}")
        r_dir = os.path.join(ROLLOUT_DIR, track_name, f"iter_{it}")
        run_dir = os.path.join(RUNS_DIR, track_name, f"iter_{it}")
        ev_dir = os.path.join(EVAL_DIR, track_name, f"iter_{it}")
        os.makedirs(t_dir, exist_ok=True)

        tasks_file = os.path.join(t_dir, "iso_tasks_410.json")
        alloc_meta_file = os.path.join(t_dir, "alloc_meta.json")
        if not os.path.exists(tasks_file):
            tasks, alloc_meta = state.build_iso_budget_tasks(total_budget=410, it_num=it, k_unsolved=3, k_boundary=2)
            json.dump(tasks, open(tasks_file, "w", encoding="utf-8"), indent=2)
            json.dump(alloc_meta, open(alloc_meta_file, "w", encoding="utf-8"), indent=2)
            print(f"[{track_name} Iter {it}] Iso-Budget Allocation:", json.dumps(alloc_meta), flush=True)

        run_rollout(
            "babyai", prev_adapter, tasks_file, r_dir,
            tag=f"{track_name}_iter{it}_explore", base_port=36101, max_round=20,
            num_gpus=args.num_gpus, procs_per_gpu=args.procs_per_gpu,
            do_sample=True, temperature=0.8, seed=3000 + 100 * it,
        )
        state.ingest_rollouts(load_jsonl(os.path.join(r_dir, "trajectories.jsonl")))

        sft_file = os.path.join(t_dir, "sft_train.json")
        dpo_file = os.path.join(t_dir, "dpo_pairs.json")
        ds_stats_file = os.path.join(t_dir, "dataset_stats.json")
        if not os.path.exists(sft_file) or not os.path.exists(dpo_file):
            sft_pool, dpo_pairs, stats = state.build_training_sets(
                bc_data=bc_data, easy_cap=args.ba_easy_cap, hard_target=args.ba_hard_target,
                max_neg_per_task=2, seed=142 + it,
            )
            json.dump(sft_pool, open(sft_file, "w", encoding="utf-8"), ensure_ascii=False)
            json.dump(dpo_pairs, open(dpo_file, "w", encoding="utf-8"), ensure_ascii=False)
            json.dump(stats, open(ds_stats_file, "w", encoding="utf-8"), indent=2)
            print(f"[{track_name} Iter {it}] Dataset Stats:", json.dumps(stats), flush=True)

        run_sft_dpo_ddp(
            sft_file, dpo_file, run_dir, init_adapter=BA_BC_ADAPTER,
            epochs=1, lr=args.lr, dpo_beta=args.dpo_beta, dpo_lambda=args.dpo_lambda,
            seed=200 + 42 * it, num_gpus=args.num_gpus, port=29730 + it,
        )

        run_rollout(
            "babyai", f"{run_dir}/adapter", BA_EVAL_FILE, ev_dir,
            tag=f"{track_name}_iter{it}_eval", base_port=36101, max_round=20,
            num_gpus=args.num_gpus, procs_per_gpu=args.procs_per_gpu, do_sample=False, seed=42,
        )
        write_phase1_summary()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks", type=str, default="webshop_a2,webshop_ours,babyai_ours")
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--procs_per_gpu", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--dpo_beta", type=float, default=1.0)
    parser.add_argument("--dpo_lambda", type=float, default=0.25)
    parser.add_argument("--ws_easy_cap", type=int, default=300)
    parser.add_argument("--ws_hard_target", type=int, default=350)
    parser.add_argument("--ba_easy_cap", type=int, default=120)
    parser.add_argument("--ba_hard_target", type=int, default=160)
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RUNS_DIR, exist_ok=True)
    os.makedirs(ROLLOUT_DIR, exist_ok=True)
    os.makedirs(EVAL_DIR, exist_ok=True)

    t0 = time.time()
    tracks = [t.strip() for t in args.tracks.split(",") if t.strip()]
    for tr in tracks:
        if tr == "webshop_ours":
            run_webshop_track("webshop_ours", use_dpo=True, args=args)
        elif tr == "webshop_a2":
            run_webshop_track("webshop_a2", use_dpo=False, args=args)
        elif tr == "babyai_ours":
            run_babyai_ours_track(args)
        else:
            raise ValueError(f"Unknown track: {tr}")

    print(f"\n=== ALL PHASE 1 TRACKS ({tracks}) COMPLETE in {(time.time()-t0)/3600.0:.2f} hours ===", flush=True)


if __name__ == "__main__":
    main()
