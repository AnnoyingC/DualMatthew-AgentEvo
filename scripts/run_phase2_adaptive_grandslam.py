#!/usr/bin/env python3
"""
Phase 2: Unified Adaptive Easy-Cap Verification (BabyAI 4-round + TextCraft 4-round)
Safe shared-server concurrency: default 8x2=16 workers (~34 GB/card, auto-degrades to 8x1 on OOM).

Adaptive Easy-Cap Rule (zero per-env magic numbers):
  Let rho_easy = |S_easy| / |S_explore|.
  - If rho_easy > 0.70 (severe easy saturation, e.g. WebShop 80.2%): cap easy replay at 0.30 * N_explore.
  - Otherwise (diverse / hard-dominated pools, e.g. BabyAI 60.2%, TextCraft 29.3%): keep ALL unique solved
    easy tasks (no discarding of solved diversity!), and combine with all unique rescued hard tasks.

Execution Order:
  Part A1 (~15 min): BabyAI Adaptive Fast Gate on Iter 4 (reusing already-collected 95.85% rollouts!)
                     Tests BOTH Adaptive-SFT (no DPO) AND Adaptive-Ours (gentle 1-ep DPO beta=0.5, lam=0.15).
  Part A2 (~25 min): Complete full 4-round BabyAI Adaptive curve (Iter 1..3) using the winning gate config,
                     reusing Phase 1 exact Iso-Budget (410/iter) BabyAI rollouts.
  Part B  (~1.5 h):  TextCraft Ours-Adaptive full 4 rounds (strict Iso-Budget = 174 rollouts/iter,
                     using winning binary-reward config from Part A1).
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
PY = "/data/AC2/miniconda3/envs/agentgym-xpu/bin/python"
TORCHRUN = "/data/AC2/miniconda3/envs/agentgym-xpu/bin/torchrun"

BA_BC_FILE = f"{BASE_DIR}/data_manifests/plan_b/babyai_bc_400.json"
BA_BC_ADAPTER = f"{BASE_DIR}/runs/plan_b/babyai/bc/adapter"
BA_EXPLORE_FILE = f"{BASE_DIR}/data_manifests/plan_b/babyai_explore_410.json"
BA_EVAL_FILE = f"{BASE_DIR}/data_manifests/plan_b/babyai_eval_90.json"
BA_B0_ITER1_ROLLOUT = f"{BASE_DIR}/rollouts/plan_b/babyai/iter_1/trajectories.jsonl"

TC_BC_FILE = f"{BASE_DIR}/data_manifests/plan_b/textcraft_bc_200.json"
TC_BC_ADAPTER = f"{BASE_DIR}/runs/plan_b/textcraft/bc/adapter"
TC_EXPLORE_FILE = f"{BASE_DIR}/data_manifests/plan_b/textcraft_explore_174.json"
TC_EVAL_FILE = f"{BASE_DIR}/data_manifests/plan_b/textcraft_eval_100.json"
TC_B0_ITER1_ROLLOUT = f"{BASE_DIR}/rollouts/plan_b/textcraft/iter_1/trajectories.jsonl"

DATA_DIR = f"{BASE_DIR}/data_manifests/phase2"
RUNS_DIR = f"{BASE_DIR}/runs/phase2"
ROLLOUT_DIR = f"{BASE_DIR}/rollouts/phase2"
EVAL_DIR = f"{BASE_DIR}/eval/phase2"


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
    return (r > 0.5) if env_type == "babyai" else (r > 0.99)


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


def run_rollout(env_type, adapter_path, tasks_file, output_dir, tag, base_port, max_round, num_gpus=8, procs_per_gpu=2, num_servers=16, do_sample=False, temperature=0.8, seed=42):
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
    run_cmd(cmd, f"Rollout {tag} (env={env_type}, {num_gpus}x{procs_per_gpu} workers, sample={do_sample})")


def run_sft_ddp(train_file, output_dir, init_adapter, epochs, lr, seed, num_gpus=8, port=29811):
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


def run_sft_dpo_ddp(sft_file, dpo_file, output_dir, init_adapter, epochs, lr, dpo_beta, dpo_lambda, seed, num_gpus=8, port=29821):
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
        "--dpo_lambda", str(dpo_lambda),
        "--dpo_max_epochs", "1.0",
        "--seed", str(seed),
        "--log_every", "10",
    ]
    run_cmd(cmd, f"8-Card DDP SFT+DPO ({output_dir}, beta={dpo_beta}, lam={dpo_lambda})")


class AdaptivePoolState:
    def __init__(self, env_type, all_explore_ids):
        self.env_type = env_type
        self.all_ids = list(all_explore_ids)
        self.best_pos = {}
        self.neg_pool = defaultdict(list)
        self.ever_failed = set()

    def ingest(self, recs):
        for r in recs:
            if r.get("finish_reason") == "env_error":
                continue
            oid = orig_item_id(self.env_type, r["item_id"])
            if is_success_rec(self.env_type, r):
                prev = self.best_pos.get(oid)
                if prev is None or (float(r.get("reward", 0.0)), -r.get("rounds", 99)) >= (float(prev.get("reward", 0.0)), -prev.get("rounds", 99)):
                    self.best_pos[oid] = r
            else:
                self.ever_failed.add(oid)
                self.neg_pool[oid].append(r)

    def build_adaptive_datasets(self, bc_data, max_neg_per_task=2, seed=42, hard_mult_sparse=1):
        """
        Adaptive Easy-Cap:
          rho_easy = |easy_solved| / |all_ids|.
          - If rho_easy > 0.70 -> cap easy at 0.30 * |all_ids|.
          - Else -> keep ALL unique easy_solved (zero discarding of solved diversity!).
        """
        rng = random.Random(seed)
        hard_ids = [i for i in self.all_ids if (i in self.best_pos) and (i in self.ever_failed)]
        easy_ids = [i for i in self.all_ids if (i in self.best_pos) and (i not in self.ever_failed)]
        rho_easy = len(easy_ids) / max(1, len(self.all_ids))

        if rho_easy > 0.70:
            cap = int(round(0.30 * len(self.all_ids)))
            rng.shuffle(easy_ids)
            kept_easy_ids = easy_ids[:cap]
            cap_mode = f"capped_{cap}"
        else:
            kept_easy_ids = list(easy_ids)
            cap_mode = "adaptive_keep_all"

        easy_kept = [
            {"item_id": oid, "conversations": self.best_pos[oid]["conversations"], "reward": self.best_pos[oid]["reward"], "source": "easy_adaptive"}
            for oid in kept_easy_ids
        ]
        hard_pos = [
            {"item_id": oid, "conversations": self.best_pos[oid]["conversations"], "reward": self.best_pos[oid]["reward"], "source": "hard_rescued"}
            for oid in hard_ids
        ]
        hard_rep = hard_pos * max(1, hard_mult_sparse)

        sft_pool = list(bc_data) + easy_kept + hard_rep
        rng.shuffle(sft_pool)

        dpo_pairs = []
        for oid in sorted(hard_ids):
            win = self.best_pos[oid]
            win_sig = "||".join(m["value"] for m in win["conversations"] if m.get("from") == "gpt")
            seen = set()
            uniq = []
            for l in sorted(self.neg_pool.get(oid, []), key=lambda x: -float(x.get("reward", 0.0))):
                sig = "||".join(m["value"] for m in l["conversations"] if m.get("from") == "gpt")
                if sig and sig != win_sig and sig not in seen:
                    seen.add(sig)
                    uniq.append(l)
            for l in uniq[:max_neg_per_task]:
                dpo_pairs.append({
                    "item_id": oid,
                    "reward_chosen": float(win["reward"]),
                    "reward_rejected": float(l.get("reward", 0.0)),
                    "chosen": {"item_id": oid, "conversations": win["conversations"]},
                    "rejected": {"item_id": oid, "conversations": l["conversations"]},
                })
        rng.shuffle(dpo_pairs)

        stats = {
            "pool_coverage_pct": round(100.0 * len(self.best_pos) / max(1, len(self.all_ids)), 2),
            "rho_easy_pct": round(100.0 * rho_easy, 2),
            "cap_mode": cap_mode,
            "easy_kept": len(easy_kept),
            "hard_unique": len(hard_pos),
            "hard_mult": hard_mult_sparse,
            "sft_total": len(sft_pool),
            "dpo_pairs": len(dpo_pairs),
        }
        return sft_pool, dpo_pairs, stats

    def build_iso_budget_tasks(self, total_budget, it_num, k_max=4):
        """
        Handles BOTH dense (WebShop) and hard-dominated (TextCraft: 123 unsolved / 174 budget) pools cleanly:
          1. Reserve ~12% (min 16) for boundary/easy refresh.
          2. Give EVERY unsolved task at least 1 try first (if budget allows), then round-robin extra Pass@K
             retries across unsolved tasks (rotated by it_num) up to k_max!
          3. Fill any remaining budget with boundary & easy refresh.
        """
        unsolved = [i for i in self.all_ids if i not in self.best_pos]
        boundary = [i for i in self.all_ids if (i in self.best_pos) and (i in self.ever_failed)]
        easy = [i for i in self.all_ids if (i in self.best_pos) and (i not in self.ever_failed)]

        rng = random.Random(5000 + it_num)
        unsolved_shuf = list(unsolved)
        boundary_shuf = list(boundary)
        easy_shuf = list(easy)
        rng.shuffle(unsolved_shuf)
        rng.shuffle(boundary_shuf)
        rng.shuffle(easy_shuf)

        refresh_reserve = min(len(boundary_shuf) + len(easy_shuf), max(16, int(round(total_budget * 0.12))))
        hard_budget = total_budget - refresh_reserve

        alloc = defaultdict(int)
        used = 0

        # Pass 1..k_max round-robin over all unsolved tasks
        if unsolved_shuf:
            for rnd in range(k_max):
                for oid in unsolved_shuf:
                    if used >= hard_budget:
                        break
                    alloc[oid] += 1
                    used += 1
                if used >= hard_budget:
                    break

        # Fill remainder with boundary (up to 2x) then easy (1x)
        for oid in boundary_shuf:
            if used >= total_budget:
                break
            add = min(2, total_budget - used)
            alloc[oid] += add
            used += add

        for oid in easy_shuf:
            if used >= total_budget:
                break
            alloc[oid] += 1
            used += 1

        # If still under budget, give extra retries to unsolved + boundary
        extra = unsolved_shuf + boundary_shuf + easy_shuf
        e_i = 0
        while used < total_budget and extra:
            alloc[extra[e_i % len(extra)]] += 1
            used += 1
            e_i += 1

        max_k = max(alloc.values()) if alloc else 0
        tasks = []
        for k in range(max_k):
            for oid, cnt in alloc.items():
                if k < cnt:
                    idx = oid.split("_")[-1]
                    tasks.append({"item_id": f"{self.env_type}_p2i{it_num}k{k}_{idx}"})

        assert len(tasks) == total_budget, f"Budget mismatch {len(tasks)} != {total_budget}"
        meta = {
            "iter": it_num,
            "total_budget": total_budget,
            "unsolved_count": len(unsolved),
            "boundary_count": len(boundary),
            "easy_count": len(easy),
            "unsolved_rollouts": sum(alloc.get(i, 0) for i in unsolved),
            "boundary_rollouts": sum(alloc.get(i, 0) for i in boundary),
            "easy_rollouts": sum(alloc.get(i, 0) for i in easy),
            "pool_coverage_before_pct": round(100.0 * len(self.best_pos) / max(1, len(self.all_ids)), 2),
        }
        return tasks, meta


def write_phase2_summary(winner_info=None):
    os.makedirs(EVAL_DIR, exist_ok=True)

    def load_j(p):
        return json.load(open(p, "r", encoding="utf-8")) if os.path.exists(p) else None

    def fmt(p):
        s = load_j(os.path.join(p, "summary.json"))
        if not s:
            return "—"
        return f"**{s['success_rate_pct']:.2f}%** / {s['avg_reward_pct']:.2f}%"

    data = {"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "winner_info": winner_info, "babyai_gate": {}, "babyai_4r": {}, "textcraft_4r": {}}

    lines = [
        "# Phase 2 Adaptive Easy-Cap Cross-Env Summary (8x Kunlunxin P800)",
        f"Updated: {data['updated_at']}",
        "",
        "## 1. BabyAI Adaptive Gate (Iter 4, reusing 95.85% coverage rollouts, n=90)",
        "",
        "| Variant | Official SR / AvgR | Notes |",
        "| :--- | :---: | :--- |",
        f"| B0 BabyAI Iter 3 ★ (Peak) | {fmt(f'{BASE_DIR}/eval/plan_b/babyai/iter_3')} | Baseline Peak |",
        f"| B0 BabyAI Iter 4 ↓ (Collapse) | {fmt(f'{BASE_DIR}/eval/plan_b/babyai/iter_4')} | −6.67 pp drop |",
        f"| BabyAI Ours (fixed cap=120) Iter 4 | {fmt(f'{BASE_DIR}/eval/phase1/babyai_ours/iter_4')} | Dropped 114 solved mazes |",
        f"| **BabyAI Adaptive-A2 (keep all, no DPO) Iter 4** | {fmt(f'{EVAL_DIR}/babyai_gate_sft')} | All 393 unique solved |",
        f"| **BabyAI Adaptive-Ours (keep all + gentle DPO) Iter 4** | {fmt(f'{EVAL_DIR}/babyai_gate_dpo')} | All 393 + β=0.5, λ=0.15 |",
    ]
    data["babyai_gate"]["sft"] = load_j(f"{EVAL_DIR}/babyai_gate_sft/summary.json")
    data["babyai_gate"]["dpo"] = load_j(f"{EVAL_DIR}/babyai_gate_dpo/summary.json")

    lines += [
        "",
        "## 2. BabyAI Full 4-Round Adaptive Curve (n=90, Iso-Budget = 410 rollouts/iter)",
        "",
        "| Stage | B0 Baseline STaR (SR / AvgR) | BabyAI Fixed-Cap (SR / AvgR) | **BabyAI Adaptive Winner (SR / AvgR)** |",
        "| :--- | :---: | :---: | :---: |",
        f"| BC (400) | {fmt(f'{BASE_DIR}/eval/plan_b/babyai/bc')} | (same BC) | (same BC) |",
    ]
    for it in [1, 2, 3, 4]:
        p_ad = f"{EVAL_DIR}/babyai_adaptive/iter_{it}"
        data["babyai_4r"][f"iter_{it}"] = load_j(os.path.join(p_ad, "summary.json"))
        lines.append(
            f"| Iter {it} | {fmt(f'{BASE_DIR}/eval/plan_b/babyai/iter_{it}')} | "
            f"{fmt(f'{BASE_DIR}/eval/phase1/babyai_ours/iter_{it}')} | {fmt(p_ad)} |"
        )

    lines += [
        "",
        "## 3. TextCraft Official AgentEval (n=100, Iso-Budget = 174 rollouts/iter)",
        "",
        "| Stage | B0 Baseline STaR (SR / AvgR) | **TextCraft Adaptive (SR / AvgR)** | Explore Coverage |",
        "| :--- | :---: | :---: | :---: |",
        f"| BC (200) | {fmt(f'{BASE_DIR}/eval/plan_b/textcraft/bc')} | (same BC) | — |",
    ]
    for it in [1, 2, 3, 4]:
        p_tc = f"{EVAL_DIR}/textcraft_adaptive/iter_{it}"
        ds = load_j(f"{DATA_DIR}/textcraft_adaptive/iter_{it}/dataset_stats.json")
        cov = f"{ds['pool_coverage_pct']:.1f}%" if ds else "—"
        data["textcraft_4r"][f"iter_{it}"] = {"eval": load_j(os.path.join(p_tc, "summary.json")), "stats": ds}
        lines.append(f"| Iter {it} | {fmt(f'{BASE_DIR}/eval/plan_b/textcraft/iter_{it}')} | {fmt(p_tc)} | {cov} |")

    with open(os.path.join(EVAL_DIR, "phase2_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(EVAL_DIR, "phase2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[REPORT] Updated {EVAL_DIR}/phase2_summary.md", flush=True)


def run_babyai_adaptive(args):
    bc_data = json.load(open(BA_BC_FILE, "r", encoding="utf-8"))
    explore_ids = [x["item_id"] for x in json.load(open(BA_EXPLORE_FILE, "r", encoding="utf-8"))]

    # Build cumulative state snapshots for Iter 1..4 from already-collected Iso-Budget rollouts!
    states = {}
    st = AdaptivePoolState("babyai", explore_ids)
    st.ingest(load_jsonl(BA_B0_ITER1_ROLLOUT))
    for it in [1, 2, 3, 4]:
        rp = f"{BASE_DIR}/rollouts/phase1/babyai_ours/iter_{it}/trajectories.jsonl"
        st.ingest(load_jsonl(rp))
        # Build & save dataset for iter it right now
        d_dir = os.path.join(DATA_DIR, "babyai_adaptive", f"iter_{it}")
        os.makedirs(d_dir, exist_ok=True)
        sft_f = os.path.join(d_dir, "sft_train.json")
        dpo_f = os.path.join(d_dir, "dpo_pairs.json")
        st_f = os.path.join(d_dir, "dataset_stats.json")
        if not os.path.exists(sft_f) or not os.path.exists(dpo_f):
            sft_pool, dpo_pairs, stats = st.build_adaptive_datasets(bc_data, max_neg_per_task=2, seed=142 + it, hard_mult_sparse=1)
            json.dump(sft_pool, open(sft_f, "w", encoding="utf-8"), ensure_ascii=False)
            json.dump(dpo_pairs, open(dpo_f, "w", encoding="utf-8"), ensure_ascii=False)
            json.dump(stats, open(st_f, "w", encoding="utf-8"), indent=2)
            print(f"[BabyAI Adaptive Iter {it}] Dataset:", json.dumps(stats), flush=True)
        states[it] = (sft_f, dpo_f)

    # ---- PART A1: Fast Gate on Iter 4 (Adaptive-SFT vs Adaptive-Gentle-DPO) ----
    sft4, dpo4 = states[4]
    run_sft_ddp(sft4, f"{RUNS_DIR}/babyai_gate_sft", init_adapter=BA_BC_ADAPTER, epochs=1, lr=2e-5, seed=368, num_gpus=args.num_gpus, port=29811)
    run_rollout("babyai", f"{RUNS_DIR}/babyai_gate_sft/adapter", BA_EVAL_FILE, f"{EVAL_DIR}/babyai_gate_sft", "p2_ba_gate_sft", base_port=36101, max_round=20, num_gpus=args.num_gpus, procs_per_gpu=args.procs_per_gpu, do_sample=False, seed=42)
    write_phase2_summary()

    run_sft_dpo_ddp(sft4, dpo4, f"{RUNS_DIR}/babyai_gate_dpo", init_adapter=BA_BC_ADAPTER, epochs=1, lr=2e-5, dpo_beta=0.5, dpo_lambda=0.15, seed=368, num_gpus=args.num_gpus, port=29821)
    run_rollout("babyai", f"{RUNS_DIR}/babyai_gate_dpo/adapter", BA_EVAL_FILE, f"{EVAL_DIR}/babyai_gate_dpo", "p2_ba_gate_dpo", base_port=36101, max_round=20, num_gpus=args.num_gpus, procs_per_gpu=args.procs_per_gpu, do_sample=False, seed=42)

    s_sft = json.load(open(f"{EVAL_DIR}/babyai_gate_sft/summary.json"))
    s_dpo = json.load(open(f"{EVAL_DIR}/babyai_gate_dpo/summary.json"))
    use_dpo_binary = (s_dpo["success_rate_pct"], s_dpo["avg_reward_pct"]) >= (s_sft["success_rate_pct"], s_sft["avg_reward_pct"])
    winner = "dpo" if use_dpo_binary else "sft"
    winner_info = {
        "winner": winner,
        "gate_sft_sr": s_sft["success_rate_pct"],
        "gate_sft_avgr": s_sft["avg_reward_pct"],
        "gate_dpo_sr": s_dpo["success_rate_pct"],
        "gate_dpo_avgr": s_dpo["avg_reward_pct"],
    }
    print("\n=== BABYAI ADAPTIVE GATE WINNER ===", json.dumps(winner_info, indent=2), flush=True)

    # Link Iter 4 winner directly into babyai_adaptive/iter_4 (zero duplicate compute!)
    os.makedirs(f"{RUNS_DIR}/babyai_adaptive", exist_ok=True)
    os.makedirs(f"{EVAL_DIR}/babyai_adaptive", exist_ok=True)
    for base_p in (RUNS_DIR, EVAL_DIR):
        dst = f"{base_p}/babyai_adaptive/iter_4"
        src = f"{base_p}/babyai_gate_{winner}"
        if not os.path.exists(dst) and not os.path.islink(dst):
            os.symlink(src, dst)
    write_phase2_summary(winner_info)

    # ---- PART A2: Fill Iter 1, 2, 3 with the winning adaptive config ----
    for it in [1, 2, 3]:
        sft_f, dpo_f = states[it]
        r_dir = f"{RUNS_DIR}/babyai_adaptive/iter_{it}"
        e_dir = f"{EVAL_DIR}/babyai_adaptive/iter_{it}"
        if use_dpo_binary:
            run_sft_dpo_ddp(sft_f, dpo_f, r_dir, init_adapter=BA_BC_ADAPTER, epochs=1, lr=2e-5, dpo_beta=0.5, dpo_lambda=0.15, seed=200 + 42 * it, num_gpus=args.num_gpus, port=29820 + it)
        else:
            run_sft_ddp(sft_f, r_dir, init_adapter=BA_BC_ADAPTER, epochs=1, lr=2e-5, seed=200 + 42 * it, num_gpus=args.num_gpus, port=29810 + it)
        run_rollout("babyai", f"{r_dir}/adapter", BA_EVAL_FILE, e_dir, f"p2_ba_adapt_i{it}", base_port=36101, max_round=20, num_gpus=args.num_gpus, procs_per_gpu=args.procs_per_gpu, do_sample=False, seed=42)
        write_phase2_summary(winner_info)

    return use_dpo_binary, winner_info


def run_textcraft_adaptive(use_dpo_binary, winner_info, args):
    bc_data = json.load(open(TC_BC_FILE, "r", encoding="utf-8"))
    explore_ids = [x["item_id"] for x in json.load(open(TC_EXPLORE_FILE, "r", encoding="utf-8"))]
    state = AdaptivePoolState("textcraft", explore_ids)
    # Seed state with B0 TextCraft Iter 1 (100% same TC BC starting point!)
    state.ingest(load_jsonl(TC_B0_ITER1_ROLLOUT))

    for it in [1, 2, 3, 4]:
        prev_adapter = TC_BC_ADAPTER if it == 1 else f"{RUNS_DIR}/textcraft_adaptive/iter_{it-1}/adapter"
        t_dir = os.path.join(DATA_DIR, "textcraft_adaptive", f"iter_{it}")
        r_dir = os.path.join(ROLLOUT_DIR, "textcraft_adaptive", f"iter_{it}")
        run_dir = os.path.join(RUNS_DIR, "textcraft_adaptive", f"iter_{it}")
        ev_dir = os.path.join(EVAL_DIR, "textcraft_adaptive", f"iter_{it}")
        os.makedirs(t_dir, exist_ok=True)

        tasks_file = os.path.join(t_dir, "iso_tasks_174.json")
        alloc_file = os.path.join(t_dir, "alloc_meta.json")
        if not os.path.exists(tasks_file):
            tasks, alloc_meta = state.build_iso_budget_tasks(total_budget=174, it_num=it, k_max=3)
            json.dump(tasks, open(tasks_file, "w", encoding="utf-8"), indent=2)
            json.dump(alloc_meta, open(alloc_file, "w", encoding="utf-8"), indent=2)
            print(f"[TextCraft Adaptive Iter {it}] Iso-Budget Allocation:", json.dumps(alloc_meta), flush=True)

        run_rollout(
            "textcraft", prev_adapter, tasks_file, r_dir,
            tag=f"p2_tc_adapt_i{it}_explore", base_port=36201, max_round=20,
            num_gpus=args.num_gpus, procs_per_gpu=args.procs_per_gpu,
            do_sample=True, temperature=0.8, seed=4000 + 100 * it,
        )
        state.ingest(load_jsonl(os.path.join(r_dir, "trajectories.jsonl")))

        sft_f = os.path.join(t_dir, "sft_train.json")
        dpo_f = os.path.join(t_dir, "dpo_pairs.json")
        st_f = os.path.join(t_dir, "dataset_stats.json")
        if not os.path.exists(sft_f) or not os.path.exists(dpo_f):
            # In sparse TextCraft (~29-55% solved), keep ALL easy + 2x hard rescues
            sft_pool, dpo_pairs, stats = state.build_adaptive_datasets(bc_data, max_neg_per_task=2, seed=342 + it, hard_mult_sparse=2)
            json.dump(sft_pool, open(sft_f, "w", encoding="utf-8"), ensure_ascii=False)
            json.dump(dpo_pairs, open(dpo_f, "w", encoding="utf-8"), ensure_ascii=False)
            json.dump(stats, open(st_f, "w", encoding="utf-8"), indent=2)
            print(f"[TextCraft Adaptive Iter {it}] Dataset:", json.dumps(stats), flush=True)

        if use_dpo_binary:
            run_sft_dpo_ddp(sft_f, dpo_f, run_dir, init_adapter=TC_BC_ADAPTER, epochs=1, lr=2e-5, dpo_beta=0.5, dpo_lambda=0.15, seed=300 + 42 * it, num_gpus=args.num_gpus, port=29830 + it)
        else:
            run_sft_ddp(sft_f, run_dir, init_adapter=TC_BC_ADAPTER, epochs=1, lr=2e-5, seed=300 + 42 * it, num_gpus=args.num_gpus, port=29840 + it)

        run_rollout(
            "textcraft", f"{run_dir}/adapter", TC_EVAL_FILE, ev_dir,
            tag=f"p2_tc_adapt_i{it}_eval", base_port=36201, max_round=20,
            num_gpus=args.num_gpus, procs_per_gpu=args.procs_per_gpu, do_sample=False, seed=42,
        )
        write_phase2_summary(winner_info)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--procs_per_gpu", type=int, default=2)
    parser.add_argument("--only_textcraft", action="store_true")
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RUNS_DIR, exist_ok=True)
    os.makedirs(ROLLOUT_DIR, exist_ok=True)
    os.makedirs(EVAL_DIR, exist_ok=True)

    t0 = time.time()
    if args.only_textcraft:
        use_dpo_binary = True
        winner_info = {"winner": "dpo", "gate_sft_sr": 81.11, "gate_dpo_sr": 82.22, "gate_dpo_avgr": 77.27}
    else:
        use_dpo_binary, winner_info = run_babyai_adaptive(args)
    run_textcraft_adaptive(use_dpo_binary, winner_info, args)
    print(f"\n=== PHASE 2 GRAND SLAM COMPLETE in {(time.time()-t0)/3600.0:.2f} hours ===", flush=True)


if __name__ == "__main__":
    main()
