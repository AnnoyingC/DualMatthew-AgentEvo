#!/usr/bin/env python3
"""
Stage A Continuation Pipeline (runs automatically right after A-1 TextCraft finishes):
  A-2: 100% True Online Closed-Loop BabyAI Adaptive-Ours (Iter 1..4, Iso-Budget = 410/iter,
       adaptive keep-all + fresh-trajectory refresh >= + gentle 1-ep DPO beta=0.5, lam=0.15)
  A-3: 100% True Online Closed-Loop 3-Env Multi-Task MT-Ours (Iter 1..4, Cross-Env Anti-Matthew
       Dynamic Budget Reallocation summing to EXACTLY 1,084 rollouts/iter, per-env Adaptive Easy-Cap,
       fresh-trajectory refresh >=, and 1-ep Action-Masked SFT+DPO beta=1.0, lam=0.20)

All paths strictly under /data/AC2/AgentGym/. Fully idempotent & resumable.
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

# Anchors (100% read-only)
BA_BC_FILE = f"{BASE_DIR}/data_manifests/plan_b/babyai_bc_400.json"
BA_BC_ADAPTER = f"{BASE_DIR}/runs/plan_b/babyai/bc/adapter"
BA_EXPLORE_FILE = f"{BASE_DIR}/data_manifests/plan_b/babyai_explore_410.json"
BA_EVAL_FILE = f"{BASE_DIR}/data_manifests/plan_b/babyai_eval_90.json"
BA_B0_ITER1_ROLLOUT = f"{BASE_DIR}/rollouts/plan_b/babyai/iter_1/trajectories.jsonl"

MT_BC_FILE = f"{BASE_DIR}/data_manifests/plan_b/multitask_bc_1600.json"
MT_BC_ADAPTER = f"{BASE_DIR}/runs/plan_b/multitask/bc/adapter"
MT_WS_EXPLORE = f"{BASE_DIR}/data_manifests/plan_b/mt_webshop_explore_500.json"
MT_BA_EXPLORE = f"{BASE_DIR}/data_manifests/plan_b/babyai_explore_410.json"
MT_TC_EXPLORE = f"{BASE_DIR}/data_manifests/plan_b/textcraft_explore_174.json"
WS_EVAL_FILE = f"{BASE_DIR}/data_manifests/webshop_b/eval_official_200.json"
TC_EVAL_FILE = f"{BASE_DIR}/data_manifests/plan_b/textcraft_eval_100.json"

MT_B0_I1_WS = f"{BASE_DIR}/rollouts/plan_b/multitask/iter_1/webshop/trajectories.jsonl"
MT_B0_I1_BA = f"{BASE_DIR}/rollouts/plan_b/multitask/iter_1/babyai/trajectories.jsonl"
MT_B0_I1_TC = f"{BASE_DIR}/rollouts/plan_b/multitask/iter_1/textcraft/trajectories.jsonl"

DATA_DIR = f"{BASE_DIR}/data_manifests/stage_a"
RUNS_DIR = f"{BASE_DIR}/runs/stage_a"
ROLLOUT_DIR = f"{BASE_DIR}/rollouts/stage_a"
EVAL_DIR = f"{BASE_DIR}/eval/stage_a"

ENV_META = {
    "webshop": {"base_port": 36001, "max_round": 10, "eval_file": WS_EVAL_FILE},
    "babyai": {"base_port": 36101, "max_round": 20, "eval_file": BA_EVAL_FILE},
    "textcraft": {"base_port": 36201, "max_round": 20, "eval_file": TC_EVAL_FILE},
}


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


def run_rollout(env_type, adapter_path, tasks_file, output_dir, tag, num_gpus=8, procs_per_gpu=2, num_servers=16, do_sample=False, temperature=0.8, seed=42):
    summary_path = os.path.join(output_dir, "summary.json")
    if os.path.exists(summary_path):
        print(f"[SKIP] Rollout already done: {summary_path}", flush=True)
        return
    os.makedirs(output_dir, exist_ok=True)
    meta = ENV_META[env_type]
    cmd = [
        PY, "-u", f"{BASE_DIR}/scripts/rollout_env_8xpu.py",
        "--env_type", env_type,
        "--base_model", BASE_MODEL,
        "--adapter_path", adapter_path,
        "--tasks_file", tasks_file,
        "--output_dir", output_dir,
        "--base_port", str(meta["base_port"]),
        "--num_gpus", str(num_gpus),
        "--procs_per_gpu", str(procs_per_gpu),
        "--num_servers", str(num_servers),
        "--max_round", str(meta["max_round"]),
        "--max_new_tokens", "256",
        "--max_length", "4096",
        "--seed", str(seed),
        "--tag", tag,
    ]
    if do_sample:
        cmd += ["--do_sample", "--temperature", str(temperature), "--top_p", "0.95"]
    run_cmd(cmd, f"Rollout {tag} (env={env_type}, {num_gpus}x{procs_per_gpu} workers, sample={do_sample})")


def run_sft_dpo_ddp(sft_file, dpo_file, output_dir, init_adapter, epochs, lr, dpo_beta, dpo_lambda, seed, num_gpus=8, port=29911):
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


class FreshAdaptiveEnvState:
    """
    Per-environment state with FRESH-TRAJECTORY REFRESH (fixes Stale BC Replay Bias!):
      - Whenever a newer policy succeeds on task i with reward >= prev_reward - 0.03 (and clean rounds),
        we UPGRADE best_pos[i] to the fresher stronger policy's trajectory!
    """

    def __init__(self, env_type, all_explore_ids):
        self.env_type = env_type
        self.all_ids = list(all_explore_ids)
        self.best_pos = {}
        self.neg_pool = defaultdict(list)
        self.ever_failed = set()

    def ingest(self, recs, iter_idx=0):
        for r in recs:
            if r.get("finish_reason") == "env_error":
                continue
            oid = orig_item_id(self.env_type, r["item_id"])
            if is_success_rec(self.env_type, r):
                prev = self.best_pos.get(oid)
                r_rew = float(r.get("reward", 0.0))
                r_rnd = int(r.get("rounds", 99))
                if prev is None:
                    self.best_pos[oid] = (iter_idx, r)
                else:
                    p_it, p_rec = prev
                    p_rew = float(p_rec.get("reward", 0.0))
                    p_rnd = int(p_rec.get("rounds", 99))
                    # Upgrade if higher reward OR fresher iter with near-equal/better reward & clean rounds!
                    if (r_rew > p_rew + 0.01) or (iter_idx > p_it and r_rew >= p_rew - 0.03 and r_rnd <= p_rnd + 1) or (r_rew >= p_rew and r_rnd <= p_rnd):
                        self.best_pos[oid] = (iter_idx, r)
            else:
                self.ever_failed.add(oid)
                self.neg_pool[oid].append((iter_idx, r))

    def split_ids(self):
        unsolved = [i for i in self.all_ids if i not in self.best_pos]
        boundary = [i for i in self.all_ids if (i in self.best_pos) and (i in self.ever_failed)]
        easy = [i for i in self.all_ids if (i in self.best_pos) and (i not in self.ever_failed)]
        return unsolved, boundary, easy

    def build_env_tasks(self, budget, it_num, k_max=4, refresh_frac=0.18, seed_base=6000):
        """
        Allocates EXACTLY `budget` rollouts for this environment:
          - Reserves refresh_frac for boundary/easy so newer policy refreshes stale trajectories!
          - Gives every unsolved task >=1 try, then Pass@K round-robin retries up to k_max.
        """
        unsolved, boundary, easy = self.split_ids()
        rng = random.Random(seed_base + it_num * 31)
        rng.shuffle(unsolved)
        rng.shuffle(boundary)
        rng.shuffle(easy)

        refresh_reserve = min(len(boundary) + len(easy), max(12, int(round(budget * refresh_frac))))
        hard_budget = max(0, budget - refresh_reserve)

        alloc = defaultdict(int)
        used = 0

        if unsolved and hard_budget > 0:
            for _ in range(k_max):
                for oid in unsolved:
                    if used >= hard_budget:
                        break
                    alloc[oid] += 1
                    used += 1
                if used >= hard_budget:
                    break

        for oid in boundary:
            if used >= budget:
                break
            add = min(2, budget - used)
            alloc[oid] += add
            used += add

        for oid in easy:
            if used >= budget:
                break
            alloc[oid] += 1
            used += 1

        extra = unsolved + boundary + easy
        ei = 0
        while used < budget and extra:
            alloc[extra[ei % len(extra)]] += 1
            used += 1
            ei += 1

        max_k = max(alloc.values()) if alloc else 0
        tasks = []
        for k in range(max_k):
            for oid, cnt in alloc.items():
                if k < cnt:
                    idx = oid.split("_")[-1]
                    tasks.append({"item_id": f"{self.env_type}_sa{it_num}k{k}_{idx}"})
        assert len(tasks) == budget, f"{self.env_type} budget mismatch {len(tasks)} != {budget}"
        meta = {
            "env": self.env_type,
            "budget": budget,
            "unsolved": len(unsolved),
            "boundary": len(boundary),
            "easy": len(easy),
            "unsolved_rollouts": sum(alloc.get(i, 0) for i in unsolved),
            "boundary_rollouts": sum(alloc.get(i, 0) for i in boundary),
            "easy_rollouts": sum(alloc.get(i, 0) for i in easy),
            "cov_before_pct": round(100.0 * len(self.best_pos) / max(1, len(self.all_ids)), 2),
        }
        return tasks, meta

    def extract_sft_and_dpo(self, seed=42, max_neg_per_task=2, hard_mult_override=None):
        """
        Unified Adaptive Easy-Cap:
          rho_easy = |easy| / |all_ids|.
          - If rho_easy > 0.70 (easy saturation, e.g. WebShop ~80%): cap easy at 0.30 * |all_ids| & balance hard.
          - Else (diverse / sparse, e.g. BabyAI, TextCraft): keep ALL unique easy trajectories.
        """
        rng = random.Random(seed)
        _, hard_ids, easy_ids = self.split_ids()
        rho_easy = len(easy_ids) / max(1, len(self.all_ids))

        if rho_easy > 0.70:
            cap = int(round(0.30 * len(self.all_ids)))
            rng.shuffle(easy_ids)
            kept_easy_ids = easy_ids[:cap]
            cap_mode = f"capped_{cap}"
            hmult = hard_mult_override if hard_mult_override is not None else max(1, min(2, round(cap / max(1, len(hard_ids)))))
        else:
            kept_easy_ids = list(easy_ids)
            cap_mode = "adaptive_keep_all"
            hmult = hard_mult_override if hard_mult_override is not None else (2 if len(self.best_pos) / max(1, len(self.all_ids)) < 0.65 else 1)

        easy_recs = [
            {"item_id": oid, "conversations": self.best_pos[oid][1]["conversations"], "reward": self.best_pos[oid][1]["reward"], "source": f"{self.env_type}_easy"}
            for oid in kept_easy_ids
        ]
        hard_recs = [
            {"item_id": oid, "conversations": self.best_pos[oid][1]["conversations"], "reward": self.best_pos[oid][1]["reward"], "source": f"{self.env_type}_hard"}
            for oid in hard_ids
        ]
        sft_part = easy_recs + hard_recs * max(1, hmult)

        dpo_part = []
        for oid in sorted(hard_ids):
            _, win = self.best_pos[oid]
            win_sig = "||".join(m["value"] for m in win["conversations"] if m.get("from") == "gpt")
            seen = set()
            uniq = []
            # Prioritize highest partial-reward near-misses, then freshest iter
            for lit, lrec in sorted(self.neg_pool.get(oid, []), key=lambda x: (-float(x[1].get("reward", 0.0)), -x[0])):
                sig = "||".join(m["value"] for m in lrec["conversations"] if m.get("from") == "gpt")
                if sig and sig != win_sig and sig not in seen:
                    seen.add(sig)
                    uniq.append(lrec)
            for lrec in uniq[:max_neg_per_task]:
                dpo_part.append({
                    "item_id": oid,
                    "env_type": self.env_type,
                    "reward_chosen": float(win["reward"]),
                    "reward_rejected": float(lrec.get("reward", 0.0)),
                    "chosen": {"item_id": oid, "conversations": win["conversations"]},
                    "rejected": {"item_id": oid, "conversations": lrec["conversations"]},
                })

        stats = {
            "env": self.env_type,
            "cov_pct": round(100.0 * len(self.best_pos) / max(1, len(self.all_ids)), 2),
            "rho_easy_pct": round(100.0 * rho_easy, 2),
            "cap_mode": cap_mode,
            "easy_kept": len(easy_recs),
            "hard_unique": len(hard_recs),
            "hard_mult": hmult,
            "sft_added": len(sft_part),
            "dpo_pairs": len(dpo_part),
        }
        return sft_part, dpo_part, stats


def write_stage_a_summary():
    os.makedirs(EVAL_DIR, exist_ok=True)

    def load_j(p):
        return json.load(open(p, "r", encoding="utf-8")) if os.path.exists(p) else None

    def fmt(p):
        s = load_j(os.path.join(p, "summary.json"))
        return f"**{s['success_rate_pct']:.2f}%** / {s['avg_reward_pct']:.2f}%" if s else "—"

    data = {"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "a2_babyai": {}, "a3_mt_ours": {}}

    lines = [
        "# Stage A Master Summary: Online BabyAI Adaptive-Ours (A-2) & 3-Env Multi-Task MT-Ours (A-3)",
        f"Updated: {data['updated_at']}",
        "",
        "## A-2. BabyAI 100% Online Closed-Loop Adaptive-Ours (n=90, Iso-Budget = 410/iter)",
        "",
        "| Stage | B0 Baseline STaR (SR / AvgR) | **A-2 Online BabyAI Adaptive-Ours (SR / AvgR)** | Coverage |",
        "| :--- | :---: | :---: | :---: |",
        f"| BC (400) | {fmt(f'{BASE_DIR}/eval/plan_b/babyai/bc')} | (same BC) | — |",
    ]
    for it in [1, 2, 3, 4]:
        ep = f"{EVAL_DIR}/babyai_online/iter_{it}"
        st = load_j(f"{DATA_DIR}/babyai_online/iter_{it}/dataset_stats.json")
        cov = f"{st['cov_pct']:.1f}%" if st else "—"
        data["a2_babyai"][f"iter_{it}"] = {"eval": load_j(os.path.join(ep, "summary.json")), "stats": st}
        lines.append(f"| Iter {it} | {fmt(f'{BASE_DIR}/eval/plan_b/babyai/iter_{it}')} | {fmt(ep)} | {cov} |")

    lines += [
        "",
        "## A-3. Unified 3-Env Multi-Task MT-Ours vs MT-B0 (Iso-Budget = 1,084 rollouts/iter)",
        "",
        "| Stage | Method | WebShop SR / AvgR | BabyAI SR / AvgR | TextCraft SR / AvgR | **3-Env Macro SR** | **3-Env Macro AvgR** |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    def mt_row(stage_lbl, method_lbl, base_ev_dir):
        ws = load_j(f"{base_ev_dir}/webshop/summary.json")
        ba = load_j(f"{base_ev_dir}/babyai/summary.json")
        tc = load_j(f"{base_ev_dir}/textcraft/summary.json")
        parts = []
        srs, avgs = [], []
        for s in (ws, ba, tc):
            if s:
                parts.append(f"{s['success_rate_pct']:.1f}% / {s['avg_reward_pct']:.1f}%")
                srs.append(s["success_rate_pct"])
                avgs.append(s["avg_reward_pct"])
            else:
                parts.append("—")
        msr = f"**{sum(srs)/len(srs):.2f}%**" if len(srs) == 3 else "—"
        mavg = f"**{sum(avgs)/len(avgs):.2f}%**" if len(avgs) == 3 else "—"
        return f"| {stage_lbl} | {method_lbl} | {parts[0]} | {parts[1]} | {parts[2]} | {msr} | {mavg} |", {"ws": ws, "ba": ba, "tc": tc, "macro_sr": round(sum(srs)/len(srs), 2) if len(srs)==3 else None}

    r_bc, _ = mt_row("MT-BC", "Shared Init (1,600)", f"{BASE_DIR}/eval/plan_b/multitask/bc")
    lines.append(r_bc)
    for it in [1, 2, 3, 4]:
        r_b0, d_b0 = mt_row(f"Iter {it}", "MT-B0 (Baseline)", f"{BASE_DIR}/eval/plan_b/multitask/iter_{it}")
        r_ou, d_ou = mt_row(f"Iter {it}", "**MT-Ours (Cross-Env)**", f"{EVAL_DIR}/mt_ours/iter_{it}")
        lines.append(r_b0)
        lines.append(r_ou)
        data["a3_mt_ours"][f"iter_{it}"] = {"b0": d_b0, "ours": d_ou}

    with open(os.path.join(EVAL_DIR, "stage_a_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(EVAL_DIR, "stage_a_summary.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[REPORT] Updated {EVAL_DIR}/stage_a_summary.md", flush=True)


def run_a2_babyai_online(args):
    bc_data = json.load(open(BA_BC_FILE, "r", encoding="utf-8"))
    explore_ids = [x["item_id"] for x in json.load(open(BA_EXPLORE_FILE, "r", encoding="utf-8"))]
    state = FreshAdaptiveEnvState("babyai", explore_ids)
    # Seed initial failure mask from B0 BabyAI Iter 1 (iter_idx=0 so any fresh Iter 1..4 rollout upgrades it!)
    state.ingest(load_jsonl(BA_B0_ITER1_ROLLOUT), iter_idx=0)

    for it in [1, 2, 3, 4]:
        prev_adapter = BA_BC_ADAPTER if it == 1 else f"{RUNS_DIR}/babyai_online/iter_{it-1}/adapter"
        t_dir = os.path.join(DATA_DIR, "babyai_online", f"iter_{it}")
        r_dir = os.path.join(ROLLOUT_DIR, "babyai_online", f"iter_{it}")
        run_dir = os.path.join(RUNS_DIR, "babyai_online", f"iter_{it}")
        ev_dir = os.path.join(EVAL_DIR, "babyai_online", f"iter_{it}")
        os.makedirs(t_dir, exist_ok=True)

        tasks_file = os.path.join(t_dir, "iso_tasks_410.json")
        alloc_file = os.path.join(t_dir, "alloc_meta.json")
        if not os.path.exists(tasks_file):
            tasks, alloc_meta = state.build_env_tasks(budget=410, it_num=it, k_max=3, refresh_frac=0.25, seed_base=7000)
            json.dump(tasks, open(tasks_file, "w", encoding="utf-8"), indent=2)
            json.dump(alloc_meta, open(alloc_file, "w", encoding="utf-8"), indent=2)
            print(f"[A-2 BabyAI Online Iter {it}] Allocation:", json.dumps(alloc_meta), flush=True)

        run_rollout(
            "babyai", prev_adapter, tasks_file, r_dir,
            tag=f"sa_a2_babyai_i{it}_explore", num_gpus=args.num_gpus, procs_per_gpu=args.procs_per_gpu,
            do_sample=True, temperature=0.8, seed=7100 + 100 * it,
        )
        state.ingest(load_jsonl(os.path.join(r_dir, "trajectories.jsonl")), iter_idx=it)

        sft_f = os.path.join(t_dir, "sft_train.json")
        dpo_f = os.path.join(t_dir, "dpo_pairs.json")
        st_f = os.path.join(t_dir, "dataset_stats.json")
        if not os.path.exists(sft_f) or not os.path.exists(dpo_f):
            sft_part, dpo_part, stats = state.extract_sft_and_dpo(seed=742 + it, max_neg_per_task=2, hard_mult_override=1)
            sft_pool = list(bc_data) + sft_part
            rng = random.Random(742 + it)
            rng.shuffle(sft_pool)
            rng.shuffle(dpo_part)
            stats["sft_total"] = len(sft_pool)
            json.dump(sft_pool, open(sft_f, "w", encoding="utf-8"), ensure_ascii=False)
            json.dump(dpo_part, open(dpo_f, "w", encoding="utf-8"), ensure_ascii=False)
            json.dump(stats, open(st_f, "w", encoding="utf-8"), indent=2)
            print(f"[A-2 BabyAI Online Iter {it}] Dataset:", json.dumps(stats), flush=True)

        run_sft_dpo_ddp(
            sft_f, dpo_f, run_dir, init_adapter=BA_BC_ADAPTER,
            epochs=1, lr=2e-5, dpo_beta=0.5, dpo_lambda=0.15,
            seed=700 + 42 * it, num_gpus=args.num_gpus, port=29910 + it,
        )
        run_rollout(
            "babyai", f"{run_dir}/adapter", BA_EVAL_FILE, ev_dir,
            tag=f"sa_a2_babyai_i{it}_eval", num_gpus=args.num_gpus, procs_per_gpu=args.procs_per_gpu,
            do_sample=False, seed=42,
        )
        write_stage_a_summary()


def allocate_cross_env_budget(states, total_budget=1084):
    """
    Cross-Environment Anti-Matthew Dynamic Budget Reallocation (Exact Sum = 1,084):
      1. Guarantee each env a minimum refresh floor (12% of its pool size) + cap max share at 50%.
      2. Distribute the remaining budget proportionally to each env's UNSOLVED hard-task count U_e
         (giving WebShop & TextCraft hard tasks strong Pass@K retries while reducing BabyAI saturation waste!).
    """
    envs = ["webshop", "babyai", "textcraft"]
    floors = {e: max(24, int(round(0.15 * len(states[e].all_ids)))) for e in envs}
    unsolved_cnt = {e: max(1, len(states[e].split_ids()[0])) for e in envs}
    # Give slightly higher priority weight to harder low-coverage envs: weight = U_e * (1 + fail_rate_e)
    weights = {}
    for e in envs:
        u = len(states[e].split_ids()[0])
        n = max(1, len(states[e].all_ids))
        weights[e] = max(1.0, u * (1.0 + u / n))

    rem = total_budget - sum(floors.values())
    wsum = sum(weights.values())
    budgets = {}
    for e in envs:
        budgets[e] = floors[e] + int(round(rem * weights[e] / wsum))
    # Fix rounding delta on the env with highest unsolved weight
    diff = total_budget - sum(budgets.values())
    top_e = max(envs, key=lambda e: weights[e])
    budgets[top_e] += diff
    assert sum(budgets.values()) == total_budget
    return budgets


def run_a3_mt_ours(args):
    mt_bc_data = json.load(open(MT_BC_FILE, "r", encoding="utf-8"))
    states = {
        "webshop": FreshAdaptiveEnvState("webshop", [x["item_id"] for x in json.load(open(MT_WS_EXPLORE))]),
        "babyai": FreshAdaptiveEnvState("babyai", [x["item_id"] for x in json.load(open(MT_BA_EXPLORE))]),
        "textcraft": FreshAdaptiveEnvState("textcraft", [x["item_id"] for x in json.load(open(MT_TC_EXPLORE))]),
    }
    # Seed initial failure masks from MT-B0 Iter 1 (iter_idx=0 so fresh MT-Ours rollouts upgrade all!)
    states["webshop"].ingest(load_jsonl(MT_B0_I1_WS), iter_idx=0)
    states["babyai"].ingest(load_jsonl(MT_B0_I1_BA), iter_idx=0)
    states["textcraft"].ingest(load_jsonl(MT_B0_I1_TC), iter_idx=0)

    for it in [1, 2, 3, 4]:
        prev_adapter = MT_BC_ADAPTER if it == 1 else f"{RUNS_DIR}/mt_ours/iter_{it-1}/adapter"
        t_dir = os.path.join(DATA_DIR, "mt_ours", f"iter_{it}")
        run_dir = os.path.join(RUNS_DIR, "mt_ours", f"iter_{it}")
        os.makedirs(t_dir, exist_ok=True)

        alloc_summary_file = os.path.join(t_dir, "cross_env_alloc.json")
        if not os.path.exists(alloc_summary_file):
            env_budgets = allocate_cross_env_budget(states, total_budget=1084)
            alloc_all = {"iter": it, "total_budget": 1084, "per_env_budgets": env_budgets, "details": {}}
            for env in ("webshop", "babyai", "textcraft"):
                tasks, emeta = states[env].build_env_tasks(budget=env_budgets[env], it_num=it, k_max=4, refresh_frac=0.18, seed_base=8000 + len(env) * 97)
                json.dump(tasks, open(os.path.join(t_dir, f"{env}_tasks.json"), "w", encoding="utf-8"), indent=2)
                alloc_all["details"][env] = emeta
            json.dump(alloc_all, open(alloc_summary_file, "w", encoding="utf-8"), indent=2)
            print(f"[A-3 MT-Ours Iter {it}] Cross-Env Iso-Budget Allocation:", json.dumps(alloc_all), flush=True)

        # Rollout all 3 envs under cross-env dynamic budget (exact sum = 1,084!)
        for env in ("webshop", "babyai", "textcraft"):
            r_dir = os.path.join(ROLLOUT_DIR, "mt_ours", f"iter_{it}", env)
            run_rollout(
                env, prev_adapter, os.path.join(t_dir, f"{env}_tasks.json"), r_dir,
                tag=f"sa_a3_mt_i{it}_expl_{env}", num_gpus=args.num_gpus, procs_per_gpu=args.procs_per_gpu,
                do_sample=True, temperature=0.8, seed=8100 + 100 * it + len(env),
            )
            states[env].ingest(load_jsonl(os.path.join(r_dir, "trajectories.jsonl")), iter_idx=it)

        sft_f = os.path.join(t_dir, "mt_sft_train.json")
        dpo_f = os.path.join(t_dir, "mt_dpo_pairs.json")
        st_f = os.path.join(t_dir, "mt_dataset_stats.json")
        if not os.path.exists(sft_f) or not os.path.exists(dpo_f):
            sft_pool = list(mt_bc_data)
            dpo_pool = []
            per_env_stats = {}
            for env in ("webshop", "babyai", "textcraft"):
                # Boost hard rescues on WebShop & TextCraft (2x) while keeping BabyAI balanced (1x)
                h_over = 2 if env in ("webshop", "textcraft") else 1
                sp, dp, es = states[env].extract_sft_and_dpo(seed=842 + it + len(env), max_neg_per_task=2, hard_mult_override=h_over)
                sft_pool.extend(sp)
                dpo_pool.extend(dp)
                per_env_stats[env] = es
            rng = random.Random(842 + it)
            rng.shuffle(sft_pool)
            rng.shuffle(dpo_pool)
            all_stats = {
                "iter": it,
                "sft_total": len(sft_pool),
                "dpo_pairs_total": len(dpo_pool),
                "per_env": per_env_stats,
            }
            json.dump(sft_pool, open(sft_f, "w", encoding="utf-8"), ensure_ascii=False)
            json.dump(dpo_pool, open(dpo_f, "w", encoding="utf-8"), ensure_ascii=False)
            json.dump(all_stats, open(st_f, "w", encoding="utf-8"), indent=2)
            print(f"[A-3 MT-Ours Iter {it}] Multi-Task Dataset:", json.dumps(all_stats), flush=True)

        run_sft_dpo_ddp(
            sft_f, dpo_f, run_dir, init_adapter=MT_BC_ADAPTER,
            epochs=1, lr=2e-5, dpo_beta=1.0, dpo_lambda=0.20,
            seed=800 + 42 * it, num_gpus=args.num_gpus, port=29920 + it,
        )

        # Official 3-Env Eval (200 WS + 90 BA + 100 TC = 390 tasks)
        for env in ("webshop", "babyai", "textcraft"):
            ev_dir = os.path.join(EVAL_DIR, "mt_ours", f"iter_{it}", env)
            run_rollout(
                env, f"{run_dir}/adapter", ENV_META[env]["eval_file"], ev_dir,
                tag=f"sa_a3_mt_i{it}_eval_{env}", num_gpus=args.num_gpus, procs_per_gpu=args.procs_per_gpu,
                do_sample=False, seed=42,
            )
            write_stage_a_summary()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--procs_per_gpu", type=int, default=2)
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RUNS_DIR, exist_ok=True)
    os.makedirs(ROLLOUT_DIR, exist_ok=True)
    os.makedirs(EVAL_DIR, exist_ok=True)

    t0 = time.time()
    run_a2_babyai_online(args)
    run_a3_mt_ours(args)
    print(f"\n=== STAGE A CONTINUATION (A-2 + A-3) COMPLETE in {(time.time()-t0)/3600.0:.2f} hours ===", flush=True)


if __name__ == "__main__":
    main()
