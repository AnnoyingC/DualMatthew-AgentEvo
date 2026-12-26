import csv
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/data/AC2/AgentGym"
EVAL_DIR = os.path.join(ROOT, "eval", "webshop_b")
ROLLOUT_DIR = os.path.join(ROOT, "rollouts", "webshop_b")
RUNS_DIR = os.path.join(ROOT, "runs", "webshop_b")
FIG_DIR = os.path.join(EVAL_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

STAGES = [
    ("E0", "E0\n(Base 7B)", os.path.join(EVAL_DIR, "e0", "summary.json")),
    ("BC", "BC\n(1k SFT)", os.path.join(EVAL_DIR, "bc", "summary.json")),
    ("Iter1", "Iter 1\n(STaR)", os.path.join(EVAL_DIR, "iter_1", "summary.json")),
    ("Iter2", "Iter 2\n(STaR)", os.path.join(EVAL_DIR, "iter_2", "summary.json")),
    ("Iter3", "Iter 3\n(STaR)", os.path.join(EVAL_DIR, "iter_3", "summary.json")),
    ("Iter4", "Iter 4\n(STaR)", os.path.join(EVAL_DIR, "iter_4", "summary.json")),
]

def load_json(p):
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

def load_jsonl(p):
    if not os.path.exists(p):
        return []
    out = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out

def main():
    eval_rows = []
    for key, label, path in STAGES:
        d = load_json(path)
        if d:
            eval_rows.append((key, label, d))

    # 1. Write summary CSV & Markdown
    csv_path = os.path.join(EVAL_DIR, "b_tier_summary.csv")
    md_path = os.path.join(EVAL_DIR, "b_tier_summary.md")
    if eval_rows:
        fieldnames = [
            "stage", "completed", "success_count", "success_rate_pct", "avg_reward_pct",
            "avg_rounds", "invalid_action_rate_pct", "max_rounds_rate_pct", "env_error_count", "wall_min"
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for key, _, d in eval_rows:
                w.writerow({
                    "stage": key,
                    "completed": d["total_completed"],
                    "success_count": d["success_count"],
                    "success_rate_pct": d["success_rate_pct"],
                    "avg_reward_pct": d["avg_reward_pct"],
                    "avg_rounds": d["avg_rounds"],
                    "invalid_action_rate_pct": d["invalid_action_rate_pct"],
                    "max_rounds_rate_pct": d["max_rounds_rate_pct"],
                    "env_error_count": d["env_error_count"],
                    "wall_min": d["wall_min"],
                })

        lines = [
            "# AgentGym WebShop B-Tier Reproduction Summary (Llama-2-7B-Chat + LoRA on 8x Kunlun P800)",
            "",
            "| Stage | Official Eval (n) | Success Rate (%) | Avg Reward (%) | Avg Rounds | Invalid Action (%) | Max-Round Timeout (%) | Wall Time (min) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for key, _, d in eval_rows:
            lines.append(
                f"| {key} | {d['total_completed']} | **{d['success_rate_pct']:.2f}** ({d['success_count']}/{d['total_completed']}) | "
                f"**{d['avg_reward_pct']:.2f}** | {d['avg_rounds']:.2f} | {d['invalid_action_rate_pct']:.2f} | "
                f"{d['max_rounds_rate_pct']:.2f} | {d['wall_min']:.1f} |"
            )

        # Exploration table
        exp_rows = []
        for it in [1, 2, 3, 4]:
            ed = load_json(os.path.join(ROLLOUT_DIR, f"iter_{it}", "summary.json"))
            fd = load_json(os.path.join(ROLLOUT_DIR, f"iter_{it}", "filter_summary.json"))
            if ed:
                exp_rows.append((it, ed, fd))
        if exp_rows:
            lines += [
                "",
                "## Exploration & Filtering Statistics (1,000 Unseen Training Tasks / Iter, T=0.7)",
                "",
                "| Iteration | Explored | Success (r=1) | Explore Success (%) | Avg Reward (%) | Merged Train Size | Wall Time (min) |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for it, ed, fd in exp_rows:
                merged_n = fd["merged_total"] if fd else "-"
                lines.append(
                    f"| Iter {it} | {ed['total_completed']} | {ed['success_count']} | {ed['success_rate_pct']:.2f} | "
                    f"{ed['avg_reward_pct']:.2f} | {merged_n} | {ed['wall_min']:.1f} |"
                )

        # Training table
        train_stages = [
            ("BC", os.path.join(RUNS_DIR, "bc", "train_summary.json")),
            ("Iter1", os.path.join(RUNS_DIR, "iter_1", "train_summary.json")),
            ("Iter2", os.path.join(RUNS_DIR, "iter_2", "train_summary.json")),
            ("Iter3", os.path.join(RUNS_DIR, "iter_3", "train_summary.json")),
            ("Iter4", os.path.join(RUNS_DIR, "iter_4", "train_summary.json")),
        ]
        t_rows = [(k, load_json(p)) for k, p in train_stages if load_json(p)]
        if t_rows:
            lines += [
                "",
                "## 8-Card DDP LoRA SFT Training Statistics",
                "",
                "| Stage | Samples | Epochs | LR | Steps | Init Loss | Final Loss | Peak Mem (GB) | Train Time (min) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for k, td in t_rows:
                lines.append(
                    f"| {k} | {td['num_samples']} | {td['epochs']} | {td['lr']:.1e} | {td['total_steps']} | "
                    f"{td['initial_loss']:.4f} | {td['final_loss']:.4f} | {td['peak_mem_gb']:.2f} | {td['elapsed_sec']/60:.2f} |"
                )

        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    # 2. Plot Fig 1: Eval Progression (Success Rate & Avg Reward + Invalid Action Rate)
    if len(eval_rows) >= 1:
        plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
        labels = [r[1] for r in eval_rows]
        succs = [r[2]["success_rate_pct"] for r in eval_rows]
        rews = [r[2]["avg_reward_pct"] for r in eval_rows]
        invs = [r[2]["invalid_action_rate_pct"] for r in eval_rows]
        x = list(range(len(labels)))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
        w = 0.34
        b1 = ax1.bar([i - w/2 for i in x], succs, width=w, label="Success Rate (r=1.0)", color="#2563EB")
        b2 = ax1.bar([i + w/2 for i in x], rews, width=w, label="Average Reward", color="#10B981")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        ax1.set_ylim(0, max(max(rews + succs) + 15, 25))
        ax1.set_ylabel("Score (%)")
        ax1.set_title("WebShop Official AgentEval (n=200): Performance")
        ax1.legend(frameon=False)
        ax1.grid(axis="y", linestyle="--", alpha=0.35)

        ax2.plot(x, invs, marker="o", linewidth=2.2, color="#EF4444", label="Invalid Action Rate (%)")
        for i, v in enumerate(invs):
            ax2.text(i, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels)
        ax2.set_ylim(0, max(max(invs) + 12, 15))
        ax2.set_ylabel("Invalid Action Rate (%)")
        ax2.set_title("WebShop Action Format Reliability")
        ax2.legend(frameon=False)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)

        fig.suptitle("AgentGym WebShop (Llama-2-7B-Chat + LoRA, 8x Kunlun P800)", fontsize=12.5, fontweight="bold", y=1.02)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "fig1_eval_progression.png"), bbox_inches="tight")
        plt.close(fig)

    # 3. Plot Fig 2: Exploration Dynamics
    exp_rows = []
    for it in [1, 2, 3, 4]:
        ed = load_json(os.path.join(ROLLOUT_DIR, f"iter_{it}", "summary.json"))
        if ed:
            exp_rows.append((it, ed))
    if exp_rows:
        fig, ax1 = plt.subplots(figsize=(6.8, 4.2), dpi=300)
        xs = [f"Iter {it}" for it, _ in exp_rows]
        esucc = [ed["success_rate_pct"] for _, ed in exp_rows]
        erew = [ed["avg_reward_pct"] for _, ed in exp_rows]
        ecnt = [ed["success_count"] for _, ed in exp_rows]
        ax1.plot(xs, esucc, marker="o", linewidth=2.4, color="#2563EB", label="Explore Success Rate (%)")
        ax1.plot(xs, erew, marker="s", linewidth=2.4, color="#10B981", label="Explore Avg Reward (%)")
        for i, (s, c) in enumerate(zip(esucc, ecnt)):
            ax1.text(i, s + 1.5, f"{s:.1f}%\n({c} trajs)", ha="center", va="bottom", fontsize=8.5, color="#1E40AF")
        ax1.set_ylim(0, max(max(erew + esucc) + 18, 30))
        ax1.set_ylabel("Percentage (%)")
        ax1.set_title("Self-Evolution Exploration on 1,000 Unseen Tasks (T=0.7)")
        ax1.legend(frameon=False)
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "fig2_exploration_dynamics.png"), bbox_inches="tight")
        plt.close(fig)

    # 4. Plot Fig 3: Training Loss Curves
    train_curves = []
    for name, rel in [("BC (1k, 3ep)", "bc"), ("Iter 1 (1ep)", "iter_1"), ("Iter 2 (1ep)", "iter_2"), ("Iter 3 (1ep)", "iter_3"), ("Iter 4 (1ep)", "iter_4")]:
        m = load_jsonl(os.path.join(RUNS_DIR, rel, "train_metrics.jsonl"))
        if m:
            train_curves.append((name, m))
    if train_curves:
        fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=300)
        for name, m in train_curves:
            steps = [r["step"] for r in m]
            losses = [r["loss"] for r in m]
            ax.plot(steps, losses, linewidth=1.8, label=name)
        ax.set_xlabel("Optimizer Step (Global Batch Size = 16)")
        ax.set_ylabel("SFT Cross-Entropy Loss")
        ax.set_title("8x Kunlun P800 DDP LoRA SFT Training Loss")
        ax.legend(frameon=False)
        ax.grid(True, linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "fig3_training_loss.png"), bbox_inches="tight")
        plt.close(fig)

    # 5. Extract Poster Case Studies (tasks improving from E0 -> BC -> latest Iter)
    traj_maps = {}
    for key, _, path in STAGES:
        tpath = os.path.join(os.path.dirname(path), "trajectories.jsonl")
        rows = load_jsonl(tpath)
        if rows:
            traj_maps[key] = {r["item_id"]: r for r in rows}

    if len(traj_maps) >= 2 and "E0" in traj_maps:
        stage_keys = [k for k, _, _ in STAGES if k in traj_maps]
        latest = stage_keys[-1]
        candidates = []
        for iid, r_last in traj_maps[latest].items():
            r_e0 = traj_maps["E0"].get(iid)
            r_bc = traj_maps.get("BC", {}).get(iid)
            if not r_e0:
                continue
            # Prioritize tasks where latest succeeded (1.0), E0 failed (0.0), and ideally BC was partial/fail (<1.0)
            score = (
                (10 if r_last["success"] == 1 and r_e0["success"] == 0 else 0)
                + (5 if (r_bc and r_bc["reward"] < 0.99 and r_last["success"] == 1) else 0)
                + (r_last["reward"] - r_e0["reward"])
                - 0.1 * r_last["rounds"]
            )
            candidates.append((score, iid))
        candidates.sort(reverse=True)
        top_ids = [iid for _, iid in candidates[:5]]

        case_lines = [
            f"# WebShop Poster Case Studies (Auto-Extracted across {' -> '.join(stage_keys)})",
            "",
        ]
        for rank_i, iid in enumerate(top_ids, 1):
            case_lines.append(f"## Case {rank_i}: `{iid}`")
            # Extract user instruction from first env observation
            first_obs = traj_maps[latest][iid]["conversations"][2]["value"]
            case_lines.append(f"- **Initial Prompt**: `{first_obs[:350]}`")
            for sk in stage_keys:
                rec = traj_maps[sk].get(iid)
                if not rec:
                    continue
                case_lines.append(f"\n### {sk}: reward={rec['reward']:.3f}, success={rec['success']}, rounds={rec['rounds']}, invalid={rec['invalid_actions']}")
                for turn_idx, msg in enumerate(rec["conversations"][3:], 1):
                    role = "Agent" if msg["from"] == "gpt" else "Env"
                    snippet = msg["value"].replace("\n", " ")[:280]
                    case_lines.append(f"- [{role} {turn_idx}] {snippet}")
            case_lines.append("\n---\n")

        with open(os.path.join(EVAL_DIR, "poster_case_studies.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(case_lines))

    print(f"Updated Poster artifacts in {EVAL_DIR} (stages={len(eval_rows)})", flush=True)


if __name__ == "__main__":
    main()
