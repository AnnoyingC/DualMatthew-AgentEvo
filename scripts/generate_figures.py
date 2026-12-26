#!/usr/bin/env python3
"""
Generate publication-grade PNG figures for DualMatthew-AgentEvo README & paper documentation.
100% real verified official AgentEval metrics (0 env errors across all Ours tracks).
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Clean academic styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.35,
    "figure.facecolor": "white",
    "axes.facecolor": "#FCFDFE",
})

PURPLE = "#5B4296"
PURPLE_LIGHT = "#EDE9F7"
SAGE = "#2A7B57"
OCHRE = "#C6861E"
TERRA = "#C04838"
SLATE = "#475569"
GRAY = "#94A3B8"


def fig1_dual_matthew():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=240)
    iters = ["BC", "Iter 1", "Iter 2", "Iter 3", "Iter 4"]
    x = np.arange(len(iters))

    # Left: Intra-Task Inverted-U Collapse
    ba = [64.44, 81.11, 80.00, 87.78, 81.11]
    ws = [52.50, 56.50, 59.00, 59.00, 56.00]
    tc = [31.00, 36.00, 38.00, 34.00, 37.00]

    ax1.plot(x, ba, "-o", color=SAGE, lw=2.5, ms=6.5, label="BabyAI (n=90)")
    ax1.plot(x, ws, "-s", color=PURPLE, lw=2.5, ms=6.5, label="WebShop (n=200)")
    ax1.plot(x, tc, "-^", color=OCHRE, lw=2.5, ms=6.5, label="TextCraft (n=100)")

    # Highlight drops
    ax1.annotate("−6.7 pp ↓", xy=(4, 81.11), xytext=(3.42, 72.5),
                 color=TERRA, fontweight="bold", fontsize=9.5,
                 arrowprops=dict(arrowstyle="->", color=TERRA, lw=1.4))
    ax1.annotate("−3.0 pp ↓", xy=(4, 56.00), xytext=(3.42, 48.0),
                 color=TERRA, fontweight="bold", fontsize=9.5,
                 arrowprops=dict(arrowstyle="->", color=TERRA, lw=1.4))
    ax1.annotate("−4.0 pp ↓", xy=(3, 34.00), xytext=(2.55, 25.5),
                 color=TERRA, fontweight="bold", fontsize=9.5,
                 arrowprops=dict(arrowstyle="->", color=TERRA, lw=1.4))

    ax1.set_xticks(x)
    ax1.set_xticklabels(iters, fontweight="bold")
    ax1.set_ylim(20, 98)
    ax1.set_ylabel("Official AgentEval SR (%)")
    ax1.set_title("(a) Intra-Task Inverted-U Collapse (Single-Task B0)")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=9)

    # Right: Inter-Task Starvation in MT-B0
    envs = ["BabyAI\n(n=90)", "WebShop\n(n=200)", "TextCraft\n(n=100)"]
    mt_bc = [75.6, 53.0, 49.0]
    mt_i3 = [88.9, 53.0, 48.0]
    mt_i4 = [85.6, 53.5, 47.0]
    xb = np.arange(len(envs))
    w = 0.25

    b1 = ax2.bar(xb - w, mt_bc, w, label="MT-BC (Shared Init)", color=GRAY, edgecolor="white")
    b2 = ax2.bar(xb, mt_i3, w, label="MT-B0 Iter 3 ★", color=PURPLE, edgecolor="white")
    b3 = ax2.bar(xb + w, mt_i4, w, label="MT-B0 Iter 4 ↓", color=TERRA, edgecolor="white")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E293B")

    badges = [("+13.3 pp ↑", SAGE, 96.5), ("0.0 pp stall", TERRA, 62.5), ("−2.0 pp ↓", TERRA, 58.5)]
    for i, (txt, col, yy) in enumerate(badges):
        ax2.text(i, yy, txt, ha="center", va="center", fontsize=9, fontweight="bold", color=col,
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, lw=1.1))

    ax2.set_xticks(xb)
    ax2.set_xticklabels(envs, fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Official AgentEval SR (%)")
    ax2.set_title("(b) Inter-Task Starvation in Unified Multi-Task (MT-B0)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8)

    fig.suptitle("Diagnosis: The Dual Matthew Effect in Agent Self-Evolution (8× Kunlunxin P800)",
                 fontsize=13.2, fontweight="bold", y=1.01, color="#1E293B")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig1_dual_matthew_diagnosis.png"), bbox_inches="tight")
    plt.close(fig)


def fig2_single_task_grandslam():
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3), dpi=240)
    iters = ["BC", "I1", "I2", "I3", "I4"]
    x = np.arange(len(iters))

    # 1. WebShop
    ax = axes[0]
    b0 = [52.5, 56.5, 59.0, 59.0, 56.0]
    a2 = [52.5, 60.5, 59.0, 59.5, 59.0]
    ours = [52.5, 60.0, 60.0, 60.0, 61.0]
    ax.plot(x, b0, "--o", color=SLATE, lw=2.0, ms=5.5, label="B0 (AgentSTaR)")
    ax.plot(x, a2, ":^", color=SAGE, lw=2.0, ms=5.5, label="A2 (Pass@K+Cap, no DPO)")
    ax.plot(x, ours, "-s", color=PURPLE, lw=2.8, ms=6.8, label="Ours-v2 (Adaptive + 1-Ep DPO)")
    ax.fill_between(x, b0, ours, where=np.array(ours) >= np.array(b0), color=PURPLE_LIGHT, alpha=0.6)
    ax.annotate("61.0% ★\n(+5.0 pp)", xy=(4, 61.0), xytext=(2.85, 62.1),
                color=PURPLE, fontweight="bold", fontsize=9, ha="center")
    ax.annotate("56.0% ↓", xy=(4, 56.0), xytext=(3.65, 53.6), color=TERRA, fontweight="bold", fontsize=8.8)
    ax.set_title("WebShop (n=200 · ρ=80% → Cap 300)")
    ax.set_xticks(x); ax.set_xticklabels(iters, fontweight="bold")
    ax.set_ylim(50, 65.5); ax.set_ylabel("Official AgentEval SR (%)")
    ax.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white")

    # 2. TextCraft
    ax = axes[1]
    b0 = [31.0, 36.0, 38.0, 34.0, 37.0]
    ours = [31.0, 40.0, 38.0, 44.0, 45.0]
    ax.plot(x, b0, "--o", color=SLATE, lw=2.0, ms=5.5, label="B0 (AgentSTaR)")
    ax.plot(x, ours, "-s", color=PURPLE, lw=2.8, ms=6.8, label="Ours (Adaptive Keep-All + DPO)")
    ax.fill_between(x, b0, ours, where=np.array(ours) >= np.array(b0), color="#FEF3C7", alpha=0.65)
    ax.annotate("45.0% ★\n(+8.0 pp vs B0)", xy=(4, 45.0), xytext=(2.65, 45.8),
                color=PURPLE, fontweight="bold", fontsize=9, ha="center")
    ax.annotate("34.0% ↓", xy=(3, 34.0), xytext=(2.95, 31.2), color=TERRA, fontweight="bold", fontsize=8.8, ha="center")
    ax.set_title("TextCraft (n=100 · ρ=29% → Keep All)")
    ax.set_xticks(x); ax.set_xticklabels(iters, fontweight="bold")
    ax.set_ylim(28, 50.5)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white")

    # 3. BabyAI
    ax = axes[2]
    b0 = [64.44, 81.11, 80.00, 87.78, 81.11]
    fcap = [64.44, 76.67, 78.89, 80.00, 81.11]
    ours = [64.44, 80.00, 80.00, 84.44, 82.22]
    ax.plot(x, b0, "--o", color=SLATE, lw=2.0, ms=5.5, label="B0 (AgentSTaR)")
    ax.plot(x, fcap, ":^", color=OCHRE, lw=2.0, ms=5.5, label="Fixed-Cap 120 (Ablation)")
    ax.plot(x, ours, "-s", color=PURPLE, lw=2.8, ms=6.8, label="Ours (Online Adaptive + DPO)")
    ax.annotate("82.2% (+1.1 pp)\n3× smaller drop", xy=(4, 82.22), xytext=(2.55, 89.2),
                color=PURPLE, fontweight="bold", fontsize=8.8, ha="center",
                arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.2))
    ax.annotate("81.1% ↓", xy=(4, 81.11), xytext=(3.65, 74.5), color=TERRA, fontweight="bold", fontsize=8.6)
    ax.set_title("BabyAI (n=90 · ρ=60% → Keep All + Fresh)")
    ax.set_xticks(x); ax.set_xticklabels(iters, fontweight="bold")
    ax.set_ylim(60, 95.5)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white")

    fig.suptitle("Single-Task 100% Online Iso-Budget Results: 3/3 Wins at Iter 4 (241 vs 222 / 390 Tasks = +19)",
                 fontsize=13, fontweight="bold", y=1.02, color="#1E293B")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_single_task_4round.png"), bbox_inches="tight")
    plt.close(fig)


def fig3_multitask_mt_ours():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5), dpi=240, gridspec_kw={"width_ratios": [1.22, 1]})
    iters = ["MT-BC", "Iter 1", "Iter 2", "Iter 3", "Iter 4"]
    x = np.arange(len(iters))

    b0_mac = [59.19, 59.46, 62.19, 63.30, 62.02]
    ours_mac = [59.19, 63.02, 64.46, 63.31, 63.09]
    b0_cnt = [223, 223, 231, 234, 231]
    ours_cnt = [223, 235, 240, 239, 238]

    ax1.plot(x, b0_mac, "--o", color=SLATE, lw=2.2, ms=6.2, label="MT-B0 (Baseline, Mean 61.74%)")
    ax1.plot(x, ours_mac, "-s", color=PURPLE, lw=3.0, ms=7.2, label="MT-Ours (Cross-Env, Mean 63.47% ★)")
    ax1.fill_between(x, b0_mac, ours_mac, color=PURPLE_LIGHT, alpha=0.72)

    for i in range(1, 5):
        delta = ours_cnt[i] - b0_cnt[i]
        ax1.annotate(f"{ours_mac[i]:.2f}%\n({ours_cnt[i]}/390, +{delta})",
                     xy=(i, ours_mac[i]), xytext=(i, ours_mac[i] + (0.65 if i != 2 else 0.60)),
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                     color=SAGE if i == 4 else PURPLE)
        ax1.annotate(f"{b0_mac[i]:.2f}% ({b0_cnt[i]})",
                     xy=(i, b0_mac[i]), xytext=(i, b0_mac[i] - 0.85),
                     ha="center", va="top", fontsize=8.2, fontweight="bold",
                     color=TERRA if i == 4 else SLATE)

    ax1.axhline(63.47, color=PURPLE, ls=":", lw=1.2, alpha=0.6)
    ax1.text(0.05, 67.25, "4/4 Rounds Won · 4-Iter Mean (63.47%) > MT-B0 Peak (63.30%)\nAverage +8.25 More Solved Tasks / Iteration (238.0 vs 229.8 / 390)",
             fontsize=8.6, fontweight="bold", color=PURPLE,
             bbox=dict(boxstyle="round,pad=0.35", fc=PURPLE_LIGHT, ec=PURPLE, lw=1.0))

    ax1.set_xticks(x); ax1.set_xticklabels(iters, fontweight="bold")
    ax1.set_ylim(57.2, 68.8)
    ax1.set_ylabel("3-Env Macro SR (%)")
    ax1.set_title("(a) Unified 3-Env Multi-Task (Iso-Budget 1,084/iter)")
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white")

    # Right: Breaking WebShop Freeze + Coverage Surge
    y_pos = np.arange(3)
    envs = ["WebShop\n(500 pool)", "BabyAI\n(410 pool)", "TextCraft\n(174 pool)"]
    cov_init = [82.0, 68.3, 47.1]
    cov_end = [93.2, 95.6, 78.7]

    ax2.barh(y_pos + 0.16, cov_init, height=0.30, color=GRAY, label="MT-Ours Iter 1 Start Coverage")
    ax2.barh(y_pos - 0.16, cov_end, height=0.30, color=[PURPLE, SAGE, OCHRE], label="MT-Ours Iter 4 Coverage")
    for i, (c0, c1) in enumerate(zip(cov_init, cov_end)):
        ax2.text(c0 + 1.2, i + 0.16, f"{c0:.1f}%", va="center", fontsize=8.6, color=SLATE, fontweight="bold")
        ax2.text(c1 + 1.2, i - 0.16, f"{c1:.1f}% (+{c1-c0:.1f} pp)", va="center", fontsize=8.8,
                 color=[PURPLE, SAGE, "#8C5E12"][i], fontweight="bold")

    ax2.text(64, 2.66, "Multi-Task WebShop Eval SR (n=200):\nMT-B0 frozen 53.0–53.5% (107)  →  MT-Ours 57.5% (115, +8 tasks!)",
             ha="center", va="center", fontsize=8.4, fontweight="bold", color=PURPLE,
             bbox=dict(boxstyle="round,pad=0.35", fc="#FBF7EF", ec=OCHRE, lw=1.1))

    ax2.set_yticks(y_pos); ax2.set_yticklabels(envs, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 132)
    ax2.set_ylim(3.05, -0.55)
    ax2.set_xlabel("Explore Pool Cumulative Coverage (%)")
    ax2.set_title("(b) Cross-Env Coverage Surge & WebShop Unfreeze")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.4, frameon=False)

    fig.suptitle("Unified 3-Env Multi-Task Victory: Curing Inter-Task Starvation with Exact Iso-Budget",
                 fontsize=13, fontweight="bold", y=1.01, color="#1E293B")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig3_multitask_mt_ours.png"), bbox_inches="tight")
    plt.close(fig)


def fig4_ablation_dpo_calibration():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.2), dpi=240)

    # Left: WebShop Iter 1 Outcome Split (100% audited from Phase 0 official eval, n=200)
    labels = ["B0 Iter 1\n(56.5%)", "Ours-v1\n9× Over-DPO\n(54.5%)", "Ours-v2\n1-Ep DPO\n(60.0%)", "A2\nNo DPO\n(60.5%)"]
    exact = np.array([113, 109, 120, 121])
    partial = np.array([77, 60, 70, 69])
    zero = np.array([10, 31, 10, 10])
    y = np.arange(len(labels))

    ax1.barh(y, exact, color=SAGE, label="Exact Success (r=1.0)")
    ax1.barh(y, partial, left=exact, color="#E9B85B", label="Partial Blind-Buy (0<r<1)")
    ax1.barh(y, zero, left=exact + partial, color=TERRA, label="Zero-Reward Fail (r=0)")

    for i in range(len(labels)):
        ax1.text(exact[i] / 2, i, f"{exact[i]}", ha="center", va="center", color="white", fontweight="bold", fontsize=9.2)
        ax1.text(exact[i] + partial[i] / 2, i, f"{partial[i]}", ha="center", va="center", color="#4A2E05", fontweight="bold", fontsize=9.2)
        ax1.text(exact[i] + partial[i] + zero[i] / 2, i, f"{zero[i]}", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)

    ax1.annotate("53 backtracks,\nzero-fails 3×!", xy=(184, 1), xytext=(142, 0.55),
                 fontsize=8.2, fontweight="bold", color=TERRA, ha="center",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FCECE8", ec=TERRA, lw=0.9),
                 arrowprops=dict(arrowstyle="->", color=TERRA, lw=1.1))
    ax1.set_yticks(y); ax1.set_yticklabels(labels, fontsize=8.8, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 206)
    ax1.set_xlabel("WebShop Official AgentEval Outcomes (n = 200 Tasks)")
    ax1.set_title("(a) 1-Epoch DPO Calibration Eliminates Over-Cycling")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=3, fontsize=8.3, frameon=False)

    # Right: Invalid Action Suppression at Iter 4 across ALL 4 tracks (100% verified JSON)
    cats = ["BabyAI ST\n(Iter 4)", "TextCraft ST\n(Iter 4)", "BabyAI MT\n(Iter 4)", "TextCraft MT\n(Iter 4)"]
    before = [27.16, 77.92, 13.22, 74.83]
    after = [15.92, 66.52, 6.36, 62.63]
    xc = np.arange(len(cats))
    w = 0.34
    ax2.bar(xc - w / 2, before, w, color="#D97766", label="Baseline AgentSTaR (B0 / MT-B0)")
    ax2.bar(xc + w / 2, after, w, color=PURPLE, label="Ours (Adaptive + 1-Ep Masked DPO)")

    for i, (v0, v1) in enumerate(zip(before, after)):
        ax2.text(i - w / 2, v0 + 1.4, f"{v0:.1f}%", ha="center", fontsize=8.6, fontweight="bold", color=TERRA)
        ax2.text(i + w / 2, v1 + 1.4, f"{v1:.1f}%", ha="center", fontsize=8.6, fontweight="bold", color=PURPLE)
        ax2.text(i, max(v0, v1) + 7.2, f"−{v0 - v1:.1f} pp", ha="center", fontsize=8.8, fontweight="bold", color=SAGE,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#EAF6F0", ec=SAGE, lw=0.9))

    ax2.set_xticks(xc); ax2.set_xticklabels(cats, fontsize=8.8, fontweight="bold")
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("Invalid Action Rate (%) ↓")
    ax2.set_title("(b) Negative-Feedback Action Error Suppression (Iter 4)")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=2, fontsize=8.4, frameon=False)

    fig.suptitle("Mechanistic Ablations: DPO Calibration & Action-Format Error Suppression",
                 fontsize=13, fontweight="bold", y=1.01, color="#1E293B")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig4_ablation_dpo_calibration.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_dual_matthew()
    fig2_single_task_grandslam()
    fig3_multitask_mt_ours()
    fig4_ablation_dpo_calibration()
    print("Generated 4 publication figures in:", OUT_DIR)
