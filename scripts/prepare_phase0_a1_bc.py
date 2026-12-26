#!/usr/bin/env python3
"""
Phase 0 - Stage 1 (A1): Build strictly leak-free Hard-Seeded 1k BC dataset for WebShop.
Iso-Budget = 1,000 trajectories (same size as B0 uniform bc_train_1000.json).
Excludes all explore_pool_1000 and eval_official_200 item_ids (0 overlap guaranteed).
"""
import json
import os
import random

FULL_TRAIN = "/data/AC2/AgentGym/datasets/AgentTraj-L/webshop_train.json"
EXPLORE_POOL = "/data/AC2/AgentGym/data_manifests/webshop_b/explore_pool_1000.json"
EVAL_OFFICIAL = "/data/AC2/AgentGym/data_manifests/webshop_b/eval_official_200.json"
OUT_DIR = "/data/AC2/AgentGym/data_manifests/phase0"
OUT_PATH = os.path.join(OUT_DIR, "a1_hard_bc_1000.json")
META_PATH = os.path.join(OUT_DIR, "a1_hard_bc_meta.json")


def analyze_traj(ex):
    acts = [
        m["value"] for m in ex["conversations"]
        if m.get("from") == "gpt" and m["value"].strip().lower() != "ok."
    ]
    txt = "\n".join(acts).lower()
    has_bt = ("< prev" in txt) or ("back to search" in txt)
    has_next = ("next >" in txt)
    return len(acts), has_bt, has_next


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    full = json.load(open(FULL_TRAIN, "r", encoding="utf-8"))
    expl_ids = {x["item_id"] for x in json.load(open(EXPLORE_POOL, "r", encoding="utf-8"))}
    eval_ids = {x["item_id"] for x in json.load(open(EVAL_OFFICIAL, "r", encoding="utf-8"))}

    avail = [x for x in full if x["item_id"] not in expl_ids and x["item_id"] not in eval_ids]

    tier_nav = []     # contains < Prev / Back to Search / Next >
    tier_long = []    # >= 6 actions (multi-attribute / complex selection)
    tier_std = []     # <= 5 actions

    for ex in avail:
        n_act, has_bt, has_next = analyze_traj(ex)
        if has_bt or has_next:
            tier_nav.append(ex)
        elif n_act >= 6:
            tier_long.append(ex)
        else:
            tier_std.append(ex)

    rng = random.Random(42)
    rng.shuffle(tier_nav)
    rng.shuffle(tier_long)
    rng.shuffle(tier_std)

    # Pack all navigation/backtrack + all >=6-act trajectories, fill remainder to 1,000 from std
    selected = []
    seen = set()
    for pool in (tier_nav, tier_long, tier_std):
        for ex in pool:
            if len(selected) >= 1000:
                break
            if ex["item_id"] not in seen:
                seen.add(ex["item_id"])
                selected.append(ex)

    rng.shuffle(selected)
    assert len(selected) == 1000, f"Expected 1000, got {len(selected)}"
    sel_ids = {x["item_id"] for x in selected}
    assert len(sel_ids & expl_ids) == 0, "Leakage into explore_pool!"
    assert len(sel_ids & eval_ids) == 0, "Leakage into eval_official!"

    ge6 = sum(1 for x in selected if analyze_traj(x)[0] >= 6)
    bt = sum(1 for x in selected if analyze_traj(x)[1])
    nxt = sum(1 for x in selected if analyze_traj(x)[2])
    avg_act = sum(analyze_traj(x)[0] for x in selected) / len(selected)

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(selected, f, ensure_ascii=False)

    meta = {
        "out_path": OUT_PATH,
        "count": len(selected),
        "leak_free_pool_size": len(avail),
        "overlap_explore": 0,
        "overlap_eval": 0,
        "tier_nav_available": len(tier_nav),
        "tier_long_available": len(tier_long),
        "selected_ge6_acts": ge6,
        "selected_ge6_pct": round(100.0 * ge6 / len(selected), 2),
        "selected_backtrack": bt,
        "selected_next_page": nxt,
        "avg_acts": round(avg_act, 3),
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("Prepared A1 Hard-Seeded BC:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
