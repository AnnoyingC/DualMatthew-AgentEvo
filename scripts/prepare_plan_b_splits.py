#!/usr/bin/env python3
"""
Prepare zero-leakage train/explore/eval splits for Plan B:
  - BabyAI (810 train -> 400 BC + 410 unseen explore; 90 official eval)
  - TextCraft (374 train -> 200 BC + 174 unseen explore; 100 official eval)
  - Multi-Task 3-Env Joint (WebShop + BabyAI + TextCraft):
      * MT-BC: 1,000 WebShop + 400 BabyAI + 200 TextCraft = 1,600 expert trajs
      * MT-Explore: 500 WebShop + 410 BabyAI + 174 TextCraft = 1,084 unseen tasks
      * MT-Eval: 200 WebShop + 90 BabyAI + 100 TextCraft = 390 official eval tasks
"""
import json
import os
import random

ROOT = "/data/AC2/AgentGym"
TRAJ_DIR = os.path.join(ROOT, "datasets", "AgentTraj-L")
EVAL_DIR = os.path.join(ROOT, "datasets", "AgentEval")
WS_DIR = os.path.join(ROOT, "data_manifests", "webshop_b")
OUT_DIR = os.path.join(ROOT, "data_manifests", "plan_b")
os.makedirs(OUT_DIR, exist_ok=True)


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def make_env_split(env_name, train_file, eval_file, n_bc, seed=42):
    with open(train_file, "r", encoding="utf-8") as f:
        train_all = json.load(f)
    with open(eval_file, "r", encoding="utf-8") as f:
        eval_all = json.load(f)

    eval_ids = {x["item_id"] for x in eval_all}
    # Filter out any accidental overlap with official eval first
    clean_train = [x for x in train_all if x["item_id"] not in eval_ids]
    overlap_removed = len(train_all) - len(clean_train)

    rng = random.Random(seed)
    idx_order = list(range(len(clean_train)))
    rng.shuffle(idx_order)
    shuffled = [clean_train[i] for i in idx_order]

    bc_set = shuffled[:n_bc]
    explore_raw = shuffled[n_bc:]
    explore_tasks = [{"item_id": x["item_id"]} for x in explore_raw]
    eval_tasks = [{"item_id": x["item_id"]} for x in eval_all]

    # Strict zero-leakage assertions
    bc_ids = {x["item_id"] for x in bc_set}
    exp_ids = {x["item_id"] for x in explore_tasks}
    assert len(bc_ids & exp_ids) == 0, f"{env_name}: BC & Explore overlap!"
    assert len(bc_ids & eval_ids) == 0, f"{env_name}: BC & Eval overlap!"
    assert len(exp_ids & eval_ids) == 0, f"{env_name}: Explore & Eval overlap!"

    save_json(os.path.join(OUT_DIR, f"{env_name}_bc_{len(bc_set)}.json"), bc_set)
    save_json(os.path.join(OUT_DIR, f"{env_name}_explore_{len(explore_tasks)}.json"), explore_tasks)
    save_json(os.path.join(OUT_DIR, f"{env_name}_eval_{len(eval_tasks)}.json"), eval_tasks)
    save_json(os.path.join(OUT_DIR, f"{env_name}_smoke_3.json"), eval_tasks[:3])

    return {
        "env": env_name,
        "raw_train": len(train_all),
        "overlap_with_eval_removed": overlap_removed,
        "bc_count": len(bc_set),
        "explore_count": len(explore_tasks),
        "eval_count": len(eval_tasks),
        "bc_file": os.path.join(OUT_DIR, f"{env_name}_bc_{len(bc_set)}.json"),
        "explore_file": os.path.join(OUT_DIR, f"{env_name}_explore_{len(explore_tasks)}.json"),
        "eval_file": os.path.join(OUT_DIR, f"{env_name}_eval_{len(eval_tasks)}.json"),
    }


def main():
    babyai_info = make_env_split(
        "babyai",
        os.path.join(TRAJ_DIR, "babyai_train.json"),
        os.path.join(EVAL_DIR, "babyai_test.json"),
        n_bc=400,
        seed=42,
    )
    textcraft_info = make_env_split(
        "textcraft",
        os.path.join(TRAJ_DIR, "textcraft_train.json"),
        os.path.join(EVAL_DIR, "textcraft_test.json"),
        n_bc=200,
        seed=42,
    )

    # Multi-Task 3-Env Joint Splits (reuse exact WebShop B-tier splits for 100% fair comparison!)
    with open(os.path.join(WS_DIR, "bc_train_1000.json"), "r", encoding="utf-8") as f:
        ws_bc = json.load(f)
    with open(os.path.join(WS_DIR, "explore_pool_1000.json"), "r", encoding="utf-8") as f:
        ws_exp_1000 = json.load(f)
    with open(babyai_info["bc_file"], "r", encoding="utf-8") as f:
        ba_bc = json.load(f)
    with open(textcraft_info["bc_file"], "r", encoding="utf-8") as f:
        tc_bc = json.load(f)

    mt_bc = list(ws_bc) + list(ba_bc) + list(tc_bc)
    rng = random.Random(42)
    rng.shuffle(mt_bc)
    mt_bc_path = os.path.join(OUT_DIR, "multitask_bc_1600.json")
    save_json(mt_bc_path, mt_bc)

    # Balanced 500-task WebShop explore subset for Multi-Task iterations (zero overlap with BC/Eval)
    mt_ws_exp_path = os.path.join(OUT_DIR, "mt_webshop_explore_500.json")
    save_json(mt_ws_exp_path, ws_exp_1000[:500])

    manifest = {
        "seed": 42,
        "babyai": babyai_info,
        "textcraft": textcraft_info,
        "multitask": {
            "bc_file": mt_bc_path,
            "bc_total": len(mt_bc),
            "bc_breakdown": {"webshop": len(ws_bc), "babyai": len(ba_bc), "textcraft": len(tc_bc)},
            "explore_files": {
                "webshop": mt_ws_exp_path,
                "babyai": babyai_info["explore_file"],
                "textcraft": textcraft_info["explore_file"],
            },
            "explore_counts": {
                "webshop": 500,
                "babyai": babyai_info["explore_count"],
                "textcraft": textcraft_info["explore_count"],
            },
            "eval_files": {
                "webshop": os.path.join(WS_DIR, "eval_official_200.json"),
                "babyai": babyai_info["eval_file"],
                "textcraft": textcraft_info["eval_file"],
            },
        },
    }
    save_json(os.path.join(OUT_DIR, "plan_b_manifest.json"), manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
