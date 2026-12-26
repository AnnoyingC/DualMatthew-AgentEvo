import hashlib
import json
import os
import random

SEED = 42
TRAIN_SRC = "/data/AC2/AgentGym/datasets/AgentTraj-L/webshop_train.json"
EVAL_SRC = "/data/AC2/AgentGym/datasets/AgentEval/webshop_test.json"
OUT_DIR = "/data/AC2/AgentGym/data_manifests/webshop_b"

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(TRAIN_SRC) as f:
        train_all = json.load(f)
    with open(EVAL_SRC) as f:
        eval_all = json.load(f)

    train_ids = {x["item_id"] for x in train_all}
    eval_ids = {x["item_id"] for x in eval_all}
    assert len(train_ids) == len(train_all), "Duplicate item_id in webshop_train.json"
    assert len(eval_ids) == len(eval_all), "Duplicate item_id in webshop_test.json"
    assert len(train_ids & eval_ids) == 0, f"Overlap between train and eval: {len(train_ids & eval_ids)}"

    rng = random.Random(SEED)
    shuffled = list(train_all)
    rng.shuffle(shuffled)

    bc_1000 = shuffled[:1000]
    explore_1000 = [{"item_id": x["item_id"]} for x in shuffled[1000:2000]]
    reserve_ids = [x["item_id"] for x in shuffled[2000:]]
    smoke_3 = explore_1000[:3]

    bc_ids = {x["item_id"] for x in bc_1000}
    exp_ids = {x["item_id"] for x in explore_1000}
    assert len(bc_ids & exp_ids) == 0
    assert len(bc_ids & eval_ids) == 0
    assert len(exp_ids & eval_ids) == 0

    files = {
        "bc_train_1000.json": bc_1000,
        "explore_pool_1000.json": explore_1000,
        "smoke_3.json": smoke_3,
        "eval_official_200.json": eval_all,
    }
    manifest = {
        "scene": "webshop",
        "tier": "B (medium subsample, 1000 BC + 1000 Explore x 4 + 200 Official Eval)",
        "seed": SEED,
        "sources": {
            "AgentTraj-L_webshop_train": {"path": TRAIN_SRC, "count": len(train_all), "sha256": sha256_file(TRAIN_SRC)},
            "AgentEval_webshop_test": {"path": EVAL_SRC, "count": len(eval_all), "sha256": sha256_file(EVAL_SRC)},
        },
        "splits": {},
        "overlap_checks": {
            "bc_vs_explore": 0,
            "bc_vs_eval": 0,
            "explore_vs_eval": 0,
        },
        "reserve_unused_train_count": len(reserve_ids),
    }

    for fname, data in files.items():
        fpath = os.path.join(OUT_DIR, fname)
        with open(fpath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        manifest["splits"][fname] = {
            "path": fpath,
            "count": len(data),
            "sample_ids": [x["item_id"] for x in data[:5]],
            "sha256": sha256_file(fpath),
        }

    mpath = os.path.join(OUT_DIR, "split_manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
