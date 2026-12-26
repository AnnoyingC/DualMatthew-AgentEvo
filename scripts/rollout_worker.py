import argparse
import glob
import json
import os
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from agentenv.envs.webshop import WebshopEnvClient


def encode_history(conversations, tokenizer):
    input_ids = []
    for msg in conversations:
        val = msg["value"]
        if msg["from"] == "human":
            text = f"<s>[INST] {val} [/INST]"
            input_ids.extend(tokenizer.encode(text, add_special_tokens=False))
        else:
            text = f" {val}"
            input_ids.extend(tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id])
    return input_ids


def run_episode(model, tokenizer, client, idx, max_rounds, max_new_tokens, max_length, do_sample, temperature, top_p):
    t0 = time.time()
    client.reset(idx)
    obs = client.observe()

    conversation = [
        {"from": "human", "loss": None, "value": client.conversation_start[0]["value"]},
        {"from": "gpt", "loss": False, "value": client.conversation_start[1]["value"]},
        {"from": "human", "loss": None, "value": obs},
    ]

    reward = 0.0
    done = False
    rounds = 0
    invalid_actions = 0
    total_gen_tokens = 0
    finish_reason = "max_rounds"

    while not done and rounds < max_rounds:
        prompt_ids = encode_history(conversation, tokenizer)
        if len(prompt_ids) >= max_length - 16:
            finish_reason = "max_length"
            break

        avail_new = min(max_new_tokens, max_length - len(prompt_ids))
        inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")

        gen_kwargs = {
            "max_new_tokens": avail_new,
            "use_cache": True,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
            "do_sample": do_sample,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        with torch.no_grad():
            out = model.generate(inp, **gen_kwargs)

        new_tokens = out[0, len(prompt_ids):].tolist()
        total_gen_tokens += len(new_tokens)

        # Strip trailing eos_token_id before decoding so WebshopEnvClient.step never triggers upstream [:-5] bug
        clean_tokens = [t for t in new_tokens if t != tokenizer.eos_token_id]
        gen_text = tokenizer.decode(clean_tokens, skip_special_tokens=True).strip()
        conversation.append({"from": "gpt", "loss": True, "value": gen_text})

        try:
            step_out = client.step(gen_text)
            state, reward, done = step_out.state, float(step_out.reward), bool(step_out.done)
            if isinstance(state, str) and state.startswith("Invalid Action."):
                invalid_actions += 1
        except Exception as e:
            state = f"Env Error: {e}"
            reward = 0.0
            done = True
            finish_reason = "env_error"

        conversation.append({"from": "human", "loss": None, "value": state})
        rounds += 1
        if done and finish_reason != "env_error":
            finish_reason = "done"

    elapsed = time.time() - t0
    return {
        "item_id": f"webshop_{idx}",
        "task_idx": idx,
        "conversations": conversation,
        "reward": reward,
        "success": 1 if reward > 0.99 else 0,
        "rounds": rounds,
        "invalid_actions": invalid_actions,
        "gen_tokens": total_gen_tokens,
        "finish_reason": finish_reason,
        "elapsed_sec": round(elapsed, 2),
    }


def load_all_done_ids(output_file):
    """Scan ALL shard_*.jsonl files in output_file's directory so concurrency changes (4->3->2->1) lose 0 tasks."""
    done_ids = set()
    shards_dir = os.path.dirname(output_file)
    candidates = sorted(glob.glob(os.path.join(shards_dir, "shard_*.jsonl"))) if shards_dir else []
    if os.path.exists(output_file) and output_file not in candidates:
        candidates.append(output_file)
    for path in candidates:
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        if "item_id" in rec:
                            done_ids.add(rec["item_id"])
                    except Exception:
                        pass
        except OSError:
            pass
    return done_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--adapter_path", type=str, default="")
    parser.add_argument("--tasks_file", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--env_server_base", type=str, required=True)
    parser.add_argument("--worker_id", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--max_round", type=int, default=10)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed + args.worker_id)
    torch.cuda.manual_seed_all(args.seed + args.worker_id)

    with open(args.tasks_file, "r", encoding="utf-8") as f:
        all_tasks = json.load(f)
    my_tasks = all_tasks[args.worker_id :: args.num_workers]

    done_ids = load_all_done_ids(args.output_file)
    todo = [t for t in my_tasks if t["item_id"] not in done_ids]
    print(
        f"[W{args.worker_id}] total_shard={len(my_tasks)} already_done_global={len(done_ids)} "
        f"todo={len(todo)} server={args.env_server_base}",
        flush=True,
    )
    if not todo:
        print(f"[W{args.worker_id}] Nothing left to do.", flush=True)
        return

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token_id = 0
    tokenizer.eos_token_id = 2

    t_load = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).to("cuda")

    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path)
        model = model.merge_and_unload()
    model.eval()
    print(f"[W{args.worker_id}] Model ready in {time.time()-t_load:.1f}s (adapter={bool(args.adapter_path)})", flush=True)

    client = WebshopEnvClient(env_server_base=args.env_server_base, data_len=len(all_tasks), timeout=300)

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    succ_so_far = 0
    rew_sum = 0.0
    t_loop = time.time()

    with open(args.output_file, "a", encoding="utf-8") as fout:
        for i, item in enumerate(todo, 1):
            idx = int(item["item_id"].split("_")[-1])
            try:
                rec = run_episode(
                    model=model,
                    tokenizer=tokenizer,
                    client=client,
                    idx=idx,
                    max_rounds=args.max_round,
                    max_new_tokens=args.max_new_tokens,
                    max_length=args.max_length,
                    do_sample=args.do_sample,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )
            except Exception as e:
                print(f"[W{args.worker_id}] Transient env error on {item['item_id']}: {e}; recreating client and retrying once...", flush=True)
                time.sleep(3)
                client = WebshopEnvClient(env_server_base=args.env_server_base, data_len=len(all_tasks), timeout=300)
                rec = run_episode(
                    model=model,
                    tokenizer=tokenizer,
                    client=client,
                    idx=idx,
                    max_rounds=args.max_round,
                    max_new_tokens=args.max_new_tokens,
                    max_length=args.max_length,
                    do_sample=args.do_sample,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            succ_so_far += rec["success"]
            rew_sum += rec["reward"]
            if i == 1 or i % 10 == 0 or i == len(todo):
                dt = time.time() - t_loop
                eta = dt / i * (len(todo) - i)
                print(
                    f"[W{args.worker_id}] {i:3d}/{len(todo)} | id={rec['item_id']} r={rec['reward']:.2f} "
                    f"succ={succ_so_far/i:.1%} avg_r={rew_sum/i:.3f} rounds={rec['rounds']} "
                    f"inv={rec['invalid_actions']} elapsed={dt/60:.1f}m eta={eta/60:.1f}m",
                    flush=True,
                )

    print(f"[W{args.worker_id}] DONE {len(todo)} tasks in {(time.time()-t_loop)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
