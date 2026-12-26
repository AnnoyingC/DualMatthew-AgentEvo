#!/usr/bin/env python3
"""
8-Card Kunlunxin P800 DDP LoRA Trainer with:
  L(theta) = L_SFT(theta; D+) + lambda * L_DPO(theta; P_hard)

v2 Calibrated Edition:
  - Enforces exact --dpo_max_epochs (default 1.0) via lockstep micro-step striding across all ranks,
    preventing 9x DPO over-cycling / likelihood displacement while cutting training time by ~2x.
  - Strict action-only token masking (-100 on all human/env observations and "Ok.").
  - Length-normalized avg log-prob for DPO computed in FP32 for P800 stability.
  - Zero-HBM-overhead reference policy: precomputes frozen BC ref_avg_logp once across 8 ranks.
  - Single batched [chosen, rejected] DPO forward pass (batch_size=2 with attention_mask).
"""
import argparse
import json
import math
import os
import random
import time
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import PeftModel


def encode_conversation(conversations, tokenizer, max_len=4096):
    input_ids, labels = [], []
    for msg in conversations:
        val = msg["value"]
        if msg["from"] == "human":
            text = f"<s>[INST] {val} [/INST]"
            ids = tokenizer.encode(text, add_special_tokens=False)
            input_ids.extend(ids)
            labels.extend([-100] * len(ids))
        else:
            text = f" {val}"
            ids = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
            input_ids.extend(ids)
            if msg.get("loss") is False:
                labels.extend([-100] * len(ids))
            else:
                labels.extend(ids)
    truncated = False
    if len(input_ids) > max_len:
        truncated = True
        input_ids = input_ids[:max_len]
        labels = labels[:max_len]
    return input_ids, labels, truncated


class AgentGymSFTDataset(Dataset):
    def __init__(self, json_path, tokenizer, max_len=4096):
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.samples = []
        self.truncated_count = 0
        self.total_tokens = 0
        self.supervised_tokens = 0
        for item in raw:
            input_ids, labels, trunc = encode_conversation(item["conversations"], tokenizer, max_len)
            if trunc:
                self.truncated_count += 1
            if any(t != -100 for t in labels):
                self.total_tokens += len(input_ids)
                self.supervised_tokens += sum(1 for t in labels if t != -100)
                self.samples.append((input_ids, labels))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ids, lbl = self.samples[idx]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(lbl, dtype=torch.long),
        }


def load_dpo_pairs(dpo_path, tokenizer, max_len=4096):
    with open(dpo_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    pairs = []
    for p in raw:
        c_ids, c_lbl, _ = encode_conversation(p["chosen"]["conversations"], tokenizer, max_len)
        r_ids, r_lbl, _ = encode_conversation(p["rejected"]["conversations"], tokenizer, max_len)
        if any(t != -100 for t in c_lbl) and any(t != -100 for t in r_lbl):
            pairs.append({
                "item_id": p.get("item_id", ""),
                "c_ids": c_ids,
                "c_lbl": c_lbl,
                "r_ids": r_ids,
                "r_lbl": r_lbl,
            })
    return pairs


def make_pair_batch(pair, pad_id, device):
    lc, lr = len(pair["c_ids"]), len(pair["r_ids"])
    L = max(lc, lr)
    ids = torch.full((2, L), pad_id, dtype=torch.long, device=device)
    lbl = torch.full((2, L), -100, dtype=torch.long, device=device)
    mask = torch.zeros((2, L), dtype=torch.long, device=device)
    ids[0, :lc] = torch.tensor(pair["c_ids"], dtype=torch.long, device=device)
    lbl[0, :lc] = torch.tensor(pair["c_lbl"], dtype=torch.long, device=device)
    mask[0, :lc] = 1
    ids[1, :lr] = torch.tensor(pair["r_ids"], dtype=torch.long, device=device)
    lbl[1, :lr] = torch.tensor(pair["r_lbl"], dtype=torch.long, device=device)
    mask[1, :lr] = 1
    return ids, lbl, mask


def compute_masked_avg_logp(model, input_ids, labels, attention_mask=None):
    """Action-token average log-probability computed in FP32 for P800 stability."""
    if attention_mask is not None:
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    else:
        out = model(input_ids=input_ids, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels.ne(-100)
    safe_labels = shift_labels.clamp(min=0)
    log_probs = F.log_softmax(logits, dim=-1)
    tok_logp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    n_tok = mask.sum(dim=-1).clamp(min=1).float()
    return (tok_logp * mask.float()).sum(dim=-1) / n_tok


def collate_single(batch):
    assert len(batch) == 1
    return {
        "input_ids": batch[0]["input_ids"].unsqueeze(0),
        "labels": batch[0]["labels"].unsqueeze(0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--init_adapter", type=str, required=True)
    parser.add_argument("--sft_file", type=str, required=True)
    parser.add_argument("--dpo_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--max_len", type=int, default=4096)
    parser.add_argument("--clip_grad_norm", type=float, default=1.0)
    parser.add_argument("--dpo_beta", type=float, default=1.0)
    parser.add_argument("--dpo_lambda", type=float, default=0.25)
    parser.add_argument("--dpo_max_epochs", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=142)
    parser.add_argument("--log_every", type=int, default=10)
    args = parser.parse_args()

    is_dist = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if is_dist:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = dist.get_world_size()
    else:
        rank = 0
        local_rank = 0
        world_size = 1

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token_id = 0
    tokenizer.eos_token_id = 2

    dataset = AgentGymSFTDataset(args.sft_file, tokenizer, max_len=args.max_len)
    dpo_pairs = load_dpo_pairs(args.dpo_file, tokenizer, max_len=args.max_len)

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed) if is_dist else None
    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        shuffle=(sampler is None),
        collate_fn=collate_single,
        num_workers=0,
    )

    # Lockstep DPO stride so total DPO updates across all ranks ~= dpo_max_epochs * len(dpo_pairs)
    use_dpo = (args.dpo_lambda > 0.0) and (len(dpo_pairs) > 0) and (args.dpo_max_epochs > 0.0)
    if use_dpo:
        total_micro_per_rank = len(loader) * args.epochs
        target_dpo_per_rank = max(1, int(round(args.dpo_max_epochs * len(dpo_pairs) / world_size)))
        dpo_every = max(1, total_micro_per_rank // target_dpo_per_rank)
    else:
        dpo_every = 10**9

    if rank == 0:
        est_dpo_total = ((len(loader) * args.epochs + dpo_every - 1) // dpo_every) * world_size if use_dpo else 0
        print(
            f"[SFT+DPO v2] SFT={len(dataset)} (trunc={dataset.truncated_count}, "
            f"avg_len={dataset.total_tokens/max(1,len(dataset)):.1f}), "
            f"DPO pairs={len(dpo_pairs)}, dpo_every={dpo_every} (~{est_dpo_total} updates, "
            f"{est_dpo_total/max(1,len(dpo_pairs)):.2f}x pairs), beta={args.dpo_beta}, lam={args.dpo_lambda}",
            flush=True,
        )

    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).to(device)
    base.config.use_cache = False

    model = PeftModel.from_pretrained(base, args.init_adapter, is_trainable=True)

    # ---- Phase A: Precompute frozen reference (init_adapter) avg_logp across 8 ranks ----
    t_ref0 = time.time()
    model.eval()
    local_ref = {}
    with torch.no_grad():
        for idx in range(rank, len(dpo_pairs), world_size):
            p = dpo_pairs[idx]
            pair_ids, pair_lbl, pair_mask = make_pair_batch(p, tokenizer.pad_token_id, device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                ref_lp = compute_masked_avg_logp(model, pair_ids, pair_lbl, pair_mask)
            local_ref[idx] = (float(ref_lp[0].item()), float(ref_lp[1].item()))

    if is_dist:
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, local_ref)
        all_ref = {}
        for g in gathered:
            all_ref.update(g)
    else:
        all_ref = local_ref

    for idx, p in enumerate(dpo_pairs):
        p["ref_c"], p["ref_r"] = all_ref[idx]

    if rank == 0:
        init_gaps = [p["ref_c"] - p["ref_r"] for p in dpo_pairs]
        mean_gap = sum(init_gaps) / max(1, len(init_gaps))
        print(
            f"[SFT+DPO v2] Cached ref_avg_logp for {len(dpo_pairs)} pairs in {time.time()-t_ref0:.1f}s "
            f"(init mean ref_c - ref_r = {mean_gap:+.4f})",
            flush=True,
        )

    # ---- Phase B: Trainable FP32 LoRA + Grad Checkpointing + DDP ----
    for _, param in model.named_parameters():
        if param.requires_grad:
            param.data = param.data.float()

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    total_count = sum(p.numel() for p in model.parameters())

    if is_dist:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    steps_per_epoch = math.ceil(len(loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda")

    # Partition DPO pairs cleanly across ranks so each pair is visited once per epoch
    rng_global = random.Random(args.seed)
    all_dpo_indices = list(range(len(dpo_pairs)))
    rng_global.shuffle(all_dpo_indices)
    my_dpo_indices = all_dpo_indices[rank::world_size] if len(dpo_pairs) >= world_size else list(all_dpo_indices)
    rng_local = random.Random(args.seed + 1009 * (rank + 1))
    dpo_cursor = 0

    def next_dpo_pair():
        nonlocal dpo_cursor
        if dpo_cursor >= len(my_dpo_indices):
            rng_local.shuffle(my_dpo_indices)
            dpo_cursor = 0
        p = dpo_pairs[my_dpo_indices[dpo_cursor]]
        dpo_cursor += 1
        return p

    torch.cuda.reset_peak_memory_stats(local_rank)
    t_start = time.time()
    metrics_fh = open(os.path.join(args.output_dir, "train_metrics.jsonl"), "w", encoding="utf-8") if rank == 0 else None

    global_step = 0
    global_micro = 0
    total_dpo_updates_local = 0
    sft_hist, dpo_hist, acc_hist, margin_hist = [], [], [], []

    for epoch in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        optimizer.zero_grad()
        acc_sft, acc_dpo, acc_hit, acc_margin = 0.0, 0.0, 0.0, 0.0
        micro_count = 0
        dpo_micro_count = 0

        for batch_idx, batch in enumerate(loader):
            is_last = (batch_idx == len(loader) - 1)
            sync_now = ((batch_idx + 1) % args.grad_accum == 0) or is_last
            denom = args.grad_accum if not (is_last and (len(loader) % args.grad_accum != 0)) else (len(loader) % args.grad_accum)
            run_dpo_now = use_dpo and ((global_micro % dpo_every) == 0)
            global_micro += 1

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            # 1) SFT forward + backward
            sft_ctx = model.no_sync() if (is_dist and (run_dpo_now or not sync_now)) else torch.enable_grad()
            with sft_ctx:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(input_ids=input_ids, labels=labels, use_cache=False)
                    sft_val = float(out.loss.item())
                    sft_loss = out.loss / denom
                scaler.scale(sft_loss).backward()
            acc_sft += sft_val

            # 2) Strided 1-epoch batched [chosen, rejected] DPO forward + backward
            if run_dpo_now:
                pair = next_dpo_pair()
                pair_ids, pair_lbl, pair_mask = make_pair_batch(pair, tokenizer.pad_token_id, device)
                dpo_ctx = model.no_sync() if (is_dist and not sync_now) else torch.enable_grad()
                with dpo_ctx:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        pi_lp = compute_masked_avg_logp(model, pair_ids, pair_lbl, pair_mask)
                    margin = (pi_lp[0] - pair["ref_c"]) - (pi_lp[1] - pair["ref_r"])
                    dpo_raw = -F.logsigmoid(args.dpo_beta * margin)
                    dpo_val = float(dpo_raw.item())
                    m_val = float(margin.item())
                    hit_val = 1.0 if m_val > 0.0 else 0.0
                    dpo_scaled = (args.dpo_lambda * dpo_raw) / denom
                    scaler.scale(dpo_scaled).backward()
                acc_dpo += dpo_val
                acc_margin += m_val
                acc_hit += hit_val
                dpo_micro_count += 1
                total_dpo_updates_local += 1

            micro_count += 1

            if sync_now:
                scaler.unscale_(optimizer)
                gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.clip_grad_norm).item())
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

                msft_loc = acc_sft / max(1, micro_count)
                has_dpo = 1.0 if dpo_micro_count > 0 else 0.0
                mdpo_loc = (acc_dpo / dpo_micro_count) if dpo_micro_count > 0 else 0.0
                mhit_loc = (acc_hit / dpo_micro_count) if dpo_micro_count > 0 else 0.0
                mmarg_loc = (acc_margin / dpo_micro_count) if dpo_micro_count > 0 else 0.0

                stats = torch.tensor([msft_loc, mdpo_loc, mhit_loc, mmarg_loc], device=device)
                if is_dist:
                    dist.all_reduce(stats, op=dist.ReduceOp.AVG)
                msft, mdpo, mhit, mmarg = [float(x) for x in stats.tolist()]

                sft_hist.append(msft)
                if has_dpo > 0.5:
                    dpo_hist.append(mdpo)
                    acc_hist.append(mhit)
                    margin_hist.append(mmarg)
                cur_lr = float(scheduler.get_last_lr()[0])
                elapsed = time.time() - t_start

                if rank == 0:
                    rec = {
                        "epoch": epoch,
                        "step": global_step,
                        "total_steps": total_steps,
                        "sft_loss": round(msft, 5),
                        "dpo_loss": round(mdpo, 5) if has_dpo > 0.5 else None,
                        "dpo_acc": round(mhit, 4) if has_dpo > 0.5 else None,
                        "dpo_margin": round(mmarg, 5) if has_dpo > 0.5 else None,
                        "grad_norm": round(gn, 4) if math.isfinite(gn) else None,
                        "lr": cur_lr,
                        "elapsed_sec": round(elapsed, 2),
                    }
                    metrics_fh.write(json.dumps(rec) + "\n")
                    metrics_fh.flush()
                    if global_step == 1 or global_step % args.log_every == 0 or global_step == total_steps:
                        dstr = f"dpo={mdpo:.4f} acc={mhit*100:.1f}% margin={mmarg:+.4f}" if has_dpo > 0.5 else f"dpo_last={dpo_hist[-1]:.4f}" if dpo_hist else "dpo=n/a"
                        print(
                            f"[E={epoch}/{args.epochs} S={global_step:3d}/{total_steps}] "
                            f"sft={msft:.4f} {dstr} gn={gn:.3f} lr={cur_lr:.2e} t={elapsed:.1f}s",
                            flush=True,
                        )

                acc_sft, acc_dpo, acc_hit, acc_margin = 0.0, 0.0, 0.0, 0.0
                micro_count = 0
                dpo_micro_count = 0

    torch.cuda.synchronize(local_rank)
    total_elapsed = time.time() - t_start
    peak_gb = torch.cuda.max_memory_allocated(local_rank) / (1024 ** 3)

    if is_dist:
        dist.barrier()

    if rank == 0:
        if metrics_fh:
            metrics_fh.close()
        adapter_dir = os.path.join(args.output_dir, "adapter")
        raw_model = model.module if is_dist else model
        raw_model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        summary = {
            "base_model": args.base_model,
            "init_adapter": args.init_adapter,
            "sft_file": args.sft_file,
            "dpo_file": args.dpo_file,
            "adapter_dir": adapter_dir,
            "world_size": world_size,
            "num_sft_samples": len(dataset),
            "num_dpo_pairs": len(dpo_pairs),
            "dpo_every": dpo_every,
            "total_dpo_updates": total_dpo_updates_local * world_size,
            "dpo_max_epochs": args.dpo_max_epochs,
            "dpo_beta": args.dpo_beta,
            "dpo_lambda": args.dpo_lambda,
            "epochs": args.epochs,
            "lr": args.lr,
            "grad_accum": args.grad_accum,
            "eff_batch_size": world_size * args.grad_accum,
            "total_steps": global_step,
            "initial_sft_loss": round(sft_hist[0], 5) if sft_hist else None,
            "final_sft_loss": round(sft_hist[-1], 5) if sft_hist else None,
            "mean_last5_sft_loss": round(sum(sft_hist[-5:]) / max(1, len(sft_hist[-5:])), 5) if sft_hist else None,
            "initial_dpo_loss": round(dpo_hist[0], 5) if dpo_hist else None,
            "final_dpo_loss": round(dpo_hist[-1], 5) if dpo_hist else None,
            "mean_last5_dpo_acc": round(sum(acc_hist[-5:]) / max(1, len(acc_hist[-5:])), 4) if acc_hist else None,
            "mean_last5_dpo_margin": round(sum(margin_hist[-5:]) / max(1, len(margin_hist[-5:])), 5) if margin_hist else None,
            "elapsed_sec": round(total_elapsed, 2),
            "peak_mem_gb": round(peak_gb, 2),
            "trainable_params": trainable_count,
            "total_params": total_count,
            "seed": args.seed,
        }
        with open(os.path.join(args.output_dir, "train_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print("SFT+DPO v2 Training COMPLETE:", json.dumps(summary, indent=2), flush=True)

    if is_dist:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
