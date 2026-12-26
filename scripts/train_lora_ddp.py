import argparse
import json
import math
import os
import time
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, PeftModel, get_peft_model


class AgentGymSFTDataset(Dataset):
    def __init__(self, json_path, tokenizer, max_len=4096):
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.samples = []
        self.truncated_count = 0
        self.total_tokens = 0
        self.supervised_tokens = 0
        for item in raw:
            input_ids, labels = [], []
            for msg in item["conversations"]:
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
            if len(input_ids) > max_len:
                self.truncated_count += 1
                input_ids = input_ids[:max_len]
                labels = labels[:max_len]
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


def collate_single(batch):
    assert len(batch) == 1
    return {
        "input_ids": batch[0]["input_ids"].unsqueeze(0),
        "labels": batch[0]["labels"].unsqueeze(0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--init_adapter", type=str, default="")
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--max_len", type=int, default=4096)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--clip_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=5)
    args = parser.parse_args()

    is_dist = "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
    if is_dist:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        world_size = dist.get_world_size()
    else:
        rank = 0
        local_rank = 0
        world_size = 1

    torch.cuda.set_device(local_rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        print(f"=== train_lora_ddp.py | world_size={world_size} | epochs={args.epochs} | lr={args.lr} ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token_id = 0
    tokenizer.eos_token_id = 2

    dataset = AgentGymSFTDataset(args.train_file, tokenizer, max_len=args.max_len)
    if rank == 0:
        print(
            f"Dataset: {len(dataset)} samples | truncated={dataset.truncated_count} | "
            f"avg_len={dataset.total_tokens / max(1, len(dataset)):.1f} | "
            f"sup_ratio={dataset.supervised_tokens / max(1, dataset.total_tokens):.2%}",
            flush=True,
        )

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed) if is_dist else None
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_single,
    )

    t_load = time.time()
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).to(f"cuda:{local_rank}")

    if args.init_adapter:
        if rank == 0:
            print(f"Initializing trainable LoRA from existing adapter: {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(base_model, args.init_adapter, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base_model, lora_cfg)

    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    total_count = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(f"Model loaded in {time.time()-t_load:.1f}s | trainable={trainable_count:,}/{total_count:,} ({trainable_count/total_count:.2%})", flush=True)

    if is_dist:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    steps_per_epoch = math.ceil(len(loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio)) if total_steps > 5 else 0

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay, eps=1e-8)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda")

    if rank == 0:
        print(f"Training plan: eff_batch={world_size * args.grad_accum} | steps/epoch={steps_per_epoch} | total_steps={total_steps} | warmup={warmup_steps}", flush=True)

    metrics_path = os.path.join(args.output_dir, "train_metrics.jsonl")
    metrics_fh = open(metrics_path, "w", encoding="utf-8") if rank == 0 else None

    torch.cuda.reset_peak_memory_stats(local_rank)
    t_start = time.time()
    global_step = 0
    loss_history = []

    model.train()
    for epoch in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        optimizer.zero_grad()
        accum_loss = 0.0
        micro_count = 0

        for batch_idx, batch in enumerate(loader):
            is_last = (batch_idx == len(loader) - 1)
            sync_now = ((batch_idx + 1) % args.grad_accum == 0) or is_last

            input_ids = batch["input_ids"].to(f"cuda:{local_rank}", non_blocking=True)
            labels = batch["labels"].to(f"cuda:{local_rank}", non_blocking=True)

            ctx = model.no_sync() if (is_dist and not sync_now) else torch.enable_grad()
            with ctx:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(input_ids=input_ids, labels=labels, use_cache=False)
                    loss_val = float(out.loss.item())
                    denom = args.grad_accum if not (is_last and (len(loader) % args.grad_accum != 0)) else (len(loader) % args.grad_accum)
                    loss = out.loss / denom
                scaler.scale(loss).backward()

            accum_loss += loss_val
            micro_count += 1

            if sync_now:
                scaler.unscale_(optimizer)
                gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.clip_grad_norm).item())
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

                avg_step_loss = accum_loss / max(1, micro_count)
                if is_dist:
                    lt = torch.tensor([avg_step_loss], device=f"cuda:{local_rank}")
                    dist.all_reduce(lt, op=dist.ReduceOp.AVG)
                    avg_step_loss = float(lt.item())

                loss_history.append(avg_step_loss)
                cur_lr = float(scheduler.get_last_lr()[0])
                elapsed = time.time() - t_start

                if rank == 0:
                    rec = {
                        "epoch": epoch,
                        "step": global_step,
                        "total_steps": total_steps,
                        "loss": round(avg_step_loss, 5),
                        "grad_norm": round(gn, 4) if math.isfinite(gn) else None,
                        "lr": cur_lr,
                        "elapsed_sec": round(elapsed, 2),
                    }
                    metrics_fh.write(json.dumps(rec) + "\n")
                    metrics_fh.flush()
                    if global_step == 1 or global_step % args.log_every == 0 or global_step == total_steps:
                        print(f"[E={epoch}/{args.epochs} S={global_step:3d}/{total_steps}] loss={avg_step_loss:.4f} gn={gn:.3f} lr={cur_lr:.2e} elapsed={elapsed:.1f}s", flush=True)

                accum_loss = 0.0
                micro_count = 0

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
            "train_file": args.train_file,
            "adapter_dir": adapter_dir,
            "world_size": world_size,
            "num_samples": len(dataset),
            "truncated_samples": dataset.truncated_count,
            "avg_seq_len": round(dataset.total_tokens / max(1, len(dataset)), 1),
            "epochs": args.epochs,
            "lr": args.lr,
            "grad_accum": args.grad_accum,
            "eff_batch_size": world_size * args.grad_accum,
            "total_steps": global_step,
            "initial_loss": round(loss_history[0], 5) if loss_history else None,
            "final_loss": round(loss_history[-1], 5) if loss_history else None,
            "mean_last5_loss": round(sum(loss_history[-5:]) / max(1, len(loss_history[-5:])), 5) if loss_history else None,
            "elapsed_sec": round(total_elapsed, 2),
            "peak_mem_gb": round(peak_gb, 2),
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "trainable_params": trainable_count,
            "total_params": total_count,
            "seed": args.seed,
        }
        with open(os.path.join(args.output_dir, "train_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print("Training COMPLETE:", json.dumps(summary, indent=2), flush=True)

    if is_dist:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
