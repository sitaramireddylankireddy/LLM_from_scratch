"""Train TinyLLM (model.py) on the tokenized TinyStories corpus from tutorial 2.

Usage:
    python scripts/train.py                      # quick smoke run (~800 steps)
    python scripts/train.py --max-steps 20000     # a longer real run
    python scripts/train.py --resume              # resume from checkpoints/latest.pt

View progress with:
    tensorboard --logdir runs
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import ModelConfig, TinyLLM


def get_batch(bin_path, batch_size, seq_len, device):
    # Reopen the memmap on every call rather than caching it across steps:
    # keeping a single np.memmap object alive across many thousands of random
    # accesses is known to leak host memory over long runs (same reason
    # nanoGPT's data loader does this) — reopening is cheap and side-steps it.
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    ix = torch.randint(len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + seq_len].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + seq_len].astype(np.int64)) for i in ix])
    if device == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y


def get_lr(step, warmup_steps, max_steps, max_lr, min_lr):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step > max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def build_optimizer(model, weight_decay, lr, betas):
    # Weight decay on matrices (Linear/Embedding, ndim >= 2), not on RMSNorm
    # scale params (ndim == 1) — decaying a norm's scale toward zero fights
    # against what the norm is trying to do.
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=betas)


@torch.no_grad()
def estimate_loss(model, data_dir, seq_len, batch_size, eval_iters, device):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            x, y = get_batch(data_dir / f"{split}.bin", batch_size, seq_len, device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                _, loss = model(x, y)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    parser.add_argument("--log-dir", type=str, default="runs")
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = ModelConfig()
    model = TinyLLM(config).to(device)
    optimizer = build_optimizer(model, args.weight_decay, args.lr, betas=(0.9, 0.95))

    start_step = 0
    best_val_loss = float("inf")
    latest_ckpt = out_dir / "latest.pt"
    if args.resume and latest_ckpt.exists():
        ckpt = torch.load(latest_ckpt, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"] + 1
        best_val_loss = ckpt["best_val_loss"]
        print(f"Resumed from {latest_ckpt} at step {start_step}")

    writer = SummaryWriter(log_dir=args.log_dir)

    print(f"Training on {device} | params: {model.num_params():,} | "
          f"effective batch size: {args.micro_batch_size * args.grad_accum_steps} tokens/step: "
          f"{args.micro_batch_size * args.grad_accum_steps * config.max_seq_len:,}")

    t0 = time.time()
    for step in range(start_step, args.max_steps):
        lr = get_lr(step, args.warmup_steps, args.max_steps, args.lr, args.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(args.grad_accum_steps):
            x, y = get_batch(data_dir / "train.bin", args.micro_batch_size, config.max_seq_len, device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                _, loss = model(x, y)
            loss = loss / args.grad_accum_steps
            loss.backward()
            accum_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        writer.add_scalar("train/loss", accum_loss, step)
        writer.add_scalar("train/lr", lr, step)

        if step % 10 == 0:
            dt = time.time() - t0
            print(f"step {step:5d} | loss {accum_loss:.4f} | lr {lr:.2e} | {dt:.1f}s")

        is_last = step == args.max_steps - 1
        if step > 0 and (step % args.eval_interval == 0 or is_last):
            losses = estimate_loss(model, data_dir, config.max_seq_len, args.micro_batch_size, args.eval_iters, device)
            writer.add_scalar("eval/train_loss", losses["train"], step)
            writer.add_scalar("eval/val_loss", losses["val"], step)
            print(f"  eval @ step {step}: train {losses['train']:.4f} | val {losses['val']:.4f}")

            ckpt = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": config,
                "step": step,
                "best_val_loss": best_val_loss,
            }
            torch.save(ckpt, latest_ckpt)
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                ckpt["best_val_loss"] = best_val_loss
                torch.save(ckpt, out_dir / "best.pt")
                print(f"  new best val loss {best_val_loss:.4f} -> saved {out_dir / 'best.pt'}")

    writer.close()
    print("Training complete.")


if __name__ == "__main__":
    main()
