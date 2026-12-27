"""Train one TinyLM variant on byte-level TinyStories and append the result to a CSV.

Example:
    python hypermemory/train.py --variant grid_blend --dims 2 --levels 16
"""
import argparse
import csv
import json
import math
import os
import time
import urllib.request

import numpy as np
import torch

from model import TinyLM, usage_stats

HF = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"


def fetch(url, path, max_bytes=None):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    req = urllib.request.Request(url)
    if max_bytes:
        req.add_header("Range", f"bytes=0-{max_bytes - 1}")
    print(f"downloading {url} -> {path}")
    with urllib.request.urlopen(req) as r, open(path + ".part", "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    os.replace(path + ".part", path)


def load_data(args):
    if args.data:  # any local text file; last 5% is validation
        raw = np.fromfile(args.data, dtype=np.uint8)
        cut = int(len(raw) * 0.95)
        return raw[:cut], raw[cut:]
    train_p = os.path.join(args.data_dir, "train.txt")
    val_p = os.path.join(args.data_dir, "valid.txt")
    fetch(HF + "TinyStoriesV2-GPT4-train.txt", train_p, max_bytes=args.train_mb << 20)
    fetch(HF + "TinyStoriesV2-GPT4-valid.txt", val_p)
    return np.fromfile(train_p, dtype=np.uint8), np.fromfile(val_p, dtype=np.uint8)


def batch(data, bs, seq, gen, device):
    ix = torch.randint(len(data) - seq - 1, (bs,), generator=gen)
    x = torch.stack([torch.from_numpy(data[i:i + seq + 1].astype(np.int64)) for i in ix.tolist()])
    x = x.to(device, non_blocking=True)
    return x[:, :-1], x[:, 1:]


@torch.no_grad()
def evaluate(model, data, args, device, amp, track=False):
    model.eval()
    for m in model.memory_layers():
        m.track_usage = track
        m.usage.zero_()
    gen = torch.Generator().manual_seed(1234)  # same val batches for every run
    losses = []
    for _ in range(args.eval_batches):
        x, y = batch(data, args.batch, args.seq, gen, device)
        with amp:
            losses.append(model(x, y).item())
    for m in model.memory_layers():
        m.track_usage = False
    model.train()
    return sum(losses) / len(losses)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="hash", choices=["dense", "hash", "grid", "grid_blend"])
    p.add_argument("--dims", type=int, default=8, help="grid dimensions per table (hash: code length)")
    p.add_argument("--levels", type=int, default=2, help="cells per grid axis")
    p.add_argument("--tables", type=int, default=32)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=2, help="gradient accumulation steps (tokens/step = batch*accum*seq)")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--table_lr_mult", type=float, default=3.0, help="MemoryFormer uses 3x LR on tables")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--eval_batches", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", default=None, help="optional local text file instead of TinyStories")
    p.add_argument("--data_dir", default="data/tinystories")
    p.add_argument("--train_mb", type=int, default=200, help="MB of TinyStories train text to download")
    p.add_argument("--out", default="results/results.csv")
    p.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.precision]
    use_amp = device == "cuda" and dtype != torch.float32
    amp = torch.autocast(device, dtype=dtype, enabled=use_amp)
    scaler = torch.amp.GradScaler(enabled=use_amp and dtype == torch.float16)

    train, val = load_data(args)
    model = TinyLM(args.variant, args.d, args.layers, args.heads, args.seq,
                   args.tables, args.dims, args.levels).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    tables = [p for n, p in model.named_parameters() if n.endswith("tables")]
    tid = {id(p) for p in tables}
    decay = [p for p in model.parameters() if id(p) not in tid and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if id(p) not in tid and p.dim() < 2]
    groups = [{"params": decay, "weight_decay": 0.1, "lr_mult": 1.0},
              {"params": no_decay, "weight_decay": 0.0, "lr_mult": 1.0}]
    if tables:
        groups.append({"params": tables, "weight_decay": 0.0, "lr_mult": args.table_lr_mult})
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95))
    step_fn = torch.compile(model) if args.compile else model

    name = args.variant if args.variant in ("dense", "hash") else f"{args.variant}_D{args.dims}_L{args.levels}"
    cells = None if args.variant == "dense" else model.memory_layers()[0].cells
    print(f"{name}: {n_params / 1e6:.2f}M params, cells/table={cells}, device={device}, precision={args.precision}")

    gen = torch.Generator().manual_seed(args.seed)
    t0, curve = time.time(), []
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1, step / args.warmup) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_mult"]
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            x, y = batch(train, args.batch, args.seq, gen, device)
            with amp:
                loss = step_fn(x, y)
            scaler.scale(loss / args.accum).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if step % 50 == 0:
            tps = step * args.batch * args.accum * args.seq / (time.time() - t0)
            print(f"step {step} loss {loss.item():.4f} lr {lr:.2e} {tps:,.0f} tok/s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            vl = evaluate(model, val, args, device, amp)
            curve.append((step, round(vl, 4)))
            print(f"  val loss {vl:.4f} ({vl / math.log(2):.3f} bits/byte)", flush=True)

    vl = evaluate(model, val, args, device, amp, track=True)
    used, ent = usage_stats(model)
    mem = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0
    row = {"run": name, "variant": args.variant, "dims": args.dims, "levels": args.levels,
           "cells": cells, "params_M": round(n_params / 1e6, 2), "steps": args.steps,
           "seed": args.seed, "val_loss": round(vl, 4), "bits_per_byte": round(vl / math.log(2), 4),
           "cells_used": None if used is None else round(used, 3),
           "usage_entropy": None if ent is None else round(ent, 3),
           "minutes": round((time.time() - t0) / 60, 1), "peak_mem_MB": round(mem),
           "curve": json.dumps(curve)}
    print(row)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    main()
