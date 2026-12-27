"""Run the whole comparison, one model after another, into results/results.csv.

    python hypermemory/run_all.py                 # 1 seed, default 3000 steps
    python hypermemory/run_all.py --seeds 0 1 2   # repeat with more seeds
    python hypermemory/run_all.py --steps 300     # quick trial

Any extra flags (e.g. --batch 16) are passed through to train.py.
"""
import argparse
import os
import subprocess
import sys

# (variant, dims, levels). Every memory variant has ~256 cells per table.
RUNS = [
    ("dense", 8, 2),         # ordinary feed-forward reference
    ("hash", 8, 2),          # MemoryFormer: 8 sign bits -> 256 cells
    ("grid", 2, 16),         # grid layouts with no neighbour coupling (controls)
    ("grid", 4, 4),
    ("grid_blend", 2, 16),   # HyperMemoryFormer: neighbours blended, 4 cells read per table
    ("grid_blend", 3, 6),    # 216 cells, 8 read per table
    ("grid_blend", 4, 4),    # 256 cells, 16 read per table
]

p = argparse.ArgumentParser()
p.add_argument("--seeds", type=int, nargs="+", default=[0])
p.add_argument("--only", nargs="*", help="run only these variants, e.g. --only hash grid_blend")
args, extra = p.parse_known_args()

here = os.path.dirname(os.path.abspath(__file__))
for seed in args.seeds:
    for variant, dims, levels in RUNS:
        if args.only and variant not in args.only:
            continue
        cmd = [sys.executable, os.path.join(here, "train.py"), "--variant", variant,
               "--dims", str(dims), "--levels", str(levels), "--seed", str(seed), *extra]
        print("\n>>>", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
