# HyperMemoryFormer: small grid-memory experiment

This tests one question: does laying out MemoryFormer's lookup-table cells on a grid,
and **blending neighbouring cells**, beat MemoryFormer's original hashed tables?

## Models

All of them are a byte-level transformer with 6 layers, width 256 and 4 heads, trained on TinyStories.
Only the feed-forward block changes:

| Run | What the feed-forward block is | Cells per table | Cells read per table |
|---|---|---|---|
| `dense` | Ordinary feed-forward layer (reference only, ~5M params) | n/a | n/a |
| `hash` | MemoryFormer: 8 sign bits pick 1 of 256 cells | 256 | 1 |
| `grid_D2_L16`, `grid_D4_L4` | Grid, nearest cell only (control: layout with no neighbour sharing) | 256 | 1 |
| `grid_blend_D2_L16` | Grid with blending between neighbours (your idea), 2-D | 256 | 4 |
| `grid_blend_D3_L6` | Same, 3-D | 216 | 8 |
| `grid_blend_D4_L4` | Same, 4-D | 256 | 16 |

The memory models have about 27M parameters (32 tables per layer, two memory layers per block,
as in MemoryFormer). Tables get 3x the learning rate, as in the paper.

Simplifications compared with the paper: attention keeps normal Q/K/V projections
(only the feed-forward is replaced), text is bytes rather than BPE tokens, and the gather is plain
PyTorch (`F.embedding_bag`) rather than the paper's CUDA kernel.

## Running it

Needs Python 3.10+ and PyTorch 2.x with CUDA (`pip install torch numpy`). From the repo root:

```
python hypermemory/run_all.py --steps 300     # quick trial, check speed and memory first
python hypermemory/run_all.py                 # full comparison (3000 steps each)
python hypermemory/run_all.py --seeds 1 2     # more seeds once the first pass looks interesting
```

The first run downloads the TinyStories validation file (~20 MB) and the first 200 MB of the
training file into `data/tinystories/`. Results go to `results/results.csv`.

Defaults are batch 16 with 2 accumulation steps, sequence length 256 and bf16 mixed precision.
Each run prints `peak_mem_MB`. If a run is out of memory (the 4-D blend is the largest),
add `--batch 8 --accum 4`, which keeps the same tokens per step.
On a GPU without bf16, use `--precision fp16`.

## Reading the results

Lower `val_loss` / `bits_per_byte` is better. `cells_used` is the share of cells that got any
traffic on the validation batches, and `usage_entropy` (0 to 1) is how evenly they were used.

- `grid_blend` beats both `hash` and `grid`: blending neighbours helps. That's the result that would
  support the idea. Confirm it with more seeds before trusting a small gap.
- `grid_blend` beats `hash` but not `grid`: the gain comes from the layout or projection, not from neighbours.
- No gain: the idea doesn't help at this scale.

Blending reads 4 to 16 cells per table instead of 1, so it costs more compute than `hash`.
Compare the `minutes` column too.
