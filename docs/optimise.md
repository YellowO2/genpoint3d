# Optimise

A checklist to walk top to bottom: tick what we have, skip what does not apply, add new items as we find them. Within each group, the biggest usual saving comes first. APIs checked against the PyTorch 2.14 docs.

## Measure

- [x] Profile a few steps, then fix what takes the most time. Ours: the dense masked memory attention is about 60% of a step.

```python
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
    model.train_step(examples, 0.0)
print(p.key_averages().table(sort_by="cuda_time_total", row_limit=15))
```

- [ ] Do not trust GPU busy alone: torch.cuda.utilization counts any time a kernel runs, so 88% can still be small kernels on a mostly idle GPU. Clips per second is the number to watch.

## Shorter test cycles

- [x] Overfit one clip first: it catches bugs in minutes (Karpathy's recipe). Ours: the 0.99 of ceiling rule.
- [ ] Short proxy runs to compare designs before a full run, at the same budget and the same point in the schedule. "If something hurts at small scale, you can confidently rule it out"; a gain needs a longer run to confirm it (smol playbook).

```bash
python -m genpoint3d.model.tracker.train --run proxy_a --train-for 2000 --post-for 0 --eval-every 500 ...
```

- [x] Warm start a changed model from trained weights, so only the new part starts from scratch. Ours: `--init`.
- [ ] Small, not too frequent val day to day; the full set only for the standard test.

## Attention

- [x] Skip masked blocks with FlexAttention. With any attn_mask, scaled_dot_product_attention cannot use FlashAttention (it takes only is_causal) and falls back to a kernel that still computes every block; FlexAttention skips fully masked blocks. Ours, done (599f80a): memory attention over 24 frames x 256 cells, each frame sees the 256 shape keys, frame 0 and the 6 before it, so about two thirds of the blocks are skipped; a step went from 798 to 500 ms. 256 cells and 256 shape keys fill whole 128-blocks; keep the shape keys a multiple of 128, or they shift every block.

```python
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
flex_attention = torch.compile(flex_attention)

def seen(b, h, q, kv):
    age = q // 256 - kv // 256
    return (kv < 256) | ((age >= 0) & (age <= 6))

mask = create_block_mask(seen, None, None, 24 * 256, 24 * 256, device="cuda")
out = flex_attention(q, k, v, block_mask=mask, scale=1.0)
```

- [ ] Attention with no mask runs FlashAttention by default. Force it to check; it raises if the inputs do not fit.

```python
from torch.nn.attention import sdpa_kernel, SDPBackend
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    F.scaled_dot_product_attention(q, k, v)
```

## Precision

- [x] bf16 autocast: matmuls on tensor cores, about twice fp32 speed, half the activation memory.

```python
with torch.autocast("cuda", dtype=torch.bfloat16):
    loss = model(x)
```

- [ ] TF32 for matmuls left in fp32. Ours: those are the exact() parts, kept fp32 on purpose, so check the error first.

```python
torch.backends.cuda.matmul.fp32_precision = "tf32"
```

## Batch

- [ ] Largest batch that still raises clips per second, usually the largest that fits; gradient accumulation gives no speedup (tuning playbook). Retune the learning rate; the usual start is square root for Adam (Malladi et al. 2022), linear for SGD (Goyal et al. 2017). Ours: time `--clips` 1, 2, 4, 8. After FlexAttention and compile, CPU time per step (269 ms) is about equal to GPU time (256 ms) on the laptop, so on an A100 the GPU waits on kernel launches: more clips per step is the next lever (design_1_closed_loop runs 2; compile cut memory to about 4.4 GB a clip, so 4 to 8 should fit in 40 GB).

```python
lr = base_lr * (batch / base_batch) ** 0.5
```

- [ ] Activation checkpointing: recomputes a block in the backward pass, about one extra forward. Slower per step; only worth it when memory limits the batch (the log's gpu_peak_gb).

```python
from torch.utils.checkpoint import checkpoint
x = checkpoint(block, x, use_reentrant=False)
```

## Compiler

- [x] torch.compile: fuses small elementwise ops (norms, GEGLU, RoPE, normalize). The PyTorch 2.0 release measured about 1.5x on average with AMP on an A100 over 163 models. Shapes that change per step (objects, points) cause recompiles: pad them or use dynamic=True. Ours, done (173fd39): each block compiled with dynamic=True; it only paid off after raising the recompile limit (the default 8 was hit by views of different strides, and past it the block silently runs uncompiled). A step 500 -> 263 ms. Check a compiled model by its score, not by output diffs: sharp masks turn bf16 rounding into large diffs at a few edge cells (one clip: 0.9363 compiled, 0.9386 plain). Prove a compiled model on each machine's own torch: NSCC's 2.11 crashed in the inductor's coalescing analysis on our dynamic shapes, which the laptop's 2.15 did not (fixed by `torch._inductor.config.triton.coalesce_tiling_analysis = False`).

```python
torch._dynamo.config.recompile_limit = 64
for block in model.blocks:
    block.compile(dynamic=True)
```

- [ ] CUDA graphs, to cut kernel launch overhead on a small model. Needs fixed shapes.

```python
model = torch.compile(model, mode="reduce-overhead")
```

## Optimiser and data

- [x] Fused AdamW: one kernel for the whole update, a few percent.

```python
torch.optim.AdamW(params, lr=lr, fused=True)
```

- [x] Data loading never makes the GPU wait. Ours: cached, 0 s wait.

```python
DataLoader(ds, num_workers=8, pin_memory=True, persistent_workers=True)
x = x.to("cuda", non_blocking=True)
```
