# 2. Colocated `sleep(L2)`, 1D Packing, and `LoRA Without Regret` (`R1 + R2`)

## Problem

Moving from `R0` to a real RL engine on one `12 GB` GPU hits three hard walls simultaneously:
1. **Colocation OOM:** You cannot hold a `vLLM` engine (`~6-7 GiB`) and a PyTorch trainer (`~8.7 GiB` padded) on a `12 GB` card at the same time, and destroying `vLLM` each step triggers a `111.8 s` cold reboot.
2. **Padding and Logits Wall:** Padding `9 x 256 + 1 x 2,048` trajectories wastes `77.3%` of compute, and materializing FP32 logits `[S, 151936]` costs `1.24 GB` per `2,048`-token sequence (`6.42 GB` for a group of 5).
3. **FullFT Optimizer Wall:** Full fine-tuning `Qwen3-1.7B` in AdamW requires `25.64 GiB` static VRAM (instant OOM on a 4070 SUPER).

![Colocated sleep L2, 1D packing, and LoRA Without Regret](images/02-sleep-l2-and-packing.png)

## 1. Colocated Sleep/Wake via Virtual-Address Pinning (`R1`)

`vLLM 0.34.0` solves colocation with `CuMemAllocator` (`enable_sleep_mode=True`). Instead of freeing virtual pointers (which invalidates captured CUDA Graphs), `sleep()` calls `cuMemUnmap` to release **physical** VRAM pages while keeping **virtual addresses pinned**. On `wake_up()`, fresh physical pages map right back to those exact virtual addresses and CUDA Graphs replay immediately.

We probed both sleep levels live on `Qwen/Qwen3-0.6B` (Stage 0) and `Qwen/Qwen3-1.7B` (R1) on WSL2 CUDA 13.0:

- **`sleep(level=1)` (CPU offload):** Freed `5.08 GiB`, **but took `2,493.4 ms`** because copying weights to unpinned WSL2 host RAM is slow. Greedy output after wake matched bit-for-bit (`exact_token_match = True`).
- **`sleep(level=2)` (RL discard mode):** Freed the exact same `5.08-6.06 GiB` in **`75-120 ms` (`20.8x` faster than L1!)** because weights are discarded directly rather than copied to CPU RAM (in RL, the trainer is about to overwrite them anyway).
- **Granular wake-up:** `wake_up(tags=["weights"])` took `47-99 ms`, and `wake_up(tags=["kv_cache"])` took `60-100 ms` — **`418x` faster** than cold-booting `vLLM` (`111.8 s`).

With `vLLM` handling rollouts, rollout wall collapsed **`5.09x`** (`93.57 s -> 18.37 s`, `236.9 tok/s`).

## 2. Zero-Padding 1D Packing Without the `transformers 5.x` 4D Mask Trap (`R2`)

Naively concatenating sequences into a `[1, S]` tensor with `attention_mask=None` hits a notorious `transformers 5.x` bug: `create_causal_mask` silently allocates an `O(S^2)` `[1, 1, S, S]` bool tensor, forcing SDPA off its fused kernel.

Our [`packing.py`](https://github.com/elvern18/rl-ladder/blob/main/rl_ladder/trainer/packing.py) fixes this cleanly in three steps:
1. Register a custom mask builder in `ALL_MASK_ATTENTION_FUNCTIONS` that returns `None` in `O(1)` (`0` bytes allocated).
2. Register a custom attention function in `ALL_ATTENTION_FUNCTIONS` that slices `Q, K, V` along each packed sequence boundary `[cu[i] : cu[i+1]]` and calls fused causal SDPA per sequence (`0` cross-sequence leakage, verified `< 1e-5` vs individual unbatched forwards).
3. Keep `out.loss.backward()` **inside** the `use_packed_sdpa(model)` context manager. We caught a real PyTorch bug during R2: exiting the context before `.backward()` caused gradient-checkpointing recomputation to revert to standard `sdpa`, throwing `CheckpointError: 132 vs 69 saved tensors`.

## 3. 256-Token Chunked FP32 LM Head

Rather than computing `[S, 151936]` logits all at once, we index `hidden[response_mask]` (skipping prompt tokens entirely!) and project slices of `256` tokens at a time through the FP32 LM head (`256 x 151,936 x 4 B = 155.6 MB` peak logits).

Measured impact on `Qwen/Qwen3-1.7B` (`R1 -> R2`):
- **Pad waste:** `77.3% -> 0.0%`
- **Train step time:** `6.88 s -> 2.28 s` (**`3.02x` faster**)
- **Mismatch tightening:** FP32 LM head immediately cut `k3 KL` from `0.00111 -> 0.00088` and `p99 rho` from `1.227 -> 1.133`.

## 4. `LoRA Without Regret` Parity Check (`Qwen/Qwen3-0.6B`)

Following Thinking Machines Lab's *LoRA Without Regret*, our ~50-line pure-PyTorch `LoRALinear` wraps **all 7 linear projections per block** (`q/k/v/o` + MLP `gate/up/down`) with `alpha / r` scaling and **`10x` the FullFT learning rate** (`1e-4` vs `1e-5`).

On 12-step fixed-seed Countdown-4 (`Qwen/Qwen3-0.6B`):

| Arm | LR | Trainable Params | Peak VRAM | Mean Train Step | Early -> Late Reward | `k3 KL` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FullFT** | `1e-5` | `596.0M` (`100%`) | `6,737.5 MiB` | `0.568 s` | `0.0609 -> 0.0922` | `0.00105` |
| **LoRA `r=16` (all 7 linears)** | `1e-4` (`10x`) | `10.1M` (`1.69%`) | **`2,659.8 MiB`** (`-60.5%`) | **`0.403 s`** (`1.41x`) | `0.0703 ->` **`0.0922`** | **`0.00091`** |

Exact late-reward parity (`0.0922` vs `0.0922`) at `2.53x` lower VRAM — unlocking `Qwen3-1.7B` (`3.47 GiB` static vs `25.64 GiB` FullFT) on a single 4070 SUPER.

---

Previous: [1. The 4-Bucket RL Bottleneck](01-the-4-bucket-bottleneck.md) | Next: [3. The 4-Way Weight Sync Spectrum](03-weight-sync-spectrum.md)
