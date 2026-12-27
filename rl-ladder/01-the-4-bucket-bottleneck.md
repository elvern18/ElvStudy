# 1. The 4-Bucket RL Bottleneck (`R0 -> R4b`)

## Introduction

Most LLM post-training tutorials treat reinforcement learning as a loss function problem: write a 30-line GRPO objective, call `model.generate()`, and run `loss.backward()`. On real hardware, the loss function is less than 1% of the story. The other 99% is a systems scheduling problem across four competing GPU buckets.

In `rl-ladder`, we built a pure-PyTorch + `vLLM 0.34.0` RL engine from scratch and measured every single optimization on `Qwen/Qwen3-1.7B` (`RTX 4070 SUPER`, `12 GB`, `USD 0`). Across four rungs, one RL step dropped from **`103.43 s` to `16.08 s` (`6.43x` faster)**, exposing a single unbreakable ceiling at the end: the **`71.8%` synchronous straggler bubble**.

## TLDR

- Measure every RL step in four buckets that sum to `100%`: **Rollout Active**, **Straggler Bubble**, **Train**, and **Weight Sync**.
- Never profile RL on fixed-length batches. Real reasoning tasks have heavy tails: we use a controlled bimodal workload (`90%` 256-tok + `10%` 2,048-tok stragglers across 3 seeds) plus a `<0.1 ms` deterministic **Countdown-4** RLVR canary.
- Fixing one bucket immediately exposes the next: HF decode (`90.5%` rollout) -> vLLM (`59.7%` Disk sync) -> Packing (`79.3%` Disk sync) -> Fast Sync (`67.8%` straggler bubble) -> FP8 (`71.8%` straggler bubble).

![Base RL loop and measured 4-bucket ladder](images/01-base-rl-loop-and-ladder.png)

## The Base Model Loop (Generic Tokens)

Before touching any optimization, look at the plain forward pass for one rollout sequence:

- Input tokens `t_0 .. t_p` are the prompt (loss mask `0`).
- Sampled tokens `o_1 .. o_T` are the rollout completion (loss mask `1`). As each token `o_t` is sampled, the rollout engine saves its scalar log-probability `log pi_roll(o_t)`.
- At the end of generation, a deterministic verifier scores the completion into a scalar reward `r`. For Countdown-4, our safe AST `Fraction` verifier runs in `< 0.1 ms` on CPU.
- During training, the trainer pushes `t_0 .. t_p, o_1 .. o_T` through all 28 Qwen3 transformer blocks (`H = 2,048`, `I = 6,144`) to produce hidden states `h_t`, projects through the tied LM head (`V = 151,936`) to get logits `z_t`, recomputes `log pi_train(o_t)`, and updates `theta_k -> theta_{k+1}`.
- Finally, the updated weights `theta_{k+1}` must reach the rollout engine before step `k+1` begins.

## Why Naive Sync RL Starves the GPU (`R0`)

On `R0`, we ran eager KV-cached HF decoding (streaming `log pi_roll` in `6 MB` live VRAM instead of letting `output_scores=True` allocate `6.22 GB` of stored logits!) paired with a naive padded BF16 trainer on `Qwen/Qwen3-1.7B` LoRA (`17.43M` trainable params).

Even on one GPU with `0.00 s` weight sync (the rollout and trainer share the exact same in-process PyTorch model), the 3-seed median step took **`103.43 s`**:

| Bucket | Time (`R0`) | Share (`R0`) | Why it happened |
| --- | ---: | ---: | --- |
| **Rollout Active** | `19.88 s` | `19.22%` | Eager Python decode loop runs at `46.5 tok/s` (`45.7 ms/step` across 2,048 steps) |
| **Straggler Bubble** | `73.69 s` | `71.24%` | 9 short sequences finish at 256 tok and wait idle for 1 sequence running to 2,048 tok |
| **Train** | `9.86 s` | `9.54%` | All 10 sequences padded to `2,095` (`77.3%` wasted pad tokens, `8,676 MiB` peak VRAM) |
| **Weight Sync** | `0.00 s` | `0.00%` | Same PyTorch object in memory |

## How the Bottleneck Moves (`R0 -> R4b`)

| Rung | Change | Step Time | Speedup | Dominant Bucket |
| --- | --- | ---: | ---: | --- |
| **R0** | Naive HF eager + padded BF16 | `103.43 s` | `1.00x` | Rollout + Bubble (`90.5%`) |
| **R1** | `vLLM 0.34` + `sleep(L2)` + Disk | `62.63 s` | `1.65x` | **Disk Weight Sync (`59.7%`)** |
| **R2** | 1D Pack + `O(S)` SDPA + 256-tok FP32 LP | `97.08 s` | `1.07x` | **Disk Weight Sync (`79.3%`)** (Train fell `3.02x`!) |
| **R3** | GPU-direct / LoRA sync | `20.67 s` | `5.00x` | **Straggler Bubble (`67.8%`)** |
| **R4b** | Ada `sm_89` FP8 + FP8 KV + LoRA | `16.08 s` | `6.43x` | **Straggler Bubble (`71.8%`)** |

Every single synchronous optimization hits the same mathematical wall: once rollout decode runs at `297 tok/s`, training takes `1.38 s`, and LoRA sync takes `0.036 s`, the single `2,048`-token straggler still consumes `71.8%` of the GPU's wall clock.

---

Next: [2. Colocated `sleep(L2)`, 1D Packing, and `LoRA Without Regret`](02-sleep-packing-and-lora.md)
