# 4. Train-Inference Mismatch Forensics (`R4 + R5`)

## Problem

Fast RL stacks quantize rollouts to FP8 to read half as many weight bytes per decode token. On our Ada `sm_89` RTX 4070 SUPER, turning on FP8 weights + FP8 KV in `vLLM` boosted `Qwen3-1.7B` synthetic decode from `244.6 -> 296.8 tok/s` (`+21.3%`) and grew KV capacity `2.75x` (`6,144 -> 16,896` tokens), dropping total step time to **`16.08 s` (`6.43x` vs R0)**.

The catch: **even at staleness `0` with identical weights, `pi_train(o_t) != pi_rollout(o_t)`**. Different GEMM reduction orders, BF16's coarse 7-bit mantissa, and FP8 quantization create a numeric gap between the rollout engine and the trainer.

![Train-inference mismatch forensics](images/04-mismatch-forensics.png)

## 1. Controlled Precision Escalation Matrix (`Qwen/Qwen3-1.7B`)

We generated 16 identical Countdown-4 prompts at `T = 1.0` across four rollout precisions and scored exact mismatch on the trainer before any weight update:

| Rollout / Train | Rollout `tok/s` | `\|log pi_tr - log pi_ro\|` | `max rho` | `k3 KL` | `clip_frac` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **FP16 / FP16** | `1,466` | **`0.00162`** | **`1.06`** | **`1.8e-5`** | **`0.00%`** |
| **BF16 / BF16** | `1,524` | `0.01106` (`6.8x`) | `1.64` | `7.4e-4` (`41x`) | `0.74%` |
| **FP8 / BF16** | **`2,038`** (`+33.7%`) | `0.06136` (`38x`) | **`50.80`** | `0.122` (`6,800x`) | `4.10%` |
| **FP8+KV / BF16** | `1,975` (`+29.6%`) | `0.08637` (`53x`) | `9.02` | `0.732` (`40,650x`) | `4.14%` |

Under the hood, FP16 has a **10-bit mantissa** (`8x` finer rounding than BF16's 7-bit mantissa), explaining why `FP16 / FP16` measured **`6.8x` tighter** than `BF16 / BF16` and **`53x` tighter** than `FP8+KV / BF16`.

## 2. Why Naive GRPO Breaks on Fork Tokens

Consider a rare reasoning fork token with positive advantage `A = +1.0` whose FP8 mismatch pushes the ratio to `rho = pi_train / pi_roll = 3.0`:

- **`GRPO` (`clip = 0.2`):** `min(3.0 * A, 1.2 * A)` hits the flat constant `1.2 * A` -> **`grad = 0.00`**. Naive GRPO silently throws away the exact fork token you most want to learn from.
- **`TIS` (`C = 2.0`):** `stop_grad(min(rho, 2.0)) * A * log pi_train` -> **`grad = -2.00`** (reweighted and bounded).
- **`CISPO` (`clip = 0.2`):** `stop_grad(clip(rho, 0.8, 1.2)) * A * log pi_train` -> **`grad = -1.20`** (keeps learning with strict variance bounds).
- **`GSPO`:** replaces noisy per-token `rho_t` with a sequence-level geometric mean `s_i = exp(mean_t log rho_t)`, averaging out single-token FP8 quantization spikes across the trajectory.

## 3. R5 Live 5-Way Forensics (12-Step Countdown-4, `seed = 0`)

| Arm | Step Time | `\|d log p\|` | `k3 KL` | `clip_frac` | Exact Rate | Late Reward | Final Format | Grad Norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `grpo_fp8` (raw) | `0.72 s` | `0.0657` | `3,776.9` | `1.04%` | `1.04%` | `0.0703` | `100.0%` | `1.042` |
| `fp32_tis_fp8` | `4.00 s` | `0.0581` | `57,809.9` | `0.35%` | **`9.38%`** (`9x`) | `0.0953` | `93.8%` | `0.229` |
| `cispo_fp8` | `6.34 s` | **`0.0488`** | **`0.558`** | `7.08%` | `2.08%` | `0.0000` | `0.0%` | `0.038` |
| `gspo_fp8` | `1.85 s` | `0.0758` | `74.3` | `1.56%` | **`6.25%`** (`6x`) | **`0.1141`** | **`100.0%`** | `0.573` |
| `fp16_control` | `2.62 s` | **`0.00112`** (`59x`↓) | **`1.7e-5`** | **`0.00%`** | **`6.77%`** | **`0.1281`** | **`100.0%`** | `0.468` |

### The Live FP16 Bug We Caught and Fixed
On our very first `fp16_control` run, Step 0 measured `|d log p| = 0.00113` and `k3 KL = 7e-6`, then **Step 1 exploded to `NaN`**. The root cause: storing `lora_a` and `lora_b` directly in `float16` caused AdamW's `eps = 1e-8` to underflow to `0.0` (FP16's smallest subnormal is `6e-8`), turning the first update into `0 / 0 = NaN`. Keeping **FP32 master adapter weights** while casting to FP16 on forward and adapter export eliminated NaNs completely and delivered the **#1 late reward (`0.1281`)** and **`0.00%` clip fraction** across all 12 steps.

---

Previous: [3. The 4-Way Weight Sync Spectrum](03-weight-sync-spectrum.md) | Next: [5. Disaggregated Async & Production Race](05-disaggregated-async-and-race.md)
