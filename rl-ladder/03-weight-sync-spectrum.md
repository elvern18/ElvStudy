# 3. The 4-Way Weight Sync Spectrum (`R3`)

## Problem

Once `R1` cut rollout wall `5.09x` and `R2` cut training `3.02x`, a naive weight-sync path became the #1 bottleneck in the entire system: writing `3,281.7 MiB` of BF16 safetensors to disk and calling `vLLM`'s `reload_weights` ate **`59.7%` to `79.3%` (`37.4 - 77.0 s`)** of every RL step.

In `R3`, we built and benchmarked four progressively smarter ways to move `theta_{k+1}` from trainer to rollout.

![4-way weight sync spectrum](images/03-weight-sync-4way.png)

## Head-to-Head Measurements (`RTX 4070 SUPER`)

| Method | Model | Wire Payload | Median Latency | Speedup vs. Disk | Mechanism |
| --- | --- | ---: | ---: | ---: | --- |
| **1. Disk safetensors** | `Qwen3-1.7B` | `3,281.7 MiB` | `43.8 - 141.8 s` | `1x` (`0.02-0.07 GB/s`) | Write ext4 + `reload_weights(weights_path)` |
| **2. In-memory GPU-direct** | `Qwen3-1.7B` | `3,281.7 MiB` | **`119.3 ms`** | **`367 - 1,189x`** (`26.9 GB/s`) | Granular `wake(["weights"])` + streaming `weights_iterator` (`0` extra GiB) |
| **3. LoRA-only hot-swap** | `Qwen3-1.7B` | **`33.3 MiB`** (`98.6x` smaller) | **`37.1 ms`** (`~110 ms` w/ load) | **`~400 - 1,200x`** | Export `A, B` safetensors only + `LoRARequest` |
| **4. Baseten XOR + `zstd`** | `Qwen3-0.6B` FullFT | **`18.51 MiB`** (`1,136.9` raw) | `pack 6.09 s / patch 1.36 s` | **`61.4x` less BW (`1.63%`)** | Bit-exact `zstd(bytes_k ^ bytes_{k+1})` |

## Three Real Systems Lessons Caught Live

### 1. Granular `wake_up(tags=["weights"])` Unlocks Zero-Copy Sync on 12 GB VRAM
You cannot hold full vLLM weights + full KV cache + trainer weights simultaneously on a 12 GB card. Calling `wake_up(tags=["weights"])` **before** waking `kv_cache` puts only `3.21 GiB` (vLLM weights) + `3.47 GiB` (LoRA trainer) = `6.68 GiB` on GPU at once. Streaming `iter_hf_weights(model)` as a generator (instead of `list(...)`, which OOMed by materializing a 3rd `3.21 GiB` copy!) moves all 311 tensors GPU-to-GPU in **`119.3 ms`**.

*(WSL2 driver finding: Windows WDDM rejects cross-process `cuIpcOpenMemHandle_v2` with `CUDA_ERROR_INVALID_HANDLE (400)`. Our `IPCWeightSyncer` targets native Linux/H100 while `sync_in_memory_gpu` gives identical zero-host-copy transfers in-process on WSL2.)*

### 2. LoRA Hot-Swap Makes Weight Sync Disappear (`0.88%` of Step)
Base weights never change during LoRA RL. On 12-step Countdown-4, keeping `vLLM` (`gpu_util = 0.48`) and the packed trainer co-resident eliminated `sleep()` and CPU offload completely: each step exported only `33.3 MiB` in **`37.1 ms`**, cutting Countdown-4 step time from `~40 s` (R1 Disk) down to **`4.45 s` (`0.88%` weight sync!)**.

### 3. Why Baseten's XOR + `zstd` Delta Shines Specifically at RL Learning Rates
After one real FullFT RL AdamW step on `Qwen/Qwen3-0.6B` (`1,136.88 MiB` BF16):
- At **`lr = 1e-6`**, **`99.394%` of BF16 bytes were bit-identical**. XOR turned them into `0x00` runs that `zstd` crushed to **`18.51 MiB` (`1.628%` of raw size)** with **`bit_exact = True`** across all 311 tensors.
- At **`lr = 1e-5` (`10x` larger step)**, identical bytes dropped to `95.128%` and the compressed delta grew `5.5x` to **`101.94 MiB` (`8.966%`)**.
- **Trade-off:** XOR delta saves `61x` network bandwidth for FullFT over slow Ethernet/WAN links; LoRA hot-swap stays `33 MiB` regardless of LR.

## End-to-End Result (`R2 -> R3`)

Total synthetic step time collapsed from **`97.08 s` -> `20.67 s` (`5.00x` faster than R0)**, cutting weight sync from `79.3%` to `6.1%` and exposing the **`67.8%` (`14.01 s`) straggler bubble**.

---

Previous: [2. Sleep(L2), 1D Packing, and LoRA](02-sleep-packing-and-lora.md) | Next: [4. Train-Inference Mismatch Forensics](04-mismatch-forensics.md)
