---
title: 1. Introduction
---

# LLM Inference Engine From Scratch: Introduction

The moment LLM inference actually clicked for me wasn't reading a paper or skimming vLLM's codebase. It was watching a GPU sit mostly idle while Python spent ~20 ms yelling 2,000 tiny kernel launches at it.

To really understand what happens under the hood, I built an [LLM inference engine from scratch](https://github.com/elvern18/inference-ladder) in pure Python, PyTorch, and Triton (no C++ extensions, no vLLM or SGLang code) and measured every optimization cumulatively on an RTX 4070 SUPER — climbing from **29.8 → 1,740.9 tok/s (58.5×)** to **~85% of vLLM**.

This first section is a short cheat-sheet overview. It covers:

- what inference serving actually optimizes
- the system architecture
- how one request flows through the server and GPU over time
- where all optimizations live in the engine, plus the full benchmark table on one RTX 4070 SUPER.

We'll zoom into each component and optimization one by one in later sections.

## Inference Serving Objectives

An inference engine balances two competing goals: fast responses for one user and high throughput across many. Four metrics capture that trade-off:

- **TTFT (Time to First Token):** wait time before the first token streams back
- **TPOT (Time Per Output Token):** average time per generated token for one user
- **ITL (Inter-Token Latency):** every token-to-token gap
- **Throughput:** aggregate output tokens/sec across all active users.

### Roofline

Every GPU step does two things at once:

- **math** (compute)
- **moving bytes out of VRAM** (memory)

Whichever finishes slower sets the step's speed — making the operation either **compute-bound** or **memory-bound**.

![LLM inference roofline](images/00-roofline-prefill-decode.png)

*LLM inference roofline*

LLM inference has 2 main operations (prefill and decode):

- **Prefill** reads the whole prompt at once (load each weight once, reuse it across hundreds of tokens) → **compute-bound**, setting **TTFT**.
- **Decode** generates one token at a time (load all weights once, use them once) → **memory-bound**, setting **TPOT** and **ITL**. Batching users shares that single weight read, which is what scales **throughput**.

Because decode runs once per output token and sits mostly idle waiting on memory bandwidth, it is where most inference optimizations focus. So serving comes down to keeping the GPU fed across both phases without letting TTFT or ITL blow up.

## System Architecture

In practice, the server splits cleanly into three zones across CPU and GPU:

![System architecture](images/01-system-architecture.png)

*System architecture · [Open Interactive 2.5D Explorer ↗](https://elvern18.github.io/ElvStudy/inference-ladder/explorer/){ target="_blank" }*

From left to right,

- **API Layer (Thread 1):** handles HTTP sockets, turns text into token IDs, and streams text back.
- **Engine Runtime (Thread 2):** one dedicated CPU thread owns the scheduler, batch packer, and KV page tables.
- **GPU (across PCIe):** holds the model weights and the paged KV cache (saved attention state). Only tiny integer IDs cross PCIe, while all heavy tensors stay on the GPU permanently.

## One Request End-to-End

Following one request across those three zones shows how CPU and GPU stay busy together:

![One request end-to-end (UML)](images/02-one-request-end-to-end.png)

*One request end-to-end (UML)*

Time runs strictly top-to-bottom:

1. **Prefill:** Thread 1 tokenizes the prompt and drops token IDs into a queue. Thread 2 checks for cached prefix pages, allocates KV pages, and launches prefill on the GPU.
2. **Overlapped Decode Loop:** While the GPU generates token N, the CPU already queues token N+1 right behind it, thus keeping the GPU busy with minimal idle gaps.
3. **Finish & KV Release:** When the request hits EOS (end-of-sequence) or the user disconnects, its page locks are freed, while complete pages stay in GPU memory for the next request to reuse.

## Hardware Roofline & Cumulative Optimization Findings

Before touching code, measure the GPU's **ridge point** (peak compute ÷ memory bandwidth):

On an RTX 4070 SUPER,

- **Peak BF16 compute: 67.5 TFLOPS**
- **Memory bandwidth: 422.4 GB/s**
- **Chip ridge point:** 67.5 TFLOPS / 422.4 GB/s ≈ **160 FLOPs/Byte** — anything below this is memory-bound.
- **Single-user decode floor:** Qwen3-0.6B (BF16) reads **1.19 GB** of weights per token at ~1 FLOP/Byte (far below 160), setting a hard physics floor of **1.19 GB / 422.4 GB/s = 2.82 ms/tok**.

That roofline exposes two gaps to close:

- **Reach the 2.82 ms/tok floor (per-user latency):** Plain PyTorch with a basic KV cache still takes **28.12 ms/tok** (~10× slower than physics) because of temporary memory copies and Python kernel launches.
- **Climb the slope (server throughput):** Because 1 user uses only ~1 of the chip's 160 FLOPs/Byte, fitting more concurrent users (from **8** in naive PyTorch up to **50**) multiplies total server throughput (**29.8 → 1,740.9 tok/s**).

Here are the nine optimizations stacked cumulatively on the exact same weights:

1. **Contiguous KV cache:** save each past token's attention state in GPU memory instead of recomputing the whole prompt on every new token.
2. **Paged KV cache:** slice that cache into 16-token blocks (like OS virtual memory) so short prompts stop wasting slots reserved for long ones.
3. **Continuous batching:** swap finished requests out and waiting ones in after every single token instead of waiting for the whole batch to finish.
4. **Chunked prefill:** split long prompts into 512-token slices so one huge prompt can't stall tokens streaming to everyone else.
5. **Triton paged attention:** a custom GPU kernel that reads scattered KV blocks directly, cutting out PyTorch's slow temporary memory copies.
6. **Prefix caching:** hash completed prompt blocks so requests sharing the same system prompt skip recomputing it.
7. **CUDA graphs:** record the full 28-layer decode step once and replay ~2,000 Python launches in a single GPU call.
8. **Overlap scheduling:** queue the next GPU step on CPU while the GPU is still running the current one, hiding Python overhead.
9. **torch.compile fusion:** merge tiny back-to-back math ops into single kernels so tensors stay in fast on-chip SRAM instead of round-tripping to VRAM.

![Where the 9 optimizations live](images/01b-where-optimizations-live.png)

*Where the 9 optimizations live*

Measured in-process on `Qwen3-0.6B` (BF16) across 400 prompts × 3 seeds (`1,024` input / `128` output tokens, greedy; online serve at `1.8 req/s`, burst with all 400 queued at once):

| Step | TTFT p50 | TPOT p50 | Burst tok/s | Max Reqs |
| --- | ---: | ---: | ---: | ---: |
| Base · naive | – | – | 29.8 | 8 |
| 1 · contiguous-kv | 2,190 ms | 28.12 ms | 441.4 | 14 |
| 2 · paged-kv | 1,964 ms | 25.94 ms | 426.0 | 53 |
| 3 · continuous | 50.0 ms | 26.33 ms | 639.1 | 53 |
| 4 · chunked-prefill | 96.2 ms | 26.44 ms | 58.5\* | 50 |
| 5 · triton-paged | 87.8 ms | 23.53 ms | 1,306.6 | 50 |
| 6 · prefix-cache | 89.0 ms | 23.67 ms | 1,310.0 | 50 |
| 7 · cuda-graphs | 78.0 ms | 6.99 ms | 1,374.4 | 50 |
| 8 · overlap | 76.6 ms | 6.66 ms | 1,431.2 | 50 |
| 9 · compile | 66.1 ms | 4.80 ms | 1,740.9 | 50 |

*\* On 400-prompt chunked bursts, PyTorch `gather()` allocates varying-size temp buffers across all 28 layers every step and thrashes the CUDA allocator (`58.5 tok/s`, while online serve stays `26.44 ms`). Step 5's in-place Triton kernel removes those allocations immediately (`1,306.6 tok/s`).*

*Two workload-specific wins don't show up on random prompts: Step 4 caps worst-case decode pauses at **28.4 ms** when a 3,072-token prompt arrives, and Step 6 drops warm TTFT to **35.1 ms** on shared system prompts.*

Putting an OpenAI-compatible HTTP/SSE server in front and comparing against **vLLM 0.34.0** with the exact same `vllm bench serve` client and identical `54,400`-token KV cache (**inference-ladder** vs **vLLM**):

- **Burst throughput: 1,537.8 vs 1,815.0 tok/s** (**84.7%** of vLLM), with **30% tighter p99 ITL** (`41.0` vs `58.9 ms`).
- **Single-user decode: 4.07 vs 3.73 ms** TPOT (within **9.1%**), lower p99 ITL (`5.2` vs `5.6 ms`).
- **Steady online serve (1.8 req/s): 229.7 vs 229.8 tok/s** (exact tie).

---

## Conclusion

Production engines like vLLM and SGLang go much deeper — quantization, speculative decoding, multi-GPU parallelism, and custom C++/CUDA kernels. Still, fundamentals in pure Python and Triton already carry you from `29.8 tok/s` to **~85% of vLLM**.

**Code:** [github.com/elvern18/inference-ladder](https://github.com/elvern18/inference-ladder)

**Next section:** [2. Paged KV Cache](02-paged-kv-cache.md) *(coming soon)*
