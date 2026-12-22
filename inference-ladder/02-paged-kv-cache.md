---
title: 2. Paged KV Cache
---

# LLM Inference Engine From Scratch: Paged KV Cache

## Introduction

You might think that storing model weights takes up most of the GPU memory during inference, but in high-concurrency serving workloads, the KV cache can actually become the dominant memory consumer.

Unlike model weights, which are static and shared across requests at inference time, KV cache grows dynamically with the number of concurrent sequences and their context lengths.

Hence, caching the intermediate Key (K) and Value (V) tensors for active requests COULD consume more VRAM than the model weights themselves.

In [Section 1](01-introduction.md), the roofline showed why batching matters so much during decode. In this section, we go deeper into the fundamental building block of inference engines: Paged KV cache.

## TLDR

![TLDR: KV Cache and Paging in one picture](images/fig2-01-tldr.png)

*TLDR: KV Cache and Paging in one picture*

- **KV Cache:** Cache the Key (`K`) and Value (`V`) states
    - **Problem:** An LLM predicts token `i+1` given past tokens `0..i`, so naive decoding recomputes the `K` and `V` matrices in attention for every token decoded
    - **Solution:** Compute each token's `K` and `V` vectors once (since they do not depend on future tokens in the sequence), save them in GPU VRAM, and reuse them later instead of recomputing `K` and `V`
- **Paging:** Use virtual pages to allocate KV cache memory dynamically (idea borrowed from paging in OS)
    - **Problem:** Naive KV caching reserves one giant contiguous slot per request upfront, resulting in internal and external fragmentation
    - **Solution:** Slice the KV cache into smaller virtual pages, allocating memory dynamically as the sequence grows

## Problem: Naive Decoding Recomputes K and V

![Naive Recompute vs KV Cache](images/fig2-02-kv-cache-steps.png)

*Naive Recompute vs KV Cache*

- When an LLM predicts the next token `t[i+1]`, attention multiplies the current token's Query (`q_i`) against the Key (`K`) and Value (`V`) vectors of every earlier token `t[0..i]` across all 28 layers.
- When predicting the next token `t[i+2]`, attention needs the new `q_(i+1)` against the `K` and `V` of all `0..i+1` tokens (past `Q` vectors are never needed again).
- Because of causal attention, token `i` only looks at tokens `0..i` and never at future tokens. Once computed, its hidden state `h_i` and its K/V vectors (`k_i = h_i W_K`, `v_i = h_i W_V`) never change as later tokens arrive.
- Hence, KV caching saves these `K` and `V` vectors in VRAM, so we don't need to recompute previous tokens' `K` and `V` on every step.
- fyi: each token has its own `k_i` and `v_i` vector, which combine across tokens `0..i` to form the `K` and `V` matrices.

## Solution: KV Cache

Compute each token's `K` and `V` vectors once, save them in GPU VRAM, and reuse them on every later step.

Here is how it looks when an LLM request with `n` prompt tokens comes in (with `i` as the token index):

1. **Prefill (`n` tokens, `i = 0..n-1`):** Run the full prompt through all 28 layers once, compute `(k_i, v_i)` for every prompt token, and store them in VRAM. Only the last token (`i = n-1`) goes through `lm_head` to predict `t[n]`.
2. **Decode (1 new token `t[i]`, starting at `i = n`):** Feed only the single new token `t[i]` through the 28 layers to compute one new `(q_i, k_i, v_i)` per layer.
3. **Append to VRAM:** Save `(k_i, v_i)` at the end of that request's cache (`112 KiB` per token across all 28 layers of `Qwen3-0.6B` BF16).
4. **Attend over saved history:** Attention runs `q_i` against all cached `K` and `V` (`0..i`) in VRAM, outputs the hidden state for `t[i]`, and `lm_head` predicts `t[i+1]`.

## Problem with Naive KV Caching

Naive KV caching reserves one giant contiguous slot per request upfront. This causes internal fragmentation and external fragmentation:

- **Internal fragmentation:** Some requests are short while some are long. When we reserve a fixed `max_len` slot for every request, a short request still occupies and owns that full space, so the unused memory goes to waste.
- **External fragmentation:** When there is a spare contiguous slot between two requests that is too small to fit a new request, that memory space goes to waste.

![Internal and external fragmentation in contiguous KV cache](images/fig2-03-fragmentation.png)

*Internal and external fragmentation in contiguous KV cache*

## Solution: Paged KV Cache

Slice the KV cache into smaller virtual pages (of 16 tokens) and allocate them one at a time as a request grows, just like OS virtual memory.

Under the hood, as a request comes in:

![Paged KV cache under the hood](images/fig2-04-paged-kv-and-slot-math.png)

*Paged KV cache under the hood*

1. **Pre-allocate one flat VRAM pool at startup:** Allocate `K` and `V` once with shape `[num_layers, n_pages, page_size, num_kv_heads, head_dim]` (`total_kv_pool_bytes = 2 * num_layers * n_pages * page_size * num_kv_heads * head_dim * dtype_bytes`, where `2` is for K and V).
2. **Track page IDs on CPU (`BlockManager`):** Host RAM holds a `free_pages` queue and a small `block_table` list per request (`block_table[virtual_page_index] -> physical_page`).
3. **Claim pages on demand:** Whenever a request grows past a 16-token (`page_size`) boundary, `BlockManager` pops one free page and appends its ID to `seq.block_table`. Pages can sit anywhere out of order in VRAM, wasting at most 15 tokens (minimal internal fragmentation).
4. **Map each logical token to a flat GPU slot:** Mapping a token's logical position to a physical address is just `block_table[position // page_size] * page_size + (position % page_size)` (refer to the diagram above).
5. **Write new K and V straight into the flat VRAM slot:** View each layer flat as `[n_pages * page_size, num_kv_heads, head_dim]` (zero copy), then write the token's `(k, v)` directly into `k_flat[slot]` and `v_flat[slot]` (which also scales cleanly to writing a batch of tokens at once).

## Results

Measured in-process on `Qwen3-0.6B` (BF16) on an RTX 4070 SUPER across 400 prompts x 3 seeds (`1,024` input / `128` output tokens, greedy; online serve at `1.8 req/s`, burst with all prompts queued at once; `Base · naive` uses 32 prompts):

| Step | TTFT p50 | TPOT p50 | Burst tok/s | Max Reqs |
| --- | ---: | ---: | ---: | ---: |
| Base · naive | - | - | 29.8 | 8 |
| 1 · contiguous-kv | 2,190 ms | 28.12 ms | 441.4 | 14 |
| 2 · paged-kv | 1,964 ms | 25.94 ms | 426.0 | 53 |

Key takeaways:

- **Burst throughput increased 14.8x with KV caching** (`29.8 -> 441.4 tok/s`).
- **Max concurrency increased 3.8x with paging** (`14 -> 53` users)
- **Internal VRAM waste dropped from 72% to under 1.5%** (at most 15 wasted tokens per request).
- **Why burst stayed at `426.0 tok/s` for now:** PyTorch attention still copies scattered pages via `gather()` (`27.7 -> 60.6 ms` burst decode steps, fixed in Section 5), and static batching still causes ~2s TTFT (fixed next in Section 3).

---

## Conclusion

Paged KV caching is one of the fundamentals of inference engineering, used in almost every serving engine, and comes down to two simple ideas:

1. caching past computations (`K` and `V`)
2. breaking huge contiguous memory slots into smaller blocks allocated on demand.

Hope this helps !

- **Write-up:** [elvern18.github.io/ElvStudy/inference-ladder/](README.md)
- **Explorer:** [elvern18.github.io/ElvStudy/inference-ladder/explorer/](https://elvern18.github.io/ElvStudy/inference-ladder/explorer/){ target="_blank" }
- **Code:** [github.com/elvern18/inference-ladder](https://github.com/elvern18/inference-ladder)

**Next section:** [3. Continuous Batching & Chunked Prefill](03-scheduling-and-packing.md) *(coming soon)*
