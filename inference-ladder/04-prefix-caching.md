---
title: Prefix Caching
---

# Prefix Caching

## Introduction

Real serving traffic repeats the same opening tokens across requests: shared system prompts, tool schemas, few-shot blocks, and multi-turn chat histories. When `N` users send the same opening context, recomputing its Key (`K`) and Value (`V`) tensors from scratch every time wastes prefill compute on identical work.

In [Section 3](03-scheduling-and-packing.md), continuous batching and chunked prefill kept requests flowing smoothly, yet every finished request still wiped its KV pages back to the free pool. In this section, we keep completed prompt pages alive in VRAM and reuse them across requests with Prefix Caching.

## TLDR

![TLDR: Prefix Caching](images/fig4-01-tldr.png)

*TLDR: Prefix Caching*

- **Prefix Caching:** Reuse completed prompt KV pages across requests that share the same opening tokens
    - **Problem:** Identical system prompts and chat histories recompute the same prefill K and V tensors on every request.
    - **Solution:** Index full KV pages by chained hashes, share matching pages via reference counts with zero VRAM copies, and keep finished pages in an `O(1)` LRU queue that evicts automatically when free pages run dry.

## Problem: Recomputing the Same Prompt Over and Over

![Why Causal Attention Needs Chained Hashes](images/fig4-02-why-hash-chains.png)

*Why Causal Attention Needs Chained Hashes*

- Across `N` users hitting the same chat or agent endpoint, prompts often start with identical tokens: system instructions, tool schemas, few-shot examples, or earlier chat turns.
- Without prefix caching, finishing a request immediately releases its KV pages. The next request with the exact same opening tokens starts from zero and burns full prefill compute to reproduce identical K and V vectors.
- Hashing each page in isolation does not work. Under causal attention, every token attends to all earlier tokens (`0..i`), so identical tokens in page 1 (`t[4..7]`) produce different K and V vectors if page 0 differs (`a[0..3]` vs `b[0..3]`).
- A cached KV page is only valid when both its own tokens and the entire preceding prefix match exactly.

## Solution: Hash-Chain Prefix Caching

Index every full KV page by a hash chain, share matching pages with zero copies, and let idle cached pages stay in VRAM until new requests need the space.

Here is how prefix caching works step by step on a small example (`page_size = 4`, an `8`-token shared prefix, and a `5`-token unique suffix = `13` prompt tokens):

![Prefix Caching Under the Hood: Steps 1 to 5](images/fig4-03-prefix-cache-under-the-hood.png)

*Prefix Caching Under the Hood: Steps 1 to 5*

1. **Chain page hashes:** Hash each full page from the previous page's hash plus its tokens (`H_i = hash(H_{i-1}, tokens)`, starting from `None` on page 0). Any change in an earlier page alters every downstream hash. A bidirectional index maps each hash to its physical page and checks exact `(prev, tokens)` equality on every hit, so a rare hash collision safely falls back to recompute.
2. **Track pages across three pool states:** Every physical page sits in one state: **active** (reference count `>= 1`, pinned by live requests, never evicted), **cached** (reference count `0`, valid K and V kept in an LRU queue), or **free** (blank). After `Req A` finishes its `13`-token prompt, its full pages (`P11`, `P14`, `P6`) sit in cached while its partial tail (`P9`) returns to free.
3. **Match on arrival and leave the last token uncached:** When `Req B` arrives with `t[0..7]` plus unique suffix `u[8..12]`, the page manager walks from page 0 and stops at the first miss. It attaches `P11` and `P14` straight to `Req B`'s page table with zero copies and increments their reference counts (moving cached to active, or bumping `1 -> 2` if another live request already shares them), skipping `8` of `13` tokens. Matching caps at `(prompt_len - 1) // page_size` pages so at least one prompt token always runs prefill and emits logits to sample the first output token.
4. **Prefill the suffix and index full pages only:** `Req B` pops `P18` and `P21` from free and prefills only `u[8..12]` (`5` tokens) against cached `P11` and `P14`. After the step, full page `P18` (`4/4` tokens, immutable) is indexed, while partial tail `P21` (`1/4` tokens) is skipped because decode will keep writing into its open slots.
5. **Release to LRU and evict only when free runs dry:** When `Req B` finishes, reference counts drop. Pages hitting `0` move to the newest end of cached if indexed (`P11`, `P14`, `P18`), or straight to free if partial (`P21`). New allocations always pop free first; only when free empties does the oldest cached page evict in `O(1)` time and drop from the index, so cold traffic loses zero capacity.

## Results

Measured in-process on `Qwen3-0.6B` (BF16) on an RTX 4070 SUPER (`54,416` KV tokens across `3,401` pages of `16` tokens) across 400 random prompts x 3 seeds (`1,024` input / `128` output tokens, greedy; online serve at `1.8 req/s`, burst with all 400 queued at once). Both rows below use the fast Triton paged-attention kernel covered in Section 5 so the cold-traffic comparison stays clean:

| Step | TTFT p50 | TPOT p50 | Burst tok/s | Max Reqs |
| --- | ---: | ---: | ---: | ---: |
| 5 · triton-paged | 87.8 ms | 23.53 ms | 1,306.6 | 50 |
| 6 · prefix-cache | 89.0 ms | 23.67 ms | 1,310.0 | 50 |

Key takeaways:

- **Shared prefixes hit `35.1 ms` warm TTFT (`927.6 tok/s` at `8.0 req/s`):** On a `512`-token prompt with `75%` shared prefix (`24` of `32` pages cached), three-quarters of prompt tokens skip prefill completely (`48.5 ms` p99 TTFT).
- **Zero cold-traffic penalty:** On random unique prompts with no hits, latency and burst throughput stay flat because CPU hashing takes microseconds.
- **Zero lost concurrency:** Idle cached pages evict in `O(1)` LRU order the moment free pages run out, holding peak concurrency steady under burst load.
- **Zero extra VRAM copies:** Concurrent requests sharing a prefix point at the exact same physical pages via reference counts.

---

## Conclusion

Prefix caching removes redundant prefill work across repeated prompts with two simple ideas:

1. index every full KV page by a chained hash of its tokens and entire preceding prefix, verified by exact token equality
2. keep finished prefix pages in an `O(1)` LRU queue that yields immediately when active requests need VRAM.

Hope this helps !

- **Write-up:** [elvern18.github.io/ElvStudy/inference-ladder/](README.md)
- **Explorer:** [elvern18.github.io/ElvStudy/inference-ladder/explorer/](https://elvern18.github.io/ElvStudy/inference-ladder/explorer/){ target="_blank" }
- **Code:** [github.com/elvern18/inference-ladder](https://github.com/elvern18/inference-ladder)

**Next section:** [5. Triton Paged Attention](05-triton-paged-attention.md) *(coming soon)*
