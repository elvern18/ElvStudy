---
title: Continuous Batching & Chunked Prefill
---

# Continuous Batching & Chunked Prefill

## Introduction

Fitting `N` concurrent users into GPU VRAM does not automatically make serving fast. If the engine waits for the slowest request in a batch to finish before admitting anyone new, finished slots sit idle while waiting users stall in the queue.

Even when requests swap in continuously, one long prompt arriving mid-serve can still freeze active token streams until its full prefill finishes.

In [Section 2](02-paged-kv-cache.md), Paged KV Cache solved VRAM capacity so many concurrent users can fit on one GPU. In this section, we look at how an inference engine schedules and packs those requests together: Continuous Batching and Chunked Prefill.

## TLDR

![TLDR: Continuous Batching and Chunked Prefill in one picture](images/fig3-01-tldr.png)

*TLDR: Continuous Batching and Chunked Prefill in one picture*

- **Continuous Batching:** Swap finished requests out and waiting ones in after every token step
    - **Problem:** Static batching holds finished slots idle until the slowest request in the batch ends, wasting GPU capacity and stalling waiting users.
    - **Solution:** Re-schedule after every single token step and pack mixed prefill and decode tokens end-to-end in 1D with zero `[PAD]` waste.
- **Chunked Prefill:** Cap each GPU step with a fixed token budget and slice long prompts across steps
    - **Problem:** Under naive continuous batching, one long prompt runs all at once in a single step, freezing inter-token latency (ITL) for every active decode user.
    - **Solution:** Limit the total tokens processed per forward pass, running active decodes first and letting long prompts ride in small slices alongside them.

## Problem: Static Batching Stalls the Queue

![Static Batching vs. Continuous Batching](images/fig3-02-static-vs-continuous.png)

*Static Batching vs. Continuous Batching*

- Under static batching, the engine groups a fixed batch of requests and refuses to admit anyone from the waiting queue until every running request finishes.
- Because real requests finish at very different output lengths, early finishers leave their batch slots sitting idle while waiting for the slowest request to hit EOS or `max_tokens`.
- Any new user arriving right after a batch launches is stuck behind that batch-drain wall before prefill can even start.

## Solution: Continuous Batching

Continuous batching swaps finished requests out and waiting requests in after every single token step instead of waiting for the entire batch to drain (a token step is one GPU step).

Here is how continuous batching works with scheduling and batch packing:

1. **Swap at every token boundary:** After each GPU step, the engine checks each newly sampled token on CPU for an EOS token or `max_tokens` limit. The moment any request finishes, it leaves the running batch and its KV pages are freed back to the pool, letting the next waiting request enter on the very next forward pass.
2. **Why mixing prefill and decode breaks 2D batches:** Swapping mid-batch mixes active decodes of `1` token each with newly admitted prefills of many tokens in the same pass. A naive 2D matrix must pad every short decode row with zeros up to the longest prefill, wasting memory space and compute.
3. **Pack active tokens into 1D with zero padding:** Every Transformer layer except Attention (`RMSNorm`, `Q/K/V/O`, `RoPE`, `MLP`, `lm_head`) runs independently per token row and does not care which request a token belongs to. So the engine concatenates active tokens end-to-end into flat 1D arrays (`token_ids`, `positions`, and KV slot indices) with zero padding.
4. **Separate requests with tiny metadata arrays:** Alongside the 1D arrays, the engine passes `cu_seq_q` to mark each request's slice fences and `context_lens` for each request's total cached plus new keys so Attention keeps requests isolated. It also passes `last_rows` so `lm_head` only projects each request's final token instead of every packed row.

![Mixing Prefill and Decode: 2D Padding vs. 1D Packing](images/fig3-03-1d-zero-padding-packing.png)

*Mixing Prefill and Decode: 2D Padding vs. 1D Packing*

## Problem with Naive Continuous Batching: Long Prompts Freeze Active Streams

Naive continuous batching removes batch-drain waits, but admitting an uncapped prompt creates a new latency stutter:

- When a long prompt arrives while other users are decoding, an uncapped scheduler packs all of its prompt tokens into one giant forward pass alongside the active decodes.
- Because every running request waits for that shared step to finish, active users see their token streams pause until the entire prompt completes.
- As prompts grow longer, those pauses spike inter-token latency (ITL) for every user currently reading an answer.

![Naive continuous batching waits on long prefills](images/fig3-04-prefill-stall.png)

*Naive continuous batching waits on long prefills*

## Solution: Chunked Prefill

Cap every GPU step with a fixed token budget, slicing long prompts into small chunks that piggyback on the same model-weight read as active decodes.

![Chunked Prefill Under the Hood: Steps 1 to 5](images/fig3-05-scheduler-under-the-hood.png)

*Chunked Prefill Under the Hood: Steps 1 to 5*

We have three tiers of scheduling priorities in descending order (the explanation below refers to the illustration above):

1. **Tier 1: Active decodes (requests already in the decode stage):** Every active decoding request gets `1` token first so live streams stay smooth. In our illustration, `Req A` and `Req B` take `2` tokens, leaving `8`. If free KV pages run out, the scheduler evicts the newest running request via LIFO preemption, frees its pages, and moves it to the front of the waiting queue with its generated tokens kept intact for later recomputation.
2. **Tier 2: Active prefill chunks (requests already midway through prefill):** Any running request still mid-prompt, or a preempted request recomputing, already holds KV pages. It takes up to the remaining token budget and available page room before admitting new work. Here `Req C` takes its final `3` prompt tokens, leaving `5`.
3. **Tier 3: Waiting requests (requests in the queue that have not prefilled yet):** If budget and KV pages allow, the scheduler peeks the oldest waiting request and checks whether its first chunk fits. If free pages are too tight, it leaves the request at the front of the queue and stops admitting until pages free up. In our illustration, `Req D` takes its first `5` of `14` tokens, filling the budget while `Req E` waits.
4. **Pack and run one shared forward pass:** The scheduler packs all scheduled decodes and prefill chunks into one zero-padding 1D batch of `10` tokens. All four requests share a single read of the model weights, and `lm_head` only projects `last_rows = [0, 1, 4, 9]`.
5. **Hold back sampling on mid-prompt chunks:** Every chunk writes its K and V vectors into VRAM, but only requests that finished their prompt or decode step sample a next token. `Req A`, `Req B`, and `Req C` all sample, while `Req D` at `5` of `14` tokens skips sampling and picks up its remaining tokens on the next step.

## Results

Measured in-process on `Qwen3-0.6B` (BF16) on an RTX 4070 SUPER (`54,400` KV tokens, `token_budget = 512` for chunked prefill) across 400 prompts x 3 seeds (`1,024` input / `128` output tokens, greedy; online serve at `1.8 req/s`, burst with all 400 queued at once):

| Step | TTFT p50 | TPOT p50 | Burst tok/s | Max Reqs |
| --- | ---: | ---: | ---: | ---: |
| 2 · paged-kv | 1,964 ms | 25.94 ms | 426.0 | 53 |
| 3 · continuous | 50.0 ms | 26.33 ms | 639.1 | 53 |
| 4 · chunked-prefill | 96.2 ms | 26.44 ms | 58.5\* | 50 |

Key takeaways:

- **Continuous batching cuts median TTFT by 39.3x and lifts burst throughput by 50%** by removing idle batch-drain waits.
- **Chunked prefill caps worst-case decode pauses at `28.4 ms`** when a `3,072`-token prompt arrives alongside 8 active decoding requests (`193.3 ms` long-prompt TTFT).
- **Serve p99 ITL tightens from `39.1 ms` to `34.3 ms`** under chunked prefill, trading a modest TTFT bump as prompts split across chunks.
- **Step 4's burst dip (`*`) comes from PyTorch `gather()`, not the scheduler:** mixing 50 decodes with variable chunks thrashes the CUDA allocator across 28 layers, and swapping in our Triton kernel in Step 5 jumps immediately to `1,306.6 tok/s`.

---

## Conclusion

Continuous batching and chunked prefill turn a paged KV pool into a responsive serving engine with two simple ideas:

1. swap finished requests out and waiting ones in after every token step, packed in 1D with zero padding
2. cap each step's token budget so long prompts share the GPU in slices instead of freezing active streams.

Hope this helps !

- **Write-up:** [elvern18.github.io/ElvStudy/inference-ladder/](README.md)
- **Explorer:** [elvern18.github.io/ElvStudy/inference-ladder/explorer/](https://elvern18.github.io/ElvStudy/inference-ladder/explorer/){ target="_blank" }
- **Code:** [github.com/elvern18/inference-ladder](https://github.com/elvern18/inference-ladder)

**Next section:** [4. Prefix Caching](04-prefix-caching.md) *(coming soon)*
