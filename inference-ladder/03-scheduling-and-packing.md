---
title: 3. Continuous Batching & Chunked Prefill
---

# 3. Continuous Batching & Chunked Prefill

!!! info "Coming soon"
    I'm still writing and reviewing this section. Check back soon, or read [1. Introduction](01-introduction.md) and browse the code on [GitHub](https://github.com/elvern18/inference-ladder).

**What this section will cover:** how continuous batching cuts serve TTFT `39×` (`1,964 ms → 50.0 ms`), how `512`-token chunked prefill caps worst-case decode pauses at `28.4 ms`, and how 1D batch packing eliminates `[PAD]` waste (`inference_ladder/scheduler.py`, `inference_ladder/batch.py`).
