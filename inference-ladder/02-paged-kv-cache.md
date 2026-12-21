---
title: 2. Paged KV Cache
---

# 2. Paged KV Cache

!!! info "Coming soon"
    I'm still writing and reviewing this section. Check back soon, or read [1. Introduction](01-introduction.md) and browse the code on [GitHub](https://github.com/elvern18/inference-ladder).

**What this section will cover:** why naive decoding stalls at `29.8 tok/s`, why fixed-slot KV caches cap out at `14` concurrent requests, and how 16-token paging (`inference_ladder/kv/cache.py`, `inference_ladder/kv/blocks.py`) lifts concurrency to `53` requests with under `1.5%` memory waste.
