---
title: 4. Prefix Caching
---

# 4. Prefix Caching

!!! info "Coming soon"
    I'm still writing and reviewing this section. Check back soon, or read [1. Introduction](01-introduction.md) and browse the code on [GitHub](https://github.com/elvern18/inference-ladder).

**What this section will cover:** hash-chain LRU prefix caching across 16-token pages, dropping warm TTFT to `35.1 ms` on shared system prompts without reducing peak concurrency (`inference_ladder/kv/prefix.py`, `inference_ladder/kv/blocks.py`).
