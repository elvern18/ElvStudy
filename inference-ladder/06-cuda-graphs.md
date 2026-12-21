---
title: 6. CUDA Graphs
---

# 6. CUDA Graphs

!!! info "Coming soon"
    I'm still writing and reviewing this section. Check back soon, or read [1. Introduction](01-introduction.md) and browse the code on [GitHub](https://github.com/elvern18/inference-ladder).

**What this section will cover:** bucketed CUDA graphs plus the dummy page trick (`#n_pages`) to replay ~2,000 Python launches in 1 GPU call, cutting decode TPOT `3.39×` from `23.67 ms` to `6.99 ms` (`inference_ladder/graphs.py`, `inference_ladder/runner.py`).
