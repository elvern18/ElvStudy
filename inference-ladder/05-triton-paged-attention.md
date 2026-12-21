---
title: 5. Triton Paged Attention
---

# 5. Triton Paged Attention

!!! info "Coming soon"
    I'm still writing and reviewing this section. Check back soon, or read [1. Introduction](01-introduction.md) and browse the code on [GitHub](https://github.com/elvern18/inference-ladder).

**What this section will cover:** writing a custom Triton paged-attention kernel that reads scattered 16-token blocks directly with online-softmax tiling, eliminating PyTorch `gather()` temp copies and jumping burst throughput to `1,306.6 tok/s` (`inference_ladder/kernels/paged_attention.py`, `inference_ladder/model/attention.py`).
