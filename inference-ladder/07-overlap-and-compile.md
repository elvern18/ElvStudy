---
title: 7. Overlap & torch.compile
---

# 7. Overlap Scheduling & torch.compile

!!! info "Coming soon"
    I'm still writing and reviewing this section. Check back soon, or read [1. Introduction](01-introduction.md) and browse the code on [GitHub](https://github.com/elvern18/inference-ladder).

**What this section will cover:** hiding CPU dispatch latency with async overlap scheduling (`6.99 → 6.66 ms`) and breaking the elementwise kernel boundary wall with `torch.compile` (`6.66 → 4.80 ms`, `1,740.9 tok/s` burst) (`inference_ladder/engine.py`, `inference_ladder/runner.py`, `inference_ladder/model/ops.py`).
