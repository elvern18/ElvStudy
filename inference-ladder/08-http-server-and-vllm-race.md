---
title: 8. HTTP Server & vLLM Race
---

# 8. HTTP Server & Race vs vLLM

!!! info "Coming soon"
    I'm still writing and reviewing this section. Check back soon, or read [1. Introduction](01-introduction.md) and browse the code on [GitHub](https://github.com/elvern18/inference-ladder).

**What this section will cover:** building the FastAPI + SSE front door around a single-owner engine thread, UTF-8 streaming holdback, and racing vLLM `0.34.0` head-to-head with an identical `54,400`-token KV cache (`84.7%` burst throughput at `30%` tighter p99 ITL) (`inference_ladder/server.py`, `bench/race.py`).
