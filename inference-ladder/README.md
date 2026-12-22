# inference-ladder

Building a paged LLM inference engine (`Qwen/Qwen3-0.6B`, BF16) from scratch in pure Python, PyTorch, and Triton. Measured every optimization cumulatively on one RTX 4070 SUPER.

- **Results:** `29.8 → 1,740.9 tok/s`, ~85% of vLLM `0.34.0`
- **Code:** [github.com/elvern18/inference-ladder](https://github.com/elvern18/inference-ladder)
- **Interactive Architecture Explorer:** [Explore the engine visually ↗](explorer.html){ target="_blank" } *(step through one prompt across CPU, PCIe, GPU VRAM & SRAM, hover any component, and toggle optimizations)*
- **Start reading:** [1. Introduction](01-introduction.md)

## Sections

| # | Section | Status |
| ---: | --- | --- |
| 1 | [Introduction: Architecture, Roofline & Results](01-introduction.md) | Published |
| 2 | [Paged KV Cache](02-paged-kv-cache.md) | Coming soon |
| 3 | [Continuous Batching & Chunked Prefill](03-scheduling-and-packing.md) | Coming soon |
| 4 | [Prefix Caching](04-prefix-caching.md) | Coming soon |
| 5 | [Triton Paged Attention](05-triton-paged-attention.md) | Coming soon |
| 6 | [CUDA Graphs](06-cuda-graphs.md) | Coming soon |
| 7 | [Overlap Scheduling & torch.compile](07-overlap-and-compile.md) | Coming soon |
| 8 | [HTTP Server & Race vs vLLM](08-http-server-and-vllm-race.md) | Coming soon |
