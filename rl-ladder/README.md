# rl-ladder

Building a profiled RL-at-scale systems and train-inference mismatch engine (`Qwen/Qwen3-1.7B` + `Qwen/Qwen3-0.6B`) from scratch in pure PyTorch and `vLLM 0.34.0` (zero `TRL`, `PEFT`, or `veRL`). Measured every optimization cumulatively on one RTX 4070 SUPER (`USD 0`), plus a live local async HTTP pool and a dry-run-verified `4x H100` race blueprint.

- **Results:** `103.43 s -> 16.08 s/step` (`6.43x`), `1.63%` XOR+`zstd` FullFT sync, `59x` tighter FP16 mismatch (`0.00%` clip)
- **Code:** [github.com/elvern18/rl-ladder](https://github.com/elvern18/rl-ladder)
- **Start reading:** [1. The 4-Bucket RL Bottleneck](01-the-4-bucket-bottleneck.md)

## Sections

| # | Section | Status |
| ---: | --- | --- |
| 1 | [The 4-Bucket RL Bottleneck (R0 -> R4b)](01-the-4-bucket-bottleneck.md) | Published |
| 2 | [Colocated sleep(L2), 1D Packing & LoRA Without Regret (R1 + R2)](02-sleep-packing-and-lora.md) | Published |
| 3 | [The 4-Way Weight Sync Spectrum (R3)](03-weight-sync-spectrum.md) | Published |
| 4 | [Train-Inference Mismatch Forensics (R4 + R5)](04-mismatch-forensics.md) | Published |
| 5 | [Breaking the 71.8% Straggler Bubble: Async & Race (R6 + R7)](05-disaggregated-async-and-race.md) | Published |
