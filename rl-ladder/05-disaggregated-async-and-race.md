# 5. Breaking the `71.8%` Straggler Bubble: Disaggregated Async & Race (`R6 + R7`)

## Problem

After `R4b` (`vLLM` + `sleep(L2)` + 1D packing + LoRA hot-swap + Ada FP8 + FP8 KV), total synthetic step time dropped **`6.43x`** (`103.43 s -> 16.08 s`). Yet look inside that `16.08 s`:
- Rollout active: `3.12 s` (`19.4%`)
- Train: `1.38 s` (`8.6%`)
- Weight sync: `0.036 s` (`0.2%`)
- **Straggler bubble: `11.55 s` (`71.8%`!)**

No single-GPU synchronous optimization can touch that `71.8%` bubble. As long as the trainer waits at a lockstep barrier for the longest trajectory in a batch, 90% of slots sit idle.

![Disaggregated async pool and R7 race blueprint](images/05-async-disaggregated-pool.png)

## Disaggregated Async Architecture (`R6`)

Modern RL stacks (`AReaL`, `prime-rl`, `slime`, `SkyRL`) split the fleet into two pools matching the ~75/25 rollout-to-trainer compute ratio (on `4x H100`: **`3 Rollout GPUs + 1 Trainer GPU`**):

1. **Rollout Pool:** Streams completions continuously over HTTP into a **Bounded Staleness Queue**.
2. **Staleness Guard (`v_train - v_traj <= D`):** Enforces a hard off-policyness bound (`D in {0, 1, 2, 4}`), dropping expired trajectories so updates stay near on-policy.
3. **Trainer Pool + Async Push:** Consumes ready packed batches non-stop and pushes `theta_{k+1}` back over NVLink NCCL / LoRA hot-swap / XOR delta.

## Live 1-GPU HTTP Trade-Off Test (`wait` vs. `/abort` vs. `AReaL` Partial Rollouts)

Before renting any cloud GPUs, we booted a real `vllm serve Qwen/Qwen3-1.7B` HTTP server locally on the RTX 4070 SUPER (`USD 0`) and drove our `asyncio + httpx` pool ([`live_pool.py`](https://github.com/elvern18/rl-ladder/blob/main/rl_ladder/async_engine/live_pool.py)) on the exact bimodal `9 x 256 + 1 x 2,048` batch:

| Policy | Wall Time | Useful `tok/s` | Completed / Aborted | Partial Resumes | Mean Completed Len | Trade-Off Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`wait`** (sync barrier) | `18.04 s` | `241.3` | `10 / 0` | `0` | `435.2` | Unbiased, but 9 slots stall `15.7 s` |
| **`abort`** (`/abort` at 85% quorum) | **`2.35 s`** (`7.68x`!) | **`981.0`** (`4.07x`!) | `9 / 1` | `0` | **`256.0`!** | Destroys bubble, **but kills 100% of long chains (length bias!)** |
| **`partial`** (`AReaL` chunk=512) | `17.83 s` (`-0.21 s`) | `244.1` | `10 / 0` | **`3`** (`v0..v3`) | **`435.2`** | Short seqs ship in `~2.3 s`; straggler resumes across `v0..v3` with **0 length bias** |

**Subtle bug caught in our unit tests:** On a multi-version partial rollout spanning `v0 -> v1 -> v2 -> v3`, tagging the trajectory with its **head** version (`v0`) caused `BoundedStalenessQueue(D = 2)` to drop every long trajectory at completion! Real `AReaL` checks the **tail** version (`v3`) for queue freshness while keeping exact per-token `token_versions` so `mask_stale_tokens()` masks only the stale prefix (in our dry-run sweep, stale-prefix masking drops monotonically from `26.7%` at `D=0` -> `19.1%` at `D=2` -> `11.4%` at `D=4`).

## Ready for the `4x H100` Burst (`R6 + R7`)

Matched `3 Rollout + 1 Trainer` configs for both [`prime-rl`](https://github.com/elvern18/rl-ladder/blob/main/rl_ladder/bench/race_configs/prime_rl_4xh100.toml) and [`AReaL`](https://github.com/elvern18/rl-ladder/blob/main/rl_ladder/bench/race_configs/areal_4xh100.yaml) plus [`run_4xh100_burst.sh`](https://github.com/elvern18/rl-ladder/blob/main/rl_ladder/bench/race_configs/run_4xh100_burst.sh) are dry-run verified locally (`--dry-run` exit `0`), ready for a single ~2-2.5 hr burst (`~USD 20-35`) whenever we launch on `4x H100`.

---

Previous: [4. Train-Inference Mismatch Forensics](04-mismatch-forensics.md) | [Series Home](README.md)
