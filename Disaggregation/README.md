# Disaggregation

## TLDR

**Disaggregation** runs the two phases of an LLM request on separate pools of GPUs: **prefill** reads the prompt, and **decode** writes the answer. The model's notes on the prompt, called the **KV cache**, travel from one pool to the other.

```txt
  COLOCATED                     DISAGGREGATED
  one pool does both jobs       two separate pools

  +----------------------+      +-----------+            +-----------+
  | GPU pool             |      | PREFILL   |  KV cache  | DECODE    |
  | prefill + decode,    |      | pool      | =========> | pool      |
  | taking turns         |      |           |            |           |
  +----------------------+      +-----------+            +-----------+
```

## Step 1: Every request has two phases

Every request runs **prefill** once, then **decode** once for each token of the answer. The two phases load the GPU in opposite ways.

```txt
    prompt                                                answer
      |                                                      ^
      v                                                      |
  +----------------------+                +--------------------------+
  | PREFILL              |   KV cache     | DECODE                   |
  | reads every prompt   | ============>  | writes 1 token per step; |
  | token in one pass    |                | each step re-reads the   |
  | -> builds KV cache   |                | weights + all the KV     |
  | -> first token       |                | -> tokens 2, 3, 4, ...   |
  +----------------------+                +--------------------------+
```

The **KV cache** is the model's notes. For every token it has seen, each layer stores a **key** (what the token is about) and a **value** (what it adds). Later tokens look back at these notes, and the cache grows by one entry per token.

```txt
  One step of work = read from memory, then do the maths.

  PREFILL  |read|==================== maths =====================|
           read the weights once, use them on every prompt token
           -> mostly maths: limited by COMPUTE

  DECODE   |========= read weights + KV cache =========|maths|
           read it all, use it on 1 new token per user
           -> mostly reading: limited by MEMORY BANDWIDTH
           -> users batched together share the same read,
              so decode wants big batches
```

|  | Prefill | Decode |
| --- | --- | --- |
| Job | Read the whole prompt | Write the answer |
| Runs | Once per request | Once per output token |
| Tokens per step | Many (the whole prompt) | One per user |
| Limited by | Compute | Memory bandwidth |
| Likes | Lots of maths power | Big batches, lots of memory |
| User feels it as | TTFT: time to first token | TPOT: time per output token |

## Step 2: Why one GPU doing both hurts

When one pool does both phases ("colocated" or "aggregated" serving), the phases get in each other's way, share one setup, and can't grow separately.

```txt
  ONE GPU, BOTH PHASES

  time --->  [d][d][d][PPPPPPPPPPPPPPPP][d][d][d][PPPPPPPP][d][d]
                      |<--- freeze --->|         |<freeze>|
                      every user's stream stops while a prompt is read

  P = prefill work    d = one decode step (+1 token for every user)
```

1. **They get in each other's way.** A long prefill pauses every user's stream. Busy decode also slows prefill, so new users wait longer for their first token.
2. **One setup for two jobs.** Prefill wants raw compute. Decode wants memory bandwidth, big batches and room for the KV cache. Parallelism, batch size and memory split can only suit one of them well.
3. **They can't grow separately.** Longer prompts and longer answers both mean adding GPUs that do both jobs.

The usual fix inside one pool is **chunked prefill**: cut long prompts into slices and mix them into the decode steps.

```txt
  CHUNKED PREFILL (the usual fix, still one GPU)

  time --->  [d+p][d+p][d+p][d+p][d][d][d+p][d+p][d]
             each step = decode for everyone + one slice of a prompt

  -> no long freezes, but every step gets a bit slower,
     and both phases still share one GPU and one setup
```

## Step 3: Split them into two pools

Give each phase its own pool of GPUs, and send each request's KV cache from the prefill pool to the decode pool.

```txt
                       +--------+
  user's request ----> | router |
                       +--------+
                           |
                           v
                 +-------------------+            +-------------------+
                 |   PREFILL POOL    |  KV cache  |    DECODE POOL    |
                 |  [P] [P] [P] [P]  | =========> |  [D] [D] [D] [D]  |
                 +-------------------+            +-------------------+
                                                            |
  user <--------- answer, streamed token by token ----------+
```

A request's journey:

1. The router picks a prefill GPU and a decode GPU for the request.
2. Prefill reads the prompt, builds the KV cache and makes the first token.
3. The KV cache is sent to the decode GPU.
4. Decode writes the rest of the answer and streams it to the user.
5. Optionally, the KV cache is saved to a shared cache, so a follow-up message can reuse it instead of recomputing it.

```txt
  prefill GPU  [PPPP][PPPPPPPPPPPPPPPP][PP][PPPPPP]
                    |                 |   |       |
                    v KV              v   v       v
  decode GPU   [d][d][d][d][d][d][d][d][d][d][d][d][d][d][d]
               streams never freeze
```

What you gain:

- **No interference.** Streams stay smooth, and the wait for the first token is more predictable.
- **Each pool gets its own setup.** Its own parallelism, batch size and memory split, even its own GPU type.
- **Each pool grows on its own.** Add prefill GPUs for longer prompts. Add decode GPUs for longer answers or more users.

## Step 4: The price is moving the KV cache

```txt
   PREFILL GPU                                     DECODE GPU
  +-----------+                                   +-----------+
  |     P     | ===============================>  |     D     |
  +-----------+   the whole prompt's KV cache     +-----------+
                  must arrive BEFORE decode
                  can carry on with the answer
```

How big is it? For standard attention:

$\text{KV cache size} = \text{prompt tokens} \times \text{KV bytes per token}$

$\text{KV bytes per token} = \text{layers} \times 2 \times \text{KV heads} \times \text{head size} \times \text{bytes per number}$

The 2 is one key plus one value. Models shrink the KV bytes per token in four main ways:

- **Fewer KV heads.** Many query heads share one key and value head (GQA, MQA).
- **A small compressed vector.** Store a compact summary instead of full keys and values (MLA).
- **Fewer bits per number.** 8-bit or 4-bit numbers instead of 16-bit.
- **Fewer entries.** Compress groups of tokens into one entry, keep only a recent window in some layers, or share KV across layers.

How long does the transfer take?

$\text{transfer time} = \dfrac{\text{KV cache size}}{\text{link bandwidth}}$

The trick is to hide it behind the prefill compute:

```txt
  (a) Send AFTER prefill finishes: the whole transfer adds to the wait

    prefill   [========= compute =========]
    transfer                               [=== send ===]
    decode                                               ^ starts
                                           |<---------->|
                                             extra wait

  (b) Send each layer AS SOON AS it is done: the transfer hides
      under the compute

    prefill   [ L1 ][ L2 ][ L3 ]  ...  [ Ln ]
    transfer        [1]   [2]   [3]   ...    [n]
    decode                                      ^ starts
                                             ^^^ the only extra wait
```

Two cases can't be hidden this way:

- **KV loaded from a cache.** If the KV comes from a store (say, an earlier turn of the chat) instead of fresh compute, there is nothing to hide behind. The whole transfer adds to the wait.
- **Traffic going back.** Decode may also write its new KV back to a shared store, using the same link.

## Step 5: Will the link keep up?

The link must carry the average flow of KV and still have room for bursts. One dial decides both: the **KV bytes per token**.

$\text{bytes to send per second} = \text{tokens prefilled per second} \times \text{KV bytes per token}$

$\text{link use} = \dfrac{\text{bytes to send per second}}{\text{link bandwidth}} \qquad \text{headroom} = \dfrac{1}{\text{link use}}$

```txt
  The link has a fixed size. Double the KV per token and you double
  the share of the link it needs.

             |<--------- link bandwidth --------->|
  plenty     |#####                               |  bursts fit easily
  tight      |#############################       |  bursts must wait
  saturated  |####################################|  no room left
  over       |####################################|######  spills over:
                                                           a queue grows
```

The **saturation point** is where link use reaches 100%. It sets the largest KV per token the link can handle:

$\text{max KV bytes per token} = \dfrac{\text{link bandwidth}}{\text{tokens prefilled per second}}$

```txt
  BELOW saturation: KV leaves as fast as it arrives

    prefill ---> [kv] ====== link ======> decode
                 nothing waits

  ABOVE saturation: KV arrives faster than it can leave

    prefill ---> [kv][kv][kv][kv][kv] ====== link ======> decode
                 ^ a waiting line that grows every second,
                   so the time to first token keeps rising
```

Rules of thumb:

- **Size the link for bursts, not the average.** Average use is often low. The link is there so one long prompt's KV arrives quickly.
- **Trouble starts before 100%.** The busier the link, the more often a transfer waits behind another one.
- **Headroom is how many times the KV per token could grow before the link fills.** Shrinking the KV per token buys headroom directly.

## Step 6: How far apart can the pools be?

The farther apart the two pools, the thinner the link between them, so the smaller the KV per token must be.

```txt
  where P and D sit       what carries the KV          link per GPU
  ---------------------   --------------------------   ------------
  same server             NVLink / NVSwitch            widest
  same datacenter         RDMA (InfiniBand, RoCE)      wide
  different datacenters   fiber / Ethernet between     narrow, and
                          buildings                    can be cut

  farther apart -> thinner link -> KV per token must be smaller
```

- **RDMA** is networking that lets one machine write straight into another machine's GPU memory, skipping the CPU. It is the usual link between pools inside one datacenter.
- Models with large, uncompressed KV caches need both pools on one fast network.
- Models with heavily compressed KV caches can use thinner links, even between buildings.
- **Why split across buildings at all?** One building runs out of power and space. Separate sites let you use GPUs wherever they are and grow each pool on its own. The cost is a longer link that can fail (next step).

## Step 7: More parts, more ways to fail

A disaggregated request needs the prefill pool, the link and the decode pool all working at once. So it has more ways to fail than a colocated one.

```txt
  COLOCATED        [ GPU pool ]                one part must work

  DISAGGREGATED    [ P pool ] ==== link ==== [ D pool ]
                   all three must work at the same moment
```

$\text{chance a request is served} = \text{P up} \times \text{link up} \times \text{D up}$

$\text{downtime} \approx \text{P down} + \text{link down} + \text{D down}$

The downtimes roughly add up, so the weakest part matters most. Over long distances, that is usually the link.

Ways to stay up:

- **Keep the pools close.** Shorter links fail less and add less delay.
- **Keep spare capacity.** If the link or one pool fails, the other side can run both phases, so requests are rerouted instead of dropped.
- **Use many small prefill and decode groups.** One failure then takes out a small slice, not everything.

```txt
  Link cut, with spare capacity kept in reserve:

    [ P pool ] ====== X ====== [ D pool ]
                               spare GPUs run prefill too,
                               so this side serves requests
                               end to end on its own

    -> requests are rerouted, not dropped
```

## Step 8: Balance the two pools

The number of prefill GPUs versus decode GPUs, the **P:D ratio**, should match the traffic. If it doesn't, one pool sits idle while the other becomes the bottleneck.

```txt
  LONG PROMPTS, SHORT ANSWERS          SHORT PROMPTS, LONG ANSWERS
  (summaries, RAG, agents with         (long-form writing,
   long context)                        long reasoning)

  [P][P][P][P] --> [D][D]              [P] --> [D][D][D][D][D]
  more prefill GPUs                    more decode GPUs
```

```txt
  too few prefill GPUs:  prompts queue -> TTFT rises,
                         decode GPUs sit idle

  too few decode GPUs:   batches overflow -> TPOT rises,
                         prefill GPUs sit idle
```

Setups are often written **xPyD**: x prefill units for every y decode units. Traffic changes during the day, so some systems move GPUs between the pools as it shifts.

## When is it worth it?

Disaggregation pays off in large deployments with strict latency targets. Small or simple setups are usually better off colocated.

```txt
  Big deployment with many GPUs? ------- no --> stay colocated
      | yes                                     (+ chunked prefill)
      v
  Strict targets for BOTH the
  first-token wait and streaming
  speed, or very mixed prompts?  ------- no --> colocated is simpler
      | yes
      v
  Link fast enough for the KV?   ------- no --> shrink the KV, or
      | yes                                     keep the pools closer
      v
  DISAGGREGATE
```

| Gains | Costs |
| --- | --- |
| No interference between the phases | A KV transfer on every request |
| Each pool tuned for its own job | Needs a fast link or a small KV cache |
| Each pool grows on its own | More parts: router, transfer, two pools |
| More predictable latency | The P:D ratio must follow the traffic |

## The whole story in one picture

Each step fixes the problem the step before it creates.

```txt
  Prefill and decode are different jobs
          |
          v
  On one GPU they get in each other's way
          |
          v
  Split them into two pools ..... disaggregation
          |
          v
  Price: each request's KV cache must travel
          |
          v
  Hide the transfer, size the link for bursts
          |
          v
  Smaller KV per token .......... pools can sit farther apart
          |
          v
  More parts that can fail ...... keep spare capacity
          |
          v
  Traffic shifts ................ rebalance the P:D ratio
```

## Glossary

| Term | Meaning |
| --- | --- |
| Attention–FFN disaggregation | Splitting decode itself: attention on some GPUs, the feed-forward (expert) layers on others |
| Chunked prefill | Cutting a long prompt into slices that are mixed into decode steps |
| Colocated (aggregated) serving | One pool runs both phases |
| Decode | Writing the answer one token per step |
| Disaggregated (PD) serving | Separate prefill and decode pools |
| EPD disaggregation | Also splitting off the image or audio encoder: encode, prefill, decode |
| Goodput | Requests per second that meet both the TTFT and TPOT targets |
| KV cache | The keys and values each layer stores for every token; later tokens look back at them |
| KV-aware routing | Sending a request to a worker that already holds part of its KV cache |
| NVLink / NVSwitch | Very fast GPU-to-GPU links inside a server or rack |
| P:D ratio, xPyD | How many prefill units there are for each decode unit |
| Prefill | Reading the whole prompt in one pass; builds the KV cache and the first token |
| Prefix caching | Reusing the KV cache for a repeated start of a prompt, like a system prompt or chat history |
| RDMA | Networking that writes straight into another machine's memory, skipping the CPU |
| TPOT (or ITL) | Time per output token (inter-token latency): the gap between streamed tokens |
| TTFT | Time to first token: the wait before the answer starts |
