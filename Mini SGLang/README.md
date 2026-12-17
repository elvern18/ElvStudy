# Mini SGLang

SGLang is an open-source inference engine for serving LLMs. mini-SGLang is the beginner friendly version of SGLang. It is small enough to read end to end yet still a real server.

This article follows one request through the engine: from the HTTP call, through the scheduler and the GPU, and back to the user as streamed text.

## TLDR on Mini-SGLang

- **Separate processes.** An API server, a tokenizer, a detokenizer and one scheduler per GPU pass messages over ZeroMQ (async messaging library for distributed systems) ⇒ turning text into tokens never pauses the loop that feeds the GPU.
- **Two tables on the GPU, one row per request.** `page_table` says where each token’s keys and values (K and V) are stored. `token_pool` holds the token ids, so each step’s sampled token is already on the GPU for the next step.
- **A radix tree of cached tokens.** A new request that starts with tokens already in the tree reuses their K and V instead of computing them again.
- **Reserve, don’t preempt.** A request starts only if its prompt plus its longest possible answer fit in memory. Long prompts are cut into chunks.
- **Overlap scheduling.** The CPU handles the results of step N−1 while the GPU runs step N.

You probably need these background knowledge:

- Prefill runs the whole prompt through the model at once.
- Decode then adds one token per step.
- KV cache keeps the keys and values each past token produced in every attention layer, so they are never computed twice.

# mini-SGLang High Level Overview

### What a serving engine has to do

A serving engine takes requests from many users at once and runs one model for all of them. Users feel two delays: the time to the first token (TTFT) and the time between the tokens after it. TTFT is used to measure latency while token per second (TPS) is used to measure throughput.

The work alternates between two chips:

- **GPU** runs the model on a batch of requests. One forward pass is one *step*, and it gives each request in the batch one new token.
- **CPU** decides what goes into the next step, keeps track of memory and turns tokens back into text.

Whenever the GPU waits for the CPU, that time is lost. Much of mini-SGLang is built to remove that wait.

### Three processes and their messages

On one GPU, `python -m minisgl` starts three processes ([`server/launch.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/server/launch.py#L40-L113)):

1. **The API server.** FastAPI, in the main process. It receives HTTP requests and streams text back.
2. **The tokenizer and detokenizer.** By default one process does both: text into token ids, and token ids back into text. `--num-tokenizer N` adds N tokenizer processes and keeps one detokenizer.
3. **The scheduler.** It owns the GPU through its `Engine`: it builds each batch, runs the model and manages memory. With `--tp 4` there are four schedulers, one per GPU.

```txt
          HTTP request           streamed text
               │                      ▲
               ▼                      │
     ┌───────────────────────────────────────┐
     │ API server (FastAPI)                  │
     └───────────────────────────────────────┘
       TokenizeMsg │              ▲ UserReply
                   ▼              │
     ┌───────────────────────────────────────┐
     │ tokenizer + detokenizer               │
     └───────────────────────────────────────┘
           UserMsg │              ▲ DetokenizeMsg
                   ▼              │
     ┌───────────────────────────────────────┐
     │ scheduler + engine             GPU 0  │
     └───────────────────────────────────────┘
```

*Figure 1. The three processes on one GPU and the messages between them. Each arrow between two processes is a ZeroMQ socket.*

The processes talk over ZeroMQ sockets (`ipc:///tmp/minisgl_*`). Every message is a small Python dataclass, packed with msgpack ([`message/`](https://github.com/sgl-project/mini-sglang/tree/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/message)). Four of them carry a request through the system:

```txt
API server  → tokenizer
  TokenizeMsg(uid, text, sampling_params)
tokenizer   → scheduler
  UserMsg(uid, input_ids, sampling_params)
scheduler   → detokenizer
  DetokenizeMsg(uid, next_token, finished)
detokenizer → API server
  UserReply(uid, incremental_output, finished)
```

`uid` is the request’s number, given by the API server. When a client disconnects, an `AbortMsg` takes the same path to the scheduler, which frees the request.

**Why separate processes?** In one Python process, only one thread runs Python code at a time. If tokenizing a long prompt or sending HTTP replies shared a process with the scheduler, the scheduler would pause while they ran, and so would the GPU. In separate processes they run side by side, and the scheduler only schedules. Full SGLang is split the same way.

**Takeaway:** the scheduler process is the heart. Everything else is arranged so that it never waits.

### A map of the code

```txt
python/minisgl/
  server/      launch the processes; the HTTP API
  tokenizer/   text → ids, ids → text
  message/     the dataclasses sent between processes
  scheduler/   the loop: what runs next, memory
  kvcache/     the KV memory pool; the radix tree
  engine/      runs the model: CUDA graphs, sampling
  attention/   FlashInfer, FlashAttention, TRT-LLM
  models/      Llama, Qwen2, Qwen3 (+MoE), Mistral
  layers/      linear, norm, RoPE, embedding
  distributed/ tensor-parallel communication
  kernel/      a few custom CUDA and C++ kernels
  moe/         mixture-of-experts layers (Appendix A)
  core.py      Req, Batch, Context: the shared state
  llm/         LLM: the same engine as a Python API
```

*Figure 2. Where things live. Part 2 visits them in about this order: server, tokenizer, scheduler, kvcache, engine, attention.*

### What a request carries

Inside the scheduler, a request is a `Req` ([`core.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/core.py#L28-L68)):

```py
@dataclass(eq=False)
class Req:
    input_ids: torch.Tensor  # cpu tensor
    table_idx: int
    cached_len: int
    output_len: int
    uid: int
    sampling_params: SamplingParams
    cache_handle: BaseCacheHandle

    def __post_init__(self) -> None:
        assert self.input_ids.is_cpu
        self.device_len = len(self.input_ids)
        self.max_device_len = (len(self.input_ids)
                               + self.output_len)
```

`input_ids` are the token ids, kept on the CPU. `table_idx` is the request’s row in two GPU tables (next section). `output_len` is its `max_tokens`. Three numbers say where the request is:

```txt
position    0 1 2 3 4 5 6 7 8 9
           ┌───────┬───┬───────┐
           │ done  │now│ left  │
           └───────┴───┴───────┘
           0       4   6       10
                   │   │       └ max_device_len
                   │   └ device_len
                   └ cached_len
```

*Figure 3. A request’s three lengths. Positions before `cached_len` already have their K and V in GPU memory. This step computes positions `cached_len` to `device_len` − 1. The request may grow up to `max_device_len`: its prompt plus `max_tokens`.*

- `cached_len`: how many tokens already have K and V stored, computed in an earlier step or shared from another request.
- `device_len`: how many tokens the GPU will have seen after this step. The step computes `extend_len = device_len - cached_len` tokens: the whole uncached prompt (or one chunk of it) in a prefill, one token in a decode.
- `max_device_len`: the prompt length plus `max_tokens`. The request never grows past it.

After every forward pass, one method moves the marks:

```py
def complete_one(self) -> None:
    self.cached_len = self.device_len
    self.device_len += 1
```

This step’s tokens now have K and V, so `cached_len` jumps to `device_len`, and `device_len` grows by one, making room for the token this step samples. A request can keep decoding while `device_len < max_device_len` (`can_decode`). Notice that `complete_one` does not need to know *which* token was sampled. That matters in Step 3.

A `Batch` ([`core.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/core.py#L71-L97)) holds a list of `Req`s and a phase, `"prefill"` or `"decode"`. A batch is never both. It also carries the flat tensors the model reads: `input_ids`, `positions` and `out_loc`.

**Takeaway:** a request is two numbers moving right, `cached_len` and `device_len`. Most of the scheduler is arithmetic on them.

### Where the KV cache lives: one pool, two tables

**The pool.** At startup the engine allocates one big tensor for all K and V ([`kvcache/mha_pool.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/kvcache/mha_pool.py#L28-L32)):

```py
self._kv_buffer = torch.empty(
    (2, num_layers, num_pages, page_size,
     local_kv_heads, head_dim),
    device=device,
    dtype=dtype,
)
```

The `2` is for K and V. A *page* holds `page_size` tokens, and the default page size is **1** ([`engine/config.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/config.py#L25)). So by default the pool is a long row of *slots*: one slot holds one token’s K and V, for every layer. A slot is just a number from 0 to N − 1.

**The tables.** Each running request owns one row in two 2-D tensors on the GPU ([`engine/engine.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/engine.py#L65-L73), [`scheduler/table.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/table.py#L4-L21)):

- `page_table[row][pos]`: the slot that holds the K and V of the token at position `pos`;
- `token_pool[row][pos]`: the id of the token at position `pos`.

There are `max_running_req + 1` rows: 256 for requests by default, plus one for a dummy request used for padding (Step 8). There are as many columns as the longest sequence allowed, rounded up to a multiple of 32.

```txt
            pos   0   1   2   3   4   5   6
  token_pool[3]   1   2   3   4   5   6   -
  page_table[3]   0   1   2   3   4   5   -
                  │   │   │   │   │   │
                  ▼   ▼   ▼   ▼   ▼   ▼
  KV pool       ┌───┬───┬───┬───┬───┬───┬───┬───┐
                │ 0 │ 1 │ 2 │ 3 │ 4 │ 5 │ 6 │ 7 │ …
                └───┴───┴───┴───┴───┴───┴───┴───┘
```

*Figure 4. One request’s row (request A from the next section). `token_pool` holds its token ids; `page_table` holds, for each position, the slot in the KV pool where that token’s K and V are stored.*

**Why one slot per token in the table, whatever the page size?** Because then a token’s K and V are always at `page_table[row][pos]`. The page size decides how slots are handed out (in runs of `page_size`) and how coarsely the radix tree matches prefixes. FlashInfer, the default attention backend on most GPUs, always sees one slot per token ([`attention/fi.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/attention/fi.py#L190-L225)). The FlashAttention and TensorRT-LLM backends build a page table from it, taking every `page_size`-th slot.

How big are they? For Qwen3-0.6B one slot holds 28 layers × 8 KV heads × 128 numbers × 2 bytes (BF16) × 2 (K and V) = 114,688 bytes: 112 KiB per token. The tables are small next to the pool. With 257 rows and 40,960 columns (Qwen3-0.6B’s longest context) of 4-byte integers, each is about 42 MB.

**Takeaway:** a slot is one token’s K and V. `page_table` maps (request, position) to a slot, and `token_pool` maps (request, position) to a token id. Both live on the GPU.

### The KV cache at work: two chats, step by step

Two users talk to the same assistant, and their prompts start the same way:

```txt
toy token ids
  1 You    2 are    3 a      4 chef
  5 Pasta  6 ?      7 Soup
answers
  8 Boil   9 Chop  10 water  11 onions
 12 and   99 <end>

A: You are a chef Pasta ?  → [1, 2, 3, 4, 5, 6]
B: You are a chef Soup ?   → [1, 2, 3, 4, 7, 6]

engine: 16 KV slots (0-15), 4 table rows (0-3),
        page size 1, max_tokens = 4 for both
```

*Figure 5. The running example. Real prompts are much longer (the chat template alone adds several tokens), but the steps are the same.*

These numbers are exact. We ran mini-SGLang’s own scheduler, table, cache and radix-tree code on these toy ids, with the model’s answers scripted, and every row, slot and tensor below is what that code produced. For now overlap scheduling is off (`MINISGL_DISABLE_OVERLAP_SCHEDULING=1`); Step 3 shows what changes when it is on.

**1 · The engine starts empty.** 16 free slots, 4 free rows, an empty tree.

**2 · A arrives.** The scheduler gives A a table row. Rows come from the end of a free list, so A gets row 3. It asks the radix tree for a cached prefix (there is none yet) and checks memory: A may need its 6 prompt tokens plus up to 4 answer tokens, 10 slots, and 16 are free. A’s token ids are copied into `token_pool[3]`, and 6 slots are taken from the front of the free list:

```txt
            pos   0   1   2   3   4   5   6
  token_pool[3]   1   2   3   4   5   6   -
  page_table[3]   0   1   2   3   4   5   -
```

*Figure 6. A’s row after it is admitted.*

**3 · A’s prefill.** The batch is A’s 6 tokens, at positions 0 to 5. Two lists of slots go to the GPU with it:

- `out_loc = [0, 1, 2, 3, 4, 5]`: where to **write** the K and V the model computes for these 6 tokens;
- `indices = [0, 1, 2, 3, 4, 5]`: where attention **reads** K and V from: A’s whole sequence.

For a fresh prompt the two lists are the same. The model returns A’s next token, “Boil”. The GPU writes it straight into `token_pool[3][6]`, and `complete_one` moves A to `cached_len = 6`, `device_len = 7`.

**4 · A’s prompt goes into the radix tree.** Right after its prefill, A’s 6 tokens and their slots are inserted into the tree, so other requests can reuse them while A is still answering. A *locks* them: locked tokens can’t be evicted.

```txt
root
 └─ [You are a chef Pasta ?] → slots 0-5   locked: A
```

*Figure 7. The tree after A’s prefill.*

**5 · B arrives.** B’s first four tokens, “You are a chef”, are in the tree. The tree splits that node in two, so the shared part gets a node of its own. B gets row 2. Its first four `page_table` entries are **A’s slots**, copied from the tree; only “Soup ?” gets new slots:

```txt
            pos   0   1   2   3   4   5   6
  token_pool[2]   1   2   3   4   7   6   -
  page_table[2]   0   1   2   3   6   7   -
                  └─ from A ──┘   └new┘
```

*Figure 8. B’s row. Positions 0 to 3 point at the slots A filled; B computes only positions 4 and 5.*

The memory check for B: B needs 2 new prompt slots and up to 4 answer slots, 6 in all. A is still running and may grow by 3 more tokens (from 7 to its limit of 10). 6 + 3 = 9, and 10 slots are free, so B is admitted.

B’s prefill has positions `[4, 5]`, `out_loc = [6, 7]` and `indices = [0, 1, 2, 3, 6, 7]`. B’s two new tokens attend over all six of its tokens, and four of those are read from A’s slots. B samples “Chop”. Then B’s prompt goes into the tree too:

```txt
root
 └─ [You are a chef] → slots 0-3        locked: A, B
     ├─ [Pasta ?] → slots 4-5           locked: A
     └─ [Soup ?]  → slots 6-7           locked: B
```

*Figure 9. The tree after B’s prefill. “You are a chef” is stored once and used by both.*

**6 · One decode step for both.** Now both requests are decoding, so the next batch is [A, B]. Each feeds in one token:

```txt
                 A (row 3)          B (row 2)
input token      Boil, pos 6        Chop, pos 6
read from        token_pool[3][6]   token_pool[2][6]
out_loc          8                  9
indices          0 1 2 3 4 5 8      0 1 2 3 6 7 9
sampled          water              onions
```

*Figure 10. A decode step for two requests. The input tokens come from `token_pool`, where the GPU wrote them during the step before.*

The new slots, 8 and 9, come from the front of the free list. The next step works the same way (`out_loc = [10, 11]`), and A samples `<end>`.

**7 · A finishes.** A’s row goes back to the free list. A’s tokens that have K and V, “You are a chef Pasta ? Boil water”, stay in the tree. `<end>` was sampled but never fed back in, so it has no K and V. A unlocks its nodes:

```txt
root
 └─ [You are a chef] → 0-3            locked: B
     ├─ [Pasta ?] → 4-5               evictable
     │   └─ [Boil water] → 8, 10      evictable
     └─ [Soup ?] → 6-7                locked: B
```

*Figure 11. After A ends. Its own branch can now be evicted; the shared part stays locked because B still uses it.*

Four slots are free (12 to 15) and four can be evicted, so 8 count as available. If memory runs short, the least recently used unlocked leaves go first: [Boil water], then [Pasta ?]. Until then, a new request that starts with “You are a chef Pasta ?” finds all of it still there.

**Takeaway:** requests share K and V by pointing their `page_table` rows at the same slots. The radix tree remembers which tokens those slots hold.

### The loop in one picture

The scheduler process runs one loop forever ([`scheduler/scheduler.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py#L83-L131)):

```txt
 ┌─► 1 receive new requests (block only if idle)
 │   2 pick a batch: prefill if one fits, else decode
 │   3 prepare it: slots, positions, metadata
 │   4 run the model, sample one token per request
 │   5 process the results: append the tokens,
 │     check for the end, reply, free or cache
 └── repeat
```

*Figure 12. The scheduler loop. With overlap scheduling (the default), box 5 handles the previous batch while the GPU runs this one.*

Part 2 walks through each box.

# Part 2 · One request, through the code

### Step 0 · Start a server and send a request

```bash
python -m minisgl --model Qwen/Qwen3-0.6B
```

This starts the three processes, loads the model and listens on port 1919. Then, from another terminal:

```bash
curl http://127.0.0.1:1919/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B",
       "messages": [{"role": "user",
                     "content": "Pasta?"}],
       "max_tokens": 64, "stream": true}'
```

Leave out `max_tokens` and you get at most 16 tokens: that is the API’s default.

The same engine also runs without a server, as a Python object ([`llm/llm.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/llm/llm.py#L28-L98)):

```py
from minisgl.core import SamplingParams
from minisgl.llm import LLM

llm = LLM("Qwen/Qwen3-0.6B")
out = llm.generate(["You are a chef. Pasta?"],
                   SamplingParams(max_tokens=64))
print(out[0]["text"])
```

`LLM` is the scheduler itself, with the ZeroMQ input and output swapped for Python lists. We follow the server.

### Step 1 · Launch: processes, model, memory

`launch_server` ([`server/launch.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/server/launch.py#L40-L113)) reads the flags, starts one scheduler process per GPU and the tokenizer processes, and waits for their “ready” messages (rank 0 sends one for all the schedulers, once they have synced):

```py
for i in range(world_size):
    new_args = replace(
        server_args,
        tp_info=DistributedInfo(i, world_size),
    )
    mp.Process(
        target=_run_scheduler,
        args=(new_args, ack_queue),
        daemon=False,
        name=f"minisgl-TP{i}-scheduler",
    ).start()
```

Each scheduler first builds an `Engine` ([`engine/engine.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/engine.py#L29-L110)), which owns the GPU. In order, the engine:

**1. Picks the attention kernels** ([`_adjust_config`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/engine.py#L218-L233)). With `auto`, a GPU of compute capability 10.0 or more (Blackwell) gets TensorRT-LLM’s kernels, a Hopper GPU (9.x) gets FlashAttention-3 for prefill and FlashInfer for decode, and anything older, such as an A100, an RTX 4090 or an L4, gets FlashInfer for both. (TensorRT-LLM also forces the page size to 64 unless it is 16, 32 or 64.)

```py
if config.attention_backend == "auto":
    backend = "trtllm" if is_sm100_supported() else (
        "fa,fi" if is_sm90_supported() else "fi")
    override("attention_backend", backend)
```

**2. Builds the model with no memory, then loads it.** The model is created on PyTorch’s `meta` device, which records shapes but stores nothing. Then each weight is streamed from the safetensors files straight onto the GPU (Appendix B; [`engine/engine.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/engine.py#L48-L52)):

```py
set_rope_device(self.device)
with torch.device("meta"), torch_dtype(config.dtype):
    self.model = create_model(config.model_config)
self.model.load_state_dict(
    self._load_weight_state_dict(config))
```

**3. Sizes the KV pool.** The engine measured the free GPU memory before loading; the drop after loading is the weights’ size ([`_determine_num_pages`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/engine.py#L148-L168)):

```py
cache_per_page = (
    2  # key + value
    * config.model_config.head_dim
    * div_even(config.model_config.num_kv_heads,
               config.tp_info.size,
               allow_replicate=True)
    * config.page_size
    * self.dtype.itemsize
    * config.model_config.num_layers
)
num_pages = config.num_page_override
if num_pages is None:
    model_memory = old_free_memory - new_free_memory
    available_memory = int(
        config.memory_ratio * old_free_memory
    ) - model_memory
    num_pages = available_memory // cache_per_page
```

In words: KV memory is 90% of the memory that was free before loading (`--memory-ratio`, default 0.9), minus the weights. Everything else must fit in the last 10%: activations, CUDA graphs and workspaces. There is no trial forward pass to measure them.

A worked example: say 11 GiB is free when the engine starts, and Qwen3-0.6B’s weights take 1.11 GiB (596 million BF16 numbers). Then 0.9 × 11 GiB − 1.11 GiB = 8.79 GiB is left for K and V, and 8.79 GiB ÷ 112 KiB per token is about 82,000 tokens. The engine prints this at startup: `Allocating N tokens for KV cache, K + V = X GiB`.

```txt
 GPU memory free when the engine starts: 11 GiB
 ┌───────┬───────────────────────────┬─────────┐
 │weights│ KV pool                   │ the     │
 │1.11   │ 8.79 GiB                  │ last    │
 │GiB    │ ≈ 82,000 tokens           │ 10%     │
 └───────┴───────────────────────────┴─────────┘
 └──── 0.9 × 11 GiB = 9.9 GiB ───────┘
```

*Figure 13. How the KV pool is sized (example numbers). The last 10% holds activations, CUDA graphs and the attention workspace.*

**4. Allocates the tables** from Part 1, plus one extra row and one extra page for the dummy request.

**5. Records CUDA graphs** for decode batches of 1, 2 and 4 requests, then every multiple of 8 up to 160 (256 if more than 80 GB is free). Step 8 explains them ([`engine/graph.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/graph.py#L49-L67)):

```py
if cuda_graph_max_bs is None:
    if free_memory_gb > 80:  # H200
        cuda_graph_max_bs = 256
    else:
        cuda_graph_max_bs = 160
# ...
return [1, 2, 4] + list(range(8, cuda_graph_max_bs + 1, 8))
```

When every scheduler is ready, the API server starts listening.

**Takeaway:** startup fixes the size of the KV pool once. From then on, memory is a fixed number of slots shared by every request.

### Step 2 · The request reaches the scheduler

**The API server** ([`server/api_server.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/server/api_server.py#L255-L278)) gives each request a `uid` and sends a `TokenizeMsg`:

```py
@app.post("/v1/chat/completions")
async def v1_completions(
    req: OpenAICompletionRequest, request: Request
):
    state = get_global_state()
    if req.messages:
        prompt = [msg.model_dump() for msg in req.messages]
    # ...
    uid = state.new_user()
    await state.send_one(
        TokenizeMsg(
            uid=uid,
            text=prompt,
            sampling_params=SamplingParams(
                ignore_eos=req.ignore_eos,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
            ),
        )
    )
```

Only these five sampling settings reach the engine. The API also accepts `stop`, `n` and two penalties, but does not use them yet (the code has a `TODO` there).

**The tokenizer** ([`tokenizer/tokenize.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/tokenizer/tokenize.py#L14-L31)) applies the model’s chat template and encodes:

```py
for msg in msgs:
    if isinstance(msg.text, list):
        prompt = self.tokenizer.apply_chat_template(
            msg.text,
            tokenize=False,
            add_generation_prompt=True,
        )
        assert isinstance(prompt, str)
    else:
        prompt = msg.text
    input_ids: torch.Tensor = (  # type: ignore
        self.tokenizer.encode(prompt, return_tensors="pt")
    )
    results.append(input_ids.view(-1).to(torch.int32))
```

The ids travel on to the scheduler in a `UserMsg`. A tensor is sent as its raw bytes plus its dtype ([`message/utils.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/message/utils.py#L20-L34)).

**The scheduler** checks its socket once per turn of its loop ([`scheduler/io.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/io.py#L79-L86)). It blocks only when it has nothing else to do:

```py
def _recv_msg_single_rank(
    self, blocking: bool = False
) -> List[BaseBackendMsg]:
    pending_msgs: List[BaseBackendMsg] = []
    if blocking:
        self.run_when_idle()
        pending_msgs.append(self._recv_from_tokenizer.get())
    while not self._recv_from_tokenizer.empty():
        pending_msgs.append(self._recv_from_tokenizer.get())
    return pending_msgs
```

Each `UserMsg` is checked against the longest sequence the engine allows, then queued ([`scheduler/scheduler.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py#L175-L189)):

```py
elif isinstance(msg, UserMsg):
    logger.debug_rank0("Received user msg:%s", msg)
    input_len, max_seq_len = (len(msg.input_ids),
                              self.engine.max_seq_len)
    max_output_len = max_seq_len - input_len
    if max_output_len <= 0:
        # ... warn, and drop the request
    if msg.sampling_params.max_tokens > max_output_len:
        msg.sampling_params.max_tokens = max_output_len
        # ... warn
    self.prefill_manager.add_one_req(msg)
```

`add_one_req` wraps it as a `PendingReq` at the end of a first-come, first-served list. Nothing is allocated yet.

**Takeaway:** when a request reaches the scheduler, it is a tensor of token ids plus five sampling settings, waiting in a list.

### Step 3 · The loop, and how it hides the CPU

This is the loop that runs by default ([`scheduler/scheduler.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py#L83-L106)):

```py
def overlap_loop(
    self, last_data: ForwardData | None
) -> ForwardData | None:
    # ...
    blocking = not (
        last_data is not None
        or self.prefill_manager.runnable
        or self.decode_manager.runnable
    )
    for msg in self.receive_msg(blocking=blocking):
        self._process_one_msg(msg)

    forward_input = self._schedule_next_batch()
    ongoing_data = None
    if forward_input is not None:
        with self.engine_stream_ctx:
            self.engine.stream.wait_stream(self.stream)
            ongoing_data = (forward_input,
                            self._forward(forward_input))

    self._process_last_data(last_data)
    return ongoing_data
```

`run_forever` calls it again and again, and each turn’s batch comes back as the next turn’s `last_data`. Look at the order: the loop **launches** this turn’s batch, and only then **processes the previous batch’s results**.

That works because launching GPU work doesn’t wait for it to finish. PyTorch puts the kernels on a *CUDA stream*, a queue that the GPU works through in order, and returns at once. So while the GPU computes batch N, the CPU appends batch N−1’s tokens, checks which requests ended, sends the replies, frees memory and updates the radix tree.

```txt
overlap off (normal_loop)
CPU │plan 1│·······│res 1│plan 2│·······│res 2│
GPU │      │ fwd 1 │     │      │ fwd 2 │     │
                    └─ GPU idle ┘

overlap on (overlap_loop, the default)
CPU │plan 1│plan 2│res 1│plan 3│res 2│plan 4│
GPU │      │ fwd 1      │ fwd 2      │ fwd 3
```

*Figure 14. Without overlap the GPU sits idle while the CPU handles results and plans the next batch. With overlap, the next batch is already queued, so that CPU work happens while the GPU is busy.*

Three things make this possible:

1. **The next input is already on the GPU.** A decode step’s input is the token the step before it sampled. The GPU writes each sampled token straight into `token_pool`, and the next step reads its inputs from there, so the CPU never has to see the token first.
2. **The lengths move without the token.** `complete_one` (Part 1) advances `cached_len` and `device_len` without knowing the token’s value, so the next batch can be planned at once.
3. **The result comes back on the side.** The sampled tokens are copied to the CPU with `non_blocking=True`, and a CUDA *event* marks when the copy is done. The CPU waits on that event only when it processes the batch, one turn later.

Two streams keep the work apart. The scheduler prepares each batch’s metadata on its own stream, and the engine’s stream waits for it (`wait_stream`) before running the batch.

**What “one step late” changes.** Results are handled one turn after their batch ran, and it shows in three places:

- A request that just produced its end token is already in the next batch, because the scheduler didn’t know yet. It rides along for one extra step. When that result comes in, the request is not freed a second time (the `finished_reqs` set), and the API server has already closed its stream, so the extra token is dropped.
- A prompt reaches the radix tree one turn after its prefill, and by then the request’s `cached_len` has moved on, so its first answer token goes in too. In our example the tree would hold “You are a chef Pasta ? Boil”.
- A request that arrives during that turn can’t reuse the prompt yet.

To compare, set `MINISGL_DISABLE_OVERLAP_SCHEDULING=1`. The scheduler then runs `normal_loop`: the same steps, with each batch’s results processed right after that batch.

**Takeaway:** overlap scheduling keeps the next batch queued on the GPU before the current one ends. The price is that the CPU learns each result one step late.

### Step 4 · Choosing the next batch

The scheduler picks each batch in `_schedule_next_batch` ([`scheduler/scheduler.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py#L219-L225)):

```py
def _schedule_next_batch(self) -> ForwardInput | None:
    #TODO: support other policies: e.g. DECODE first
    batch = (
        self.prefill_manager.schedule_next_batch(
            self.prefill_budget)
        or self.decode_manager.schedule_next_batch()
    )
    return self._prepare_batch(batch) if batch else None
```

If any waiting request can start, the next batch is a prefill. If not, it is a decode step for every running request.

**Why prefill first?** A new request gets its first token sooner, so TTFT stays low. The cost: each prefill batch pauses every running request for one step, so their time between tokens jumps whenever new requests arrive.

**The prefill batch** ([`scheduler/prefill.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/prefill.py#L126-L151)) takes waiting requests in arrival order, until one doesn’t fit:

```py
def schedule_next_batch(
    self, prefill_budget: int
) -> Batch | None:
    if len(self.pending_list) == 0:
        return None

    # estimated offset due to in-flight decode
    adder = PrefillAdder(
        token_budget=prefill_budget,
        reserved_size=self.decode_manager.inflight_tokens,
        cache_manager=self.cache_manager,
        table_manager=self.table_manager,
    )
    reqs: List[Req] = []
    chunked_list: List[PendingReq] = []
    for pending_req in self.pending_list:
        if req := adder.try_add_one(pending_req):
            pending_req.chunked_req = None
            if isinstance(req, ChunkedReq):
                pending_req.chunked_req = req
                chunked_list.append(pending_req)
            reqs.append(req)
        else:
            break  # We cannot add more requests
    if len(reqs) == 0:
        return None
    self.pending_list = (chunked_list
                         + self.pending_list[len(reqs):])
    return Batch(reqs=reqs, phase="prefill")
```

Two limits apply: a **token budget** per batch (`--max-prefill-length`, default 8,192 tokens) and **memory**. The loop stops at the first request that doesn’t fit, so a large request at the front holds back smaller ones behind it.

**The memory check** ([`_try_allocate_one`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/prefill.py#L39-L63)) is where mini-SGLang makes its biggest choice:

```py
def _try_allocate_one(
    self, req: PendingReq
) -> Tuple[BaseCacheHandle, int] | None:
    if self.table_manager.available_size == 0:
        return None

    #TODO: consider host cache match case
    handle = self.cache_manager.match_req(req).cuda_handle
    cached_len = handle.cached_len
    #TODO: better estimate policy
    extend_len = req.input_len - cached_len
    estimated_len = extend_len + req.output_len

    if (estimated_len + self.reserved_size
            > self.cache_manager.available_size):
        return None
    self.cache_manager.lock(handle)
    if (estimated_len + self.reserved_size
            > self.cache_manager.available_size):
        return self.cache_manager.unlock(handle)

    table_idx = self.table_manager.allocate()
    if cached_len > 0:  #NOTE: set the cached part
        device_ids = self.table_manager.token_pool[
            table_idx][:cached_len]
        page_entry = self.table_manager.page_table[
            table_idx][:cached_len]
        device_ids.copy_(
            req.input_ids[:cached_len].pin_memory(),
            non_blocking=True)
        page_entry.copy_(handle.get_matched_indices())

    return handle, table_idx
```

`req.output_len` is the request’s `max_tokens`. In order, it:

1. needs a free table row (at most 256 requests run at once: `--max-running-requests`);
2. asks the radix tree for the longest cached prefix (Step 5);
3. counts the worst case: the uncached prompt tokens plus `max_tokens`;
4. adds `reserved_size`: what is already promised. That is each running request’s remaining room, `max_device_len − device_len` ([`inflight_tokens`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/decode.py#L27-L30); plus `page_size − 1` slots each, zero at page size 1), plus what this batch already promised to the requests before it;
5. compares the total with `available_size`: the free slots plus the cached slots that no running request has locked, since those can be evicted;
6. locks the matched prefix and checks again, because locking turns those evictable slots into protected ones;
7. takes a table row and copies the cached prefix’s token ids and slots into it.

```txt
 available = free slots + evictable cached slots
 ┌──────────────────┬────────────────┬────────┐
 │ promised to      │ this request's │  left  │
 │ running requests │ worst case:    │        │
 │ (reserved_size)  │ prompt + max   │        │
 └──────────────────┴────────────────┴────────┘
 admit only if reserved + worst case ≤ available
```

*Figure 15. The admission check. Memory is promised up front, so a request that has started can always finish.*

For B in Part 1: a worst case of 2 + 4 = 6, A’s remaining room of 3, and 9 ≤ 10 available.

**Why reserve the worst case?** Because then nothing ever has to be stopped. Once a request starts, its whole answer is sure to fit, so mini-SGLang has no preemption at all: no pausing a request, freeing its memory and redoing its prefill later. The cost is room. A request with `max_tokens = 4096` keeps room for 4,096 answer tokens promised until it ends, even if it stops after 50, so fewer requests run at once. Full SGLang instead admits on an estimate and, when memory runs out during decode, “retracts” running requests back to the queue (`retract_decode` in its scheduler). The `TODO: better estimate policy` above marks that spot.

**Chunked prefill.** The token budget caps how many prompt tokens one batch computes. A prompt longer than the budget left is cut ([`_add_one_req`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/prefill.py#L65-L90)):

```py
remain_len = pending_req.input_len - cached_len
chunk_size = min(self.token_budget, remain_len)
is_chunked = chunk_size < remain_len
CLS = ChunkedReq if is_chunked else Req
self.token_budget -= chunk_size
self.reserved_size += (remain_len
                       + pending_req.output_len)
```

A cut request becomes a `ChunkedReq`. It can’t decode, and the token the model samples after a partial prompt is thrown away. It goes back to the **front** of the waiting list, so its next chunk is in the next batch:

```txt
 a 20,000-token prompt, a budget of 8,192 per batch
 batch 1  [ chunk 1: 8,192 tokens ]  token dropped
 batch 2  [ chunk 2: 8,192 tokens ]  token dropped
 batch 3  [ chunk 3: 3,616 tokens ]  first real token
          then the request decodes as usual
```

*Figure 16. Chunked prefill. Each chunk’s K and V go into the cache, so the next chunk attends over all the chunks before it.*

**Why chunk?** The model’s activation memory grows with the number of tokens in one forward pass. Capping that number at 8,192 keeps peak memory bounded however long the prompt, which is the reason mini-SGLang’s docs give. In mini-SGLang, chunks never share a batch with decode steps: prefill goes first, and a chunked request is first in line, so running requests wait until its last chunk is done.

**Takeaway:** a request starts only if its worst case fits next to everyone else’s. Long prompts go through in chunks of 8,192 tokens.

### Step 5 · The radix cache

A *radix tree* stores sequences so that shared beginnings are stored once. Each node holds a run of tokens, and here it also holds the slots where those tokens’ K and V live ([`kvcache/radix_cache.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/kvcache/radix_cache.py#L17-L42)). Each node has:

- `_key`: its tokens (a CPU tensor);
- `_value`: their slots (a GPU tensor);
- `children`: its child nodes, looked up by each child’s first token (or first page, when `page_size` > 1);
- `ref_count`: how many running requests use it;
- `timestamp`: when it was last used, for eviction.

**Matching** walks down from the root ([`_tree_walk`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/kvcache/radix_cache.py#L205-L231)):

```py
def _tree_walk(
    self, input_ids: torch.Tensor
) -> Tuple[RadixTreeNode, int]:
    prefix_len = 0
    indice_len = len(input_ids)
    node = self.root_node
    tic = time.monotonic_ns()

    while prefix_len < indice_len:
        child_node = node.children.get(
            self.key_fn(input_ids[prefix_len:]))
        if child_node is None:
            return node, prefix_len
        node = child_node  # walk to child node

        #NOTE: at least 1 page is matched,
        # so match_len >= page_size
        match_len = node.get_match_len(
            input_ids[prefix_len:])
        match_len = align_down(match_len, self.page_size)
        prefix_len += match_len

        # need to split the node if not fully matched
        if match_len != node.length:
            node = node.split_at(match_len)
            node.timestamp = tic
            return node, prefix_len

        # update timestamp for accessed node
        node.timestamp = tic

    return node, prefix_len
```

At each node it finds where the tokens first differ (`get_match_len` calls a few lines of C++). If the match ends inside a node, the node is **split** in two (`split_at`) so that the matched part has a node of its own. That is what happened to “You are a chef Pasta ?” when B arrived.

The scheduler matches all of the prompt but its last token ([`scheduler/cache.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/cache.py#L27-L30)):

```py
def match_req(self, req: PendingReq) -> MatchResult:
    input_len = req.input_len
    assert input_len > 0, (
        "Input length must be greater than 0.")
    return self.prefix_cache.match_prefix(
        req.input_ids[: input_len - 1])
```

**Why leave out the last token?** The model must run on at least one token to produce the next token’s scores. So even when a whole prompt is cached, its last token is computed again.

**Locking.** A matched prefix is in use for as long as a request reads its slots, so the request *locks* it: `ref_count` goes up by one on every node from the match up to the root. Nodes with `ref_count == 0` are *evictable* ([`lock_handle`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/kvcache/radix_cache.py#L113-L130)):

```py
def lock_handle(
    self, handle: BaseCacheHandle, unlock: bool = False
) -> None:
    assert isinstance(handle, RadixCacheHandle)
    node = handle.node
    if unlock:
        while not node.is_root():
            node.ref_count -= 1
            assert node.ref_count >= 0
            if node.ref_count == 0:
                self.evictable_size += node.length
                self.protected_size -= node.length
            node = node.parent
    else:
        while not node.is_root():
            if node.ref_count == 0:
                self.evictable_size -= node.length
                self.protected_size += node.length
            node.ref_count += 1
            node = node.parent
```

**Inserting** happens twice for most requests, in `cache_req` ([`scheduler/cache.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/cache.py#L55-L79)): right after its prefill, so others can share the prompt while it decodes, and when it ends, so its answer stays for later. The insert walks the tree and hangs the new tokens under the deepest match as one new leaf:

```py
def cache_req(self, req: Req, *, finished: bool) -> None:
    # ...
    insert_ids = req.input_ids[: req.cached_len]
    page_indices = self.page_table[
        req.table_idx, : req.cached_len]
    old_handle = req.cache_handle
    cached_len, new_handle = (
        self.prefix_cache.insert_prefix(
            insert_ids, page_indices))
    # unlock until all operations on handle is done
    self.unlock(old_handle)
    # this part is already in the prefix cache, free it
    self._free(
        page_indices[old_handle.cached_len : cached_len])
    if finished:  # this tail part should be freed
        self._free(page_indices[new_handle.cached_len :])
    else:  # keep the tail part, update the handle
        req.cache_handle = new_handle
        self.lock(new_handle)
```

Only the tokens before `cached_len` go in: the ones whose K and V exist. Two more details:

- If another request inserted the same tokens after this one started, this request’s own copy of them is freed, and the tree keeps the first copy.
- With a page size above 1, only whole pages go in. A leftover partial page is freed when the request ends.

**Evicting** happens only when a batch needs more slots than the free list has ([`CacheManager._allocate`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/cache.py#L106-L113)). Then the least recently used unlocked **leaves** are removed first, and a parent becomes a candidate once its last child is gone ([`evict`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/kvcache/radix_cache.py#L148-L175)):

```py
while evicted_size < size:
    # ...
    node = heapq.heappop(leave_nodes)
    assert (node.ref_count == 0 and node.is_leaf()
            and not node.is_root())
    evicted_size += node.length
    evicted_indices.append(node.value)
    self.evictable_size -= node.length
    parent = node.parent
    del parent.children[self.key_fn(node._key)]
    #NOTE: root is always protected, so won't be evicted
    if parent.is_leaf() and parent.ref_count == 0:
        heapq.heappush(leave_nodes, parent)
```

Leaves go first because a parent’s tokens are the beginning of its children’s: removing the parent would cut the children off. Cached K and V cost nothing until the memory is needed, which is why finished requests leave theirs in the tree.

**Takeaway:** the radix tree maps token sequences to slots. Requests lock what they use; everything unlocked is cache that can be evicted, oldest leaves first.

### Step 6 · Building the batch

The chosen batch becomes flat tensors in `_prepare_batch` ([`scheduler/scheduler.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py#L204-L217)):

```py
def _prepare_batch(self, batch: Batch) -> ForwardInput:
    self.engine.graph_runner.pad_batch(batch)
    self.cache_manager.allocate_paged(batch.reqs)
    batch.positions = _make_positions(batch, self.device)
    input_mapping = _make_input_tuple(batch, self.device)
    write_mapping = _make_write_tuple(batch, self.device)
    batch.out_loc = self.engine.page_table[input_mapping]
    self.engine.attn_backend.prepare_metadata(batch)
    return ForwardInput(
        batch=batch,
        sample_args=self.engine.sampler.prepare(batch),
        input_tuple=input_mapping,
        write_tuple=write_mapping,
    )
```

Line by line:

- `pad_batch` adds dummy requests to fit a recorded CUDA graph size (Step 8). Prefill batches are not padded.
- `allocate_paged` gives each request slots for positions `cached_len` to `device_len` − 1 and writes them into its `page_table` row.
- `positions` lists every new token’s position: `range(cached_len, device_len)` for each request, one after another.
- `input_mapping` is a pair (rows, positions): where in `token_pool` the inputs are. The forward pass gathers `input_ids = token_pool[rows, positions]`.
- `write_mapping` is a pair (rows, columns): where each request’s sampled token will be written, at column `device_len`. A chunk, which must not get a token, has `-1` there.
- `out_loc = page_table[input_mapping]`: the slots where this batch’s new K and V will be written.
- `prepare_metadata` builds what the attention kernel needs (below).
- `sampler.prepare` builds each request’s temperature, top-k and top-p, or nothing if every request is greedy.

**The attention metadata** ([`attention/fi.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/attention/fi.py#L190-L225)) describes the whole ragged batch to FlashInfer:

```py
reqs = batch.padded_reqs

padded_size = len(reqs)
seqlens_q = [req.extend_len for req in reqs]
seqlens_k = [req.device_len for req in reqs]
cached_lens = [req.cached_len for req in reqs]
max_seqlen_q = max(seqlens_q)
# ...
cu_seqlens_k_cpu = torch.tensor(
    [0] + seqlens_k, **CPU_KWARGS).cumsum_(dim=0)
if max_seqlen_q == 1:  # decode with all extend_len = 1
    cu_seqlens_q_cpu = torch.arange(
        0, padded_size + 1, **CPU_KWARGS)
elif all(l == 0 for l in cached_lens):  # no cache hit
    cu_seqlens_q_cpu = cu_seqlens_k_cpu
else:  # normal extend prefill, with partial cache hit
    cu_seqlens_q_cpu = torch.tensor(
        [0] + seqlens_q, **CPU_KWARGS).cumsum_(dim=0)
```

and, inside the metadata object:

```py
indices=torch.cat(
    [page_table[req.table_idx, : req.device_len]
     for req in reqs]),
```

- `cu_seqlens_q`: where each request’s new tokens start and end in the flat batch (“cu” is for cumulative);
- `cu_seqlens_k`: the same for each request’s whole sequence, cached part included;
- `indices`: every request’s `page_table` row up to `device_len`, one after another. These are the slots attention reads.

For the decode step in Figure 10:

```txt
batch [A, B]          A               B
new tokens (q)        1               1
whole sequence (k)    7               7
cu_seqlens_q      0 ───── 1 ───────── 2
cu_seqlens_k      0 ───── 7 ───────── 14
indices       0 1 2 3 4 5 8 │ 0 1 2 3 6 7 9
              └──── A ────┘   └──── B ────┘
```

*Figure 17. The flat batch FlashInfer sees for the decode step in Figure 10. A’s and B’s sequences sit end to end, and `cu_seqlens_k` marks the border at 7.*

For B’s prefill alone it was `cu_seqlens_q = [0, 2]` and `cu_seqlens_k = [0, 6]`: two new tokens attend over six.

**Takeaway:** a batch becomes a few flat tensors: the inputs (gathered from `token_pool`), their positions, where to write their K and V (`out_loc`) and where to read K and V from (`indices`).

### Step 7 · Running the model

`_forward` ([`scheduler/scheduler.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py#L227-L233)) gathers the inputs, runs the engine and writes the sampled tokens back into `token_pool`:

```py
def _forward(
    self, forward_input: ForwardInput
) -> ForwardOutput:
    (batch, sample_args,
     input_mapping, output_mapping) = forward_input
    batch.input_ids = self.token_pool[input_mapping]
    forward_output = self.engine.forward_batch(
        batch, sample_args)
    self.token_pool[output_mapping] = (
        forward_output.next_tokens_gpu)
    self.decode_manager.filter_reqs(
        forward_input.batch.reqs)
    return forward_output
```

`Engine.forward_batch` ([`engine/engine.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/engine.py#L191-L206)):

```py
def forward_batch(
    self, batch: Batch, args: BatchSamplingArgs
) -> ForwardOutput:
    assert torch.cuda.current_stream() == self.stream
    with self.ctx.forward_batch(batch):
        if self.graph_runner.can_use_cuda_graph(batch):
            logits = self.graph_runner.replay(batch)
        else:
            logits = self.model.forward()

    for req in batch.reqs:
        req.complete_one()

    next_tokens_gpu = self.sampler.sample(
        logits[: batch.size], args).to(torch.int32)
    next_tokens_cpu = next_tokens_gpu.to(
        "cpu", non_blocking=True)
    copy_done_event = torch.cuda.Event()
    copy_done_event.record(self.stream)
    return ForwardOutput(
        next_tokens_gpu, next_tokens_cpu, copy_done_event)
```

**Why does `self.model.forward()` take no arguments?** The batch is set on one global `Context` (`with self.ctx.forward_batch(batch)`), and every layer reads what it needs from there. The model reads `input_ids`; the attention layers read `positions`, `out_loc` and the metadata. Deep layers get the batch without it being passed down through every call ([`models/qwen3.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/models/qwen3.py#L66-L80)):

```py
class Qwen3ForCausalLM(BaseLLMModel):
    # ...
    def forward(self) -> torch.Tensor:
        output = self.model.forward(
            get_global_ctx().batch.input_ids)
        logits = self.lm_head.forward(output)
        return logits
```

**One decoder layer** ([`models/qwen3.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/models/qwen3.py#L33-L41)) is the usual pair, attention then an MLP, each after an RMSNorm:

```py
def forward(
    self,
    x: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    x, residual = self.input_layernorm.forward(x, residual)
    x = self.self_attn.forward(x)
    x, residual = self.post_attention_layernorm.forward(
        x, residual)
    x = self.mlp.forward(x)
    return x, residual
```

The norm adds the residual in the same kernel (FlashInfer’s `fused_add_rmsnorm`). Q, K and V come from one merged matrix multiply (`qkv_proj`), and the MLP’s gate and up projections are merged too (`gate_up_proj`, then `silu_and_mul`).

**The attention layer** ([`layers/attention.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/layers/attention.py#L47-L57)) splits Q, K and V, normalizes Q and K per head (Qwen3 does this), applies RoPE at `positions` and hands off to the backend:

```py
def forward(self, qkv: torch.Tensor) -> torch.Tensor:
    ctx = get_global_ctx()
    q, k, v = qkv.split([self.qo_attn_dim,
                         self.kv_attn_dim,
                         self.kv_attn_dim], dim=-1)
    if self.q_norm is not None:
        self.q_norm.forward_inplace(
            q.view(-1, self.num_qo_heads, self.head_dim))
    if self.k_norm is not None:
        self.k_norm.forward_inplace(
            k.view(-1, self.num_kv_heads, self.head_dim))
    q, k = self.rotary.forward(ctx.batch.positions, q, k)
    q = q.view(-1, self.num_qo_heads, self.head_dim)
    o = ctx.attn_backend.forward(
        q, k, v, self.layer_id, ctx.batch)
    return o.view(-1, self.qo_attn_dim)
```

**The FlashInfer backend** ([`attention/fi.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/attention/fi.py#L176-L188)) first *plans* the batch, once, at the first layer: FlashInfer works out how to split the work from `cu_seqlens` and `indices`. Then, in every layer, it **writes** the new K and V to `out_loc` and **reads** the whole context through `indices`:

```py
metadata = batch.attn_metadata
assert isinstance(metadata, FIMetadata)
self._initialize_metadata_once(metadata)
self.kvcache.store_kv(k, v, batch.out_loc, layer_id)
kv_cache = (self.kvcache.k_cache(layer_id),
            self.kvcache.v_cache(layer_id))
kv_cache = (_flatten_cache(kv_cache[0]),
            _flatten_cache(kv_cache[1]))
return metadata.wrapper.run(q=q, paged_kv_cache=kv_cache)
```

```txt
          one layer, one decode step (A and B)
 hidden ─► qkv_proj ─┬─► q ──────────────────┐
                     ├─► k ─┐                ▼
                     └─► v ─┴─► store_kv   attention:
                                into        reads K, V
                                out_loc     at indices
                                (8, 9)      (14 slots)
                                               │
                         o_proj ◄──────────────┘
```

*Figure 18. Inside the attention layer. This step’s K and V are written to their slots first, then attention reads every slot in `indices`, the new ones included.*

`_flatten_cache` views the pool as pages of one token, which is why FlashInfer gets one index per token whatever `--page-size` is.

**The LM head scores only the last token.** In a prefill the model computes a hidden state for every prompt token, but only the last one’s next-token scores are needed ([`layers/embedding.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/layers/embedding.py#L87-L98)):

```py
if batch.is_prefill:
    indices = batch.attn_metadata.get_last_indices(bs)
    x = x[indices].contiguous()
    del indices

module = self.tied_embedding or self
logits = F.linear(x, module.weight, self.bias)
```

With a vocabulary of 151,936 tokens, that skips a large matrix multiply for every other prompt token.

**Sampling** ([`engine/sample.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/sample.py#L52-L75)). If every request in the batch is greedy, sampling is `torch.argmax`. Otherwise FlashInfer’s kernels apply each request’s temperature, then top-k and top-p. (Temperature 0 is the default of `SamplingParams`, but the HTTP API’s default is 1.0.)

**The custom kernels** ([`kernel/`](https://github.com/sgl-project/mini-sglang/tree/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/kernel)). mini-SGLang writes only a few kernels of its own, and FlashInfer does the heavy lifting. They are compiled on your machine the first time they are used (which is why mini-SGLang needs the CUDA toolkit) and called from Python through TVM FFI:

- `store_cache` (CUDA) copies this step’s K and V into their slots, one warp (a group of 32 GPU threads) per token ([`kernel/csrc/jit/store.cu`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/kernel/csrc/jit/store.cu#L41-L50)):

```c++
// each warp handles one element
if (warp_id < length) {
  const auto pos = static_cast<const T *>(indices)[warp_id];
  const auto dst_k =
      pointer::offset(k_cache, pos * kv_cache_stride);
  const auto src_k =
      pointer::offset(k, warp_id * kv_input_stride);
  warp::copy<kElementSize>(dst_k, src_k);
  // ... the same for v
}
```

- `indexing` (CUDA) is the embedding lookup. It also handles a vocabulary split across GPUs.
- `fast_compare_key` (C++, on the CPU) finds where two token sequences first differ, for the radix tree. The tree’s keys live on the CPU; its values, the slots, live on the GPU.
- `pynccl` wraps NVIDIA’s NCCL library for tensor parallelism (Step 10).

MoE models also use a Triton kernel (Appendix A).

**Takeaway:** each layer writes this step’s K and V to `out_loc`, then reads the full context through `indices`. The model itself is ordinary; what’s special is how the batch is laid out.

### Step 8 · Decode steps and CUDA graphs

After its prefill, a request joins the decode set: `filter_reqs` adds every request in a batch that can still decode, and drops those that can’t. A decode batch is simply all of them ([`scheduler/decode.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/decode.py#L14-L35)):

```py
def filter_reqs(self, reqs: Iterable[Req]) -> None:
    self.running_reqs = {
        req for req in self.running_reqs.union(reqs)
        if req.can_decode}
# ...
def schedule_next_batch(self) -> Batch | None:
    if not self.runnable:
        return None
    return Batch(
        reqs=sorted(self.running_reqs,
                    key=lambda req: req.uid),
        phase="decode")
```

Sorting by `uid` keeps the order the same on every GPU (Step 10). In each step, `allocate_paged` gives each request one new slot, and the request’s new token sits at position `cached_len`.

**CUDA graphs.** A decode step of a small model is hundreds of tiny kernels: Qwen3-0.6B has 28 layers, each with norms, matrix multiplies, attention and activations. Launching each one from Python costs CPU time, often more than the kernel itself takes. A CUDA graph records a whole forward pass once, then replays it later with a single launch. The catch: a replay repeats the same work on the same memory addresses, so the shapes must not change.

So, at startup, mini-SGLang records one graph per batch size (1, 2, 4, then every multiple of 8 up to 160), for decode only. Each decode batch is then padded up to the next recorded size with the dummy request ([`engine/graph.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/engine/graph.py#L160-L166)):

```py
def pad_batch(self, batch: Batch) -> None:
    padded_size = (  # choose the first available batch size
        next(bs for bs in self.graph_bs_list
             if bs >= batch.size)
        if self.can_use_cuda_graph(batch)
        else batch.size
    )
    batch.padded_reqs = (batch.reqs + [self.dummy_req]
                         * (padded_size - batch.size))
```

```txt
 3 running requests → padded to the graph for 4
 ┌─────┬─────┬─────┬───────┐
 │  A  │  B  │  C  │ dummy │
 └─────┴─────┴─────┴───────┘
 dummy: table row 256 → points at one spare page
        its K and V land there; its token is not
        sampled
```

*Figure 19. Padding a decode batch of 3 up to the recorded size 4. The dummy request’s table row points at a spare page, so whatever it writes lands somewhere harmless.*

The replay copies the batch’s inputs into the graph’s fixed buffers, re-plans the attention metadata and launches. Prefill batches never use graphs, because their token counts vary too much; neither do decode batches above 160. `--cuda-graph-max-bs 0` turns graphs off.

**Takeaway:** decode is every running request, one token each, replayed from a recorded CUDA graph when the batch is small enough.

### Step 9 · Back to the user

One turn later, `_process_last_data` ([`scheduler/scheduler.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py#L138-L167)) handles the batch’s results:

```py
def _process_last_data(
    self, last_data: ForwardData | None
) -> None:
    if last_data is None:
        return

    batch, (_, next_tokens_cpu, copy_done) = (
        last_data[0].batch, last_data[1])
    copy_done.synchronize()
    reply: List[DetokenizeMsg] = []
    new_finished_reqs: Set[Req] = set()
    with self.cache_manager.lazy_free_region():
        for i, req in enumerate(batch.reqs):
            if isinstance(req, ChunkedReq):
                continue
            next_token = next_tokens_cpu[i]
            req.append_host(next_token.unsqueeze(0))
            next_token = int(next_token.item())
            finished = not req.can_decode
            if not req.sampling_params.ignore_eos:
                finished |= next_token == self.eos_token_id
            reply.append(DetokenizeMsg(
                uid=req.uid, next_token=next_token,
                finished=finished))

            #NOTE: overlap scheduling may make the
            # request freed twice, skip second free
            if finished and req not in self.finished_reqs:
                self.decode_manager.remove_req(req)
                self._free_req_resources(req)
                new_finished_reqs.add(req)
            elif batch.is_prefill:
                # for prefill, non-chunk req,
                # cache the prefix
                self.cache_manager.cache_req(
                    req, finished=False)

    self.finished_reqs = new_finished_reqs
    self.send_result(reply)
```

It waits once for the batch’s token copy. Then, for each request, it appends the token to the request’s ids on the CPU and decides whether the request has ended: it reached `max_device_len`, or it produced the end token (unless `ignore_eos` is set). Then:

- every token goes out as a `DetokenizeMsg`;
- a request that ended leaves the decode set and gives back its table row, and `cache_req(finished=True)` puts its tokens into the tree and unlocks them;
- a request that just finished its prefill gets its prompt into the tree (`cache_req(finished=False)`);
- slots freed here go back to the free list together, at the end (`lazy_free_region`).

**The detokenizer** ([`tokenizer/detokenize.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/tokenizer/detokenize.py#L69-L111), borrowed from SGLang) turns tokens into text one at a time. That is harder than decoding a finished list, because one token can be half a character: an emoji can span two tokens, and the first one alone decodes to “�”. So for each request it keeps the ids so far and how much text it has sent, and sends only text that can no longer change:

```py
new_text = read_str[len(surr_str) :]
# Streaming chunk: update the decode status
if len(new_text) > 0 and not new_text.endswith("�"):
    output_str = s.decoded_str + new_text
    s.decoded_str = output_str
    s.surr_offset = s.read_offset
    s.read_offset = len(s.decoded_ids)
else:
    new_text = find_printable_text(new_text)
    output_str = s.decoded_str + new_text

incremental_output = output_str[s.sent_offset :]
s.sent_offset = len(output_str)
```

```txt
 new token        all ids decode to  sent now
 "Boil"           "Boil"             "Boil"
 " water"         "Boil water"       " water"
 🍝, first half   "Boil water�"      nothing
 🍝, second half  "Boil water🍝"     "🍝"
```

*Figure 20. Streaming text. A half character is held back until its other half arrives. (How many tokens an emoji takes depends on the tokenizer.)*

**The API server** receives a `UserReply` with the new text and streams it as server-sent events in OpenAI’s format, ending with `data: [DONE]`. If the client disconnects, it sends an `AbortMsg`; the scheduler removes the request from the waiting list or the decode set, gives back its row, and puts its K and V into the tree, as for a finished request.

**Takeaway:** the CPU appends, checks and frees one step behind the GPU, and text leaves the detokenizer only once it can’t change.

### Step 10 · More than one GPU

With `--tp N`, each layer of the model is split across N GPUs, and every GPU computes its part of every layer. This is *tensor parallelism*. mini-SGLang runs **one scheduler process per GPU**, each with its own copy of the scheduler state, and keeps them in step:

```txt
 tokenizer ─► rank 0 scheduler ──────────┐
                 │  GPU 0                │ same
                 │                       │ messages
                 │                       ▼
                 │             rank 1 … N-1 schedulers
                 │               GPUs 1 … N-1
                 ▼
             detokenizer  (only rank 0 replies)
```

*Figure 21. Tensor parallelism. Only rank 0 talks to the tokenizer; it forwards every message to the other ranks, so all ranks schedule the same batches.*

How the ranks stay identical ([`scheduler/io.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/io.py#L88-L107)):

- Rank 0 receives from the tokenizer and republishes each raw message to the other ranks over a ZeroMQ publish/subscribe socket.
- It also broadcasts *how many* messages it got this turn, over a CPU process group, so every rank reads the same number before it schedules.
- Every rank then runs the same scheduling code on the same input, so the batches match. Decode batches are sorted by `uid` for the same reason.
- Only rank 0 sends results to the detokenizer.

```py
pending_raw_msgs: List[bytes] = []
while not self._recv_from_tokenizer.empty():
    pending_raw_msgs.append(
        self._recv_from_tokenizer.get_raw())

# broadcast the number of raw messages to all ranks
src_tensor = torch.tensor(len(pending_raw_msgs))
self.tp_cpu_group.broadcast(src_tensor, root=0).wait()

for raw in pending_raw_msgs:
    self._send_into_ranks.put_raw(raw)
    pending_msgs.append(
        self._recv_from_tokenizer.decode(raw))
```

**How a layer is split** ([`layers/linear.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/layers/linear.py#L109-L127)):

- `qkv_proj` and `gate_up_proj` are *column-parallel*: each GPU holds a slice of the outputs, so it computes some of the attention heads and part of the MLP’s hidden layer. No communication is needed.
- `o_proj` and `down_proj` are *row-parallel*: each GPU holds the matching slice of the inputs and computes a partial sum, and the GPUs add their sums together with an **all-reduce**.
- The embedding and the LM head split the vocabulary: the embedding ends with an all-reduce, the logits with an all-gather.
- The KV cache is split by KV head: each GPU stores K and V only for its own heads. If there are fewer KV heads than GPUs, heads are copied.

```py
class LinearRowParallel(_LinearTPImpl):
    # ...
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias)
        if self._tp_size > 1:
            y = self._comm.all_reduce(y)
        return y
```

So each layer needs two all-reduces, one after attention and one after the MLP. By default they go through mini-SGLang’s own small NCCL wrapper (`pynccl`); `--disable-pynccl` switches to PyTorch’s.

**Takeaway:** every GPU runs its own scheduler on identical input, and two all-reduces per layer stitch the split model back together.

# Wrapping up

One request, start to finish:

1. The API server gives it a `uid`, and the tokenizer turns it into ids.
2. The scheduler queues it and admits it once its worst case fits: a table row, the cached prefix from the radix tree, slots for the rest.
3. Prefill runs its uncached tokens, in chunks of 8,192 if needed, and its prompt goes into the tree.
4. Decode steps add one token each. Their inputs are read straight from `token_pool`, they are replayed from CUDA graphs, and the CPU works one step behind the GPU.
5. Each token is detokenized and streamed back. When the request ends, its row is freed and its tokens stay in the tree until the memory is needed.

**Where to start reading.** This order follows the article:

1. `core.py`: `Req`, `Batch`, `Context` (about 140 lines);
2. `scheduler/scheduler.py`: `overlap_loop`, `_prepare_batch`, `_process_last_data`;
3. `scheduler/prefill.py` and `scheduler/decode.py`: admission and chunks;
4. `scheduler/cache.py` and `kvcache/radix_cache.py`: slots and the tree;
5. `engine/engine.py` and `engine/graph.py`: memory, the forward pass, graphs;
6. `attention/fi.py`, `layers/attention.py`, `models/qwen3.py`: the model;
7. `server/` and `tokenizer/`: the two ends.

**Things to try**, each one flag or variable away:

- `MINISGL_DISABLE_OVERLAP_SCHEDULING=1`: turn overlap off and compare tokens per second;
- `--cache-type naive`: turn the radix cache off;
- `--max-prefill-length 2048`: smaller chunks;
- `--cuda-graph-max-bs 0`: no CUDA graphs;
- `--page-size 16`: bigger pages, coarser prefix matching;
- `python -m minisgl --model Qwen/Qwen3-0.6B --shell`: chat in the terminal.

The whole engine is one loop around two tables and a tree. Most of the remaining code is there to make that loop fast.

# Appendix A · Mixture-of-experts models

mini-SGLang also runs Qwen3’s mixture-of-experts (MoE) models ([`models/qwen3_moe.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/models/qwen3_moe.py#L18-L41)). Only the MLP changes. Instead of one MLP per layer there are many *experts*, and a small *router* sends each token to a few of them ([`models/utils.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/models/utils.py#L68-L76)):

```py
num_tokens, hidden_dim = hidden_states.shape
hidden_states = hidden_states.view(-1, hidden_dim)
router_logits = self.gate.forward(hidden_states)
final_hidden_states = self.experts.forward(
    hidden_states=hidden_states, router_logits=router_logits
)
```

The `fused` backend ([`moe/fused.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/moe/fused.py#L225-L256)) then:

1. picks each token’s top-k experts and their weights from the router’s scores (`topk_softmax`, renormalized when the model’s config asks for it);
2. sorts the (token, expert) pairs by expert and pads each expert’s group to the kernel’s block size (`moe_align_block_size`; these two come from `sgl-kernel`, SGLang’s kernel library);
3. runs every expert’s gate-and-up projection in one Triton kernel (`fused_moe_kernel`), then `silu_and_mul`, then the down projection with the same kernel, scaled by the router weights;
4. adds up each token’s top-k results (`moe_sum_reduce`).

```txt
 token ─► router ─► top-k experts, e.g. 2 and 5 (k = 2)
            │
            ├─► expert 2: gate_up → silu × up → down ─┐
            └─► expert 5: gate_up → silu × up → down ─┤
                          weighted sum of the two ◄───┘
```

*Figure 22. Mixture of experts. Each token goes through only its top-k experts. Grouping the tokens by expert lets one kernel launch serve all the experts.*

With tensor parallelism, every GPU holds a slice of every expert’s hidden layer, and the layer ends with an all-reduce, as in a dense MLP.

# Appendix B · Loading the weights

Two choices keep loading simple ([`layers/base.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/layers/base.py#L15-L53), [`models/weight.py`](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/models/weight.py#L16-L23)):

- **No `torch.nn.Module`.** Layers subclass a small `BaseOP` whose `state_dict` and `load_state_dict` walk the object’s attributes: every public tensor attribute is a weight, and every `BaseOP` attribute is a sub-layer. Loading swaps each `meta` tensor for the real one, after checking its shape and dtype.
- **Stream, slice and merge on the way in.** `load_weight` reads the safetensors files one tensor at a time, straight onto the GPU. It cuts each tensor down to this GPU’s slice, and merges `q_proj`, `k_proj` and `v_proj` into `qkv_proj`, and `gate_proj` and `up_proj` into `gate_up_proj`, holding only the parts it is still waiting for:

```py
_MERGE_GROUPS = {
    ".q_proj": (".qkv_proj", ("q", "k", "v")),
    ".k_proj": (".qkv_proj", ("q", "k", "v")),
    ".v_proj": (".qkv_proj", ("q", "k", "v")),
    ".gate_proj": (".gate_up_proj", ("gate", "up")),
    ".up_proj": (".gate_up_proj", ("gate", "up")),
}
```

# References

1. mini-SGLang at commit `9a91cfa`, with its `docs/structures.md` and `docs/features.md`: https://github.com/sgl-project/mini-sglang/tree/9a91cfafe754aa85daee49998176275667eb58f2
2. Ziyi Xu, “Mini-SGLang: Efficient Inference Engine in a Nutshell”, LMSYS blog, December 17, 2025: https://www.lmsys.org/blog/2025-12-17-minisgl
3. Lianmin Zheng et al., “SGLang: Efficient Execution of Structured Language Model Programs” (RadixAttention), NeurIPS 2024: https://arxiv.org/abs/2312.07104
4. “SGLang v0.4” (the overlap scheduler), LMSYS blog, December 4, 2024: https://lmsys.org/blog/2024-12-04-sglang-v0-4/
5. NanoFlow (overlapping CPU and GPU work): https://arxiv.org/abs/2408.12757
6. Sarathi-Serve (chunked prefill): https://arxiv.org/abs/2403.02310
7. Woosuk Kwon et al., “Efficient Memory Management for Large Language Model Serving with PagedAttention”, SOSP 2023: https://arxiv.org/abs/2309.06180
8. FlashInfer: https://github.com/flashinfer-ai/flashinfer
9. PyTorch, CUDA graphs: https://pytorch.org/docs/stable/notes/cuda.html#cuda-graphs
10. This note’s format follows junuxyz’s “Inside nano-vLLM”: https://github.com/junuxyz/mlsys-notes/blob/main/notes/inference-engine/inside-nano-vllm.md
