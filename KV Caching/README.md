# KV Cache

# TLDR:

Caching the Key ($K$) and Value ($V$) states during multiple token generation steps and only happens in the decoder.

Encoder models are not generative and thus do not have KV caching

# Why cache?

Since the decode is causal, at each generation step we are recalculating the same previous token attention, even when we only want to calculate the attention for the new token (e.g. token 4 in the image below) 

$$
A = \mathrm{softmax}(\frac{Q K^\top}{\sqrt{d_k}})V 
$$

![image.png](images/image.png)

In the image above, the purple $K^T$ columns and $V$ rows are cached. With KV Caching, the matrices are smaller and thus matrix multiplication is faster. 

# Step-by-step Process:

1. **First generation:** when the model sees the first input, it calculates and stores its keys and values in the cache
2. **Next tokens**: for each new token, the model retrieves the stored keys and values and add the new ones instead of starting over 
3. **Efficient Attention Computation**: Calculate attention using cached $K$ and $V$along with the new $Q$ to compute the output 
4. **Update input**: add the newly generated token to the input.
5. Repeat from step 2 until $<EOS>$ token generated. 

# Computations that will not be repeated

1. $K$ and $V$ projections for previous tokens
2. All earlier layers’ forward pass for the whole prefix i.e. dont need to re-encode tokens $1…t$ through layer $1…L$ again 
3. Full attention matrix work for `prefix x prefix` at each step
    1. no longer do attention where queries include all tokens
    2. instead at each step $t + 1$ , compute attention only for the new query against cached keys 

With cache, at step $t + 1$ per layer, only compute:

1. new tokens’s $Q, K, V$
2. attention scores for token $t+1$: $QK^T$
3. attention output: $softmax(scores)V$

# Comparison

| **Feature** | **Standard Inference** | **KV Caching** |
| --- | --- | --- |
| **Computation per token** | The model repeats the same calculations for every token. | The model reuses past calculations for faster results. |
| **Memory Usage** | Uses less memory at each step, but memory grows with longer texts. | Uses extra memory to store past information, but keeps things efficient. |
| **Speed** | Gets slower as the text gets longer because it repeats work. | Stays fast even with longer texts by avoiding repeated work. |
| **Efficiency** | High computational cost and slower response times. | Faster and more efficient since the model remembers past work. |
| **Handling Long Texts** | Struggles with long texts due to repeated calculations. | Perfect for long texts as it remembers past steps. |

# Paged Attention

PagedAttention in KV cache is similar to OS virtual paging: think of blocks as pages, tokens as bytes, and requests as processes. PagedAttention is the attention kernel that reads K and V through a block table. The part that hands out blocks is vLLM's KV cache manager.

Before PagedAttention, request KV cache allocated space was sized for the longest the request might grow as we won’t know how long the sequence will grow.

With it, each request now has its own block table that maps its logical blocks to physical blocks. Note that both blocks are of the same size (64 tokens by default on vLLM).

![image.png](images/image%201.png)

Similar to OS virtual addresses and pages, an OS needs virtual addresses for 4 problems:

1. two programs want the same address;
2. a bug in one program wrecks another;
3. a program can't grow (internal fragmentation);
4. free space breaks into gaps (external fragmentation).

KV Caching faces problem (3) and (4) as well.

So we have pages so that:

1. **A request can grow.** It gets one more block each time it fills one, instead of a big piece reserved up front.
    - This removes the slots held for tokens not made yet.
    - It shrinks internal fragmentation to the last block, the one that's partly full: at most 63 empty slots per request.

    ![image.png](images/image%202.png)

2. KV cache memory can be split up into multiple pages to use up free memory even if there are no contiguous physical blocks of memory (solves external fragmentation).
3. **Requests can share.** Two block tables can list the same physical block (prefix caching, see below).

# Prefix caching

Prefix caching builds on PagedAttention.

Requests that start with the same prompt (e.g. system prompt) point at the same KV blocks, so that prompt is stored and computed once. It is hashed by taking `hash(parent_hash, this block's 64 tokens, extras)`:

- The parent's hash already stands for every token before it. So the result is the same as hashing all the tokens so far, but each block hashes only its own 64.
- The extras are the LoRA adapter, image hashes, `cache_salt` and prompt embeddings.

These prefixes are modelled as a tree, whereby the nodes are the KV cache matrices while the edges are prompts.

![image.png](images/image%203.png)

**When a new request comes in:**

1. Cut its prompt into full blocks and hash them in order.
2. Look each hash up, and stop at the first miss.
3. Start its block table with the blocks that matched; their ref counts go up.
4. Give it new blocks for the rest. Each new block joins the dictionary once it is full, so later requests can share it.

## Eviction

While a request runs, its blocks have a ref count of 1 or more, so nothing can evict them. When ref count drops to 0, they are not evicted yet, but instead depend on the eviction policy (e.g. least recently used). It frees the request’s last blocks (i.e. starting from the leaf nodes) first, so that a shared prefix outlives the request’s own tails.

![image.png](images/image%204.png)

# References:

1. [https://huggingface.co/blog/not-lain/kv-caching](https://huggingface.co/blog/not-lain/kv-caching)
2. [https://medium.com/@joaolages/kv-caching-explained-276520203249](https://medium.com/@joaolages/kv-caching-explained-276520203249)