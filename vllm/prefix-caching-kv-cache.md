# Prefix Caching + KV Cache in vLLM

Current deep-dive topic. Concepts first: [KV cache](../concepts/kv-cache.md),
[prefix cache](../concepts/prefix-cache.md). Full 15-page version:
[PDF guide](../docs/vllm-prefix-caching-kv-cache-guide.pdf).

> Code snippets below are abridged from vLLM design/API docs; confirm
> version-specific defaults and flags against the checkout you run.

## 1. What it is (in vLLM terms)

Automatic Prefix Caching (APC) reuses full KV blocks across requests whose
token prefixes are identical. Blocks are content-addressed by a chained hash,
reference-counted while in use, and evictable (LRU) when free. Only **full**
blocks are cacheable — a partial tail block is never shared.

## 2. Request / code workflow

1. Request arrives; scheduler asks the KV cache manager what is already computed.
2. `get_computed_blocks` hashes the prompt block-by-block and finds the longest
   cached prefix.
3. Scheduler sets `num_computed_tokens` to the matched length; prefill only
   runs for the remainder (possibly chunked across steps).
4. `allocate_slots` allocates new blocks for the uncomputed tail, touching
   (pinning) the reused blocks so they cannot be evicted mid-request.
5. As decode appends tokens and blocks fill, new full blocks are hashed and
   inserted into the cache index.
6. On finish/preemption, blocks are freed: refcount drops; at zero they join
   the free queue and become eviction candidates, still reusable until reused
   for another block.

## 3. Code map (read in this order)

| File (vllm/v1/core/…) | What to learn |
|---|---|
| `kv_cache_utils.py` | Block hashing (`hash_block_tokens`), block IDs, free queue |
| `block_pool.py` | Physical block pool, cached-block index, touch/free, eviction |
| `kv_cache_manager.py` | `get_computed_blocks`, `allocate_slots`, coordinator glue |
| `kv_cache_coordinator.py` | Multi-group / hybrid-model cache coordination |
| `sched/scheduler.py` | How computed tokens + token budget drive scheduling |
| `tests/v1/core/test_prefix_caching.py` (and neighbours) | Behaviour contracts |

## 4. Code snippets (abridged)

### Chained block hash — identity includes the whole prefix

```python
def hash_block_tokens(parent_block_hash, curr_block_token_ids, extra_keys=None):
    # A block is reusable only if its parent chain and tokens match exactly.
    return hash((parent_block_hash, tuple(curr_block_token_ids), extra_keys))
```

Why chained: identical tokens after a different prefix have different KV, so
the parent hash must be part of the key. `extra_keys` separates e.g. LoRA
adapters or multimodal inputs that change KV for the same tokens.

### Finding the cached prefix

```python
def get_computed_blocks(request):
    computed = []
    parent_hash = None
    for block_token_ids in chunk(request.prompt_token_ids, block_size):
        if len(block_token_ids) < block_size:
            break  # partial tail block: never cached/shared
        h = hash_block_tokens(parent_hash, block_token_ids, extra_keys)
        block = block_pool.get_cached_block(h)
        if block is None:
            break  # first miss ends the reusable prefix
        computed.append(block)
        parent_hash = h
    return computed, len(computed) * block_size  # blocks, num_computed_tokens
```

### Allocating the tail and pinning reuse

```python
def allocate_slots(request, num_new_tokens, computed_blocks):
    block_pool.touch(computed_blocks)      # refcount++ : cannot be evicted
    new_blocks = block_pool.get_new_blocks(num_blocks_needed)
    # If allocation fails, scheduler preempts / waits; cached-but-free
    # blocks are evicted LRU-first to make room.
    return computed_blocks + new_blocks
```

### Freeing and eviction

```python
def free_blocks(blocks):
    for b in reversed(blocks):   # suffix first: leaves evict before prefixes
        b.ref_cnt -= 1
        if b.ref_cnt == 0:
            free_queue.append(b)  # reusable until evicted for a new block
```

Freeing in reverse keeps shared prefixes alive longest — eviction naturally
trims suffixes before the common prefix.

## 5. Debugging walkthrough (how inputs change state)

Block size 4 for illustration. Watch block table, cached set, computed tokens.

| Step | Request tokens | Cache before | Hit | Computed tokens | After |
|---|---|---|---|---|---|
| T1 | A B C D E F | empty | none | 0 | blocks [ABCD] cached, [EF..] partial |
| T2 | A B C D X Y | [ABCD] | [ABCD] | 4 | prefill only X Y; [ABCD] refcount pinned |
| T3 | A B C D E F G H | [ABCD] | [ABCD] | 4 | [EFGH] fills → cached |
| T4 | A B C D E F G H I | [ABCD][EFGH] | both | 8 | prefill only I |
| T5 | A B C X … | [ABCD][EFGH] | none* | 0 | *block [ABCX] ≠ [ABCD]: one token change kills the block and everything after |

Lessons: reuse is block-granular (T2/T5), partial tails never hit (T1),
prefix identity is chained (T5), and hits grow as repeated structure fills
whole blocks (T3→T4). When debugging a "cache not hitting" report, check in
order: prefix actually identical? divergence inside first block? block size vs
prompt structure? eviction between requests? extra keys (LoRA/mm) differing?

## 6. Outside vLLM (summary)

- **SGLang**: token-level radix tree + HiCache tiering — finer matching,
  tree-aware eviction. See [comparison](../sglang/radix-attention-hicache.md).
- **LMCache / CacheBlend**: tiered + non-prefix chunk reuse for RAG.
- **Mooncake**: shared distributed KV store across instances.
- **Dynamo / llm-d**: cache-aware routing above the engine.
- **TensorRT-LLM**: paged KV + partial-block reuse, NVIDIA kernels.

## 7. Improvements / contribution ladder

1. Tests + docs for edge cases (partial tail, extra keys, hybrid groups).
2. Observability: hit-rate by prefix source, eviction reasons, wasted residency.
3. Eviction quality for agent workloads (protect shared system prompt,
   revisit-gap-aware policies — see recent papers).
4. Partial-tail / finer-granularity reuse to close the gap with radix matching.
5. Hybrid-model checkpoint residency (KV + recurrent state co-scheduling).
6. Tiering: smarter CPU/NVMe offload admission; anti-thrashing under rewrites.
7. Non-prefix chunk reuse (CacheBlend-style) as an RFC.

## 8. Open-issue angles

Filter the vLLM issue board to prefix-caching / KV-cache / KV-offloading;
few are labelled good-first-issue, so enter via tests/docs/observability on a
real issue, claim it with a reproduction, then climb the ladder above.

## Sources

- vLLM prefix caching design docs: https://docs.vllm.ai/en/latest/design/prefix_caching/
- vLLM repo: https://github.com/vllm-project/vllm
- Recent papers: [papers/recent-papers-2026-11-12.md](../papers/recent-papers-2026-11-12.md)

[← vLLM index](README.md)
