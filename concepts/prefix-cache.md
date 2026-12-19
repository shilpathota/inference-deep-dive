# Prefix Cache

## What it is

**Prefix caching** reuses KV-cache state computed for a previous request when a
new request starts with the *identical token prefix*. The engine skips prefill
for the matched prefix and only computes the rest, cutting TTFT and cost.

It matters most where prefixes repeat:

- **Agents**: same system prompt + tool definitions every turn; long multi-turn
  history resent each step, short outputs.
- **RAG**: shared instructions + overlapping retrieved passages.
- **Chat**: conversation history is a prefix of the next request.
- **Few-shot / structured prompts**: identical scaffolding, different payload.

Rule of reuse: exact token match from position 0 up to the first difference —
and, in block-based systems, only in whole blocks.

## Strategies and types

### 1. Exact-prefix indexing
- **Hash-based blocks** (vLLM): each block hashed from parent hash + its tokens
  (+ extra keys like LoRA/multimodal). Lookup is a hash-table hit per block.
- **Radix tree** (SGLang RadixAttention): token-level tree of cached prefixes;
  match can end mid-block, and eviction is tree-aware (leaves first).

### 2. Non-prefix (position-independent) reuse
Reuse a chunk (e.g. a retrieved passage) even when it appears after a different
prefix. Systems: CacheBlend, Nebula, LMCache chunk reuse. Harder: KV depends on
position and preceding context, so selective recompute/blending is needed.

### 3. Tiering and offloading
Keep more prefix state than GPU memory allows: GPU → CPU RAM → NVMe → shared
remote store (LMCache, Mooncake, SGLang HiCache, vLLM native offloading /
KV connectors). Trade-off: transfer time vs recompute time.

### 4. Compression
Quantized KV (FP8/INT4), low-rank/recurrent-state compression for hybrid
models (PrefixChain), deduplication across instances (CoRE).

### 5. Eviction policy
Which blocks to drop under pressure: LRU is the default almost everywhere;
research shows agent workloads need better (revisit-gap models, protecting
shared system prompts, anti-thrashing admission). See
[recent papers](../papers/recent-papers-2026-11-12.md).

### 6. Cache-aware scheduling and routing
Send a request to the replica that already holds its prefix (Dynamo, llm-d,
SGLang router), or order/admit requests so shared prefixes are computed once
(KaleidoKV-style planning for offline RAG).

### 7. Privacy-aware sharing
Shared caches leak through timing (hit = faster). DP-Prefix explores
differentially-private admission for cross-user sharing.

## Mental model

```
Request tokens:  [system prompt........][tools....][history......][new]
Cached blocks:   [==== hit ====][==== hit ====][== hit ==][compute]
Prefill paid:    only for the uncached tail
```

Savings ≈ matched prefix length; granularity (block vs token), residency
(which tier), and hit probability (eviction/routing) decide real-world gains.

## Where to go next

- Implementation: [vLLM prefix caching](../vllm/prefix-caching-kv-cache.md)
- Comparison: [SGLang RadixAttention + HiCache](../sglang/radix-attention-hicache.md)
- Research frontier: [recent papers](../papers/recent-papers-2026-11-12.md)

[← Concepts index](README.md)
