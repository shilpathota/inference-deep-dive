# KV Cache

## What it is

During transformer inference, every token produces a **key (K)** and **value (V)**
vector at every layer. When generating the next token, attention needs K/V of
*all previous tokens*. Recomputing them each step would be quadratic waste, so
engines store them: that store is the **KV cache**.

- **Prefill**: the prompt is processed in parallel; K/V for every prompt token
  is computed and cached. Prefill cost drives **time to first token (TTFT)**.
- **Decode**: one token at a time; each step reads the whole KV cache and
  appends one token's K/V. Decode is usually **memory-bandwidth bound**.

## Why it dominates memory

KV cache size per token:

```
bytes/token = 2 (K and V) × layers × kv_heads × head_dim × bytes_per_element
```

Example (Llama-3-8B class: 32 layers, 8 KV heads, head_dim 128, FP16):

```
2 × 32 × 8 × 128 × 2 bytes = 128 KB per token
```

A 8K-token request ≈ 1 GB of KV cache. Multiply by concurrent requests and
long agent contexts, and KV cache — not weights — decides how many requests
fit on a GPU. This is why KV management is the central problem of serving.

## Key ideas built on KV cache

- **PagedAttention** (vLLM): split KV cache into fixed-size blocks (pages),
  allocated on demand and shared by reference — OS virtual memory for attention.
  Kills fragmentation and enables sharing.
- **Prefix caching**: if two requests share an identical token prefix, their
  KV blocks for that prefix are identical and can be reused. See
  [prefix-cache.md](prefix-cache.md).
- **KV quantization**: FP8/INT8 KV halves memory vs FP16 with small quality cost.
- **Tiering/offloading**: move cold KV blocks GPU → CPU RAM → NVMe → remote store.
- **Eviction**: when memory is full, drop blocks least likely to be reused
  (usually LRU) — the quality of this choice is an active research area.

## Hybrid models complicate it

Linear-attention / sliding-window layers keep a fixed-size recurrent state
instead of a growing KV cache. Prefix reuse then needs *both* the KV blocks
and a recurrent-state checkpoint — see Premix and PrefixChain in
[recent papers](../papers/recent-papers-2026-11-12.md).

[← Concepts index](README.md) · [Prefix Cache →](prefix-cache.md)
