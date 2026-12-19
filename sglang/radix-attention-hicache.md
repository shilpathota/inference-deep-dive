# SGLang: RadixAttention + HiCache vs vLLM

## RadixAttention

SGLang indexes cached KV in a **radix tree** keyed by token sequences:

- Match is **token-granular**: reuse can end mid-block, unlike vLLM's
  full-block-only hits.
- The tree makes sharing structure explicit: common prefixes are shared nodes,
  divergence creates branches.
- Eviction is tree-aware: leaf nodes (least-shared suffixes) go first,
  protecting popular prefixes.
- The scheduler can order requests to maximise prefix reuse (cache-aware
  scheduling), and the router can send requests to replicas holding the prefix.

## HiCache

Hierarchical KV caching: GPU memory → CPU memory → external storage
(e.g. Mooncake / file / distributed backends), with the radix tree spanning
tiers. Goal: keep far more prefix state than GPU memory alone, paying transfer
instead of recompute.

## Comparison

| Dimension | vLLM APC | SGLang |
|---|---|---|
| Index | Hash table of blocks | Radix tree of token sequences |
| Match granularity | Full blocks only | Token-level |
| Eviction | LRU over free blocks (suffix-first free) | Tree-aware, leaves first |
| Tiering | Native offloading + KV connectors (LMCache, Mooncake…) | HiCache built in |
| Scheduling | Chunked prefill, token budget | Cache-aware request ordering + router |
| Strength | Broad hardware/model support, ecosystem | Shared-prefix / agentic workloads |

Measured reality check (multi-turn chat): both reuse ~91–92% of prompt tokens
when the cache fits the working set; cache **capacity and eviction** matter
more than match granularity. Granularity wins when prefixes diverge mid-block
or prompts are short.

## Contribution-relevant takeaways for vLLM

- Partial-tail reuse and eviction quality are the visible gaps.
- Tiering and routing are converging across engines; interfaces (connectors)
  matter as much as kernels.
- Hybrid-model state (recurrent checkpoints) is where both engines are weakest.

[← SGLang index](README.md) · [vLLM implementation](../vllm/prefix-caching-kv-cache.md)
