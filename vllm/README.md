# vLLM

[vLLM](https://github.com/vllm-project/vllm) — high-throughput LLM inference
and serving engine (PagedAttention, continuous batching, chunked prefill,
automatic prefix caching, speculative decoding, disaggregated serving).

## Deep dives

- [Prefix Caching + KV Cache](prefix-caching-kv-cache.md) — current focus:
  implementation, code walkthrough, debugging example, improvements, issues
- [PDF guide](../docs/vllm-prefix-caching-kv-cache-guide.pdf) — 15-page version

## Contribution goal

First merged PR in the prefix-caching / KV-cache area, climbing the ladder:
tests/docs → observability → bugfix → eviction/partial-reuse → RFC.

[← Back to knowledge base index](../README.md)
