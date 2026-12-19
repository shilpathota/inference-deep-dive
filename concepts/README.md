# Concepts

Engine-independent ideas behind LLM inference. Read these before any engine.

- [KV Cache](kv-cache.md) — per-layer key/value state, prefill vs decode, memory sizing
- [Prefix Cache](prefix-cache.md) — reusing KV state across requests; strategies and types

Planned: paged attention, chunked prefill, continuous batching, speculative
decoding, quantization, disaggregated serving, MoE routing.

[← Back to knowledge base index](../README.md)
