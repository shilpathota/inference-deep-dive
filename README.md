# Inference Deep Dive — Knowledge Base

A learning knowledge base on LLM inference systems: how engines serve models
fast, where the memory goes, and how the major open-source engines differ.
Maintained by [Shilpa Thota](https://shilpathota.com) as part of a public
open-source contribution journey, starting with **vLLM prefix caching + KV cache**.

> Status: active deep dive #1 — Prefix Caching + KV Cache (Dec 2026).

## How to read this repo

Start with the concepts, then read one engine's implementation, then compare
with the others, then check recent papers for where the field is moving.

## Index

### Concepts
- [Concepts index](concepts/README.md)
- [KV Cache](concepts/kv-cache.md) — what it is, why it dominates memory, sizing math
- [Prefix Cache](concepts/prefix-cache.md) — reuse across requests, strategies and types

### vLLM
- [vLLM index](vllm/README.md)
- [Prefix Caching + KV Cache in vLLM](vllm/prefix-caching-kv-cache.md) — implementation,
  code snippets, debugging walkthrough, improvements, open-issue angles
- [PDF guide](docs/vllm-prefix-caching-kv-cache-guide.pdf) — 15-page detailed documentation

### SGLang
- [SGLang index](sglang/README.md)
- [RadixAttention + HiCache](sglang/radix-attention-hicache.md) — comparison with vLLM

### Other engines & systems
- [Other engines index](other-engines/README.md)
- [TensorRT-LLM](other-engines/tensorrt-llm.md)
- [LMCache](other-engines/lmcache.md)
- [Mooncake](other-engines/mooncake.md)
- [NVIDIA Dynamo + llm-d](other-engines/dynamo-llm-d.md)

### Papers
- [Papers index](papers/README.md)
- [Recent papers: Nov–Dec 2026](papers/recent-papers-2026-11-12.md)

### Experiments
- [Experiments index](experiments/README.md)

## Roadmap of deep dives

1. ✅ Prefix Caching + KV Cache (current)
2. ⏳ Scheduler + chunked prefill + continuous batching
3. ⏳ Speculative decoding (EAGLE / MTP / n-gram)
4. ⏳ Structured outputs
5. ⏳ Quantization (FP8 / NVFP4 / AWQ)
6. ⏳ Disaggregated prefill/decode
7. ⏳ MoE / expert parallelism

## Conventions

- Every claim links to docs, code, or a paper where possible.
- Code snippets are abridged; file paths point to the real source.
- "Improvements" sections double as open-source contribution ideas.
