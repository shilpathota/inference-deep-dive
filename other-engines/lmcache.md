# LMCache

A KV-cache layer that plugs into engines (notably vLLM) to extend prefix reuse
beyond GPU memory.

- **Tiering**: GPU → CPU RAM → NVMe / remote backends, with chunked KV storage
  and asynchronous transfer overlapped with compute.
- **CacheBlend**: non-prefix reuse — retrieved chunks (RAG passages) are reused
  even at different positions, with selective recompute of a small fraction of
  tokens to fix cross-attention, instead of full prefill.
- **Sharing**: KV can be shared across engine instances through the store.

Why it matters: RAG/agent prompts are assembled from reusable pieces whose
order varies; exact-prefix caching alone leaves most reuse on the table.

[← Other engines](README.md)
