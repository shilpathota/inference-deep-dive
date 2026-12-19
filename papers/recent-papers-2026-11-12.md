# Recent Papers: Prefix / KV Cache (Nov–Dec 2026)

Theme of the month: agent workloads break naive LRU prefix caching — context
rewrites, shared system prompts, hybrid-model state, and multi-instance
residency are the frontier.

## Coordinated residency + adaptive eviction (CoRE/APP)
- arXiv:2612.16206 (10 Dec 2026) — https://arxiv.org/abs/2612.16206
- Multi-instance KV as one globally shared logical object; reclaim duplicates
  first; evict suffixes made unusable by context rewriting; revisit gaps
  measured in interleaved requests, not wall time.
- vLLM + Mooncake: mean TTFT −38% with host tier, −52% without; APP alone −34%.

## Premix: optimal caching for hybrid LLMs
- arXiv:2612.17776 (10 Dec 2026) — https://arxiv.org/abs/2612.17776v1
- RadixGraph co-schedules KV cache + recurrent state with dependency-aware,
  near-optimal eviction; extends to tiered memory and DP replicas.
- 2.8–7.1× throughput, ~2× lower mean TTFT vs state-of-the-art serving.

## PrefixChain: compact prefix caching for hybrid LLMs
- arXiv:2611.40264 (30 Nov 2026) — https://arxiv.org/abs/2611.40264
- Recurrent-state checkpoints compressed like video: anchor I-states + low-rank
  residual P-states; 31–56× smaller checkpoints, up to ~5× lower mean TTFT.

## Shared system prompt eviction for agents
- arXiv:2612.00909 (1 Dec 2026)
- Eviction policies that treat shared prefix tokens like any others destroy
  tool-doc recall; keeping the shared prefix costs no extra per-session memory
  under prefix caching and improves command-format adherence 10–22 points.

## DP-Prefix: private prefix sharing
- arXiv:2612.23651 — https://arxiv.org/html/2612.23651
- Differentially-private admission to a shared prefix cache; keeps ~78% of
  unrestricted-sharing hits at strong privacy (ε=1).

## KaleidoKV: rearranging RAG evidence for reuse
- arXiv:2611.19253 (14 Nov 2026) — https://arxiv.org/abs/2611.19253
- Plans evidence order across an offline batch + prefix-ready admission;
  1.24–1.75× throughput vs strongest baseline.

## Nebula: distributed position-independent caching
- arXiv:2611.09474 (6 Nov 2026) — http://arxiv.org/abs/2611.09474
- Non-prefix segment reuse as a first-class cluster citizen; median TTFT
  −61% vs strongest baseline, recovers ~76% of prefix-cache misses.

## Implications for vLLM contributions

1. Eviction is the highest-leverage small change: protect shared prefixes,
   model revisit gaps, handle context-rewrite invalidation.
2. Hybrid-model residency (KV + recurrent state) is underserved in all engines.
3. Residency/observability metrics are prerequisites for every policy above.
4. Non-prefix reuse is coming; connector interfaces should anticipate it.

[← Papers index](README.md)
