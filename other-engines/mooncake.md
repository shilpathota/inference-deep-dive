# Mooncake

A KV-cache-centric serving architecture: a **shared distributed KV store**
across a cluster, so prefix state computed once can be reused by any instance.

- Decouples KV residency from a single engine's GPU memory.
- Enables prefill/decode disaggregation with KV transfer between pools.
- Used as a backend by SGLang HiCache and vLLM KV connectors; recent research
  (CoRE/APP) builds coordinated residency + adaptive eviction on vLLM+Mooncake.

Open problems: duplicate copies across tiers, global eviction, transfer vs
recompute decisions — see [recent papers](../papers/recent-papers-2026-11-12.md).

[← Other engines](README.md)
