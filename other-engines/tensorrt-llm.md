# TensorRT-LLM

NVIDIA's inference engine; now PyTorch-runtime based (the ahead-of-time
TensorRT engine backend was removed in the v1.3 line).

Notes for the prefix/KV topic:

- In-flight (continuous) batching over a **paged KV cache**, like vLLM.
- Prefix reuse with **partial-block reuse** — finer than vLLM's full-block hits.
- Strength: NVIDIA's own kernels and quantization formats (FP8/NVFP4) on
  Hopper/Blackwell; pairs with Dynamo for disaggregated serving.
- Limitation: NVIDIA-only hardware; release cadence/maturity differs from vLLM.

Watch: whether partial reuse + kernel quality beats vLLM's ecosystem breadth
on shared-prefix workloads at equal cache capacity.

[← Other engines](README.md)
