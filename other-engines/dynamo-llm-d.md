# NVIDIA Dynamo + llm-d

Orchestration layer above engines (vLLM, SGLang, TensorRT-LLM):

- **Prefill/decode disaggregation**: separate GPU pools scaled independently,
  KV transferred between them.
- **Cache-aware routing**: send requests to replicas already holding their
  prefix KV; track cache state cluster-wide.
- **Flow control / autoscaling**: admission, queueing, heterogeneous placement.

llm-d brings the same ideas to Kubernetes-native serving. The trend: engines
converge on paged KV + prefix reuse; differentiation moves up to routing,
residency, and SLO-aware control.

[← Other engines](README.md)
