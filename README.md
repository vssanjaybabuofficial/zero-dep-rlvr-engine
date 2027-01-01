# zero-dep-rlvr-engine

**Zero-dependency PyTorch + Triton distributed inference and verifiable RLVR post-training engine.**

One small, readable codebase that does the two halves of modern LLM post-training:

1. **Serving**: a paged-KV-cache inference engine with continuous batching, tensor parallelism and Triton kernels.
2. **Learning**: Reinforcement Learning from Verifiable Rewards (RLVR). The model produces rollouts, programmatic verifiers score them (math answers, unit tests, format rules) and a GRPO-style policy update learns from the scores.

The only runtime dependency is `torch`. `triton` is optional and used when a CUDA GPU is present. There is no `transformers`, `vllm`, `deepspeed`, `accelerate`, `safetensors` or `tokenizers` dependency: every component is implemented here, so you can read it, change it and trust it.

## Why

Production RLVR stacks usually glue together a serving framework, a training framework and a reward service, and then fight weight-sync and version drift between them. This project keeps the whole loop in one process group and one codebase:

```
prompts ──► [ inference engine ] ──► completions ──► [ verifiers ] ──► rewards
                 ▲  (paged KV, continuous batching, TP)                    │
                 │                                                         ▼
                 └──────── shared weights ◄──── [ GRPO trainer ] ◄── advantages
```

## Features (target scope)

- **Model**: Llama / Qwen2-family decoder (RMSNorm, RoPE with Llama-3 scaling, GQA, SwiGLU), loaded directly from Hugging Face `safetensors` checkpoints with a built-in reader.
- **Inference**: paged KV cache with a block manager, a continuous-batching scheduler with preemption, and temperature, top-k and top-p sampling that returns per-token logprobs.
- **Kernels**: Triton RMSNorm, SwiGLU and paged decode attention, each with a pure-PyTorch reference fallback so everything also runs on CPU and Apple Silicon.
- **Distributed**: Megatron-style tensor parallelism (column/row-parallel linears and a vocab-parallel embedding) on `torch.distributed`, SPMD-launched with `torchrun`.
- **RLVR**: math-answer, code-execution, exact-match and format verifiers that can be combined; group-relative advantages; a clipped-ratio policy loss with a KL penalty to a reference model; a trainer where rollouts always use the latest weights.

## Status

Early development. Work happens on the `develop` branch. `main` holds only reviewed releases.

## License

Apache-2.0. See [LICENSE](LICENSE).
