# zero-dep-rlvr-engine

**Zero-dependency PyTorch + Triton distributed inference and verifiable RLVR post-training engine.**

[![CI](https://github.com/vssanjaybabuofficial/zero-dep-rlvr-engine/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/vssanjaybabuofficial/zero-dep-rlvr-engine/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![deps](https://img.shields.io/badge/runtime%20deps-torch%20only-brightgreen)
![license](https://img.shields.io/badge/license-Apache--2.0-lightgrey)

One small, readable codebase that does both halves of modern LLM post-training:

1. **Serving**: a paged-KV-cache inference engine with continuous batching, tensor parallelism and Triton kernels.
2. **Learning**: Reinforcement Learning from Verifiable Rewards (RLVR). The model produces rollouts, programmatic verifiers score them (math answers, unit tests, format rules) and a GRPO-style update learns from the scores.

The only runtime dependency is `torch`. `triton` is optional and used automatically on CUDA. There is no `transformers`, `vllm`, `deepspeed`, `accelerate`, `safetensors` or `tokenizers` dependency.

```
prompts ──► [ LLMEngine ] ──► completions ──► [ verifiers ] ──► rewards
               ▲  paged KV · continuous batching · TP              │
               │                                                   ▼
               └──── same nn.Module ◄──── [ GRPO update ] ◄── group advantages
```

Rollouts run on the same `nn.Module` that is being trained, so every rollout uses the latest weights and there is no weight-sync step.

## Features

| Area | What's there |
|---|---|
| **Model** | Llama / Qwen2 family: RMSNorm, GQA, SwiGLU, RoPE (default, linear, Llama-3 scaling), q/k/v bias, tied embeddings. Logits match HF `transformers` (parity tests included). |
| **Checkpoints** | Built-in memory-mapped `safetensors` reader/writer. Loads HF directories directly and shards tensors per rank while loading. |
| **Inference** | Paged KV cache with a block manager; continuous batching that mixes prefill and decode in one ragged batch; recompute preemption when memory runs out; greedy, temperature, top-k and top-p sampling with per-token logprobs; seeded and deterministic. |
| **Kernels** | Triton RMSNorm, SwiGLU and paged flash-decoding attention. Each has a pure-PyTorch reference fallback (CPU/MPS) and a reference-parity test. |
| **Distributed** | Megatron-style tensor parallelism (column/row-parallel linears, vocab-parallel embedding) on `torch.distributed`. Collectives are autograd-aware, so the same code trains under TP. SPMD launch with `torchrun`. |
| **RLVR** | Math (`\boxed{}`, LaTeX-aware normalization, exact fractions), code execution (per-test partial credit, resource limits, anti-forgery nonce), exact-match, regex-format and weighted composite verifiers. |
| **GRPO** | Group-relative advantages (optional std scaling, as in Dr. GRPO), clipped ratio with DAPO clip-higher, k3 KL to a frozen reference, token- or sequence-mean loss, micro-batched gradient accumulation with global normalization, zero-variance group filtering. |

## Install

```bash
git clone https://github.com/vssanjaybabuofficial/zero-dep-rlvr-engine.git
cd zero-dep-rlvr-engine
pip install -e ".[dev]"          # add ,triton on a CUDA machine
pytest -q
```

## Quickstart

### Generate from a Hugging Face checkpoint

```python
import torch
from zengine import LLMEngine, EngineConfig, SamplingParams
from zengine.model import from_pretrained

model = from_pretrained("/models/Qwen2.5-0.5B-Instruct", device="cuda", dtype=torch.bfloat16)
engine = LLMEngine(model, EngineConfig(gpu_memory_utilization=0.5))
outs = engine.generate([[151644, 872, 198]], SamplingParams(temperature=0.7, top_p=0.9, max_tokens=128))
print(outs[0].token_ids, outs[0].logprobs[:5])
```

With tensor parallelism, the same script runs on every rank:

```bash
torchrun --nproc-per-node 2 examples/generate.py --model /models/Llama-3.2-1B --prompt "The capital of France is"
```

### Train with verifiable rewards

```python
from zengine.rlvr import GRPOTrainer, GRPOConfig, MathVerifier, FormatVerifier, CompositeVerifier

verifier = CompositeVerifier([
    (MathVerifier(), 1.0),                                      # correctness
    (FormatVerifier(r"<think>.*</think>.*\\boxed\{"), 0.1),     # small format bonus
])
trainer = GRPOTrainer(model, tokenizer, verifier,
                      GRPOConfig(group_size=8, lr=1e-6, kl_coef=0.0, clip_eps_high=0.28, max_new_tokens=1024))

for batch in loader:                      # batch: [{"prompt": ..., "answer": ...}, ...]
    metrics = trainer.train_step(batch)   # rollout -> verify -> advantages -> update
```

### See RL learn, on CPU, in about 20 seconds

```bash
python examples/train_toy_addition.py
# greedy accuracy before: 0.04
# ...
# greedy accuracy after:  0.76
```

A randomly initialized 2-layer transformer learns single-digit addition from exact-match rewards alone.

## Project layout

```
zengine/
  config.py              ModelConfig (+ HF config.json reader)
  model/llama.py         transformer, dense and paged forward paths
  model/loader.py        HF safetensors loading with TP sharding
  kernels/               Triton kernels, PyTorch references, dispatcher
  distributed/           tensor-parallel layers and process-group setup
  inference/             block manager, scheduler, sampler, LLMEngine
  rlvr/                  verifiers, GRPO loss, trainer
  utils/safetensors.py   dependency-free safetensors I/O
  tokenizer.py           byte and char tokenizers (BPE is on the roadmap)
examples/                generate, throughput benchmark, toy RLVR
tests/                   CPU tests; Triton tests run on CUDA; HF parity if transformers is installed
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for design notes.

## Roadmap

- [ ] Zero-dependency byte-level BPE tokenizer (load `tokenizer.json`) and chat templates
- [ ] Triton prefill (varlen flash) attention, plus split-K decode for long contexts
- [ ] CUDA graphs for decode steps
- [ ] Prefix caching (shared prompt blocks across a GRPO group)
- [ ] Chunked prefill
- [ ] Data-parallel and FSDP training alongside TP, with a separate rollout/train placement option
- [ ] Async / off-policy rollouts with importance-ratio correction
- [ ] Container-sandboxed code verifier; more verifiers (SQL, JSON schema, Lean)
- [ ] GSM8K / MATH end-to-end recipe with a small instruct model

## Status

Pre-alpha. `develop` is the integration branch; `main` only receives reviewed releases. The Triton kernels have parity tests, but those only run on CUDA machines, so please report any GPU results.

## License

Apache-2.0. See [LICENSE](LICENSE).
