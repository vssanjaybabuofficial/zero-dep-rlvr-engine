<div align="center">

<img src="docs/assets/icons/pytorch.svg" height="72" alt="PyTorch">&nbsp;&nbsp;&nbsp;<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/nvidia-dark.svg"><img src="docs/assets/icons/nvidia-light.svg" height="72" alt="NVIDIA / Triton"></picture>

# zero-dep-rlvr-engine

**Zero-dependency PyTorch + Triton distributed inference and verifiable RLVR post-training engine.**

[![CI](https://github.com/vssanjaybabuofficial/zero-dep-rlvr-engine/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/vssanjaybabuofficial/zero-dep-rlvr-engine/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![deps](https://img.shields.io/badge/runtime%20deps-torch%20only-brightgreen)
![license](https://img.shields.io/badge/license-Apache--2.0-lightgrey)

<table align="center">
<tr><td colspan="5" align="center"><sub>BUILT WITH</sub></td></tr>
<tr>
<td align="center" width="96"><a href="https://pytorch.org"><img src="docs/assets/icons/pytorch.svg" height="44" alt="PyTorch"></a><br><sub><b>PyTorch</b></sub></td>
<td align="center" width="96"><a href="https://www.python.org"><img src="docs/assets/icons/python.svg" height="44" alt="Python"></a><br><sub><b>Python 3.10+</b></sub></td>
<td align="center" width="96"><a href="https://triton-lang.org"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/nvidia-dark.svg"><img src="docs/assets/icons/nvidia-light.svg" height="44" alt="NVIDIA"></picture></a><br><sub><b>CUDA · Triton</b></sub></td>
<td align="center" width="96"><a href="https://pytest.org"><img src="docs/assets/icons/pytest.svg" height="44" alt="pytest"></a><br><sub><b>pytest</b></sub></td>
<td align="center" width="96"><a href="https://github.com/features/actions"><img src="docs/assets/icons/github-actions.svg" height="44" alt="GitHub Actions"></a><br><sub><b>GitHub Actions</b></sub></td>
</tr>
</table>

<table align="center">
<tr><td colspan="4" align="center"><sub>RUNS CHECKPOINTS FROM</sub></td></tr>
<tr>
<td align="center" width="96"><a href="https://huggingface.co/Qwen"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/qwen-dark.svg"><img src="docs/assets/icons/qwen-light.svg" height="44" alt="Qwen"></picture></a><br><sub><b>Qwen2 / 2.5</b></sub></td>
<td align="center" width="96"><a href="https://huggingface.co/meta-llama"><img src="docs/assets/icons/meta.svg" height="44" alt="Meta Llama"></a><br><sub><b>Llama 3.x</b></sub></td>
<td align="center" width="96"><a href="https://huggingface.co/deepseek-ai"><img src="docs/assets/icons/deepseek.svg" height="44" alt="DeepSeek"></a><br><sub><b>R1-Distill</b></sub></td>
<td align="center" width="96"><a href="https://huggingface.co"><img src="docs/assets/icons/huggingface.svg" height="44" alt="Hugging Face"></a><br><sub><b>HF checkpoints</b></sub></td>
</tr>
</table>

<table align="center">
<tr><td colspan="3" align="center"><sub>RUNS ON</sub></td></tr>
<tr>
<td align="center" width="96"><a href="https://kernel.org"><img src="docs/assets/icons/linux.svg" height="44" alt="Linux"></a><br><sub><b>Linux</b></sub></td>
<td align="center" width="96"><a href="https://developer.apple.com/metal/pytorch/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/apple-dark.svg"><img src="docs/assets/icons/apple-light.svg" height="44" alt="macOS"></picture></a><br><sub><b>macOS (CPU/MPS)</b></sub></td>
<td align="center" width="96"><a href="https://developer.nvidia.com/cuda-zone"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/nvidia-dark.svg"><img src="docs/assets/icons/nvidia-light.svg" height="44" alt="NVIDIA GPU"></picture></a><br><sub><b>NVIDIA GPU</b></sub></td>
</tr>
</table>

</div>

---

One small, readable codebase that does both halves of modern LLM post-training:

1. **Serving**: a paged-KV-cache inference engine with continuous batching, tensor parallelism and Triton kernels.
2. **Learning**: Reinforcement Learning from Verifiable Rewards (RLVR). The model produces rollouts, programmatic verifiers score them (math answers, unit tests, format rules) and a GRPO-style update learns from the scores.

The only runtime dependency is `torch`. `triton` is optional and used automatically on CUDA. There is no `transformers`, `vllm`, `deepspeed`, `accelerate`, `safetensors` or `tokenizers` dependency.

Tested against Hugging Face on real checkpoints: greedy generations from Qwen2.5-0.5B-Instruct match `transformers.generate` token for token, and tokenization matches `tokenizers` exactly for Qwen2.5, Llama-3.2, DeepSeek-R1-Distill and GPT-2.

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
| <img src="docs/assets/icons/pytorch.svg" height="18" alt="PyTorch"> **Model** | Llama / Qwen2 family: RMSNorm, GQA, SwiGLU, RoPE (default, linear, Llama-3 scaling), q/k/v bias, tied embeddings. Logits match HF `transformers` (parity tests included). |
| <img src="docs/assets/icons/huggingface.svg" height="18" alt="Hugging Face"> **Tokenizer** | Built-in byte-level BPE that loads HF `tokenizer.json` (Llama-3, Qwen2/2.5, DeepSeek-R1-Distill, GPT-2) and matches `tokenizers` output exactly. Special-token injection guard (`parse_special=False`). Chat templates render the checkpoint's own Jinja <img src="docs/assets/icons/jinja.svg" height="18" alt="Jinja"> template if `jinja2` is installed, with built-in ChatML and Llama-3 renderers otherwise. |
| <img src="docs/assets/icons/huggingface.svg" height="18" alt="Hugging Face"> **Checkpoints** | Built-in memory-mapped `safetensors` reader/writer. Loads HF directories directly and shards tensors per rank while loading. |
| <img src="docs/assets/icons/pytorch.svg" height="18" alt="PyTorch"> **Inference** | Paged KV cache with a block manager; exact, ref-counted **prefix caching**, so a GRPO group's samples prefill their shared prompt once; continuous batching that mixes prefill and decode in one ragged batch; recompute preemption when memory runs out; greedy, temperature, top-k, top-p, min-p and repetition-penalty sampling with per-token logprobs; the model author's defaults load from `generation_config.json`; seeded and deterministic. |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/nvidia-dark.svg"><img src="docs/assets/icons/nvidia-light.svg" height="18" alt="NVIDIA"></picture> **Kernels** | Triton RMSNorm, SwiGLU, paged flash-decoding attention, and an opt-in paged varlen prefill attention (`ZENGINE_TRITON_PREFILL=1`) that reads K/V straight from the pages for ragged prefill, chunked-prefill and decode rows. Each has a pure-PyTorch reference fallback (CPU/MPS) and a reference-parity test. |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/nvidia-dark.svg"><img src="docs/assets/icons/nvidia-light.svg" height="18" alt="NVIDIA"></picture> **Distributed** | Megatron-style tensor parallelism (column/row-parallel linears, vocab-parallel embedding) on `torch.distributed`. Collectives are autograd-aware, so the same code trains under TP. SPMD launch with `torchrun`. |
| <img src="docs/assets/icons/python.svg" height="18" alt="Python"> **RLVR** | Math (`\boxed{}`, LaTeX-aware normalization, exact fractions), code execution (per-test partial credit, resource limits, anti-forgery nonce), exact-match, regex-format and weighted composite verifiers. |
| <img src="docs/assets/icons/pytorch.svg" height="18" alt="PyTorch"> **GRPO** | Group-relative advantages (optional std scaling, as in Dr. GRPO), clipped ratio with DAPO clip-higher, k3 KL to a frozen reference, token- or sequence-mean loss, micro-batched gradient accumulation with global normalization, zero-variance group filtering. DAPO **dynamic sampling** that refills zero-signal groups with fresh prompts; **LoRA** (tensor-parallel; the frozen base serves as the KL reference, so no model copy); **chunked logprobs** that never build the `[B, T, vocab]` logits tensor; optional gradient checkpointing. |

## Install

```bash
git clone https://github.com/vssanjaybabuofficial/zero-dep-rlvr-engine.git
cd zero-dep-rlvr-engine
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # add ,triton on a CUDA machine
pytest -q                        # CPU suite, ~10s

pip install -e ".[dev,parity]"   # optional: HF parity tests (transformers/tokenizers/jinja2, test-only)
ZENGINE_NETWORK_TESTS=1 pytest -q -m network   # real-checkpoint tokenizer parity
```

## Quickstart

### Generate from a Hugging Face checkpoint

```python
import torch
from zengine import LLMEngine, EngineConfig, SamplingParams
from zengine.model import from_pretrained
from zengine.tokenizer import load_tokenizer

path = "/models/Qwen2.5-0.5B-Instruct"
model = from_pretrained(path, device="cuda", dtype=torch.bfloat16)
tok = load_tokenizer(path)
prompt = tok.apply_chat_template([{"role": "user", "content": "What is 17 * 23?"}], tokenize=True)

engine = LLMEngine(model, EngineConfig(gpu_memory_utilization=0.5))
outs = engine.generate([prompt], SamplingParams.from_generation_config(path, max_tokens=128))
print(tok.decode(outs[0].token_ids, skip_special_tokens=True))
```

With tensor parallelism, the same script runs on every rank:

```bash
torchrun --nproc-per-node 2 examples/generate.py --model /models/Llama-3.2-1B-Instruct --chat --prompt "Explain RLVR in one line"
```

### Train with verifiable rewards

```python
from zengine.rlvr import GRPOTrainer, GRPOConfig, MathVerifier, FormatVerifier, CompositeVerifier

verifier = CompositeVerifier([
    (MathVerifier(), 1.0),                                      # correctness
    (FormatVerifier(r"<think>.*</think>.*\\boxed\{"), 0.1),     # small format bonus
])
trainer = GRPOTrainer(model, tok, verifier,
                      GRPOConfig(group_size=8, lr=1e-6, kl_coef=0.0, clip_eps_high=0.28, max_new_tokens=1024,
                                 use_chat_template=True, system_prompt="Reason step by step, then give \\boxed{answer}."))

for batch in loader:                      # batch: [{"prompt": ..., "answer": ...}, ...]
    metrics = trainer.train_step(batch)   # rollout -> verify -> advantages -> update
```

Cheaper training on one GPU: LoRA adapters, memory savers, and DAPO dynamic sampling:

```python
from zengine.lora import apply_lora, save_lora

apply_lora(model, r=16, alpha=32)   # freezes the base; call before building the trainer
trainer = GRPOTrainer(model, tok, verifier, GRPOConfig(
    group_size=16, kl_coef=0.01,                 # KL reference = base model with adapters disabled
    gradient_checkpointing=True, logprob_chunk_size=1024,
    dynamic_sampling=True))                      # replace groups where every sample scored the same
prompts = iter(dataset)
for _ in range(steps):
    trainer.train_step([next(prompts) for _ in range(8)], refill=prompts)
save_lora(model, "adapter.safetensors")
```

### Recipe: GRPO on GSM8K (one GPU)

```bash
python recipes/gsm8k_grpo.py --model Qwen/Qwen2.5-0.5B-Instruct --out runs/gsm8k --steps 100 --lr 5e-5
python recipes/gsm8k_grpo.py --out runs/gsm8k --steps 100 --resume   # continue from the latest checkpoint
```

One command runs the whole pipeline, with no extra packages:
- **Download:** fetches the model (built-in Hub client) and GSM8K (built-in loader).
- **Baseline:** evaluates greedy pass@1 on the test set.
- **Train:** GRPO with LoRA on an fp16 base with fp32 adapters under autocast, prefix-cached rollouts, DAPO dynamic sampling, chunked logprobs and gradient checkpointing.
- **Track progress:** evaluates and checkpoints every `--eval-every` steps, then runs a final evaluation.

Outputs go to `--out`: `metrics.jsonl`, `samples.jsonl`, `summary.json`, `adapter.safetensors`, `checkpoints/`.

**First run** (Kaggle T4; Qwen2.5-0.5B-Instruct; 100 steps × 16 prompts × 8 samples; LoRA r=32; lr 5e-5):

| | GSM8K test, greedy pass@1 | uses `\boxed{}` |
|---|---|---|
| Base model (1,319 problems) | 49.96% | 94.0% |
| Step 50 / 75 (500-problem subset) | 52.0% / 52.6% | 98.8% / 98.4% |
| Step 100 (1,319 problems) | 50.42% | 99.2% |

Training reward (sampled at temperature 1.0) rose from 0.63 to about 0.74 and plateaued after step 40. Greedy test accuracy moved by less than its ±1.4-point standard error. In this short run (about 20% of an epoch), RL mainly made sampled answers more reliable and fixed the answer format. It has not yet raised greedy accuracy; that needs longer runs (several hundred steps). With the mixed-batch attention fix, a full 1,319-problem evaluation now takes 174 s on a T4 (it was 2,555 s).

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
  tokenizer/             HF byte-level BPE, Rust-regex translation, chat templates
  lora.py                tensor-parallel LoRA adapters
  hub.py, data/          stdlib Hugging Face downloader, GSM8K loader
recipes/                 end-to-end training recipes (GSM8K GRPO)
examples/                generate, throughput benchmark, toy RLVR
tests/                   CPU tests; Triton tests run on CUDA; HF parity if transformers is installed
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for design notes.

## Roadmap

- [x] Zero-dependency byte-level BPE tokenizer (load `tokenizer.json`) and chat templates
- [ ] SentencePiece/byte-fallback tokenizers (Llama-2, Mistral, Gemma)
- [x] Triton paged varlen prefill attention (opt-in until benchmarked on Ampere+)
- [ ] Split-K decode for long contexts; length-aware prefill dispatch
- [ ] CUDA graphs for decode steps
- [x] Prefix caching (shared prompt blocks across a GRPO group)
- [x] LoRA, chunked logprobs, gradient checkpointing, DAPO dynamic sampling
- [ ] Chunked prefill
- [ ] Data-parallel and FSDP training alongside TP, with a separate rollout/train placement option
- [ ] Async / off-policy rollouts with importance-ratio correction
- [ ] Container-sandboxed code verifier; more verifiers (SQL, JSON schema, Lean)
- [x] GSM8K end-to-end GRPO recipe (`recipes/gsm8k_grpo.py`)
- [ ] MATH / code recipes

## Status

Pre-alpha. `develop` is the integration branch; `main` only receives reviewed releases.

### GPU validation (Kaggle, 2× Tesla T4, torch 2.11 / CUDA 13.0 / Triton 3.6)

| Check | Result |
|---|---|
| Triton kernels vs PyTorch references (`pytest -m cuda`) | 15/15 passed: RMSNorm fp16/bf16, SwiGLU, paged decode attention (MHA and GQA), paged prefill attention (fp16/fp32, head dim 64/128, chunked-prefill rows) |
| GPU generation, Triton on vs off | identical tokens |
| Full test suite on the GPU machine | 57 passed (network and bf16-on-T4 tests skipped) |
| Tensor parallel TP=2 over NCCL vs 1 GPU | max logit diff 1.5e-6, identical greedy generations |
| Decode throughput, 1B-class model, bf16, 32 seqs | **336 tok/s with Triton** vs 104 tok/s reference path (3.2×) |
| End-to-end, 1B-class, fp16, 32 × 512-token prompts → 128 tokens | **505 tok/s** vs 102 tok/s with Triton disabled (4.9×) |
| Prefill, 1B-class, fp16, 16 × 1024 tokens | 4,350 tok/s default (SDPA); **6,165 tok/s** with opt-in Triton prefill |
| Toy GRPO on GPU | greedy accuracy 0.04 → 0.88 in 200 steps (28 s) |

#### Efficient RL (same T4 machine)

GRPO rollouts, 1B-class model, fp16, 16 prompts × 16 samples, 512-token prompts, 128 new tokens:

| | Prompt tokens computed | Throughput |
|---|---|---|
| Prefix caching off | 131,072 | 526 tok/s |
| **Prefix caching on** (default) | **12,032** (−91%) | **735 tok/s** (1.4×) |

Peak activation + gradient memory for one training step of a Qwen2.5-0.5B-shaped model (494M params, 152K vocabulary, fp16, 1,024-token sequences, loss on the last 768):

| | batch 2 | batch 4 | batch 8 |
|---|---|---|---|
| Full logits (naive) | 7.50 GiB | out of memory | out of memory |
| Chunked logprobs | 5.43 GiB | 8.15 GiB | out of memory |
| Chunked + gradient checkpointing | 2.67 GiB | 2.77 GiB | 2.96 GiB |
| **LoRA r=16** + chunked + checkpointing | **2.42 GiB** | **2.51 GiB** | **2.70 GiB** |

LoRA's larger saving is in optimizer state, which these numbers leave out. AdamW on all 494M parameters keeps about 4 GB of fp32 moments; on the adapters alone, it keeps a few MB.

T4 has no native bf16, so these throughput numbers are a lower bound. Expect much more on Ampere or newer.

Why Triton prefill is opt-in: Triton 3.6 emits no tensor-core (`mma`) instructions on sm75, so the kernel does its matmuls as plain FMAs. In isolation it is 5–20× slower than SDPA's hand-written kernels. Inside the engine it still wins at 1K-token prompts, because it avoids the reference path's per-sequence K/V gather and GQA expansion, but it loses at 4K tokens, where attention FLOPs dominate. On Ampere+, Triton does use tensor cores; benchmarks there are needed before turning it on by default.

## License

<img src="docs/assets/icons/apache.svg" height="20" alt="Apache"> Apache-2.0. See [LICENSE](LICENSE).

<sub>Brand icons from [theSVG](https://thesvg.org) (CC0-1.0 / MIT / Apache-2.0 per icon). They are used only to name compatible technologies; all trademarks belong to their owners, and no affiliation or endorsement is implied.</sub>
