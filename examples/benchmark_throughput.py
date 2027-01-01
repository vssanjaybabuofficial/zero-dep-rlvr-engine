"""Offline decode throughput with random weights (no checkpoint needed).

    python examples/benchmark_throughput.py --preset 1b --num-prompts 64
"""

import argparse
import time

import torch

from zengine import EngineConfig, LLMEngine, ModelConfig, SamplingParams, Transformer

PRESETS = {
    "tiny": dict(dim=256, n_layers=4, n_heads=8, n_kv_heads=4, ffn_dim=768, vocab_size=32000),
    "1b": dict(dim=2048, n_layers=16, n_heads=32, n_kv_heads=8, ffn_dim=8192, vocab_size=128256),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, default="tiny")
    ap.add_argument("--num-prompts", type=int, default=32)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--dtype", default=None, help="default: bfloat16 on CUDA, float32 on CPU")
    ap.add_argument("--prefill-only", action="store_true", help="measure prompt processing (1 output token)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, args.dtype) if args.dtype else (torch.bfloat16 if dev == "cuda" else torch.float32)
    model = Transformer(ModelConfig(max_position_embeddings=4096, **PRESETS[args.preset])).to(dev, dtype).eval()
    engine = LLMEngine(model, EngineConfig(num_kv_blocks=None if dev == "cuda" else 2048))
    g = torch.Generator().manual_seed(0)
    prompts = torch.randint(0, model.cfg.vocab_size, (args.num_prompts, args.prompt_len), generator=g).tolist()
    sp = SamplingParams(temperature=1.0, max_tokens=1 if args.prefill_only else args.max_tokens, ignore_eos=True)

    engine.generate(prompts[:2], SamplingParams(max_tokens=4))  # warm-up
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    outs = engine.generate(prompts, sp)
    if dev == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    if args.prefill_only:
        n = args.num_prompts * args.prompt_len
        print(f"{args.preset} on {dev} ({dtype}): prefill {n} prompt tokens in {dt:.2f}s -> {n / dt:.0f} tok/s")
        return
    n = sum(len(o.token_ids) for o in outs)
    print(f"{args.preset} on {dev} ({dtype}): {n} generated tokens in {dt:.2f}s -> {n / dt:.1f} tok/s "
          f"({engine.stats.steps} steps, {engine.stats.preemptions} preemptions)")


if __name__ == "__main__":
    main()
