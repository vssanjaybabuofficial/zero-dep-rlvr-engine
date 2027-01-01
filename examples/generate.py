"""Generate from a Hugging Face Llama/Qwen2 checkpoint directory.

Single GPU:        python examples/generate.py --model /path/to/Qwen2.5-0.5B-Instruct
Tensor parallel:   torchrun --nproc-per-node 2 examples/generate.py --model ...

zengine itself needs only torch. Text prompts need a BPE tokenizer: this
example uses the optional `tokenizers` package if it is installed; otherwise
pass raw ids with --prompt-ids.
"""

import argparse
import time
from pathlib import Path

import torch
import torch.distributed as dist

from zengine import EngineConfig, LLMEngine, SamplingParams
from zengine.distributed import init_distributed
from zengine.model import from_pretrained


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", action="append", default=[])
    ap.add_argument("--prompt-ids", action="append", default=[], help="comma-separated token ids")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    rank, world = init_distributed()
    device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
    model = from_pretrained(args.model, device=device, dtype=getattr(torch, args.dtype))

    tokenizer = None
    if args.prompt:
        from tokenizers import Tokenizer  # optional, example-only

        tokenizer = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
    prompts = [tokenizer.encode(p).ids for p in args.prompt] if tokenizer else []
    prompts += [[int(x) for x in s.split(",")] for s in args.prompt_ids]
    if not prompts:
        raise SystemExit("pass --prompt or --prompt-ids")

    engine = LLMEngine(model, EngineConfig())
    t0 = time.perf_counter()
    outs = engine.generate(prompts, SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens))
    dt = time.perf_counter() - t0
    if rank == 0:
        for o in outs:
            print("---")
            print(tokenizer.decode(o.token_ids) if tokenizer else o.token_ids)
        n = sum(len(o.token_ids) for o in outs)
        print(f"\n{n} tokens in {dt:.2f}s ({n / dt:.1f} tok/s), TP={world}")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
