"""Generate from a Hugging Face Llama/Qwen2 checkpoint directory.

Single GPU:        python examples/generate.py --model /path/to/Qwen2.5-0.5B-Instruct
Tensor parallel:   torchrun --nproc-per-node 2 examples/generate.py --model ...

Prompts are tokenized with zengine's built-in BPE tokenizer (no extra
packages). --chat wraps each prompt in the model's chat template.
"""

import argparse
import time
import torch
import torch.distributed as dist

from zengine import EngineConfig, LLMEngine, SamplingParams
from zengine.distributed import init_distributed
from zengine.model import from_pretrained
from zengine.tokenizer import load_tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", action="append", default=[])
    ap.add_argument("--chat", action="store_true", help="apply the model's chat template")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    rank, world = init_distributed()
    device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
    model = from_pretrained(args.model, device=device, dtype=getattr(torch, args.dtype))

    tok = load_tokenizer(args.model)
    if not args.prompt:
        raise SystemExit("pass at least one --prompt")
    if args.chat:
        prompts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=True) for p in args.prompt]
    else:
        prompts = [tok.encode(p) for p in args.prompt]

    eos = sorted({tok.eos_token_id, *model.cfg.eos_token_id} - {None})
    engine = LLMEngine(model, EngineConfig(), eos_token_ids=eos)
    t0 = time.perf_counter()
    outs = engine.generate(prompts, SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens))
    dt = time.perf_counter() - t0
    if rank == 0:
        for o in outs:
            print("---")
            print(tok.decode(o.token_ids, skip_special_tokens=True))
        n = sum(len(o.token_ids) for o in outs)
        print(f"\n{n} tokens in {dt:.2f}s ({n / dt:.1f} tok/s), TP={world}")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
