"""GRPO with verifiable rewards on GSM8K, with LoRA, on one GPU.

    python recipes/gsm8k_grpo.py --model Qwen/Qwen2.5-0.5B-Instruct --out runs/gsm8k

Pipeline: download the model and data, evaluate the base model (greedy
pass@1), train with GRPO (LoRA, prefix-cached rollouts, DAPO dynamic
sampling, chunked logprobs, gradient checkpointing), evaluate periodically,
checkpoint, evaluate at the end. Everything goes into --out:
metrics.jsonl, summary.json, samples.jsonl, and checkpoints/.

Resume an interrupted run with --resume (it picks up the latest checkpoint).
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import time
from pathlib import Path

import torch

from zengine import EngineConfig
from zengine.data.gsm8k import SYSTEM_PROMPT, load_gsm8k
from zengine.hub import snapshot_download
from zengine.lora import apply_lora, save_lora
from zengine.model import from_pretrained
from zengine.rlvr import CompositeVerifier, FormatVerifier, GRPOConfig, GRPOTrainer, MathVerifier
from zengine.tokenizer import load_tokenizer
from zengine.utils.logging import MetricsLogger


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="HF repo id or local directory")
    ap.add_argument("--out", default="runs/gsm8k")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--prompts-per-step", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64)
    ap.add_argument("--kl", type=float, default=0.0)
    ap.add_argument("--clip-eps-high", type=float, default=0.28)
    ap.add_argument("--format-bonus", type=float, default=0.1, help="reward for using \\boxed{} (0 disables)")
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-size", type=int, default=500, help="test examples for periodic evals")
    ap.add_argument("--final-eval-size", type=int, default=1319, help="test examples for the first/last eval")
    ap.add_argument("--kv-blocks", type=int, default=None, help="default: size from free GPU memory")
    ap.add_argument("--dtype", default=None, help="frozen base dtype; default float16 on CUDA, float32 on CPU")
    ap.add_argument("--amp", default=None, choices=["fp16", "bf16", "none"],
                    help="autocast for rollouts+training; default fp16 on CUDA (LoRA adapters stay fp32)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--cache-dir", default=None, help="where to download the model (default: <out>/../models)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_dir = Path(args.model)
    if not model_dir.exists():
        cache = Path(args.cache_dir) if args.cache_dir else out.parent / "models"
        model_dir = snapshot_download(args.model, cache / args.model.replace("/", "--"))
    dtype = getattr(torch, args.dtype) if args.dtype else (torch.float16 if device == "cuda" else torch.float32)
    amp = (args.amp if args.amp != "none" else None) if args.amp else ("fp16" if device == "cuda" else None)
    if dtype != torch.float32 and amp is None:
        raise SystemExit("a half-precision base needs --amp (fp32 LoRA adapters are mixed in under autocast)")
    model = from_pretrained(model_dir, device=device, dtype=dtype)
    tok = load_tokenizer(model_dir)
    apply_lora(model, r=args.lora_r, alpha=args.lora_alpha, dtype=torch.float32)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())

    train = load_gsm8k("train", cache_dir=args.data_dir, shuffle_seed=args.seed)
    test = load_gsm8k("test", cache_dir=args.data_dir)
    correctness = MathVerifier()
    reward = correctness if args.format_bonus <= 0 else CompositeVerifier(
        [(correctness, 1.0), (FormatVerifier(r"\\boxed\{"), args.format_bonus)])

    cfg = GRPOConfig(
        group_size=args.group_size, max_new_tokens=args.max_new_tokens, temperature=args.temperature,
        lr=args.lr, kl_coef=args.kl, amp=amp, clip_eps_high=args.clip_eps_high, loss_agg="token_mean",
        micro_batch_size=args.micro_batch, use_chat_template=True, system_prompt=SYSTEM_PROMPT,
        dynamic_sampling=True, gradient_checkpointing=True, logprob_chunk_size=1024, seed=args.seed,
        engine=EngineConfig(num_kv_blocks=args.kv_blocks, gpu_memory_utilization=0.35, max_num_seqs=256,
                            max_model_len=1024, seed=args.seed),
    )
    trainer = GRPOTrainer(model, tok, reward, cfg)
    log = MetricsLogger(out / "metrics.jsonl")
    ckpt_root = out / "checkpoints"

    if args.resume and ckpt_root.exists():
        latest = max(ckpt_root.glob("step_*"), key=lambda p: int(p.name.split("_")[1]), default=None)
        if latest is not None:
            trainer.load_checkpoint(latest)
            print(f"resumed from {latest} at step {trainer.global_step}")

    def evaluate(n: int, tag: str) -> float:
        t0 = time.perf_counter()
        acc, texts, scores = trainer.evaluate(test[:n], args.max_new_tokens, verifier=correctness, return_outputs=True)
        boxed = sum("\\boxed{" in t for t in texts) / len(texts)
        log.log(trainer.global_step, {"accuracy": acc, "boxed_rate": boxed, "n": n,
                                      "time_s": time.perf_counter() - t0}, prefix=f"eval_{tag}/")
        with open(out / "samples.jsonl", "a") as f:
            for ex, t, s in list(zip(test[:n], texts, scores))[:5]:
                f.write(json.dumps({"step": trainer.global_step, "tag": tag, "question": ex["prompt"],
                                    "gold": ex["answer"], "completion": t, "correct": s}) + "\n")
        return acc

    print(f"model {args.model}: {n_total / 1e6:.0f}M params, {n_train / 1e6:.2f}M trainable (LoRA r={args.lora_r}), "
          f"base {dtype}, amp {amp}, device {device}")
    summary = {"model": args.model, "params_M": n_total / 1e6, "trainable_M": n_train / 1e6, "args": vars(args)}
    if trainer.global_step == 0:
        summary["baseline_accuracy"] = evaluate(args.final_eval_size, "full")

    stream = itertools.cycle(train)
    for _ in range(trainer.global_step * args.prompts_per_step):  # keep data order on resume
        next(stream)
    t_start = time.perf_counter()
    while trainer.global_step < args.steps:
        batch = [next(stream) for _ in range(args.prompts_per_step)]
        m = trainer.train_step(batch, refill=stream)
        log.log(trainer.global_step, m, prefix="train/")
        if trainer.global_step % args.eval_every == 0 or trainer.global_step == args.steps:
            trainer.save_checkpoint(ckpt_root / f"step_{trainer.global_step}")
            if trainer.global_step < args.steps:
                evaluate(args.eval_size, "subset")

    summary["final_accuracy"] = evaluate(args.final_eval_size, "full")
    summary["train_time_min"] = (time.perf_counter() - t_start) / 60
    save_lora(model, out / "adapter.safetensors")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "args"}, indent=2))


if __name__ == "__main__":
    main()
