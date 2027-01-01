"""Pure RLVR from random init: a tiny transformer learns single-digit
addition using only a verifiable exact-match reward. Runs on CPU in ~20s.

    python examples/train_toy_addition.py
"""

import argparse
import time

import torch

from zengine import EngineConfig, ModelConfig, Transformer
from zengine.rlvr import ExactMatchVerifier, GRPOConfig, GRPOTrainer
from zengine.tokenizer import CharTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(0)
    tok = CharTokenizer("0123456789+=")
    cfg = ModelConfig(vocab_size=tok.vocab_size, dim=64, n_layers=2, n_heads=4, n_kv_heads=2,
                      ffn_dim=128, max_position_embeddings=64)
    model = Transformer(cfg).to(args.device)
    data = [{"prompt": f"{a}+{b}=", "answer": str(a + b)} for a in range(5) for b in range(5)]

    trainer = GRPOTrainer(
        model, tok, ExactMatchVerifier(prefix=True),
        GRPOConfig(group_size=args.group_size, max_new_tokens=2, lr=args.lr, micro_batch_size=128,
                   verifier_workers=1, engine=EngineConfig(block_size=4, num_kv_blocks=512)),
    )
    print(f"greedy accuracy before: {trainer.evaluate(data):.2f}")
    t0 = time.time()
    for step in range(args.steps):
        batch = [data[(step * args.prompts_per_step + i) % len(data)] for i in range(args.prompts_per_step)]
        m = trainer.train_step(batch)
        if step % 20 == 0 or step == args.steps - 1:
            print(f"step {step:4d}  reward {m['reward_mean']:.3f}  zero-var groups "
                  f"{m['frac_zero_variance_groups']:.2f}  clip {m.get('clip_frac', 0):.3f}")
    print(f"greedy accuracy after:  {trainer.evaluate(data):.2f}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
