import torch

from zengine.config import ModelConfig
from zengine.inference.engine import EngineConfig
from zengine.model.llama import Transformer
from zengine.rlvr.grpo import group_advantages, policy_loss, token_logprobs
from zengine.rlvr.trainer import GRPOConfig, GRPOTrainer
from zengine.rlvr.verifiers import ExactMatchVerifier
from zengine.tokenizer import CharTokenizer


def test_group_advantages():
    r = torch.tensor([1.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0])
    a = group_advantages(r, 4)
    assert torch.allclose(a[4:], torch.zeros(4))  # zero-variance group -> no signal
    assert a[0] > 0 and (a[1:4] < 0).all() and abs(a[:4].sum()) < 1e-5
    assert torch.allclose(group_advantages(r, 4, scale_by_std=False)[:4], torch.tensor([0.75, -0.25, -0.25, -0.25]))


def test_token_logprobs_matches_log_softmax():
    logits = torch.randn(2, 5, 7)
    ids = torch.randint(0, 7, (2, 5))
    ref = logits[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    assert torch.allclose(token_logprobs(logits, ids), ref, atol=1e-5)


def test_policy_loss_on_policy_gradient_is_reinforce():
    # With old == current, ratio == 1 and the gradient is -A * grad(logprob).
    lp = torch.zeros(2, 3, requires_grad=True)
    adv = torch.tensor([1.0, -2.0])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    loss, m = policy_loss(lp, lp.detach(), adv, mask, loss_agg="token_mean")
    loss.backward()
    expected = -(adv[:, None] * mask) / mask.sum()
    assert torch.allclose(lp.grad, expected)
    assert m["clip_frac"] == 0.0 and abs(m["ratio_mean"] - 1) < 1e-6


def test_policy_loss_clipping_and_kl():
    old = torch.zeros(1, 2)
    lp = torch.log(torch.tensor([[1.5, 0.5]])).requires_grad_()
    loss, m = policy_loss(lp, old, torch.tensor([1.0]), torch.ones(1, 2), clip_eps=0.2)
    loss.backward()
    # token 0: ratio 1.5 > 1.2 with A>0 -> clipped, zero grad; token 1: ratio 0.5, unclipped side wins
    assert lp.grad[0, 0] == 0 and lp.grad[0, 1] != 0
    assert m["clip_frac"] == 1.0
    _, m = policy_loss(lp, old, torch.tensor([1.0]), torch.ones(1, 2), ref_logprobs=old, kl_coef=0.1)
    assert m["kl"] > 0


def test_grpo_learns_toy_task_end_to_end():
    """Pure RL from random init: learn to answer three fixed sums."""
    torch.manual_seed(0)
    tok = CharTokenizer("0123456789+=")
    cfg = ModelConfig(vocab_size=tok.vocab_size, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128,
                      max_position_embeddings=32)
    data = [{"prompt": "1+2=", "answer": "3"}, {"prompt": "4+4=", "answer": "8"}, {"prompt": "2+3=", "answer": "5"}]
    trainer = GRPOTrainer(
        Transformer(cfg), tok, ExactMatchVerifier(prefix=True),
        GRPOConfig(group_size=16, max_new_tokens=2, lr=3e-3, micro_batch_size=64, verifier_workers=1,
                   kl_coef=0.01, engine=EngineConfig(block_size=4, num_kv_blocks=128)),
    )
    before = trainer.evaluate(data)
    for _ in range(40):
        m = trainer.train_step(data)
    assert "kl" in m and m["grad_norm"] >= 0
    after = trainer.evaluate(data)
    assert before < 1.0 and after == 1.0, (before, after)


def _toy_trainer(**cfg_kw):
    torch.manual_seed(0)
    tok = CharTokenizer("0123456789+=")
    cfg = ModelConfig(vocab_size=tok.vocab_size, dim=32, n_layers=1, n_heads=2, n_kv_heads=1, ffn_dim=64,
                      max_position_embeddings=32)

    def verifier(completion, ex):  # "dead" prompts never vary; "live" ones depend on the sample
        return 0.0 if ex["kind"] == "dead" else float(completion[:1] in "02468")

    kw = dict(group_size=8, max_new_tokens=2, lr=1e-3, micro_batch_size=64, verifier_workers=1,
              engine=EngineConfig(block_size=4, num_kv_blocks=256))
    kw.update(cfg_kw)
    return GRPOTrainer(Transformer(cfg), tok, verifier, GRPOConfig(**kw))


def test_dynamic_sampling_refills_zero_variance_groups():
    trainer = _toy_trainer(dynamic_sampling=True)
    dead = [{"prompt": "1+1=", "kind": "dead"}, {"prompt": "2+2=", "kind": "dead"}]
    live = iter([{"prompt": f"{i}+3=", "kind": "live"} for i in range(50)])
    before = [p.detach().clone() for p in trainer.model.parameters()]
    m = trainer.train_step(dead, refill=live)
    assert m["frac_zero_variance_groups"] == 1.0  # first round had no signal at all...
    assert m["groups_kept"] == 2 and m["refill_rounds"] >= 1 and "skipped" not in m  # ...refill fixed it
    assert any(not torch.equal(a, b) for a, b in zip(before, trainer.model.parameters()))


def test_zero_variance_batch_is_skipped_without_refill():
    dead = [{"prompt": "1+1=", "kind": "dead"}]
    for kw in ({"dynamic_sampling": True}, {"drop_zero_variance_groups": True}):
        trainer = _toy_trainer(**kw)
        before = [p.detach().clone() for p in trainer.model.parameters()]
        m = trainer.train_step(dead)
        assert m.get("skipped") == 1.0 and m["groups_kept"] == 0
        assert all(torch.equal(a, b) for a, b in zip(before, trainer.model.parameters()))
