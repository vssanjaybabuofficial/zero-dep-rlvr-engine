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


def test_chunked_logprobs_match_full_values_and_grads():
    from zengine.rlvr.grpo import chunked_token_logprobs

    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=50, dim=32, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=64, max_position_embeddings=64)
    model = Transformer(cfg)
    ids = torch.randint(0, 50, (3, 17))
    mask = torch.zeros(3, 16)
    mask[:, 6:] = 1
    mask[2, 12:] = 0

    full = token_logprobs(model(ids), ids)
    (full * mask).sum().backward()
    ref_grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()

    for chunk in (1, 7, 1000):
        for m in (None, mask):
            out = chunked_token_logprobs(model, ids, m, chunk_size=chunk)
            exp = full if m is None else full * m
            assert torch.allclose(out, exp.detach(), atol=1e-5), (chunk, m is None)
    out = chunked_token_logprobs(model, ids, mask, chunk_size=5)
    (out * mask).sum().backward()
    for g, r in zip((p.grad for p in model.parameters()), ref_grads):
        assert torch.allclose(g, r, atol=1e-5)


def test_gradient_checkpointing_gives_identical_gradients():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=50, dim=32, n_layers=3, n_heads=4, n_kv_heads=2, ffn_dim=64, max_position_embeddings=64)
    model = Transformer(cfg).train()
    ids = torch.randint(0, 50, (2, 12))
    model(ids).pow(2).mean().backward()
    ref = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    model.gradient_checkpointing = True
    model(ids).pow(2).mean().backward()
    for p, r in zip(model.parameters(), ref):
        assert torch.allclose(p.grad, r, atol=1e-6)


def test_trainer_with_all_memory_savers_still_learns():
    from zengine.lora import apply_lora

    torch.manual_seed(0)
    tok = CharTokenizer("0123456789+=")
    cfg = ModelConfig(vocab_size=tok.vocab_size, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128,
                      max_position_embeddings=32)
    model = apply_lora(Transformer(cfg), r=8, alpha=16)
    data = [{"prompt": "1+2=", "answer": "3"}, {"prompt": "4+4=", "answer": "8"}]
    trainer = GRPOTrainer(model, tok, ExactMatchVerifier(prefix=True), GRPOConfig(
        group_size=16, max_new_tokens=2, lr=1e-2, micro_batch_size=8, logprob_chunk_size=3,
        gradient_checkpointing=True, kl_coef=0.01, verifier_workers=1,
        engine=EngineConfig(block_size=4, num_kv_blocks=128)))
    before = trainer.evaluate(data)
    for _ in range(25):
        trainer.train_step(data)
    assert trainer.evaluate(data) > before


def test_mixed_precision_training_learns_with_fp32_master_weights():
    """bf16 autocast on CPU exercises the same code path as fp16/bf16 on GPU."""
    from zengine.lora import apply_lora

    torch.manual_seed(0)
    tok = CharTokenizer("0123456789+=")
    cfg = ModelConfig(vocab_size=tok.vocab_size, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128,
                      max_position_embeddings=32)
    model = apply_lora(Transformer(cfg), r=8, alpha=16)
    data = [{"prompt": "1+2=", "answer": "3"}, {"prompt": "4+4=", "answer": "8"}]
    trainer = GRPOTrainer(model, tok, ExactMatchVerifier(prefix=True), GRPOConfig(
        group_size=16, max_new_tokens=2, lr=1e-2, micro_batch_size=16, amp="bf16", verifier_workers=1,
        engine=EngineConfig(block_size=4, num_kv_blocks=128)))
    assert trainer.amp_dtype == torch.bfloat16 and trainer.scaler is None  # no loss scaling for bf16
    before = trainer.evaluate(data)
    for _ in range(25):
        m = trainer.train_step(data)
    assert all(p.dtype == torch.float32 for p in model.parameters())  # master weights stay fp32
    assert m["grad_norm"] == m["grad_norm"]  # finite
    assert trainer.evaluate(data) > before


def test_amp_requires_fp32_master_weights():
    import pytest

    tok = CharTokenizer("01")
    model = Transformer(ModelConfig(vocab_size=tok.vocab_size, dim=16, n_layers=1, n_heads=2, n_kv_heads=1,
                                    ffn_dim=32, max_position_embeddings=16)).to(torch.bfloat16)
    with pytest.raises(ValueError, match="fp32 master"):
        GRPOTrainer(model, tok, ExactMatchVerifier(), GRPOConfig(amp="fp16", engine=EngineConfig(num_kv_blocks=8)))


def test_half_precision_base_with_fp32_lora_under_autocast_learns():
    from zengine.lora import apply_lora, lora_parameters

    torch.manual_seed(0)
    tok = CharTokenizer("0123456789+=")
    cfg = ModelConfig(vocab_size=tok.vocab_size, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128,
                      max_position_embeddings=32)
    model = apply_lora(Transformer(cfg).to(torch.bfloat16), r=8, alpha=16, dtype=torch.float32)
    assert all(p.dtype == torch.float32 for p in lora_parameters(model))
    assert all(p.dtype == torch.bfloat16 for n, p in model.named_parameters() if "lora_" not in n)
    data = [{"prompt": "1+2=", "answer": "3"}, {"prompt": "4+4=", "answer": "8"}]
    trainer = GRPOTrainer(model, tok, ExactMatchVerifier(prefix=True), GRPOConfig(
        group_size=16, max_new_tokens=2, lr=1e-2, micro_batch_size=16, amp="bf16", kl_coef=0.01,
        verifier_workers=1, engine=EngineConfig(block_size=4, num_kv_blocks=128)))
    assert trainer.engine.kv_caches[0][0].dtype == torch.bfloat16  # half-precision KV cache
    before = trainer.evaluate(data)
    for _ in range(25):
        trainer.train_step(data)
    assert trainer.evaluate(data) > before
