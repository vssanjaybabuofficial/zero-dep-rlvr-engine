import torch

from zengine.inference.engine import EngineConfig
from zengine.lora import (
    apply_lora, disable_lora, has_lora, load_lora, lora_modules, lora_parameters, merge_lora, save_lora, unmerge_lora,
)
from zengine.model.llama import Transformer

from conftest import tiny_config


def _randomize_B(model, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, m in lora_modules(model):
            m.lora_B.copy_(torch.randn(m.lora_B.shape, generator=g) * 0.05)


def test_zero_init_equals_base_and_only_adapters_train():
    torch.manual_seed(0)
    model = Transformer(tiny_config())
    x = torch.randint(0, 64, (2, 9))
    base_out = model(x).detach()
    apply_lora(model, r=4, alpha=8)
    assert has_lora(model) and len(list(lora_modules(model))) == 2 * 7
    assert torch.allclose(model(x), base_out)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert {id(p) for p in trainable} == {id(p) for p in lora_parameters(model)}
    model(x).sum().backward()
    assert all(p.grad is None for n, p in model.named_parameters() if "lora_" not in n)
    assert all(m.lora_B.grad is not None for _, m in lora_modules(model))


def test_merge_unmerge_disable_and_save_load(tmp_path):
    torch.manual_seed(0)
    model = apply_lora(Transformer(tiny_config()), r=4, alpha=8)
    _randomize_B(model)
    x = torch.randint(0, 64, (2, 9))
    with torch.no_grad():
        adapted = model(x)
        with disable_lora(model):
            base = model(x)
        assert not torch.allclose(adapted, base)
        merge_lora(model)
        assert torch.allclose(model(x), adapted, atol=1e-5)
        unmerge_lora(model)
        assert torch.allclose(model(x), adapted, atol=1e-5)
    save_lora(model, tmp_path / "adapter.safetensors")
    torch.manual_seed(0)
    other = apply_lora(Transformer(tiny_config()), r=4, alpha=8)
    load_lora(other, tmp_path / "adapter.safetensors")
    with torch.no_grad():
        assert torch.allclose(other(x), adapted, atol=1e-6)


def test_grpo_with_lora_uses_base_as_reference_and_freezes_base():
    from zengine.config import ModelConfig
    from zengine.rlvr.trainer import GRPOConfig, GRPOTrainer
    from zengine.rlvr.verifiers import ExactMatchVerifier
    from zengine.tokenizer import CharTokenizer

    torch.manual_seed(0)
    tok = CharTokenizer("0123456789+=")
    cfg = ModelConfig(vocab_size=tok.vocab_size, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128,
                      max_position_embeddings=32)
    model = apply_lora(Transformer(cfg), r=8, alpha=16)
    base_before = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" not in n}
    trainer = GRPOTrainer(model, tok, ExactMatchVerifier(prefix=True),
                          GRPOConfig(group_size=16, max_new_tokens=2, lr=1e-2, kl_coef=0.05, micro_batch_size=64,
                                     verifier_workers=1, engine=EngineConfig(block_size=4, num_kv_blocks=128)))
    assert trainer.ref_model is None and trainer._ref_is_base  # no deep copy kept
    data = [{"prompt": "1+2=", "answer": "3"}, {"prompt": "4+4=", "answer": "8"}]
    before = trainer.evaluate(data)
    for _ in range(25):
        m = trainer.train_step(data)
    assert "kl" in m and m["kl"] > 0
    assert all(torch.equal(p, base_before[n]) for n, p in model.named_parameters() if "lora_" not in n)
    assert trainer.evaluate(data) > before
