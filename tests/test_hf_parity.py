"""Logit parity against Hugging Face transformers on randomly-initialized
checkpoints. Optional: skipped when transformers is not installed."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from zengine.model import from_pretrained  # noqa: E402


def _llama(tmp_path):
    cfg = transformers.LlamaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=160, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=512, rope_theta=500000.0,
        rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                      "original_max_position_embeddings": 64},
    )
    return transformers.LlamaForCausalLM(cfg)


def _qwen2(tmp_path):
    cfg = transformers.Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=160, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=512, tie_word_embeddings=True,
    )
    return transformers.Qwen2ForCausalLM(cfg)


@pytest.mark.parametrize("build", [_llama, _qwen2], ids=["llama3", "qwen2"])
def test_logits_match_transformers(tmp_path, build):
    torch.manual_seed(0)
    hf = build(tmp_path).eval()
    hf.save_pretrained(tmp_path)
    ours = from_pretrained(tmp_path, dtype=torch.float32)
    ids = torch.randint(0, 128, (2, 200))  # long enough to exercise llama3 rope scaling
    with torch.no_grad():
        ref = hf(ids).logits
        out = ours(ids)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("penalty", [1.0, 1.3])
def test_greedy_generation_matches_transformers(tmp_path, penalty):
    from zengine import EngineConfig, LLMEngine, SamplingParams

    torch.manual_seed(0)
    hf = _qwen2(tmp_path).eval()
    hf.save_pretrained(tmp_path)
    ours = from_pretrained(tmp_path, dtype=torch.float32)
    prompts = [[5, 17, 3], [99, 1, 2, 3, 4, 5, 6]]
    outs = LLMEngine(ours, EngineConfig(block_size=4, num_kv_blocks=64), eos_token_ids=[]).generate(
        prompts, SamplingParams(temperature=0, max_tokens=20, repetition_penalty=penalty))
    for p, o in zip(prompts, outs):
        ref = hf.generate(torch.tensor([p]), max_new_tokens=20, min_new_tokens=20, do_sample=False,
                          repetition_penalty=penalty, top_k=None, top_p=None, temperature=None)[0, len(p):]
        assert o.token_ids == ref.tolist()
