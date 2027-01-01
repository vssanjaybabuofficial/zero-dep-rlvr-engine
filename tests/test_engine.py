import torch

from zengine.inference.engine import EngineConfig, LLMEngine
from zengine.inference.sampler import SamplingParams, sample


def _dense_greedy(model, prompt, n):
    toks = list(prompt)
    with torch.no_grad():
        for _ in range(n):
            toks.append(int(model(torch.tensor([toks]))[0, -1].argmax()))
    return toks[len(prompt):]


def test_greedy_engine_matches_dense_loop(tiny_model):
    torch.manual_seed(2)
    prompts = [torch.randint(0, 64, (n,)).tolist() for n in (3, 11, 6, 1, 17)]
    eng = LLMEngine(tiny_model, EngineConfig(block_size=4, num_kv_blocks=64))
    outs = eng.generate(prompts, SamplingParams(temperature=0, max_tokens=12))
    for p, o in zip(prompts, outs):
        assert o.token_ids == _dense_greedy(tiny_model, p, 12)
        assert o.finish_reason == "length"


def test_preemption_under_tiny_cache_gives_same_results(tiny_model):
    torch.manual_seed(3)
    prompts = [torch.randint(0, 64, (8,)).tolist() for _ in range(6)]
    sp = SamplingParams(temperature=0, max_tokens=10)
    ref = LLMEngine(tiny_model, EngineConfig(block_size=4, num_kv_blocks=200)).generate(prompts, sp)
    small = LLMEngine(tiny_model, EngineConfig(block_size=4, num_kv_blocks=10))
    out = small.generate(prompts, sp)
    assert small.stats.preemptions > 0
    assert [o.token_ids for o in out] == [o.token_ids for o in ref]
    assert small.block_manager.num_free == 10  # everything released


def test_stop_token_and_max_seqs(tiny_model):
    prompts = [[1, 2, 3]] * 5
    eng = LLMEngine(tiny_model, EngineConfig(block_size=4, num_kv_blocks=64, max_num_seqs=2))
    first = eng.generate(prompts[:1], SamplingParams(temperature=0, max_tokens=5))[0].token_ids
    out = eng.generate(prompts, SamplingParams(temperature=0, max_tokens=5, stop_token_ids=[first[2]]))
    for o in out:
        assert o.token_ids == first[:3] and o.finish_reason == "stop"


def test_sampling_is_seeded_and_logprobs_are_consistent(tiny_model):
    sp = SamplingParams(temperature=0.8, top_p=0.9, max_tokens=8)
    a = LLMEngine(tiny_model, EngineConfig(num_kv_blocks=64, seed=7)).generate([[5, 6]] * 3, sp)
    b = LLMEngine(tiny_model, EngineConfig(num_kv_blocks=64, seed=7)).generate([[5, 6]] * 3, sp)
    assert [o.token_ids for o in a] == [o.token_ids for o in b]
    assert all(lp <= 0 for o in a for lp in o.logprobs)


def test_sampler_filters():
    logits = torch.tensor([[1.0, 3.0, 2.0, 0.5]])
    g = torch.Generator().manual_seed(0)
    for p in (SamplingParams(top_k=1), SamplingParams(top_p=1e-6), SamplingParams(temperature=0)):
        tok, lp = sample(logits, [p], g)
        assert tok.item() == 1
    tok, lp = sample(logits, [SamplingParams(top_k=1)], g)
    assert lp.item() == 0.0  # the only allowed token has probability 1
    toks = {sample(logits, [SamplingParams(top_k=2)], g)[0].item() for _ in range(50)}
    assert toks == {1, 2}


def test_repetition_penalty_min_p_and_generation_config(tmp_path):
    import json

    from zengine.inference.sampler import apply_repetition_penalty

    logits = torch.tensor([[2.0, -2.0, 1.0]])
    out = apply_repetition_penalty(logits.clone(), [[0, 1, 1]], [2.0])
    assert torch.equal(out, torch.tensor([[1.0, -4.0, 1.0]]))
    # min_p=0.5 keeps only tokens with prob >= half the max prob
    g = torch.Generator().manual_seed(0)
    lg = torch.log(torch.tensor([[0.5, 0.3, 0.2]]))
    toks = {sample(lg, [SamplingParams(min_p=0.5)], g)[0].item() for _ in range(100)}
    assert toks == {0, 1}

    (tmp_path / "generation_config.json").write_text(json.dumps(
        {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05}))
    sp = SamplingParams.from_generation_config(tmp_path, max_tokens=9)
    assert (sp.temperature, sp.top_p, sp.top_k, sp.repetition_penalty, sp.max_tokens) == (0.7, 0.8, 20, 1.05, 9)
    (tmp_path / "generation_config.json").write_text(json.dumps({"do_sample": False}))
    assert SamplingParams.from_generation_config(tmp_path).temperature == 0.0
