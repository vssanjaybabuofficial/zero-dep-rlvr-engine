import torch

from zengine.inference.engine import EngineConfig, LLMEngine
from zengine.inference.kv_cache import BlockManager
from zengine.inference.sampler import SamplingParams
from zengine.inference.sequence import Sequence


def _engine(model, caching, blocks=256, **kw):
    return LLMEngine(model, EngineConfig(block_size=4, num_kv_blocks=blocks, enable_prefix_caching=caching, **kw),
                     eos_token_ids=[])


def test_grpo_style_groups_share_prompt_blocks_and_match_uncached(tiny_model):
    torch.manual_seed(0)
    prompts = [torch.randint(0, 64, (n,)).tolist() for n in (13, 8, 21)]
    grouped = [p for p in prompts for _ in range(6)]  # 6 samples per prompt
    sp = SamplingParams(temperature=0, max_tokens=10)
    ref = _engine(tiny_model, caching=False).generate(grouped, sp)
    eng = _engine(tiny_model, caching=True)
    out = eng.generate(grouped, sp)
    assert [o.token_ids for o in out] == [o.token_ids for o in ref]
    # shareable = full blocks before the last prompt token: 13->3, 8->1, 21->5 blocks
    assert eng.stats.prefix_hit_tokens == 5 * 4 * (3 + 1 + 5)
    assert eng.stats.prefill_tokens == sum(len(p) for p in grouped) - eng.stats.prefix_hit_tokens
    assert eng.block_manager.num_free == 256 and not eng.block_manager._cache  # all released


def test_sampled_logprobs_match_with_and_without_cache(tiny_model):
    prompts = [list(range(1, 18))] * 4
    sp = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=12)
    a = _engine(tiny_model, caching=False, seed=3).generate(prompts, sp)
    b = _engine(tiny_model, caching=True, seed=3).generate(prompts, sp)
    assert [o.token_ids for o in a] == [o.token_ids for o in b]
    for x, y in zip(a, b):
        assert max(abs(p - q) for p, q in zip(x.logprobs, y.logprobs)) < 1e-5


def test_partial_prefix_sharing_across_different_prompts(tiny_model):
    base = list(range(1, 13))  # 3 full blocks
    prompts = [base + [40, 41, 42], base + [50, 51], base[:8] + [60, 61, 62, 63, 1]]
    sp = SamplingParams(temperature=0, max_tokens=6)
    ref = [_engine(tiny_model, caching=False).generate([p], sp)[0].token_ids for p in prompts]
    eng = _engine(tiny_model, caching=True)
    assert [o.token_ids for o in eng.generate(prompts, sp)] == ref
    assert eng.stats.prefix_hit_tokens == 12 + 8  # 2nd shares 3 blocks, 3rd shares 2


def test_sharing_survives_preemption_under_tiny_cache(tiny_model):
    prompts = [list(range(1, 14))] * 8
    sp = SamplingParams(temperature=0, max_tokens=12)
    ref = _engine(tiny_model, caching=False, blocks=400).generate(prompts, sp)
    eng = _engine(tiny_model, caching=True, blocks=16)
    out = eng.generate(prompts, sp)
    assert eng.stats.preemptions > 0
    assert [o.token_ids for o in out] == [o.token_ids for o in ref]
    assert eng.block_manager.num_free == 16


def test_block_manager_refcounts_and_memory_savings():
    from zengine.inference.sampler import SamplingParams as SP

    bm = BlockManager(num_blocks=20, block_size=4)
    seqs = [Sequence(list(range(1, 18)), SP()) for _ in range(4)]  # 17 tokens -> 4 shareable + 1 private
    for s in seqs:
        assert bm.can_allocate(s)
        bm.allocate(s)
    assert all(s.block_table[:4] == seqs[0].block_table[:4] for s in seqs)
    assert [s.num_computed_tokens for s in seqs] == [0, 16, 16, 16]
    assert bm.num_free == 20 - (4 + 4 * 1)  # 4 shared + 1 private each (vs 20 without sharing)
    bm.free(seqs[0])  # owner leaves first: shared blocks must survive for the others
    assert bm.num_free == 20 - 7 and len(bm._cache) == 4
    for s in seqs[1:]:
        bm.free(s)
    assert bm.num_free == 20 and not bm._cache
