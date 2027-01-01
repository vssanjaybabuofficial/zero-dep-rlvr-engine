"""Triton kernels vs PyTorch references. Skipped without CUDA + Triton."""

import pytest
import torch

from zengine import kernels
from zengine.kernels import reference

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not (torch.cuda.is_available() and kernels.HAS_TRITON), reason="needs CUDA and Triton"),
]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("n", [64, 1000, 4096])
def test_rms_norm(dtype, n):
    from zengine.kernels import triton_kernels as tk

    x = torch.randn(33, n, device="cuda", dtype=dtype)
    w = torch.randn(n, device="cuda", dtype=dtype)
    torch.testing.assert_close(tk.rms_norm(x, w, 1e-6), reference.rms_norm(x, w, 1e-6), atol=2e-2, rtol=2e-2)


def test_swiglu():
    from zengine.kernels import triton_kernels as tk

    g, u = torch.randn(2, 3000, device="cuda", dtype=torch.bfloat16).unbind(0)
    torch.testing.assert_close(tk.swiglu(g, u), reference.swiglu(g, u), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("heads,kv_heads", [(8, 8), (8, 2)])
def test_paged_decode_attention(heads, kv_heads):
    from zengine.kernels import triton_kernels as tk

    torch.manual_seed(0)
    nb, bs, d = 64, 16, 128
    kc = torch.randn(nb, bs, kv_heads, d, device="cuda", dtype=torch.float16)
    vc = torch.randn_like(kc)
    ctx = [1, 17, 100, 250]
    bt = torch.stack([torch.randperm(nb, device="cuda")[:16] for _ in ctx]).int()
    q = torch.randn(len(ctx), heads, d, device="cuda", dtype=torch.float16)
    out = tk.paged_decode_attention(q, kc, vc, bt, torch.tensor(ctx, device="cuda", dtype=torch.int32), d**-0.5)
    ref = reference.paged_attention(q, kc, vc, bt, ctx, [1] * len(ctx), d**-0.5)
    torch.testing.assert_close(out, ref, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("heads,kv_heads,d", [(8, 8, 64), (8, 2, 128)])
def test_paged_prefill_attention(dtype, heads, kv_heads, d):
    from zengine.kernels import triton_kernels as tk

    if dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("bf16 tl.dot needs Ampere or newer (dispatcher falls back to the reference)")
    torch.manual_seed(0)
    nb, page = 128, 16
    kc = torch.randn(nb, page, kv_heads, d, device="cuda", dtype=dtype)
    vc = torch.randn_like(kc)
    # (query_len, context_len): fresh prefills, chunked prefill with a cached prefix, decode rows
    shapes = [(1, 1), (17, 17), (64, 64), (130, 130), (5, 300), (40, 200), (1, 77)]
    ql = [a for a, _ in shapes]
    cl = [b for _, b in shapes]
    bt = torch.stack([torch.randperm(nb, device="cuda")[:32] for _ in shapes]).int()
    q = torch.randn(sum(ql), heads, d, device="cuda", dtype=dtype)
    cu = torch.tensor([0, *ql], device="cuda").cumsum(0).int()
    out = tk.paged_prefill_attention(q, kc, vc, bt, cu, torch.tensor(cl, device="cuda").int(), max(ql), d**-0.5)
    ref = reference.paged_attention(q.float(), kc.float(), vc.float(), bt, cl, ql, d**-0.5)
    tol = {torch.float32: 1e-4, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
    torch.testing.assert_close(out.float(), ref, atol=tol, rtol=tol)


def test_dispatcher_routes_mixed_batches_to_prefill_kernel(monkeypatch):
    from zengine import kernels

    monkeypatch.setenv("ZENGINE_TRITON_PREFILL", "1")
    torch.manual_seed(0)
    kc = torch.randn(32, 16, 2, 64, device="cuda", dtype=torch.float16)
    vc = torch.randn_like(kc)
    bt = torch.arange(32, device="cuda", dtype=torch.int32).view(2, 16)
    q = torch.randn(1 + 50, 8, 64, device="cuda", dtype=torch.float16)
    out = kernels.paged_attention(q, kc, vc, bt, [100, 50], [1, 50], 0.125)
    ref = reference.paged_attention(q, kc, vc, bt, [100, 50], [1, 50], 0.125)
    torch.testing.assert_close(out, ref, atol=5e-3, rtol=5e-3)


def test_mixed_batches_split_decode_rows_to_the_triton_kernel(monkeypatch):
    from zengine import kernels

    monkeypatch.delenv("ZENGINE_TRITON_PREFILL", raising=False)
    torch.manual_seed(0)
    kc = torch.randn(64, 16, 2, 64, device="cuda", dtype=torch.float16)
    vc = torch.randn_like(kc)
    bt = torch.arange(64, device="cuda", dtype=torch.int32).view(4, 16)
    ql, cl = [1, 30, 1, 7], [120, 30, 5, 60]
    q = torch.randn(sum(ql), 8, 64, device="cuda", dtype=torch.float16)
    calls = []
    real = kernels._tk.paged_decode_attention
    monkeypatch.setattr(kernels._tk, "paged_decode_attention", lambda *a, **k: calls.append(1) or real(*a, **k))
    out = kernels.paged_attention(q, kc, vc, bt, cl, ql, 0.125)
    ref = reference.paged_attention(q, kc, vc, bt, cl, ql, 0.125)
    assert calls, "decode rows should use the Triton kernel"
    torch.testing.assert_close(out, ref, atol=5e-3, rtol=5e-3)


def test_continuous_batching_with_mixed_steps_matches_reference(monkeypatch):
    """Few slots and many requests: most steps mix new prompts with decodes."""
    from zengine import EngineConfig, LLMEngine, ModelConfig, SamplingParams, Transformer

    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=512, dim=256, n_layers=2, n_heads=8, n_kv_heads=2, ffn_dim=512,
                      max_position_embeddings=512)
    model = Transformer(cfg).cuda().eval()
    prompts = [torch.randint(0, 512, (n,)).tolist() for n in (5, 33, 12, 70, 9, 21, 48, 3)]
    sp = SamplingParams(temperature=0, max_tokens=24)

    def run():
        return LLMEngine(model, EngineConfig(block_size=16, num_kv_blocks=128, max_num_seqs=3),
                         eos_token_ids=[]).generate(prompts, sp)

    fast = run()
    monkeypatch.setenv("ZENGINE_DISABLE_TRITON", "1")
    slow = run()
    assert [o.token_ids for o in fast] == [o.token_ids for o in slow]


def test_engine_generation_same_with_and_without_triton(monkeypatch):
    """End to end on GPU: the Triton decode path must reproduce the
    PyTorch reference path token for token."""
    from zengine import EngineConfig, LLMEngine, ModelConfig, SamplingParams, Transformer

    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=512, dim=256, n_layers=2, n_heads=8, n_kv_heads=2, ffn_dim=512,
                      max_position_embeddings=512)
    model = Transformer(cfg).cuda().eval()
    prompts = [torch.randint(0, 512, (n,)).tolist() for n in (3, 40, 17, 90)]
    sp = SamplingParams(temperature=0, max_tokens=32)

    def run():
        return LLMEngine(model, EngineConfig(block_size=16, num_kv_blocks=128), eos_token_ids=[]).generate(prompts, sp)

    with_triton = run()
    monkeypatch.setenv("ZENGINE_TRITON_PREFILL", "1")  # also exercise the opt-in prefill kernel
    with_prefill_kernel = run()
    monkeypatch.delenv("ZENGINE_TRITON_PREFILL")
    monkeypatch.setenv("ZENGINE_DISABLE_TRITON", "1")
    reference = run()
    for a, c, b in zip(with_triton, with_prefill_kernel, reference):
        assert a.token_ids == b.token_ids == c.token_ids
        assert max(abs(x - y) for x, y in zip(a.logprobs, b.logprobs)) < 1e-3
        assert max(abs(x - y) for x, y in zip(c.logprobs, b.logprobs)) < 1e-3
