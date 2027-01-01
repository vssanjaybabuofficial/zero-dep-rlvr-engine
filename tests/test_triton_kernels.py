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
    monkeypatch.setenv("ZENGINE_DISABLE_TRITON", "1")
    reference = run()
    for a, b in zip(with_triton, reference):
        assert a.token_ids == b.token_ids
        assert max(abs(x - y) for x, y in zip(a.logprobs, b.logprobs)) < 1e-3
