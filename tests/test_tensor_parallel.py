"""Tensor parallelism on CPU: 2 gloo processes must reproduce the
single-process logits, gradients and greedy generations."""

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from zengine.inference.engine import EngineConfig, LLMEngine
from zengine.inference.sampler import SamplingParams
from zengine.model.llama import Transformer
from zengine.model.loader import load_weights
from zengine.utils.safetensors import save_file

from conftest import tiny_config

CFG = dict(attention_bias=True)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, ckpt, x, prompts, out_dir):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        model = Transformer(tiny_config(**CFG))
        load_weights(model, ckpt)
        logits = model(x)
        logits.float().pow(2).mean().backward()
        grad = model.model.layers[0].mlp.down_proj.weight.grad  # row-parallel shard
        gens = LLMEngine(model.eval(), EngineConfig(block_size=4, num_kv_blocks=64)).generate(
            prompts, SamplingParams(temperature=0, max_tokens=6)
        )
        torch.save({"logits": logits.detach(), "grad": grad, "gens": [g.token_ids for g in gens]},
                   os.path.join(out_dir, f"rank{rank}.pt"))
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
def test_tp2_matches_single_process(tmp_path):
    torch.manual_seed(0)
    ref = Transformer(tiny_config(**CFG))
    ckpt = tmp_path / "m.safetensors"
    save_file(ref.state_dict(), ckpt)
    x = torch.randint(0, 64, (2, 9))
    prompts = [[1, 2, 3], [9, 8, 7, 6, 5]]

    ref_logits = ref(x)
    ref_logits.float().pow(2).mean().backward()
    ref_grad = ref.model.layers[0].mlp.down_proj.weight.grad
    ref_gens = [g.token_ids for g in LLMEngine(ref.eval(), EngineConfig(block_size=4, num_kv_blocks=64))
                .generate(prompts, SamplingParams(temperature=0, max_tokens=6))]

    mp.spawn(_worker, args=(2, _free_port(), str(ckpt), x, prompts, str(tmp_path)), nprocs=2, join=True)
    for rank in range(2):
        r = torch.load(tmp_path / f"rank{rank}.pt")
        assert torch.allclose(r["logits"], ref_logits.detach(), atol=1e-5)
        half = ref_grad.shape[1] // 2
        assert torch.allclose(r["grad"], ref_grad[:, rank * half : (rank + 1) * half], atol=1e-6)
        assert r["gens"] == ref_gens


def _lora_worker(rank, world, port, ckpt, adapter, x, out_dir):
    from zengine.lora import apply_lora, load_lora, lora_modules

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        model = Transformer(tiny_config(**CFG))
        load_weights(model, ckpt)
        apply_lora(model, r=4, alpha=8)
        load_lora(model, adapter)  # unsharded file, sliced per rank
        logits = model(x)
        logits.float().pow(2).mean().backward()
        grads = {n: (m.lora_A.grad, m.lora_B.grad) for n, m in lora_modules(model)}
        torch.save({"logits": logits.detach(), "grads": grads}, os.path.join(out_dir, f"lora{rank}.pt"))
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
def test_tp2_lora_matches_single_process(tmp_path):
    from zengine.lora import apply_lora, lora_modules, save_lora

    torch.manual_seed(0)
    ref = Transformer(tiny_config(**CFG))
    ckpt = tmp_path / "m.safetensors"
    save_file(ref.state_dict(), ckpt)
    apply_lora(ref, r=4, alpha=8)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for _, m in lora_modules(ref):
            m.lora_B.copy_(torch.randn(m.lora_B.shape, generator=g) * 0.05)
    adapter = tmp_path / "adapter.safetensors"
    save_lora(ref, adapter)
    x = torch.randint(0, 64, (2, 9))
    ref_logits = ref(x)
    ref_logits.float().pow(2).mean().backward()

    mp.spawn(_lora_worker, args=(2, _free_port(), str(ckpt), str(adapter), x, str(tmp_path)), nprocs=2, join=True)
    for rank in range(2):
        r = torch.load(tmp_path / f"lora{rank}.pt")
        assert torch.allclose(r["logits"], ref_logits.detach(), atol=1e-5)
        for name, m in lora_modules(ref):
            gA, gB = r["grads"][name]
            if m.kind == "column":  # A replicated, B split on outputs
                n = m.lora_B.shape[0] // 2
                exp_A, exp_B = m.lora_A.grad, m.lora_B.grad[rank * n : (rank + 1) * n]
            else:  # A split on inputs, B replicated
                n = m.lora_A.shape[1] // 2
                exp_A, exp_B = m.lora_A.grad[:, rank * n : (rank + 1) * n], m.lora_B.grad
            assert torch.allclose(gA, exp_A, atol=1e-6), (name, "A")
            assert torch.allclose(gB, exp_B, atol=1e-6), (name, "B")
