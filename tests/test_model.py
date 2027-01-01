import torch

from zengine.inference.kv_cache import BlockManager, allocate_kv_caches
from zengine.inference.sequence import Sequence
from zengine.inference.sampler import SamplingParams
from zengine.model.llama import AttentionMetadata, Transformer, rope_inv_freq
from zengine.model.loader import load_weights
from zengine.utils.safetensors import save_file

from conftest import tiny_config


def test_paged_matches_dense_prefill_and_decode(tiny_model):
    torch.manual_seed(1)
    model = tiny_model
    cfg = model.cfg
    bm = BlockManager(num_blocks=32, block_size=4)
    attn = model.model.layers[0].self_attn
    caches = allocate_kv_caches(cfg.n_layers, 32, 4, attn.n_kv, attn.head_dim, torch.float32, "cpu")

    prompts = [torch.randint(0, cfg.vocab_size, (n,)).tolist() for n in (5, 9, 3)]
    full = [p + torch.randint(0, cfg.vocab_size, (4,)).tolist() for p in prompts]
    seqs = [Sequence(list(f), SamplingParams()) for f in full]
    for s in seqs:
        bm.allocate(s)

    def step(lo, hi):  # tokens [lo_i, hi_i) of each sequence are new
        ids, pos, slots, ql, cl = [], [], [], [], []
        for s, a, b in zip(seqs, lo, hi):
            ids += s.token_ids[a:b]; pos += range(a, b)
            slots += [bm.slot(s, p) for p in range(a, b)]
            ql.append(b - a); cl.append(b)
        width = max(len(s.block_table) for s in seqs)
        bt = torch.tensor([s.block_table + [0] * (width - len(s.block_table)) for s in seqs], dtype=torch.int32)
        meta = AttentionMetadata(torch.tensor(slots), bt, cl, ql)
        with torch.no_grad():
            h = model.forward_paged(torch.tensor(ids), torch.tensor(pos), meta, caches)
        return model.compute_logits(h), ql

    # prefill prompts, then decode the 4 extra tokens one at a time (mixed ragged batch)
    outs = [[] for _ in seqs]
    logits, ql = step([0] * 3, [len(p) for p in prompts])
    off = 0
    for i, n in enumerate(ql):
        outs[i].append(logits[off : off + n]); off += n
    for t in range(4):
        lo = [len(p) + t for p in prompts]
        logits, _ = step(lo, [x + 1 for x in lo])
        for i in range(3):
            outs[i].append(logits[i : i + 1])

    for i, f in enumerate(full):
        with torch.no_grad():
            dense = model(torch.tensor([f]))[0]
        assert torch.allclose(torch.cat(outs[i]), dense, atol=1e-4), i


def test_llama3_rope_scaling_changes_low_frequencies_only():
    base = rope_inv_freq(128, 500000.0, None)
    scaled = rope_inv_freq(128, 500000.0, {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                                           "high_freq_factor": 4.0, "original_max_position_embeddings": 8192})
    assert torch.allclose(scaled[:8], base[:8])  # high frequency untouched
    assert torch.allclose(scaled[-4:], base[-4:] / 8.0)  # low frequency divided by factor


def test_load_weights_roundtrip_with_tied_embeddings(tmp_path):
    torch.manual_seed(0)
    cfg = tiny_config(tie_word_embeddings=True, attention_bias=True)
    src = Transformer(cfg)
    sd = {k: v for k, v in src.state_dict().items() if k != "lm_head.weight"}
    save_file(sd, tmp_path / "model.safetensors")
    dst = Transformer(cfg)
    load_weights(dst, tmp_path / "model.safetensors")
    x = torch.randint(0, cfg.vocab_size, (2, 7))
    with torch.no_grad():
        assert torch.allclose(src(x), dst(x))
    assert dst.lm_head.weight is dst.model.embed_tokens.weight


def test_config_reads_both_rope_formats(tmp_path):
    import json

    from zengine.config import ModelConfig

    base = dict(vocab_size=8, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32)
    scaling = {"rope_type": "llama3", "factor": 8.0, "original_max_position_embeddings": 64}
    (tmp_path / "old.json").write_text(json.dumps(base | {"rope_theta": 5e5, "rope_scaling": scaling}))
    (tmp_path / "new.json").write_text(json.dumps(base | {"rope_parameters": {"rope_theta": 5e5, **scaling}}))
    (tmp_path / "plain.json").write_text(json.dumps(base | {"rope_parameters": {"rope_theta": 1e6, "rope_type": "default"}}))
    old, new = ModelConfig.from_hf(tmp_path / "old.json"), ModelConfig.from_hf(tmp_path / "new.json")
    assert old.rope_theta == new.rope_theta == 5e5
    assert old.rope_scaling["factor"] == new.rope_scaling["factor"] == 8.0
    plain = ModelConfig.from_hf(tmp_path / "plain.json")
    assert plain.rope_theta == 1e6 and plain.rope_scaling is None
