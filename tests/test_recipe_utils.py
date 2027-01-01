import io
import json

import pytest
import torch

from zengine.config import ModelConfig
from zengine.data.gsm8k import load_gsm8k, parse_example
from zengine.inference.engine import EngineConfig
from zengine.lora import apply_lora
from zengine.model.llama import Transformer
from zengine.rlvr.trainer import GRPOConfig, GRPOTrainer
from zengine.rlvr.verifiers import ExactMatchVerifier, MathVerifier
from zengine.tokenizer import CharTokenizer
from zengine.utils.logging import MetricsLogger, read_metrics


def _trainer(lora: bool):
    torch.manual_seed(0)
    tok = CharTokenizer("0123456789+=")
    cfg = ModelConfig(vocab_size=tok.vocab_size, dim=32, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=64,
                      max_position_embeddings=32)
    model = Transformer(cfg)
    if lora:
        apply_lora(model, r=4, alpha=8)
    return GRPOTrainer(model, tok, ExactMatchVerifier(prefix=True), GRPOConfig(
        group_size=8, max_new_tokens=2, lr=1e-2, micro_batch_size=4, verifier_workers=1,
        engine=EngineConfig(block_size=4, num_kv_blocks=128)))


@pytest.mark.parametrize("lora", [True, False], ids=["lora", "full"])
def test_checkpoint_resume_is_exact(tmp_path, lora):
    data = [{"prompt": "1+2=", "answer": "3"}, {"prompt": "4+4=", "answer": "8"}]
    a = _trainer(lora)
    a.train_step(data)
    a.train_step(data)
    a.save_checkpoint(tmp_path / "ckpt")
    m_a = a.train_step(data)

    b = _trainer(lora)
    b.load_checkpoint(tmp_path / "ckpt")
    assert b.global_step == 2
    m_b = b.train_step(data)
    assert m_a["reward_mean"] == m_b["reward_mean"] and m_a["loss"] == pytest.approx(m_b["loss"], abs=1e-7)
    for pa, pb in zip(a.model.parameters(), b.model.parameters()):
        assert torch.allclose(pa, pb, atol=1e-6)


def test_gsm8k_parsing_and_cached_loading(tmp_path):
    rec = {"question": " How many? ", "answer": "2 + 2 = <<2+2=4>>4\nSo 1,004 total.\n#### 1,004"}
    ex = parse_example(rec)
    assert ex == {"prompt": "How many?", "answer": "1004", "solution": "2 + 2 = <<2+2=4>>4\nSo 1,004 total."}
    assert MathVerifier()("... so the total is \\boxed{1,004}.", ex) == 1.0
    cache = tmp_path / "gsm8k"
    cache.mkdir()
    (cache / "test.jsonl").write_text("\n".join(json.dumps(dict(rec, question=f"q{i}")) for i in range(5)))
    rows = load_gsm8k("test", cache_dir=tmp_path, limit=3, shuffle_seed=0)  # served from cache, no network
    assert len(rows) == 3 and {r["answer"] for r in rows} == {"1004"}
    with pytest.raises(ValueError):
        load_gsm8k("validation", cache_dir=tmp_path)


def test_hub_snapshot_download_filters_and_skips_existing(tmp_path, monkeypatch):
    from zengine import hub

    files = {"config.json": b'{"a": 1}', "model.safetensors": b"x" * 100, "README.md": b"readme"}
    calls = []

    def fake_urlopen(req, timeout=None):
        url = req.full_url
        calls.append(url)
        if "/api/models/" in url:
            body = json.dumps([{"type": "file", "path": p, "size": len(b)} for p, b in files.items()]).encode()
        else:
            body = files[url.rsplit("/", 1)[1]]
        return io.BytesIO(body)

    monkeypatch.setattr(hub.urllib.request, "urlopen", fake_urlopen)
    out = hub.snapshot_download("org/model", tmp_path, allow_patterns=("*.json", "*.safetensors"))
    assert sorted(p.name for p in out.iterdir()) == ["config.json", "model.safetensors"]
    assert (out / "model.safetensors").read_bytes() == b"x" * 100
    n = len(calls)
    hub.snapshot_download("org/model", tmp_path, allow_patterns=("*.json", "*.safetensors"))
    assert len(calls) == n + 1  # only the listing; existing files skipped


def test_metrics_logger_roundtrip(tmp_path):
    log = MetricsLogger(tmp_path / "m.jsonl", echo=False)
    log.log(1, {"reward_mean": 0.5})
    log.log(2, {"accuracy": 0.7}, prefix="eval/")
    recs = read_metrics(tmp_path / "m.jsonl")
    assert [r["step"] for r in recs] == [1, 2] and recs[1]["eval/accuracy"] == 0.7
