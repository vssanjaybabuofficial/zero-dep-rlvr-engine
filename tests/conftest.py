import pytest
import torch

from zengine.config import ModelConfig
from zengine.model.llama import Transformer


def tiny_config(**kw) -> ModelConfig:
    base = dict(vocab_size=64, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128,
                max_position_embeddings=256, eos_token_id=[])
    base.update(kw)
    return ModelConfig(**base)


@pytest.fixture
def tiny_model():
    torch.manual_seed(0)
    return Transformer(tiny_config()).eval()
