"""Model configuration, readable from a Hugging Face ``config.json``."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    vocab_size: int = 32000
    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: int = 32
    ffn_dim: int = 11008
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_scaling: dict[str, Any] | None = None
    max_position_embeddings: int = 4096
    tie_word_embeddings: bool = False
    attention_bias: bool = False  # Qwen2 uses bias on q/k/v
    head_dim: int | None = None
    bos_token_id: int | None = None
    eos_token_id: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.head_dim is None:
            self.head_dim = self.dim // self.n_heads
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be a multiple of n_kv_heads")

    @classmethod
    def from_hf(cls, path: str | Path) -> "ModelConfig":
        """Build a config from a HF model directory or a ``config.json`` path."""
        path = Path(path)
        if path.is_dir():
            path = path / "config.json"
        hf = json.loads(path.read_text())
        arch = (hf.get("architectures") or [""])[0]
        eos = hf.get("eos_token_id")
        eos_list = eos if isinstance(eos, list) else ([] if eos is None else [eos])
        # transformers>=5 writes a single "rope_parameters" dict (theta included);
        # older checkpoints use top-level "rope_theta" and "rope_scaling".
        rope = hf.get("rope_parameters")
        if rope:
            rope_theta = rope.get("rope_theta", 10000.0)
            rope_scaling = rope if rope.get("rope_type", "default") != "default" else None
        else:
            rope_theta = hf.get("rope_theta", 10000.0)
            rope_scaling = hf.get("rope_scaling")
        return cls(
            vocab_size=hf["vocab_size"],
            dim=hf["hidden_size"],
            n_layers=hf["num_hidden_layers"],
            n_heads=hf["num_attention_heads"],
            n_kv_heads=hf.get("num_key_value_heads", hf["num_attention_heads"]),
            ffn_dim=hf["intermediate_size"],
            norm_eps=hf.get("rms_norm_eps", 1e-5),
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=hf.get("max_position_embeddings", 4096),
            tie_word_embeddings=hf.get("tie_word_embeddings", False),
            attention_bias=hf.get("attention_bias", arch.startswith("Qwen2")),
            head_dim=hf.get("head_dim"),
            bos_token_id=hf.get("bos_token_id"),
            eos_token_id=eos_list,
        )
