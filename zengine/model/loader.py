"""Load Hugging Face safetensors checkpoints into :class:`Transformer`,
sharding tensors for tensor parallelism on the fly."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from zengine.config import ModelConfig
from zengine.model.llama import Transformer
from zengine.utils.safetensors import SafeTensorsFile

_IGNORED_SUFFIXES = ("rotary_emb.inv_freq",)


def load_weights(model: Transformer, path: str | Path, strict: bool = True) -> list[str]:
    """Copy checkpoint tensors into ``model``. Returns parameter names that
    were not found in the checkpoint."""
    path = Path(path)
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"no .safetensors files under {path}")

    owners: dict[str, tuple[torch.nn.Module, torch.nn.Parameter]] = {}
    for mod_name, mod in model.named_modules():
        for p_name, p in mod.named_parameters(recurse=False):
            owners[f"{mod_name}.{p_name}" if mod_name else p_name] = (mod, p)

    loaded: set[int] = set()
    for f in files:
        with SafeTensorsFile(f) as st:
            for name in st.keys():
                if name.endswith(_IGNORED_SUFFIXES):
                    continue
                if name not in owners:
                    if strict:
                        raise KeyError(f"unexpected checkpoint tensor {name!r}")
                    continue
                mod, param = owners[name]
                full = st.get(name)
                with torch.no_grad():
                    if hasattr(mod, "weight_loader"):
                        mod.weight_loader(param, full.to(param.dtype))
                    else:
                        param.copy_(full)
                loaded.add(id(param))

    missing = [n for n, (_, p) in owners.items() if id(p) not in loaded]
    if strict and missing:
        raise KeyError(f"parameters missing from checkpoint: {missing[:8]}")
    return missing


def from_pretrained(
    path: str | Path, device: str | torch.device = "cpu", dtype: torch.dtype = torch.bfloat16
) -> Transformer:
    """Build a model from a HF directory (``config.json`` + ``*.safetensors``)."""
    cfg = ModelConfig.from_hf(path)
    gen_cfg = Path(path) / "generation_config.json"
    if gen_cfg.exists():  # models often list extra stop tokens here (e.g. Qwen's <|endoftext|>)
        eos = json.loads(gen_cfg.read_text()).get("eos_token_id")
        eos = eos if isinstance(eos, list) else [] if eos is None else [eos]
        cfg.eos_token_id = sorted(set(cfg.eos_token_id) | set(eos))
    with torch.device("meta"):
        model = Transformer(cfg)
    model = model.to_empty(device=device).to(dtype)
    if cfg.tie_word_embeddings:  # _apply() un-ties shared parameters
        model.lm_head.weight = model.model.embed_tokens.weight
    load_weights(model, path)
    return model.eval()
