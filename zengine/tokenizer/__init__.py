"""Dependency-free tokenizers.

* :class:`BPETokenizer` loads Hugging Face ``tokenizer.json`` byte-level BPE
  vocabularies (GPT-2, Llama-3, Qwen2/2.5, ...) and matches ``tokenizers``.
* :class:`ByteTokenizer` / :class:`CharTokenizer` are tiny vocabularies for
  tests and toy RL tasks.

Any object with ``encode``, ``decode`` and ``eos_token_id`` works wherever
zengine takes a tokenizer.
"""

from pathlib import Path

from zengine.tokenizer.bpe import BPETokenizer
from zengine.tokenizer.simple import ByteTokenizer, CharTokenizer


def load_tokenizer(path: str | Path) -> BPETokenizer:
    """Load the tokenizer of a HF model directory."""
    return BPETokenizer.from_file(path)


__all__ = ["BPETokenizer", "ByteTokenizer", "CharTokenizer", "load_tokenizer"]
