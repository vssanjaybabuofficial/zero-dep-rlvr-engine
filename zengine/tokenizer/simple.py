"""Dependency-free tokenizers.

``ByteTokenizer`` covers any text; ``CharTokenizer`` gives a tiny vocabulary
for toy RL tasks and tests. Real checkpoints need their own BPE vocabulary:
any object with ``encode(str) -> list[int]``, ``decode(list[int]) -> str``
and ``eos_token_id`` can be used in its place.
"""

from __future__ import annotations


class ByteTokenizer:
    """UTF-8 bytes 0..255 plus BOS/EOS/PAD specials."""

    def __init__(self) -> None:
        self.bos_token_id, self.eos_token_id, self.pad_token_id = 256, 257, 258
        self.vocab_size = 259

    def encode(self, text: str, add_bos: bool = False) -> list[int]:
        ids = list(text.encode("utf-8"))
        return [self.bos_token_id, *ids] if add_bos else ids

    def decode(self, ids: list[int]) -> str:
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


class CharTokenizer:
    """Fixed alphabet of single characters; id 0 is EOS, 1 is PAD."""

    def __init__(self, alphabet: str):
        if len(set(alphabet)) != len(alphabet):
            raise ValueError("alphabet has duplicate characters")
        self.eos_token_id, self.pad_token_id = 0, 1
        self.bos_token_id = None
        self._stoi = {c: i + 2 for i, c in enumerate(alphabet)}
        self._itos = {i: c for c, i in self._stoi.items()}
        self.vocab_size = len(alphabet) + 2

    def encode(self, text: str, add_bos: bool = False) -> list[int]:
        return [self._stoi[c] for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self._itos.get(i, "") for i in ids)
