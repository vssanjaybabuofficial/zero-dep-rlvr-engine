"""Dependency-free byte-level BPE tokenizer that loads Hugging Face
``tokenizer.json`` files (GPT-2, Llama-3, Qwen2/2.5, DeepSeek-R1-Distill and
other byte-level BPE models) and matches the ``tokenizers`` library output.

Supported pipeline pieces (anything else raises ``NotImplementedError``):

* normalizers: NFC/NFD/NFKC/NFKD, Lowercase, Sequence
* pre-tokenizers: Split (regex or string, all behaviors), ByteLevel, Digits, Sequence
* model: BPE (``ignore_merges``, string or pair merges)
* post-processors: TemplateProcessing, ByteLevel, Sequence
* decoder: ByteLevel
"""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from zengine.tokenizer.chat import render_chat
from zengine.tokenizer.unicode_regex import compile_hf_regex

GPT2_PATTERN = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"


@lru_cache(maxsize=1)
def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's reversible byte -> printable-character map."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


# ------------------------------------------------------------------ normalizers
def _build_normalizer(spec: dict | None) -> Callable[[str], str]:
    if not spec:
        return lambda s: s
    t = spec["type"]
    if t in ("NFC", "NFD", "NFKC", "NFKD"):
        return lambda s: unicodedata.normalize(t, s)
    if t == "Lowercase":
        return str.lower
    if t == "Sequence":
        fns = [_build_normalizer(x) for x in spec["normalizers"]]

        def seq(s: str) -> str:
            for f in fns:
                s = f(s)
            return s

        return seq
    raise NotImplementedError(f"normalizer {t!r}")


# -------------------------------------------------------------- pre-tokenizers
def _split(text: str, regex: re.Pattern, behavior: str, invert: bool) -> list[str]:
    """Implements tokenizers' Split with Isolated/Removed/MergedWith*/Contiguous."""
    pieces: list[tuple[str, bool]] = []  # (text, is_match)
    last = 0
    for m in regex.finditer(text):
        if m.start() == m.end():
            continue
        if m.start() > last:
            pieces.append((text[last : m.start()], False))
        pieces.append((m.group(), True))
        last = m.end()
    if last < len(text):
        pieces.append((text[last:], False))
    if invert:
        pieces = [(p, not ism) for p, ism in pieces]

    behavior = behavior.lower()
    if behavior == "isolated":
        return [p for p, _ in pieces]
    if behavior == "removed":
        return [p for p, ism in pieces if not ism]
    out: list[str] = []
    if behavior == "mergedwithprevious":
        for p, ism in pieces:
            if ism and out:
                out[-1] += p
            else:
                out.append(p)
        return out
    if behavior == "mergedwithnext":
        carry = ""
        for p, ism in pieces:
            if ism:
                carry += p
            else:
                out.append(carry + p)
                carry = ""
        if carry:
            out.append(carry)
        return out
    if behavior == "contiguous":
        for p, ism in pieces:
            if out and ism and out[-1][1]:
                out[-1] = (out[-1][0] + p, True)
            else:
                out.append((p, ism))
        return [p for p, _ in out]
    raise NotImplementedError(f"split behavior {behavior!r}")


class _PreTokenizer:
    """Produces (piece, byte_level) words. ``byte_level`` marks that the
    piece must be mapped through the GPT-2 byte alphabet."""

    def __init__(self, spec: dict | None):
        self.steps: list[Callable[[str], list[str]]] = []
        self.byte_level = False
        self._add(spec)

    def _add(self, spec: dict | None) -> None:
        if not spec:
            return
        t = spec["type"]
        if t == "Sequence":
            for s in spec["pretokenizers"]:
                self._add(s)
        elif t == "Split":
            pat = spec["pattern"]
            regex = compile_hf_regex(pat["Regex"]) if "Regex" in pat else re.compile(re.escape(pat["String"]))
            behavior, invert = spec.get("behavior", "Isolated"), spec.get("invert", False)
            self.steps.append(lambda s, r=regex, b=behavior, i=invert: _split(s, r, b, i))
        elif t == "ByteLevel":
            self.byte_level = True
            if spec.get("add_prefix_space"):
                self.steps.append(lambda s: [s if s.startswith(" ") else " " + s])
            if spec.get("use_regex", True):
                regex = compile_hf_regex(GPT2_PATTERN)
                self.steps.append(lambda s, r=regex: _split(s, r, "isolated", False))
        elif t == "Digits":
            regex = re.compile(r"\d" if spec.get("individual_digits") else r"\d+")
            self.steps.append(lambda s, r=regex: _split(s, r, "isolated", False))
        else:
            raise NotImplementedError(f"pre-tokenizer {t!r}")

    def __call__(self, text: str) -> list[str]:
        words = [text]
        for step in self.steps:
            words = [w for word in words for w in step(word) if w]
        return words


# ----------------------------------------------------------------- tokenizer
class BPETokenizer:
    def __init__(self, tokenizer_json: dict, tokenizer_config: dict | None = None):
        model = tokenizer_json["model"]
        if model.get("type", "BPE") != "BPE" or "merges" not in model:
            raise NotImplementedError(f"tokenizer model {model.get('type')!r}; only byte-level BPE is supported")
        if model.get("byte_fallback"):
            raise NotImplementedError("byte_fallback (SentencePiece-style) BPE is not supported yet")
        self.vocab: dict[str, int] = model["vocab"]
        merges = [tuple(m.split(" ", 1)) if isinstance(m, str) else tuple(m) for m in model["merges"]]
        self.merge_ranks: dict[tuple[str, str], int] = {m: i for i, m in enumerate(merges)}
        self.ignore_merges = bool(model.get("ignore_merges"))
        self.unk_token = model.get("unk_token")

        self.normalize = _build_normalizer(tokenizer_json.get("normalizer"))
        self.pre_tokenize = _PreTokenizer(tokenizer_json.get("pre_tokenizer"))
        dec = tokenizer_json.get("decoder") or {}
        if dec and dec.get("type") != "ByteLevel":
            raise NotImplementedError(f"decoder {dec.get('type')!r}")
        if not self.pre_tokenize.byte_level:
            raise NotImplementedError("non byte-level BPE is not supported yet")

        self.added: dict[str, dict] = {t["content"]: t for t in tokenizer_json.get("added_tokens", [])}
        for content, t in self.added.items():
            self.vocab.setdefault(content, t["id"])
        self.id_to_token = {i: t for t, i in self.vocab.items()}
        self.special_ids = {t["id"] for t in self.added.values() if t.get("special")}
        self._added_regex = (
            re.compile("|".join(re.escape(c) for c in sorted(self.added, key=len, reverse=True)))
            if self.added else None
        )
        self._b2u = bytes_to_unicode()
        self._u2b = {c: b for b, c in self._b2u.items()}
        self._cache: dict[str, list[int]] = {}
        self._prefix_ids, self._suffix_ids = self._parse_post_processor(tokenizer_json.get("post_processor"))

        cfg = tokenizer_config or {}
        self.chat_template: str | None = cfg.get("chat_template")
        self.bos_token = self._token_str(cfg.get("bos_token"))
        self.eos_token = self._token_str(cfg.get("eos_token"))
        self.pad_token = self._token_str(cfg.get("pad_token"))

    # ----------------------------------------------------------- loading
    @classmethod
    def from_file(cls, path: str | Path) -> "BPETokenizer":
        """``path`` is a model directory or a ``tokenizer.json`` file;
        ``tokenizer_config.json`` next to it is read if present."""
        path = Path(path)
        tj = path / "tokenizer.json" if path.is_dir() else path
        cfg_path = tj.parent / "tokenizer_config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else None
        return cls(json.loads(tj.read_text(encoding="utf-8")), cfg)

    @staticmethod
    def _token_str(tok: Any) -> str | None:
        return tok.get("content") if isinstance(tok, dict) else tok

    def _parse_post_processor(self, spec: dict | None) -> tuple[list[int], list[int]]:
        if not spec:
            return [], []
        t = spec["type"]
        if t == "ByteLevel":
            return [], []  # only affects offsets
        if t == "Sequence":
            pre: list[int] = []
            suf: list[int] = []
            for p in spec["processors"]:
                a, b = self._parse_post_processor(p)
                pre += a
                suf += b
            return pre, suf
        if t == "TemplateProcessing":
            pre, suf, seen_seq = [], [], False
            for item in spec["single"]:
                if "Sequence" in item:
                    seen_seq = True
                elif "SpecialToken" in item:
                    tid = spec["special_tokens"][item["SpecialToken"]["id"]]["ids"]
                    (suf if seen_seq else pre).extend(tid)
            return pre, suf
        raise NotImplementedError(f"post-processor {t!r}")

    # ----------------------------------------------------------- properties
    @property
    def vocab_size(self) -> int:
        return max(self.id_to_token) + 1

    def token_to_id(self, token: str | None) -> int | None:
        return None if token is None else self.vocab.get(token)

    @property
    def eos_token_id(self) -> int | None:
        return self.token_to_id(self.eos_token)

    @property
    def bos_token_id(self) -> int | None:
        return self.token_to_id(self.bos_token)

    @property
    def pad_token_id(self) -> int | None:
        return self.token_to_id(self.pad_token)

    # ----------------------------------------------------------- encode
    def _bpe(self, word: str) -> list[int]:
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        if self.ignore_merges and word in self.vocab:
            ids = [self.vocab[word]]
        else:
            parts = list(word)
            ranks = self.merge_ranks
            while len(parts) > 1:
                best, best_rank = None, None
                for pair in zip(parts, parts[1:]):
                    r = ranks.get(pair)
                    if r is not None and (best_rank is None or r < best_rank):
                        best, best_rank = pair, r
                if best is None:
                    break
                merged, i = [], 0
                while i < len(parts):
                    if i + 1 < len(parts) and parts[i] == best[0] and parts[i + 1] == best[1]:
                        merged.append(parts[i] + parts[i + 1])
                        i += 2
                    else:
                        merged.append(parts[i])
                        i += 1
                parts = merged
            ids = []
            for p in parts:
                tid = self.vocab.get(p, self.vocab.get(self.unk_token) if self.unk_token else None)
                if tid is None:
                    raise KeyError(f"token {p!r} not in vocabulary and no unk_token")
                ids.append(tid)
        if len(self._cache) < 100_000:
            self._cache[word] = ids
        return ids

    def _encode_plain(self, text: str) -> list[int]:
        ids: list[int] = []
        for word in self.pre_tokenize(self.normalize(text)):
            mapped = "".join(self._b2u[b] for b in word.encode("utf-8"))
            ids.extend(self._bpe(mapped))
        return ids

    def encode(self, text: str, add_special_tokens: bool = True, parse_special: bool = True) -> list[int]:
        """Encode text. Added/special tokens written literally in ``text`` are
        recognized when ``parse_special`` (HF default). Pass ``False`` for
        untrusted text so it cannot inject control tokens."""
        ids: list[int] = list(self._prefix_ids) if add_special_tokens else []
        if parse_special and self._added_regex is not None:
            last = 0
            for m in self._added_regex.finditer(text):
                if m.start() > last:
                    ids.extend(self._encode_plain(text[last : m.start()]))
                ids.append(self.added[m.group()]["id"])
                last = m.end()
            if last < len(text):
                ids.extend(self._encode_plain(text[last:]))
        else:
            ids.extend(self._encode_plain(text))
        if add_special_tokens:
            ids.extend(self._suffix_ids)
        return ids

    # ----------------------------------------------------------- decode
    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out: list[str] = []
        buf = bytearray()
        for i in ids:
            if skip_special_tokens and i in self.special_ids:
                continue
            tok = self.id_to_token.get(i)
            if tok is None:
                continue
            if tok in self.added:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf = bytearray()
                out.append(tok)
            else:
                buf.extend(self._u2b[c] for c in tok)
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)

    # ----------------------------------------------------------- chat
    def apply_chat_template(
        self,
        messages: list[dict],
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        template: str | None = None,
        **kwargs: Any,
    ) -> str | list[int]:
        """Render messages with the checkpoint's own Jinja template when
        ``jinja2`` is installed, else with a built-in renderer for the model
        family (ChatML or Llama-3). See :func:`zengine.tokenizer.chat.render_chat`."""
        text = render_chat(self, messages, add_generation_prompt, template=template, **kwargs)
        return self.encode(text, add_special_tokens=False) if tokenize else text
