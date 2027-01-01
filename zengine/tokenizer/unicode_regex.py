"""Translate Hugging Face (Rust ``regex`` / Oniguruma) pre-tokenizer patterns
into Python ``re`` patterns.

Python's ``re`` has no ``\\p{..}`` Unicode classes, and its ``\\s`` is wider
than Rust's (it also matches ``\\x1c``-``\\x1f``). We expand ``\\p{X}``,
``\\P{X}``, ``\\s`` and ``\\S`` into explicit code-point ranges built from
``unicodedata`` so the translated pattern splits text exactly as the Rust
tokenizer does.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from functools import lru_cache

# Unicode White_Space property (what Rust's Unicode-aware \s matches).
_WHITE_SPACE = [
    (0x09, 0x0D), (0x20, 0x20), (0x85, 0x85), (0xA0, 0xA0), (0x1680, 0x1680), (0x2000, 0x200A),
    (0x2028, 0x2029), (0x202F, 0x202F), (0x205F, 0x205F), (0x3000, 0x3000),
]


def _ranges_to_class_body(ranges: list[tuple[int, int]]) -> str:
    def esc(cp: int) -> str:
        return f"\\U{cp:08x}"  # always unambiguous inside a character class

    return "".join(esc(a) if a == b else f"{esc(a)}-{esc(b)}" for a, b in ranges)


@lru_cache(maxsize=None)
def category_ranges(cat: str) -> str:
    """Character-class body for a general category (``L``, ``Lu``, ``N``, ...)."""
    ranges: list[tuple[int, int]] = []
    start = prev = None
    for cp in range(sys.maxunicode + 1):
        if unicodedata.category(chr(cp)).startswith(cat):
            if start is None:
                start = cp
            elif cp != prev + 1:
                ranges.append((start, prev))
                start = cp
            prev = cp
    if start is not None:
        ranges.append((start, prev))
    return _ranges_to_class_body(ranges)


_WS_BODY = _ranges_to_class_body(_WHITE_SPACE)
_CAT_ALIASES = {"Letter": "L", "Number": "N", "Mark": "M", "Punctuation": "P", "Symbol": "S", "Separator": "Z"}


def translate(pattern: str) -> str:
    """Rewrite a Rust-regex pattern into an equivalent Python ``re`` pattern."""
    out: list[str] = []
    i, in_class = 0, False
    n = len(pattern)
    while i < n:
        c = pattern[i]
        if c == "\\" and i + 1 < n:
            nxt = pattern[i + 1]
            if nxt in "pP":
                m = re.match(r"\{(\^?)([A-Za-z_]+)\}", pattern[i + 2 :])
                if m:
                    neg, name = (nxt == "P") != bool(m.group(1)), m.group(2)
                    body = category_ranges(_CAT_ALIASES.get(name, name))
                    i += 2 + m.end()
                else:  # \pL shorthand
                    neg, body = nxt == "P", category_ranges(pattern[i + 2])
                    i += 3
                if in_class:
                    if neg:
                        raise NotImplementedError("negated \\P{..} inside a character class")
                    out.append(body)
                else:
                    out.append(f"[{'^' if neg else ''}{body}]")
                continue
            if nxt in "sS":
                neg = nxt == "S"
                if in_class:
                    if neg:
                        raise NotImplementedError("\\S inside a character class")
                    out.append(_WS_BODY)
                else:
                    out.append(f"[{'^' if neg else ''}{_WS_BODY}]")
                i += 2
                continue
            out.append(pattern[i : i + 2])
            i += 2
            continue
        if c == "[" and not in_class:
            in_class = True
            out.append(c)
            # a leading ']' or '^]' is literal
            if pattern[i + 1 : i + 2] == "^":
                out.append("^")
                i += 1
            i += 1
            continue
        if c == "]" and in_class:
            in_class = False
        out.append(c)
        i += 1
    return "".join(out)


@lru_cache(maxsize=64)
def compile_hf_regex(pattern: str) -> re.Pattern:
    return re.compile(translate(pattern))
