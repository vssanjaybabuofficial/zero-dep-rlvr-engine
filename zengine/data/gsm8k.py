"""GSM8K (Cobbe et al., 2021) grade-school math, loaded without extra packages.

Each example becomes ``{"prompt": question, "answer": "72", "solution": ...}``
so it plugs straight into :class:`~zengine.rlvr.MathVerifier` and the
trainer's ``prompt_key``.
"""

from __future__ import annotations

import json
import os
import random
import urllib.request
from pathlib import Path

_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{split}.jsonl"
SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def parse_example(record: dict) -> dict:
    solution, _, final = record["answer"].rpartition("####")
    return {
        "prompt": record["question"].strip(),
        "answer": final.strip().replace(",", ""),
        "solution": solution.strip(),
    }


def load_gsm8k(
    split: str = "train",
    cache_dir: str | Path | None = None,
    limit: int | None = None,
    shuffle_seed: int | None = None,
) -> list[dict]:
    """Load the ``train`` (7,473) or ``test`` (1,319) split, cached locally."""
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    cache = Path(cache_dir or os.environ.get("ZENGINE_DATA", Path.home() / ".cache" / "zengine")) / "gsm8k"
    path = cache / f"{split}.jsonl"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(_URL.format(split=split), headers={"User-Agent": "zengine/0.1"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)
    examples = [parse_example(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(examples)
    return examples[:limit] if limit else examples
