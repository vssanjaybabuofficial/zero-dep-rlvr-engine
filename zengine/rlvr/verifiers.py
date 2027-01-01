"""Programmatic reward functions ("verifiers") for RLVR.

A verifier is any callable ``(completion: str, example: dict) -> float``.
Rewards are deterministic functions of the text and the example's reference
data, which is what makes them *verifiable*: no learned reward model.
"""

from __future__ import annotations

import os
import re
import secrets
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from typing import Iterable, Protocol


class Verifier(Protocol):
    def __call__(self, completion: str, example: dict) -> float: ...


# ======================================================================== math
def extract_boxed(text: str) -> str | None:
    """Contents of the last ``\\boxed{...}`` / ``\\fbox{...}``, braces balanced."""
    idx = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if idx < 0:
        return None
    i = text.index("{", idx) + 1
    depth, start = 1, i
    while i < len(text):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[start:i]
        i += 1
    return None


_NUM = r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?|-?\.\d+"


def extract_answer(text: str) -> str | None:
    """Final answer from a completion: ``\\boxed{}``, ``<answer>`` tags, ``#### x`` /
    ``answer: x``, then the last number in the text."""
    boxed = extract_boxed(text)
    if boxed is not None:
        return boxed
    tags = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if tags:
        return tags[-1].strip()
    m = re.findall(r"(?:####|\b[Aa]nswer\s*(?:is\s*)?[:=]|\b[Aa]nswer\s+is)\s*([^\n]+)", text)
    if m:
        return m[-1].strip()
    nums = re.findall(_NUM, text)
    return nums[-1] if nums else None


def _replace_frac(s: str) -> str:
    # \frac{a}{b} -> (a)/(b), repeatedly for nesting; also \frac12 -> 1/2
    pat = re.compile(r"\\frac\{([^{}]*)\}\{([^{}]*)\}")
    while True:
        new = pat.sub(r"(\1)/(\2)", s)
        if new == s:
            break
        s = new
    return re.sub(r"\\frac(\d)(\d)", r"\1/\2", s)


def normalize_math(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", s)
    for tok in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\ ", "$", "^\\circ", "^{\\circ}", "\\%", "%"):
        s = s.replace(tok, "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = _replace_frac(s)
    s = re.sub(r"(\d),(\d{3})", r"\1\2", s)  # 1,000 -> 1000
    s = s.replace(" ", "").rstrip(".").lower()
    if s.startswith(("x=", "y=", "n=", "k=")):
        s = s[2:]
    return s


def _to_number(s: str) -> Fraction | None:
    s = s.strip("()")
    m = re.fullmatch(r"\(?(-?[\d.]+)\)?/\(?(-?[\d.]+)\)?", s)
    try:
        if m:
            return Fraction(m.group(1)) / Fraction(m.group(2))
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def math_equal(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    p, g = normalize_math(pred), normalize_math(gold)
    if p == g:
        return True
    pn, gn = _to_number(p), _to_number(g)
    if pn is not None and gn is not None:
        return abs(pn - gn) <= Fraction(1, 10**6) * max(1, abs(gn))
    return False


class MathVerifier:
    """1.0 if the completion's final answer equals ``example[answer_key]``."""

    def __init__(self, answer_key: str = "answer", require_boxed: bool = False):
        self.answer_key = answer_key
        self.require_boxed = require_boxed

    def __call__(self, completion: str, example: dict) -> float:
        pred = extract_boxed(completion) if self.require_boxed else extract_answer(completion)
        return float(math_equal(pred, str(example[self.answer_key])))


# =============================================================== exact / format
class ExactMatchVerifier:
    def __init__(self, answer_key: str = "answer", strip: bool = True, prefix: bool = False):
        self.answer_key, self.strip, self.prefix = answer_key, strip, prefix

    def __call__(self, completion: str, example: dict) -> float:
        c, a = completion, str(example[self.answer_key])
        if self.strip:
            c, a = c.strip(), a.strip()
        return float(c.startswith(a) if self.prefix else c == a)


class FormatVerifier:
    """Reward for matching a regex, e.g. ``<think>.*</think>\\s*<answer>.*</answer>``."""

    def __init__(self, pattern: str, reward: float = 1.0, flags: int = re.DOTALL):
        self.pattern = re.compile(pattern, flags)
        self.reward = reward

    def __call__(self, completion: str, example: dict) -> float:
        return self.reward if self.pattern.search(completion) else 0.0


class CompositeVerifier:
    """Weighted sum of verifiers, e.g. correctness plus a small format bonus."""

    def __init__(self, parts: Iterable[tuple[Verifier, float]]):
        self.parts = list(parts)

    def __call__(self, completion: str, example: dict) -> float:
        return sum(w * v(completion, example) for v, w in self.parts)


# ======================================================================== code
_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)

# The harness reads a per-run nonce from stdin *before* the generated code
# runs, then executes that code with exec(). A completion that prints a fake
# result line or exits early (os._exit) therefore cannot forge a score.
_HARNESS = """
def _zengine_run(_sys=__import__("sys")):
    nonce = _sys.stdin.readline().strip()  # local: not reachable as a global
    g = {{"__name__": "__main__"}}
    try:
        exec(compile({code!r}, "solution.py", "exec"), g)
    except BaseException:
        pass
    passed = 0
    for t in {tests!r}:
        try:
            exec(t, g)
            passed += 1
        except BaseException:
            pass
    _sys.stdout.write("\\n%s %d\\n" % (nonce, passed))
_zengine_run()
del _zengine_run
"""


def extract_code(text: str) -> str:
    blocks = _CODE_BLOCK.findall(text)
    return blocks[-1] if blocks else text


_PRELUDE = """
try:
    import resource as _r
    _r.setrlimit(_r.RLIMIT_CPU, ({cpu}, {cpu}))
    _r.setrlimit(_r.RLIMIT_AS, ({mem}, {mem}))
except Exception:  # RLIMIT_AS is unsupported on macOS; the wall-clock timeout still applies
    pass
"""


class CodeVerifier:
    """Runs the completion's code against ``example[tests_key]`` (a list of
    assert statements) in a subprocess; reward = fraction of tests passed
    (or 1/0 with ``all_or_nothing``).

    This isolates crashes, hangs and memory blow-ups, but it is **not a
    security sandbox**: run untrusted generations inside a container or VM.
    """

    def __init__(
        self,
        tests_key: str = "tests",
        timeout: float = 10.0,
        memory_mb: int = 1024,
        all_or_nothing: bool = False,
        python: str = sys.executable,
    ):
        self.tests_key = tests_key
        self.timeout = timeout
        self.memory_mb = memory_mb
        self.all_or_nothing = all_or_nothing
        self.python = python

    def __call__(self, completion: str, example: dict) -> float:
        tests = example[self.tests_key]
        tests = [tests] if isinstance(tests, str) else list(tests)
        # Limits are applied by the child itself: preexec_fn is unsafe with
        # the threads verify_batch uses.
        prelude = _PRELUDE.format(cpu=int(self.timeout) + 1, mem=self.memory_mb * 1024 * 1024)
        program = prelude + _HARNESS.format(code=extract_code(completion), tests=tests)
        nonce = secrets.token_hex(16)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "solution.py")
            with open(path, "w") as f:
                f.write(program)
            try:
                proc = subprocess.run(
                    [self.python, "-I", path],
                    cwd=tmp,
                    input=nonce + "\n",
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    env={"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"},
                    start_new_session=True,
                )
            except subprocess.TimeoutExpired:
                return 0.0
        m = re.findall(rf"^{nonce} (\d+)$", proc.stdout, re.MULTILINE)
        passed = int(m[-1]) if m else 0
        frac = passed / max(len(tests), 1)
        return float(frac == 1.0) if self.all_or_nothing else frac


# ===================================================================== batching
def verify_batch(verifier: Verifier, completions: list[str], examples: list[dict], max_workers: int = 8) -> list[float]:
    """Score completions concurrently (threads suffice: code runs out of process)."""
    if max_workers <= 1:
        return [verifier(c, e) for c, e in zip(completions, examples)]
    with ThreadPoolExecutor(max_workers) as pool:
        return list(pool.map(verifier, completions, examples))
