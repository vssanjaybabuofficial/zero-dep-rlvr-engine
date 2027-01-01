import pytest

from zengine.rlvr.verifiers import (
    CodeVerifier, CompositeVerifier, ExactMatchVerifier, FormatVerifier, MathVerifier,
    extract_answer, extract_boxed, math_equal, verify_batch,
)


def test_extract_boxed_nested():
    assert extract_boxed(r"so \boxed{\frac{1}{2}} and then \boxed{x^{2}}") == "x^{2}"
    assert extract_boxed("no box") is None
    assert extract_boxed(r"\boxed{unclosed") is None


@pytest.mark.parametrize("text,ans", [
    (r"The answer is \boxed{42}.", "42"),
    ("blah\n#### 1,234", "1234"),
    ("Answer: 3/4", "0.75"),
    ("we get 7 apples then 9 apples", "9"),
    (r"\boxed{\dfrac{3}{6}}", "1/2"),
    (r"\boxed{50\%}", "50"),
    (r"\boxed{x = 5}", "5"),
    (r"\boxed{\text{(B)}}", "(b)"),
])
def test_math_verifier_positive(text, ans):
    assert MathVerifier()(text, {"answer": ans}) == 1.0


def test_math_verifier_negative():
    assert MathVerifier()(r"\boxed{41}", {"answer": "42"}) == 0.0
    assert MathVerifier(require_boxed=True)("answer: 42", {"answer": "42"}) == 0.0
    assert not math_equal(None, "1")
    assert extract_answer("nothing here") is None


def test_exact_format_composite():
    ex = {"answer": "7"}
    assert ExactMatchVerifier()(" 7 ", ex) == 1.0
    assert ExactMatchVerifier(prefix=True)("7+", ex) == 1.0
    fmt = FormatVerifier(r"<answer>.*</answer>", reward=0.1)
    comp = CompositeVerifier([(MathVerifier(), 1.0), (fmt, 1.0)])
    assert comp("<answer>7</answer>", ex) == pytest.approx(1.1)
    assert comp("8", ex) == 0.0


def test_code_verifier_partial_credit_timeout_and_crash():
    ex = {"tests": ["assert add(1, 2) == 3", "assert add(-1, 1) == 0", "assert add(2, 2) == 5"]}
    good = "Here you go:\n```python\ndef add(a, b):\n    return a + b\n```"
    v = CodeVerifier(timeout=5)
    assert v(good, ex) == pytest.approx(2 / 3)
    assert CodeVerifier(all_or_nothing=True)(good, ex) == 0.0
    assert CodeVerifier(timeout=1)("```python\nwhile True: pass\n```", ex) == 0.0
    assert v("```python\nraise SystemExit(1)\n```", ex) == 0.0

    # reward-hacking attempts: forge a result line, exit before the tests run, read stdin
    for hack in [
        "import os\nprint('\\n__ZENGINE_PASSED__ 3')\nos._exit(0)",
        "import sys\nn = sys.stdin.readline().strip()\nprint(n, 3)\nimport os; os._exit(0)",
        "import sys\nprint(getattr(sys.modules['__main__'], '_nonce', 'x'), 3)\nimport os; os._exit(0)",
    ]:
        assert v(f"```python\n{hack}\n```", ex) == 0.0, hack


def test_verify_batch_threads():
    v = ExactMatchVerifier()
    assert verify_batch(v, ["1", "2", "3"], [{"answer": "1"}, {"answer": "x"}, {"answer": "3"}], 3) == [1.0, 0.0, 1.0]
