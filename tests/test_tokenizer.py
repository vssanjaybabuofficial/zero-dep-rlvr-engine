import json
import os
import random

import pytest

from zengine.tokenizer import BPETokenizer, ByteTokenizer, CharTokenizer
from zengine.tokenizer.bpe import bytes_to_unicode
from zengine.tokenizer.chat import render_chat
from zengine.tokenizer.unicode_regex import compile_hf_regex

LLAMA3_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*"
                r"|\s*[\r\n]+|\s+(?!\S)|\s+")


def _fuzz_texts(n=300, seed=0):
    rng = random.Random(seed)
    alphabet = [chr(c) for c in list(range(32, 127)) * 3 + [9, 10, 13, 0xA0, 0x1C, 0x85, 0x2028, 0x3000]
                + list(range(0x400, 0x430)) + list(range(0x4E00, 0x4E20)) + list(range(0x1F600, 0x1F608))
                + [0x301, 0x200D, 0x660, 0x663]]
    fixed = ["Hello world! I'LL go, you'RE late. 1234567", "def f(x):\r\n\treturn x  \n\n", "", " ", "naïve café 中文 🤖",
             "<|im_start|>user\nhi<|im_end|>"]
    return fixed + ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 60))) for _ in range(n)]


def _tiny_tokenizer_json(added=(), post=None):
    b2u = bytes_to_unicode()
    vocab = {c: i for i, c in enumerate(b2u.values())}
    for tok in ("he", "hel", "lo"):
        vocab[tok] = len(vocab)
    added_tokens = []
    for content in added:
        added_tokens.append({"id": len(vocab), "content": content, "special": True})
        vocab[content] = len(vocab)
    return {
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
        "post_processor": post,
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": vocab, "merges": ["h e", ["he", "l"], "l o"]},
    }


# ------------------------------------------------------------ pure, offline
def test_regex_translation_uses_rust_whitespace_semantics():
    r = compile_hf_regex(r"\s+")
    assert r.fullmatch(" \t\n\u00a0\u3000")
    assert not r.search("\x1c")  # Python's \s matches this; Rust's does not
    letters = compile_hf_regex(r"\p{L}+")
    assert letters.fullmatch("abcÉßжф中文") and not letters.search("123 !")
    assert compile_hf_regex(r"[^\s\p{L}\p{N}]+").fullmatch("!?@#")


def test_bpe_merges_by_rank_and_roundtrips():
    tok = BPETokenizer(_tiny_tokenizer_json())
    ids = tok.encode("hello")
    assert [tok.id_to_token[i] for i in ids] == ["hel", "lo"]
    for t in ["hello world", "naïve 🤖 中文\r\n", ""]:
        assert tok.decode(tok.encode(t)) == t


def test_special_tokens_bos_and_injection_guard():
    post = {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<s>"}}, {"Sequence": {"id": "A"}}],
            "special_tokens": {"<s>": {"id": "<s>", "ids": [300], "tokens": ["<s>"]}}}
    tj = _tiny_tokenizer_json(added=["<|eos|>"], post=post)
    tj["model"]["vocab"]["<s>"] = 300
    tj["added_tokens"].append({"id": 300, "content": "<s>", "special": True})
    tok = BPETokenizer(tj, {"eos_token": "<|eos|>", "bos_token": "<s>"})
    eos = tok.eos_token_id
    assert tok.bos_token_id == 300
    ids = tok.encode("hi<|eos|>")
    assert ids[0] == 300 and ids[-1] == eos
    assert eos not in tok.encode("hi<|eos|>", parse_special=False)
    assert tok.decode(ids, skip_special_tokens=True) == "hi"
    assert tok.decode(ids) == "<s>hi<|eos|>"


def test_builtin_chatml_and_llama3_rendering():
    tj = _tiny_tokenizer_json(added=["<|im_start|>", "<|im_end|>"])
    tok = BPETokenizer(tj, {"chat_template": "... You are Qwen, created by Alibaba Cloud. You are a helpful assistant. ..."})
    msgs = [{"role": "user", "content": "2+2?"}]
    assert render_chat(tok, msgs, use_jinja=False) == (
        "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n")
    ids = tok.apply_chat_template(msgs, tokenize=True, use_jinja=False)
    assert ids[0] == tok.vocab["<|im_start|>"]

    tj = _tiny_tokenizer_json(added=["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"])
    tok = BPETokenizer(tj, {"bos_token": "<|begin_of_text|>", "chat_template": "Cutting Knowledge Date"})
    out = render_chat(tok, [{"role": "system", "content": "S"}, {"role": "user", "content": " hi "}],
                      use_jinja=False, date_string="26 Jul 2024")
    assert out == ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\n"
                   "Today Date: 26 Jul 2024\n\nS<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|>"
                   "<|start_header_id|>assistant<|end_header_id|>\n\n")


def test_simple_tokenizers():
    b = ByteTokenizer()
    assert b.decode(b.encode("héllo 🤖")) == "héllo 🤖"
    c = CharTokenizer("ab")
    assert c.encode("ba") == [3, 2] and c.decode([3, 2, 0]) == "ba"


def test_unsupported_models_fail_loudly():
    tj = _tiny_tokenizer_json()
    tj["model"]["type"] = "Unigram"
    with pytest.raises(NotImplementedError):
        BPETokenizer(tj)


# ------------------------------------------------ parity with HF tokenizers
def _train_reference(tmp_path, regex):
    tk = pytest.importorskip("tokenizers")
    from tokenizers import Regex, models, normalizers, pre_tokenizers, processors, trainers

    t = tk.Tokenizer(models.BPE())
    t.normalizer = normalizers.NFC()
    t.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(regex), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    t.decoder = tk.decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=600, special_tokens=["<|bos|>", "<|eos|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    t.train_from_iterator(_fuzz_texts(500, seed=1) * 3, trainer)
    bos = t.token_to_id("<|bos|>")
    t.post_processor = processors.TemplateProcessing(single="<|bos|> $A", special_tokens=[("<|bos|>", bos)])
    path = tmp_path / "tokenizer.json"
    t.save(str(path))
    return t, path


@pytest.mark.parametrize("regex", [LLAMA3_SPLIT, LLAMA3_SPLIT.replace(r"\p{N}{1,3}", r"\p{N}")], ids=["llama3", "qwen2"])
def test_matches_hf_tokenizers_on_fuzz(tmp_path, regex):
    ref, path = _train_reference(tmp_path, regex)
    ours = BPETokenizer.from_file(path)
    for text in _fuzz_texts(300, seed=2):
        expected = ref.encode(text).ids
        assert ours.encode(text) == expected, repr(text)
        assert ours.decode(expected) == ref.decode(expected, skip_special_tokens=False)


# ------------------------------------------- real checkpoints (opt-in network)
@pytest.mark.network
@pytest.mark.skipif(os.environ.get("ZENGINE_NETWORK_TESTS") != "1", reason="set ZENGINE_NETWORK_TESTS=1")
@pytest.mark.parametrize("repo", ["Qwen/Qwen2.5-0.5B-Instruct", "unsloth/Llama-3.2-1B-Instruct",
                                  "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "openai-community/gpt2"])
def test_real_tokenizers_match_transformers(tmp_path, repo):
    hub = pytest.importorskip("huggingface_hub")
    transformers = pytest.importorskip("transformers")
    for f in ("tokenizer.json", "tokenizer_config.json"):
        hub.hf_hub_download(repo, f, local_dir=tmp_path)
    hf = transformers.AutoTokenizer.from_pretrained(tmp_path)
    ours = BPETokenizer.from_file(tmp_path)
    for text in _fuzz_texts(200, seed=3):
        assert ours.encode(text) == hf.encode(text), repr(text)
    assert ours.eos_token_id == hf.eos_token_id
    if hf.chat_template:
        msgs = [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "What is 2+2?"}]
        ref = hf.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, date_string="26 Jul 2024")
        assert ours.apply_chat_template(msgs, date_string="26 Jul 2024") == ref
