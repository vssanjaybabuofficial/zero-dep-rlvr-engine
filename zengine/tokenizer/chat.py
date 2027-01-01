"""Chat templates.

Hugging Face checkpoints ship a Jinja ``chat_template``. When the optional
``jinja2`` package is installed we render that template exactly, as
``transformers`` does. Without it, a built-in renderer covers the two
dominant families:

* **ChatML** (Qwen, Qwen2.5 and many fine-tunes): ``<|im_start|>role\\n...<|im_end|>``.
  Qwen2.5's default system prompt is reproduced when its template has one.
* **Llama-3** (3.0 to 3.3): header/eot tokens. The 3.1+ "Cutting Knowledge
  Date" system preamble is reproduced when the template contains it.

The built-in path handles plain text conversations (no tools or images);
anything else needs ``jinja2``.
"""

from __future__ import annotations

import json
import time
from typing import Any

_QWEN25_DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def _render_jinja(template: str, messages: list[dict], add_generation_prompt: bool, tok, **kwargs: Any) -> str:
    from jinja2.exceptions import TemplateError
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg: str):
        raise TemplateError(msg)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False, separators=None, sort_keys=False: json.dumps(
        x, indent=indent, ensure_ascii=ensure_ascii, separators=separators, sort_keys=sort_keys
    )
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
    return env.from_string(template).render(
        messages=messages,
        add_generation_prompt=add_generation_prompt,
        bos_token=tok.bos_token or "",
        eos_token=tok.eos_token or "",
        pad_token=tok.pad_token or "",
        **kwargs,
    )


def _chatml(messages: list[dict], add_generation_prompt: bool, default_system: str | None) -> str:
    parts = []
    if default_system and (not messages or messages[0]["role"] != "system"):
        parts.append(f"<|im_start|>system\n{default_system}<|im_end|>\n")
    for m in messages:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _llama3(messages: list[dict], add_generation_prompt: bool, bos: str, dated: bool, date_string: str | None) -> str:
    def block(role: str, content: str) -> str:
        return f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"

    out = [bos]
    msgs = list(messages)
    if dated:  # Llama 3.1+: always emit a system block with the date preamble
        system = msgs.pop(0)["content"].strip() if msgs and msgs[0]["role"] == "system" else ""
        date = date_string or time.strftime("%d %b %Y")
        out.append(block("system", f"Cutting Knowledge Date: December 2023\nToday Date: {date}\n\n{system}"))
    for m in msgs:
        out.append(block(m["role"], m["content"].strip()))
    if add_generation_prompt:
        out.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    return "".join(out)


def render_chat(tok, messages: list[dict], add_generation_prompt: bool = True, template: str | None = None,
                use_jinja: bool | None = None, **kwargs: Any) -> str:
    """Render ``messages`` for ``tok``. ``use_jinja=None`` means use jinja2 if
    it is importable and a template exists."""
    template = template or tok.chat_template
    if isinstance(template, list):  # some configs store named templates
        template = next((t["template"] for t in template if t.get("name") == "default"), template[0]["template"])
    if use_jinja is None:
        try:
            import jinja2  # noqa: F401

            use_jinja = template is not None
        except ImportError:
            use_jinja = False
    if use_jinja:
        if template is None:
            raise ValueError("tokenizer has no chat_template")
        return _render_jinja(template, messages, add_generation_prompt, tok, **kwargs)

    src = template or ""
    if "<|im_start|>" in tok.vocab:
        default = _QWEN25_DEFAULT_SYSTEM if _QWEN25_DEFAULT_SYSTEM in src else kwargs.get("default_system")
        return _chatml(messages, add_generation_prompt, default)
    if "<|start_header_id|>" in tok.vocab:
        dated = "Cutting Knowledge Date" in src
        return _llama3(messages, add_generation_prompt, tok.bos_token or "", dated, kwargs.get("date_string"))
    raise NotImplementedError("no built-in chat format for this tokenizer; install jinja2 to use its template")
