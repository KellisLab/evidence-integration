"""Tests for the token ids that scripts/engine_prompts.py hands the engine.

The module needs one symbol from vLLM, so when vLLM is not installed
`vllm.inputs.TokensPrompt` is stubbed as a function returning a dict, which
is what it returns at runtime.

The tests check three properties:
  * a text prompt is encoded without special tokens, so a template text
    that already starts with a BOS token (Llama's <|begin_of_text|>) gets
    one BOS, not two;
  * a text prompt is refused with an error when the tokenizer cannot read
    the template's control tokens back out of text (Mistral's tekken spells
    every marker out as characters), so only prompts carrying their render's
    token ids reach the engine;
  * a batch may mix forms: rendered text with ids, bare id lists, and
    explicit {"prompt_token_ids": ...} dicts.
"""

from __future__ import annotations

import sys
import types
from collections import UserDict
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

if "vllm" not in sys.modules:                       # stub before the import
    vllm = types.ModuleType("vllm")
    inputs = types.ModuleType("vllm.inputs")
    inputs.TokensPrompt = lambda prompt_token_ids: {
        "prompt_token_ids": list(prompt_token_ids)}
    vllm.inputs = inputs
    sys.modules["vllm"] = vllm
    sys.modules["vllm.inputs"] = inputs

import engine_prompts as ep                                    # noqa: E402


# --------------------------------------------------------------------------
# tokenizers: one that round-trips its template text, one that does not
# --------------------------------------------------------------------------
class RoundTripTok:
    """Llama-like: re-encoding the template text reproduces the template's
    ids exactly, control marker included."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        text = "<bos>" + "".join(m["content"] for m in msgs)
        # The template knows its own control token; only `encode` may not.
        return ([7] + [ord(c) for c in text.removeprefix("<bos>")] if tokenize
                else text)

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        ids = [7] if text.startswith("<bos>") else []
        return ids + [ord(c) for c in text.removeprefix("<bos>")]

    def __call__(self, text, add_special_tokens=False):
        return types.SimpleNamespace(
            input_ids=self.encode(text, add_special_tokens=add_special_tokens))


class SpelledOutTok(RoundTripTok):
    """Tekken-like: `encode` does not know the marker the template writes, so
    re-tokenizing the text spells `<bos>` out character by character."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class BatchEncodingTok(SpelledOutTok):
    """Returns what transformers 5.x returns from
    `apply_chat_template(tokenize=True)`: a BatchEncoding, which is a UserDict
    and not an instance of `dict`."""

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        out = super().apply_chat_template(msgs, tokenize=tokenize,
                                          add_generation_prompt=True, **kw)
        if not tokenize:
            return out
        return UserDict({"input_ids": out, "attention_mask": [1] * len(out)})


class FakeLLM:
    def __init__(self, tok):
        self._tok = tok
        self.seen = None
        self.other = "passed through"

    def get_tokenizer(self):
        return self._tok

    def generate(self, prompts, *args, **kwargs):
        self.seen = prompts
        return ["out"] * (len(prompts) if isinstance(prompts, list) else 1)


class Rendered(str):
    """The renderers' return type, in miniature."""

    def __new__(cls, text, token_ids=None):
        obj = super().__new__(cls, text)
        obj.token_ids = token_ids and tuple(token_ids)
        return obj


MSGS = [{"role": "user", "content": "hi"}]


# --------------------------------------------------------------------------
def test_text_roundtrip_probe_separates_the_two_tokenizers():
    assert ep.text_roundtrips(RoundTripTok()) is True
    assert ep.text_roundtrips(SpelledOutTok()) is False


def test_probe_reads_a_batchencoding_result():
    """The probe reads ids from a BatchEncoding, detects the spelled-out
    markers and refuses a text prompt."""
    assert ep.text_roundtrips(BatchEncodingTok()) is False
    llm = FakeLLM(BatchEncodingTok())
    with pytest.raises(RuntimeError, match="control tokens"):
        ep.wrap_llm(llm).generate(["<bos>ab"])


def test_probe_defaults_to_the_incumbent_path_when_it_cannot_decide():
    """A tokenizer that cannot be probed (no chat template) is treated as
    round-tripping, so text prompts are encoded rather than refused."""

    class NoTemplate:
        def apply_chat_template(self, *a, **kw):
            raise ValueError("no chat template")

    assert ep.text_roundtrips(NoTemplate()) is True


def test_text_prompt_is_encoded_without_specials():
    llm = FakeLLM(RoundTripTok())
    ep.wrap_llm(llm).generate(["<bos>ab"])
    assert llm.seen == [{"prompt_token_ids": [7, ord("a"), ord("b")]}]


def test_render_token_ids_are_submitted_verbatim():
    llm = FakeLLM(SpelledOutTok())
    ep.wrap_llm(llm).generate([Rendered("<bos>ab", [1, 2, 3])])
    assert llm.seen == [{"prompt_token_ids": [1, 2, 3]}]


def test_text_prompt_is_refused_when_the_tokenizer_spells_markers_out():
    """A bare text prompt raises before reaching the engine when the tokenizer
    spells control markers out."""
    llm = FakeLLM(SpelledOutTok())
    with pytest.raises(RuntimeError, match="control tokens"):
        ep.wrap_llm(llm).generate(["<bos>ab"])
    assert llm.seen is None


def test_mixed_batch_of_every_accepted_form():
    llm = FakeLLM(SpelledOutTok())
    ep.wrap_llm(llm).generate([Rendered("x", [5, 6]), [8, 9],
                               {"prompt_token_ids": [1]}])
    assert llm.seen == [{"prompt_token_ids": [5, 6]},
                        {"prompt_token_ids": [8, 9]},
                        {"prompt_token_ids": [1]}]


def test_every_element_is_converted_not_just_the_first():
    """Each element of a batch is converted, including text after an id list."""
    llm = FakeLLM(RoundTripTok())
    ep.wrap_llm(llm).generate([[5, 6], "ab"])
    assert llm.seen == [{"prompt_token_ids": [5, 6]},
                        {"prompt_token_ids": [ord("a"), ord("b")]}]


def test_non_generate_attributes_reach_the_engine():
    llm = FakeLLM(RoundTripTok())
    assert ep.wrap_llm(llm).other == "passed through"
