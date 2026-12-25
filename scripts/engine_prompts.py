"""Hand the vLLM engine token ids instead of text prompts it would re-tokenize.

`wrap_llm` wraps a vLLM `LLM` so that every prompt passed to `generate` is
submitted as explicit token ids. Two tokenizer behaviors make this necessary.

1. vLLM tokenizes text prompts with add_special_tokens=True. A chat-template
   text that already starts with a BOS token (Llama's <|begin_of_text|>) would
   then carry two BOS tokens, while the scoring paths submit ids encoded with
   add_special_tokens=False. Encoding text prompts here with
   add_special_tokens=False gives exactly the template's own tokens, so
   generation and scoring see the same prompt. Qwen (no BOS token) and Gemma
   (the template's <bos> parses as the single BOS) are unaffected.

2. Mistral's tekken tokenizer does not parse control tokens out of plain text,
   so [SYSTEM_PROMPT], [INST] and </s> in a rendered text would be encoded as
   ordinary characters. No add_special_tokens setting changes that. The ids
   have to come from apply_chat_template(tokenize=True) at render time. The
   domain renderers attach those ids to the rendered text as `.token_ids` (the
   text remains the stored record), and this module submits them.

`text_roundtrips(tok)` tells the two cases apart by measurement: it renders a
probe conversation both ways and checks whether re-tokenizing the text
reproduces the template's ids. When it does not, a bare text prompt raises an
error instead of being encoded with spelled-out markers.

Accepted prompt forms: rendered text carrying `.token_ids`, plain `str`, a
bare `list[int]`, and anything else (TokensPrompt, dicts with
prompt_token_ids), which passes through unchanged. Batches may mix them.
"""

from collections.abc import Mapping

from vllm.inputs import TokensPrompt

_PROBE = [{"role": "user", "content": "ping"}]


def _as_ids(out):
    """Return the ids in an apply_chat_template(tokenize=True) result, or None.

    transformers 5.x returns a BatchEncoding, a UserDict rather than a dict,
    so the check is against Mapping."""
    if isinstance(out, Mapping):
        out = out["input_ids"]
    if isinstance(out, (list, tuple)) and out and all(
            isinstance(i, int) for i in out):
        return [int(i) for i in out]
    return None


def text_roundtrips(tok) -> bool:
    """True when re-encoding a rendered chat text reproduces the template's ids.

    False for Mistral's tekken tokenizer. A tokenizer that cannot be probed (no
    chat template, a test double) is treated as True. Prompts that carry
    `.token_ids` are submitted as ids regardless of this answer.
    """
    try:
        text = tok.apply_chat_template(_PROBE, tokenize=False,
                                       add_generation_prompt=True)
        ids = _as_ids(tok.apply_chat_template(_PROBE, tokenize=True,
                                              add_generation_prompt=True))
        if ids is None:
            return True
        return list(tok.encode(text, add_special_tokens=False)) == ids
    except Exception:
        return True


def _payload(tok, p, text_ok: bool):
    ids = getattr(p, "token_ids", None)
    if ids:
        return TokensPrompt(prompt_token_ids=list(ids))
    if isinstance(p, str):
        if not text_ok:
            raise RuntimeError(
                "this tokenizer does not parse its own control tokens back out "
                "of text (mistral/tekken), so a TEXT prompt would reach the "
                "engine with [INST]-style markers spelled out as characters. "
                "Render it through the domain renderer, which attaches the "
                "template's token ids to the text it returns.")
        return TokensPrompt(prompt_token_ids=tok(
            p, add_special_tokens=False).input_ids)
    if isinstance(p, (list, tuple)) and p and all(isinstance(i, int) for i in p):
        return TokensPrompt(prompt_token_ids=list(p))
    return p


def wrap_llm(llm):
    """Wrap a vLLM LLM so that `generate` submits every prompt as token ids."""
    tok = llm.get_tokenizer()
    text_ok = text_roundtrips(tok)
    print("[engine] chat-template text "
          + ("round-trips: prompts encoded with add_special_tokens=False"
             if text_ok else
             "does not round-trip: token ids required, text prompts rejected"),
          flush=True)

    class _EnginePrompts:
        def generate(self, prompts, *args, **kwargs):
            if isinstance(prompts, (list, tuple)):
                prompts = [_payload(tok, p, text_ok) for p in prompts]
            return llm.generate(prompts, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(llm, name)

    return _EnginePrompts()
