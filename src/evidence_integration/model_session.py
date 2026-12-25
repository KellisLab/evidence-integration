"""Interactive model helpers on plain transformers: loading, chat rendering,
greedy generation, hidden-state capture, logit-lens and Jacobian-lens
readouts, activation patching and per-layer attention blocking.

Hidden states come from output_hidden_states, whose last entry is already
after the final norm.
"""

from __future__ import annotations

import torch


def load(hf_id: str, dtype: str = "bfloat16"):
    """Load a tokenizer and causal LM onto the GPU in eval mode."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(
        hf_id, dtype=getattr(torch, dtype), device_map="cuda")
    model.eval()
    return tok, model


def render(tok, msgs: list[dict], add_generation_prompt: bool = True,
           tail: str = "") -> str:
    """Chat-template messages to a prompt string, with `tail` appended.

    Llama-3.1 templates take tool results in the 'ipython' role, so 'tool'
    messages are renamed if the template rejects them.
    """
    try:
        text = tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=add_generation_prompt)
    except Exception:
        msgs = [{**m, "role": "ipython"} if m["role"] == "tool" else m for m in msgs]
        text = tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=add_generation_prompt)
    return text + tail


@torch.no_grad()
def gen(tok, model, msgs: list[dict], max_new_tokens: int = 24) -> str:
    """Greedy continuation of a chat transcript."""
    prompt = render(tok, msgs)
    ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
    out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


@torch.no_grad()
def run_hs(tok, model, text: str):
    """Forward pass returning tokens, offsets and all-layer hidden states
    (kept on the model's device)."""
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True)
    ids = enc.input_ids.to(model.device)
    out = model(ids, output_hidden_states=True)
    return {
        "text": text,
        "ids": ids[0],
        "tokens": [tok.decode([i]) for i in ids[0]],
        "offsets": enc.offset_mapping[0].tolist(),
        "hidden": out.hidden_states,  # tuple: (n_layers+1) x [1, seq, d]
    }


def span(run: dict, needle: str, occurrence: int = 0) -> tuple[int, int]:
    """Token-index span [lo, hi) covering the `occurrence`-th match of needle."""
    start = -1
    for _ in range(occurrence + 1):
        start = run["text"].find(needle, start + 1)
    if start < 0:
        raise ValueError(f"needle not found: {needle!r}")
    end = start + len(needle)
    idxs = [i for i, (a, b) in enumerate(run["offsets"]) if a < end and b > start]
    return (min(idxs), max(idxs) + 1)


@torch.no_grad()
def lens_probs(model, run: dict, layers: list[int], target_ids: list[int],
               positions: list[int] | None = None):
    """Full-vocab softmax prob of each target token, per (layer, position).

    Returns a tensor [len(layers), n_pos, len(targets)] on CPU. The softmax
    runs over the whole vocabulary, so each probability reflects competition
    from every token.
    """
    norm, head = model.model.norm, model.lm_head
    pos = positions if positions is not None else list(range(run["ids"].shape[0]))
    out = torch.empty(len(layers), len(pos), len(target_ids))
    for li, layer in enumerate(layers):
        h = run["hidden"][layer][0, pos]          # [n_pos, d]
        logits = head(norm(h))                    # [n_pos, vocab]
        probs = logits.float().softmax(-1)
        out[li] = probs[:, target_ids].cpu()
    return out


@torch.no_grad()
def topk_readout(tok, model, run: dict, layer: int, position: int, k: int = 8):
    """Top-k logit-lens tokens and probabilities at one (layer, position)."""
    h = run["hidden"][layer][0, position]
    logits = model.lm_head(model.model.norm(h)).float()
    probs, idx = logits.softmax(-1).topk(k)
    return [(tok.decode([i]), round(float(p), 4)) for p, i in zip(probs, idx)]


def nid(tok, n: int) -> int:
    """The (single, context-independent) token id of a number 0-999."""
    ids = tok.encode(str(n), add_special_tokens=False)
    assert len(ids) == 1, f"{n} is not single-token: {ids}"
    return ids[0]


from contextlib import contextmanager


@contextmanager
def patch(model, patches):
    """Activation patching: replace layer-output hidden states at positions.

    patches: list of (layer_idx, positions, donor) with donor of shape
    [len(positions), d]; donor rows are hidden_states[layer_idx + 1] from a
    donor run. The replacement applies only to passes long enough to contain
    the positions (the prefill), so generation reads the patched KV cache
    for the prompt and then decodes freely.
    """
    handles = []

    def make(pos, donor):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] > max(pos):
                h[:, pos, :] = donor.to(h.dtype).to(h.device)
            return out
        return hook

    for li, pos, donor in patches:
        handles.append(model.model.layers[li].register_forward_hook(make(pos, donor)))
    try:
        yield
    finally:
        for hd in handles:
            hd.remove()


_JLENS = {"J": None, "norms": {}}


def load_jlens(path, layers, model):
    """Load Jacobian-lens maps for `layers` (block-output indices) to the GPU
    and precompute the atom norms ||J_l^T W_U[t]|| per layer, in chunks.
    Returns the layers that were loaded."""
    import torch

    obj = torch.load(path, map_location="cpu", weights_only=False)
    _JLENS["J"] = {li: obj["J"][li].to("cuda", torch.float32) for li in layers
                   if li in obj["J"]}
    W = model.lm_head.weight.detach().float()          # [V, d]
    for li, J in _JLENS["J"].items():
        norms = torch.empty(W.shape[0], device="cuda")
        for s in range(0, W.shape[0], 16384):
            norms[s:s + 16384] = (W[s:s + 16384] @ J).norm(dim=1)
        _JLENS["norms"][li] = norms.clamp_min(1e-6)
    return sorted(_JLENS["J"].keys())


def workspace_component(model, li, h, k=25):
    """Jacobian-lens component of h: sparse nonnegative matching pursuit of
    h onto the layer-li atoms, for at most k steps.

    The atom for token t is a_t = J^T W_U[t]. Returns (h_J, coeffs), where
    h_J is the reconstruction and coeffs maps token id to coefficient.
    """
    import torch

    J, norms = _JLENS["J"][li], _JLENS["norms"][li]
    W = model.lm_head.weight.detach().float()
    r = h.float().clone()
    h_J = torch.zeros_like(r)
    coeffs = {}
    for _ in range(k):
        scores = (W @ (J @ r)) / norms                 # correlation per atom
        t = int(scores.argmax())
        a = (W[t] @ J)                                  # atom in layer space
        c = float((r @ a) / (a @ a))
        if c <= 0:
            break
        r -= c * a
        h_J += c * a
        coeffs[t] = coeffs.get(t, 0.0) + c
    return h_J, coeffs


def jlens_topk(model, li, h, tok, k=6):
    """Top-k tokens by normalized Jacobian-lens projection of h at layer li."""
    import torch

    J, norms = _JLENS["J"][li], _JLENS["norms"][li]
    W = model.lm_head.weight.detach().float()
    scores = (W @ (J @ h.float())) / norms
    v, i = scores.topk(k)
    return [(tok.decode([int(t)]), round(float(s), 3)) for s, t in zip(v, i)]


ATTN_BLOCK = {"active": False, "layers": set(), "key_pos": [], "q_from": 0}


def install_blockable_attention(model):
    """Register a wrapped SDPA that can mask query-to-key reads per layer.

    While `attn_block` is active, absolute query positions >= q_from cannot
    attend to key_pos at the configured layers. The absolute query index is
    key_len - q_len + i, which holds for prefill and for cached decoding.
    """
    import torch
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.modeling_utils import AttentionInterface

    def blockable(module, query, key, value, attention_mask, **kwargs):
        if ATTN_BLOCK["active"] and getattr(module, "layer_idx", -1) in ATTN_BLOCK["layers"]:
            qlen, klen = query.shape[-2], key.shape[-2]
            q_abs0 = klen - qlen
            rows = [i for i in range(qlen) if q_abs0 + i >= ATTN_BLOCK["q_from"]]
            cols = [p for p in ATTN_BLOCK["key_pos"] if p < klen]
            if rows and cols:
                bias = torch.zeros(1, 1, qlen, klen, dtype=query.dtype,
                                   device=query.device)
                for r in rows:
                    bias[0, 0, r, cols] = torch.finfo(query.dtype).min
                attention_mask = bias if attention_mask is None else \
                    attention_mask + bias
        return sdpa_attention_forward(module, query, key, value,
                                      attention_mask, **kwargs)

    AttentionInterface.register("blockable", blockable)
    model.set_attn_implementation("blockable")


from contextlib import contextmanager as _cm


@_cm
def attn_block(layers, key_pos, q_from):
    """Turn on the attention blocking of install_blockable_attention."""
    ATTN_BLOCK.update(active=True, layers=set(layers), key_pos=list(key_pos),
                      q_from=q_from)
    try:
        yield
    finally:
        ATTN_BLOCK["active"] = False


def call_span_positions(run: dict, call: str, b: int) -> list[int]:
    """Positions of the second-operand token (and neighbors) inside the call."""
    lo, hi = span(run, call)
    pb = [p for p in range(lo, hi) if run["tokens"][p].strip() == str(b)]
    if not pb:
        raise ValueError(f"operand {b} not found in call span {lo}:{hi}")
    p = pb[-1]
    return [max(lo, p - 1), p, min(hi - 1, p + 1)]


def heatmap(matrix, row_labels, col_labels, title: str, out_path: str,
            xtick_every: int = 1):
    """Save a [rows x cols] matrix as a PNG heatmap; returns the path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    m = np.asarray(matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(max(8, m.shape[1] * 0.35), max(4, m.shape[0] * 0.3)))
    im = ax.imshow(m, aspect="auto", cmap="viridis", vmin=0.0)
    ax.set_yticks(range(len(row_labels)), row_labels, fontsize=7)
    cols = list(range(0, len(col_labels), xtick_every))
    ax.set_xticks(cols, [col_labels[i] for i in cols], rotation=90, fontsize=6)
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, shrink=0.7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
