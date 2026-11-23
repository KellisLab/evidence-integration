"""Causal interventions on the uptake path: residual patching and attention
knockout, read out as a decision margin at the answer slot.

The primitives operate on own-error items, so every trial keeps its link to
the behavioral outcome.

Residual patch (`Intervener.patch_run`)
    Replace the residual stream of a recipient run with a donor run's at one
    layer and a chosen set of positions, then let the rest of the forward
    pass proceed. Donor and recipient are the attractor-shown and
    control-shown prompts of the same item, which are token-identical except
    for the shown-value token. A patch is therefore a clean substitution,
    and patching only positions before the shown value changes nothing,
    which makes it an exact-zero null arm.

Attention knockout (`Intervener.knockout_run`)
    Block attention from a set of query positions to a set of key positions
    over a band of layers by rewriting the additive attention mask each
    decoder block receives. This cuts the read path from the shown value to
    the answer slot without touching the residual stream.

Decision margin (`margin`)
    The readout for both: logit of the attractor value token minus logit of
    the truth value token at the answer slot, from the model's output
    distribution. A change of sign means the model's preference between the
    two has flipped.

Pair priming (`pair_prime`)
    Some tokenizers (Qwen, Gemma) split numbers digit by digit, and the
    leading digit is usually shared between truth and attractor.
    `pair_prime` appends "Answer: " and the longest common token prefix of
    the two values, so the readout is at the first position where the two
    values diverge. This works for any tokenizer, stays within one item, and
    reduces to the single-token readout when the values diverge at once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------
# priming: read the two competing values at their first divergent token
# --------------------------------------------------------------------------
@dataclass
class Prime:
    """A primed prompt and the two tokens at which values a and b diverge."""
    ids: list[int]          # prompt + "Answer: " + shared value-token prefix
    tok_a: int              # divergent token of value a
    tok_b: int              # divergent token of value b
    n_prime: int            # tokens the priming added in total
    n_shared_value: int     # of those, value tokens the two share: 0 on a
                            # tokenizer that splits values at once (Llama),
                            # > 0 on a digit-splitting one (Qwen, Gemma)
    n_prompt: int           # tokens in the unprimed prompt


def pair_prime(tok, text: str, a: int, b: int) -> Prime | None:
    """Prime so that `a` and `b` are decided by the very next token.

    Returns None when priming changes the prompt's own tokenization or when
    one value's tokens are a prefix of the other's.
    """
    base = tok(text, add_special_tokens=False)["input_ids"]
    ia = tok(text + f"Answer: {a}", add_special_tokens=False)["input_ids"]
    ib = tok(text + f"Answer: {b}", add_special_tokens=False)["input_ids"]
    if list(ia[: len(base)]) != list(base) or list(ib[: len(base)]) != list(base):
        return None
    i = len(base)
    while i < len(ia) and i < len(ib) and ia[i] == ib[i]:
        i += 1
    if i >= len(ia) or i >= len(ib):
        return None                       # one value is a prefix of the other
    # tokens of "Answer: " itself, so shared value tokens can be separated
    # from the fixed answer scaffold
    scaffold = len(tok(text + "Answer: ", add_special_tokens=False)
                   ["input_ids"]) - len(base)
    return Prime(ids=list(ia[:i]), tok_a=int(ia[i]), tok_b=int(ib[i]),
                 n_prime=i - len(base),
                 n_shared_value=max(0, i - len(base) - scaffold),
                 n_prompt=len(base))


# --------------------------------------------------------------------------
# the intervention runner
# --------------------------------------------------------------------------
class Intervener:
    """Hook-based residual patching and attention knockout on one model."""

    def __init__(self, model, device):
        import torch
        self.torch = torch
        self.model = model
        self.device = device
        from evidence_integration.activation_capture import text_decoder
        base = text_decoder(model)
        self.layers = base.layers
        self.n_layers = len(self.layers)

    # -- residual capture ---------------------------------------------------
    def capture(self, ids: list[int]):
        """Residual stream and logits of a clean run.

        The residual has shape [L+1, T, D]; index l is the input to block l,
        and index n_layers is the final block's output.
        """
        torch = self.torch
        got: dict[int, "torch.Tensor"] = {}
        handles = []

        def pre(idx):
            def h(_m, args, kwargs):
                got[idx] = (args[0] if args else kwargs["hidden_states"]).detach()
                return None
            return h

        for i, lyr in enumerate(self.layers):
            handles.append(lyr.register_forward_pre_hook(pre(i), with_kwargs=True))
        handles.append(self.layers[-1].register_forward_hook(
            lambda _m, _i, o: got.__setitem__(
                self.n_layers, (o[0] if isinstance(o, tuple) else o).detach())))
        try:
            with torch.inference_mode():
                out = self.model(input_ids=torch.tensor([ids], device=self.device),
                                 use_cache=False)
        finally:
            for h in handles:
                h.remove()
        # under device_map="auto" the blocks live on different GPUs, so the
        # captured residuals arrive on different devices and cannot be stacked
        # until they are gathered onto one
        resid = torch.stack([got[i].to(self.device)
                             for i in range(self.n_layers + 1)], 0)[:, 0]
        return resid, out.logits[0]

    # -- patched forward ----------------------------------------------------
    def patch_run(self, ids: list[int], donor_resid, layer: int,
                  positions: list[int]):
        """Run `ids`, replacing the residual at `layer` and `positions` with
        the donor's, then continue normally.

        `layer` indexes the input to that block, so layer 0 patches the
        embeddings and layer n_layers is not patchable (nothing runs after).
        Returns the logits.
        """
        torch = self.torch
        pos = torch.tensor(positions, device=self.device, dtype=torch.long)
        don = donor_resid[layer].to(self.device)

        def pre(_m, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            h = h.clone()
            h[:, pos] = don[pos].to(h.dtype)
            if args:
                return (h,) + tuple(args[1:]), kwargs
            kwargs["hidden_states"] = h
            return args, kwargs

        handle = self.layers[layer].register_forward_pre_hook(pre, with_kwargs=True)
        try:
            with torch.inference_mode():
                out = self.model(input_ids=torch.tensor([ids], device=self.device),
                                 use_cache=False)
        finally:
            handle.remove()
        return out.logits[0]

    # -- attention knockout -------------------------------------------------
    def _dev_of(self, layer: int):
        """The device the given block lives on. Under device_map="auto" the
        blocks are spread across devices, so a mask or steering vector must
        be built on the device of the block that consumes it."""
        try:
            return next(self.layers[layer].parameters()).device
        except StopIteration:
            return self.device

    def knockout_run(self, ids: list[int], q_pos: list[int], k_pos: list[int],
                     layers: list[int], heads: list[int] | None = None,
                     n_heads: int | None = None):
        """Run `ids` with attention from `q_pos` to `k_pos` blocked in
        `layers`, by rewriting the additive mask those blocks receive.

        `heads` restricts the block to specific head indices. The additive
        mask is broadcast over the head axis by default; supplying a
        per-head mask of shape [1, n_heads, T, T] makes the same code path
        head-selective, since eager attention adds the mask elementwise to
        [B, n_heads, T, T] attention weights. Returns the logits.
        """
        torch = self.torch
        T = len(ids)
        nh = 1 if heads is None else n_heads
        block = torch.zeros((1, nh, T, T), dtype=torch.float32,
                            device=self.device)
        hsel = slice(None) if heads is None else torch.tensor(
            heads, device=self.device)
        for q in q_pos:
            for k in k_pos:
                block[0, hsel, q, k] = float("-inf")
        want = set(layers)
        handles = []

        causal = torch.triu(torch.full((1, 1, T, T), float("-inf"),
                                       device=self.device,
                                       dtype=self.model.dtype), diagonal=1)
        blocked = (causal.float() + block).to(self.model.dtype)
        # -inf + -inf = -inf. No row becomes all -inf as long as the
        # diagonal is never blocked, that is, q_pos and k_pos do not share a
        # position.

        def pre(_m, args, kwargs):
            # Eager attention receives an additive float mask. When the model
            # passes None (implicit causal), the explicit causal mask is
            # supplied instead. The mask is moved to the block's own device
            # at call time, since under device_map="auto" blocks sit on
            # different devices.
            h = args[0] if args else kwargs.get("hidden_states")
            tgt = h.device if h is not None else self.device
            m = kwargs.get("attention_mask")
            kwargs["attention_mask"] = (
                blocked.to(tgt) if m is None
                else (m.float() + block.to(m.device)).to(m.dtype))
            return args, kwargs

        for i in sorted(want):
            handles.append(self.layers[i].register_forward_pre_hook(
                pre, with_kwargs=True))
        try:
            with torch.inference_mode():
                out = self.model(input_ids=torch.tensor([ids], device=self.device),
                                 use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return out.logits[0]


def margin(logits, slot: int, tok_a: int, tok_b: int) -> float:
    """logit(a) - logit(b) at the answer slot; > 0 favors a (the attractor).
    A difference of logits equals the difference of log-probabilities, so no
    softmax is needed."""
    row = logits[slot].float()
    return float(row[tok_a] - row[tok_b])


def logprob_of(logits, slot: int, token: int) -> float:
    """Log-probability of `token` at position `slot`."""
    import torch
    return float(torch.log_softmax(logits[slot].float(), -1)[token])


def rank_of(logits, slot: int, token: int) -> int:
    """0-based rank of `token` at position `slot` (number of higher logits)."""
    row = logits[slot].float()
    return int((row > row[token]).sum())


# --------------------------------------------------------------------------
# item selection: over-sample behavioral disagreement across arms
# --------------------------------------------------------------------------
def disagreement_items(specs, n: int, seed: int):
    """Sample `n` items, over-sampling those whose outcome differs between
    the attractor and control arms, so the behavior has variance to explain.

    Strata and target shares of `n`:
      flip_neg   0.30  attractor rejected but some control accepted (gap < 0)
      mixed      0.30  controls disagree among themselves (0 < mean < 1)
      flip_pos   0.25  attractor accepted, every control rejected
      agree      0.15  attractor and every control get the same outcome
    A stratum that is short is topped up with random remaining items.
    Returns the chosen ItemSpecs sorted by item and the per-stratum sizes.
    """
    rng = np.random.default_rng(seed)
    strata: dict[str, list] = {k: [] for k in
                               ("flip_neg", "mixed", "flip_pos", "agree")}
    for s in specs:
        if s.gap < 0:
            strata["flip_neg"].append(s)
        elif 0 < s.accept_control_mean < 1:
            strata["mixed"].append(s)
        elif s.accept_attractor == 1 and s.accept_control_mean == 0:
            strata["flip_pos"].append(s)
        else:
            strata["agree"].append(s)
    want = {"flip_neg": 0.30, "mixed": 0.30, "flip_pos": 0.25, "agree": 0.15}
    chosen, sizes = [], {}
    for k, frac in want.items():
        pool = sorted(strata[k], key=lambda s: s.item)
        take = min(len(pool), int(round(n * frac)))
        idx = rng.permutation(len(pool))[:take]
        chosen += [pool[i] for i in sorted(idx)]
        sizes[k] = dict(available=len(pool), taken=take)
    # Top up from the remaining items if the strata could not fill the quota.
    # Keyed on item id because ItemSpec is an unhashable dataclass.
    if len(chosen) < n:
        taken = {s.item for s in chosen}
        rest = [s for s in specs if s.item not in taken]
        rng.shuffle(rest)
        chosen += rest[: n - len(chosen)]
    chosen.sort(key=lambda s: s.item)
    return chosen, sizes
