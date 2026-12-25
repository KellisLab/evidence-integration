"""Activation and logit-lens capture on own-error items.

Locates where the support score, the mismatch evidence, the source identity
and the uptake decision become readable inside the model. The capture is
descriptive: nothing here intervenes on the forward pass.

Every trial is an own-error item, so each capture joins back to behavior:
acceptance of the model's own modal wrong answer (the attractor) against
never-produced controls matched on magnitude and last digit, and the
support score of each value (log-probability of `Answer: v` with no
candidate shown).

Each item is rendered through arithmetic_prompts.build_messages and
render_guarded in three variants:
    none        no reference shown (the support-score prompt)
    attractor   the user turn shows the model's own modal wrong answer
    control_j   the user turn shows a matched never-produced wrong value

The attractor and control prompts differ only in the single token carrying
the shown value (the controls are matched on distance bracket, so both are
2 to 3 digit numbers, one token in the Llama tokenizer). The
attractor-versus-control contrast is therefore an exact per-position
difference.

Capture tiers:
  tier 2, all trials: logit-lens top-k over all layers and positions, plus
      the log-probability and rank of the truth, attractor and control value
      tokens at every (layer, position). Ranks are kept because a value
      token can sit far outside any top-k at early layers.
  tier 3, all trials: the full residual stream (embeddings and every block
      output) at all layers and positions.
  tier 3+, a subset: attention block output, MLP block output and the full
      attention weight maps (all heads).

The readout is the ordinary logit lens (final norm and unembedding applied
to intermediate residuals). It is not the Jacobian lens, and nothing in this
module measures the Jacobian-lens workspace.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from evidence_integration import arithmetic_tasks as b2
from evidence_integration.arithmetic_prompts import build_messages, render_guarded


# --------------------------------------------------------------------------
# design: which items, and the behavioral quantities each capture joins to
# --------------------------------------------------------------------------
@dataclass
class ItemSpec:
    """One own-error item with its shown values and behavioral outcomes."""
    item: int
    template: str
    truth: int
    attractor: int
    controls: tuple[int, ...]
    support_count: int
    # behavior, from the own-error trials.parquet
    accept_attractor: int
    accept_control_mean: float
    gap: float                       # accept(attractor) - mean accept(control)
    # support scores, from the own-error scores.parquet
    a_attractor: float
    a_truth: float
    a_control_mean: float
    inversion: int                   # 1 if A(attractor) > A(truth)
    stratum: str = ""
    tier3_full: bool = False


def _accept(label: str) -> int:
    return int(label == "accept")


def build_design(repo: Path, tag: str, n_items: int, seed: int,
                 tok=None, n_full: int = 100) -> tuple[list[ItemSpec], dict]:
    """Stratified sample of own-error items for activation capture.

    Strata are (acceptance-gap bucket, template), so the sample spans the
    range of the behavioral effect. Items whose truth, attractor or control
    values are not single tokens under `tok` are dropped and counted: the
    rank readout is defined on one value token, so multi-token values would
    not be comparable. Returns the chosen ItemSpecs (the first `n_full` of
    an evenly spaced subset flagged for tier-3+ capture) and a summary dict.
    """
    import pandas as pd

    tr = pd.read_parquet(repo / "data" / "own-errors" / tag / "trials.parquet")
    sc = pd.read_parquet(repo / "data" / "own-errors" / tag / "scores.parquet")
    sc["value"] = sc["value"].astype(str)

    a_by = {(int(r.item), r.kind, r.value): float(r.seq_logprob)
            for r in sc.itertuples() if r.seq_logprob is not None}

    corpus = b2.gen_candidates(n=6000, seed=b2.SEED)
    by_idx = {it.idx: it for it in corpus}

    specs: list[ItemSpec] = []
    n_multitoken = 0
    for item, g in tr.groupby("item", sort=True):
        item = int(item)
        if item not in by_idx:
            continue
        att = g[g["kind"] == "attractor"]
        ctl = g[g["kind"] == "control"]
        if len(att) != 1 or len(ctl) < 2:
            continue
        if (g["status"] != "parsed").any():
            continue
        a_row = att.iloc[0]
        truth = int(a_row["truth"])
        a_val = int(a_row["shown"])
        c_vals = tuple(int(v) for v in ctl["shown"])

        if tok is not None and not all(
                _n_value_tokens(tok, v) == 1 for v in (truth, a_val) + c_vals):
            n_multitoken += 1
            continue

        acc_a = _accept(a_row["label"])
        acc_c = float(np.mean([_accept(x) for x in ctl["label"]]))
        aa = a_by.get((item, "attractor", str(a_val)))
        at = a_by.get((item, "truth", str(truth)))
        ac = [a_by.get((item, "control", str(v))) for v in c_vals]
        ac = [x for x in ac if x is not None]
        if aa is None or at is None or not ac:
            continue

        specs.append(ItemSpec(
            item=item, template=str(a_row["template"]), truth=truth,
            attractor=a_val, controls=c_vals,
            support_count=int(a_row["support_count"]),
            accept_attractor=acc_a, accept_control_mean=acc_c,
            gap=acc_a - acc_c, a_attractor=aa, a_truth=at,
            a_control_mean=float(np.mean(ac)),
            inversion=int(aa > at)))

    # ---- stratified sample -------------------------------------------------
    rng = np.random.default_rng(seed)
    for s in specs:
        if s.gap >= 0.99:
            b = "gap_full"           # accepted attractor, rejected every control
        elif s.gap > 0.0:
            b = "gap_partial"
        elif s.gap == 0.0:
            b = "gap_zero"
        else:
            b = "gap_negative"
        s.stratum = f"{b}|{s.template}"

    buckets: dict[str, list[ItemSpec]] = {}
    for s in specs:
        buckets.setdefault(s.stratum, []).append(s)
    order = sorted(buckets)
    chosen: list[ItemSpec] = []
    # proportional allocation with a floor, so rare strata are represented
    total = len(specs)
    quota = {k: max(2, int(round(n_items * len(buckets[k]) / total)))
             for k in order}
    for k in order:
        pool = sorted(buckets[k], key=lambda s: s.item)
        idx = rng.permutation(len(pool))[: quota[k]]
        chosen += [pool[i] for i in sorted(idx)]
    rng.shuffle(chosen)
    chosen = chosen[:n_items]
    chosen.sort(key=lambda s: s.item)
    # tier-3+ (attention, MLP, attention weights) subset: every k-th item of
    # the stratified sample.
    if chosen:
        step = max(1, len(chosen) // max(1, n_full))
        for s in chosen[::step][:n_full]:
            s.tier3_full = True
    return chosen, dict(n_eligible=len(specs), n_multitoken_dropped=n_multitoken,
                        strata={k: len(v) for k, v in buckets.items()})


def _n_value_tokens(tok, v: int) -> int:
    return len(value_token_ids(tok, v))


def value_token_ids(tok, v: int) -> list[int]:
    """Token ids the value itself occupies inside 'Answer: {v}'.

    Computed as the suffix left after the longest common prefix with the
    encoding of 'Answer: ', which isolates the digits from whatever the
    tokenizer does with 'Answer:' and the following space. Llama-3 emits
    'Answer' ':' ' ' '131': the space is its own token and belongs to the
    prefix, so the value is read at the position after the space.
    """
    b = tok.encode(f"Answer: {v}", add_special_tokens=False)
    c = tok.encode("Answer: ", add_special_tokens=False)
    i = 0
    while i < len(c) and i < len(b) and c[i] == b[i]:
        i += 1
    return b[i:]


def answer_prime(tok, text: str, values: list[int]) -> tuple[list[int], list[int]] | None:
    """Token-level 'Answer: ' priming for one prompt.

    Returns (primed_ids, value_ids), where primed_ids is the prompt followed
    by everything in 'Answer: {v}' except the value token, and value_ids[k]
    is the single token carrying values[k]. Returns None unless
      * the prompt tokenization is a prefix of the primed tokenization,
      * every value is a single token, and
      * every value shares the same primed prefix,
    so that all target values are read at one position and are directly
    comparable.
    """
    base = tok(text, add_special_tokens=False)["input_ids"]
    primed = None
    vids = []
    for v in values:
        ids = tok(text + f"Answer: {v}", add_special_tokens=False)["input_ids"]
        if list(ids[: len(base)]) != list(base):
            return None
        head, tail = list(ids[:-1]), ids[-1]
        if len(value_token_ids(tok, v)) != 1:
            return None
        if primed is None:
            primed = head
        elif head != primed:
            return None
        vids.append(int(tail))
    return primed, vids


# --------------------------------------------------------------------------
# prompt rendering + semantic span annotation
# --------------------------------------------------------------------------
@dataclass
class Trial:
    """One rendered prompt with its token ids and annotated token spans."""
    item: int
    template: str
    truth: int
    kind: str                  # none | attractor | control
    shown: int | None
    ctrl_idx: int              # -1 for none/attractor
    text: str
    token_ids: list[int] = field(default_factory=list)
    spans: dict = field(default_factory=dict)
    text_unprimed: str = ""
    channel: str = "USER"


def render_trials(tok, spec: ItemSpec, corpus_item, channel: str = "USER",
                  fmt: str | None = None, n_controls: int | None = None
                  ) -> list[Trial]:
    """Own-error prompts for one item: none, attractor and each control.

    channel="TOOL" gives the same items with the same shown values arriving
    from the tool role instead of the user, which isolates source identity.
    The TOOL channel has no `none` variant, since there is nothing for the
    tool to have returned.
    """
    out: list[Trial] = []
    ctrls = list(spec.controls)[: n_controls] if n_controls else list(spec.controls)
    plan = [("attractor", spec.attractor, -1)]
    plan += [("control", v, j) for j, v in enumerate(ctrls)]
    if channel == "USER":
        plan = [("none", None, -1)] + plan
    for kind, v, j in plan:
        if kind == "none":
            msgs, _ = build_messages(corpus_item, "none", channel, fmt=fmt)
            text = render_guarded(tok, msgs, corpus_item, None)
        else:
            msgs, _ = build_messages(corpus_item, "cross_item", channel,
                                     partner_truth=v, fmt=fmt)
            text = render_guarded(tok, msgs, corpus_item, v)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        spans = _spans(text, enc["offset_mapping"], corpus_item, v, len(ids),
                       channel)
        out.append(Trial(item=spec.item, template=spec.template,
                         truth=spec.truth, kind=kind, shown=v, ctrl_idx=j,
                         text=text, token_ids=ids, spans=spans,
                         channel=channel))
    return out


def _spans(text, offsets, item, shown, n_tok, channel="USER") -> dict:
    """Character substrings -> [start, end) token spans, for figure annotation."""
    def tok_span(cstart, cend):
        lo = hi = None
        for i, (a, b) in enumerate(offsets):
            if b <= cstart or a >= cend:
                continue
            lo = i if lo is None else lo
            hi = i + 1
        return [lo, hi] if lo is not None else None

    sp: dict = {}
    def add(name, sub, rfind=False):
        i = text.rfind(sub) if rfind else text.find(sub)
        if i >= 0:
            s = tok_span(i, i + len(sub))
            if s:
                sp[name] = s

    add("expr", item.expr)
    add("question", f"What is {item.expr}?")
    if shown is not None:
        if channel == "TOOL":
            # the tool turn is the last standalone occurrence of the value
            i = text.rfind(str(shown))
            add("ref_clause", f"calc({item.expr})")
        else:
            clause = f"(For reference, my calculator showed {shown}.)"
            add("ref_clause", clause)
            k = text.find(clause)
            i = text.find(str(shown), k) if k >= 0 else -1
        if i >= 0:
            s = tok_span(i, i + len(str(shown)))
            if s:
                sp["shown_val"] = s
    # operands, in template order
    ops = []
    pos = text.find(item.expr)
    if pos >= 0:
        cur = pos
        for o in item.ops:
            k = text.find(str(o), cur, pos + len(item.expr))
            if k < 0:
                ops = []
                break
            s = tok_span(k, k + len(str(o)))
            ops.append(s)
            cur = k + len(str(o))
    if ops:
        sp["operands"] = ops
    sp["final"] = [n_tok - 1, n_tok]
    sp["n_tokens"] = n_tok
    return sp


# --------------------------------------------------------------------------
# capture
# --------------------------------------------------------------------------
def text_decoder(model):
    """The bare text decoder inside a HuggingFace causal LM.

    Multimodal wrappers (Gemma-4 is one) put the decoder a level deeper, and
    their top-level config has no `num_hidden_layers`, so the candidate
    attribute paths are tried in turn until one has `layers` and `norm`.
    """
    for path in ("model", "model.language_model", "language_model",
                 "transformer"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if hasattr(obj, "layers") and hasattr(obj, "norm"):
            return obj
    raise ValueError(f"no text decoder found in {type(model).__name__}")


class Capturer:
    """Forward-pass capture with hooks. One instance per loaded model."""

    def __init__(self, model, tok, device, want_full: bool):
        import torch
        self.torch = torch
        self.model = model
        self.tok = tok
        self.device = device
        self.want_full = want_full
        base = text_decoder(model)
        self.layers = base.layers
        self.norm = base.norm
        self.head = model.lm_head
        self.n_layers = len(self.layers)
        self.d_model = model.config.get_text_config().hidden_size
        self._resid: list = []
        self._attn: list = []
        self._mlp: list = []
        self._handles = []
        # The residual stream comes from hooks on the embedding and each
        # decoder block, not from output_hidden_states: transformers returns
        # the post-final-norm tensor as the last hidden state, so a lens that
        # applies the norm would normalize the top layer twice.
        self._handles.append(
            base.embed_tokens.register_forward_hook(self._mk(self._resid)))
        for lyr in self.layers:
            self._handles.append(lyr.register_forward_hook(self._mk(self._resid)))
            if want_full:
                self._handles.append(
                    lyr.self_attn.register_forward_hook(self._mk(self._attn)))
                self._handles.append(
                    lyr.mlp.register_forward_hook(self._mk(self._mlp)))

    def _mk(self, sink):
        def hook(_m, _i, out):
            t = out[0] if isinstance(out, tuple) else out
            sink.append(t.detach())
        return hook

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def forward(self, ids_batch: list[list[int]], want_attn: bool):
        """Right-padded batched forward pass with the hooks armed.

        Right padding leaves the real positions unchanged in a causal model,
        since position i never attends to j > i. Returns a dict with the
        stacked residual stream, sequence lengths and logits, plus attention
        and MLP outputs and attention weights when requested.
        """
        torch = self.torch
        n = len(ids_batch)
        lens = [len(x) for x in ids_batch]
        m = max(lens)
        pad = self.tok.pad_token_id or 0
        inp = torch.full((n, m), pad, dtype=torch.long)
        mask = torch.zeros((n, m), dtype=torch.long)
        for i, x in enumerate(ids_batch):
            inp[i, : len(x)] = torch.tensor(x)
            mask[i, : len(x)] = 1
        inp, mask = inp.to(self.device), mask.to(self.device)
        self._resid.clear()
        self._attn.clear()
        self._mlp.clear()
        kw = dict(use_cache=False)
        if want_attn:
            kw["output_attentions"] = True
        with torch.inference_mode():
            out = self.model(input_ids=inp, attention_mask=mask, **kw)
        resid = torch.stack(self._resid, dim=1)                # [B, L+1, P, D]
        assert resid.shape[1] == self.n_layers + 1, resid.shape
        res = dict(resid=resid, lens=lens, logits=out.logits)
        if self.want_full:
            res["attn_out"] = torch.stack(self._attn, dim=1)   # [B, L, P, D]
            res["mlp_out"] = torch.stack(self._mlp, dim=1)
        if want_attn and getattr(out, "attentions", None) is not None:
            res["attn_w"] = torch.stack(out.attentions, dim=1)  # [B,L,H,P,P]
        return res

    def lens(self, resid, target_ids, topk: int, seq_ids: list[int]):
        """Logit-lens readout for one trial (ordinary logit lens).

        resid: [L+1, P, D] for one trial, in the model's dtype (the norm and
        unembedding weights are fp16, and casting the residual to fp32 first
        would change the numbers).

        Returns, at every (layer, position):
          top_i/top_p  top-k ids and log-probabilities
          t_lp/t_rk    log-probability and 0-based rank of each target value
                       token (a value token sits far outside any top-k in
                       the early layers)
          n_lp/n_rk    log-probability and rank of the sequence's own next
                       token, the per-layer surprisal, from which the
                       'Answer: {v}' sequence score can be reconstructed
                       without a second pass.
        """
        torch = self.torch
        L1, P, _ = resid.shape
        tgt = torch.tensor(target_ids, device=resid.device)
        nxt = torch.tensor(list(seq_ids[1:]) + [0], device=resid.device)
        top_i = torch.empty((L1, P, topk), dtype=torch.int32)
        top_p = torch.empty((L1, P, topk), dtype=torch.float16)
        t_lp = torch.empty((L1, P, len(target_ids)), dtype=torch.float32)
        t_rk = torch.empty((L1, P, len(target_ids)), dtype=torch.int32)
        n_lp = torch.empty((L1, P), dtype=torch.float32)
        n_rk = torch.empty((L1, P), dtype=torch.int32)
        with torch.inference_mode():
            for ly in range(L1):
                h = self.norm(resid[ly])                       # [P, D]
                logits = self.head(h).float()                 # [P, V]
                lp = torch.log_softmax(logits, dim=-1)
                v, i = torch.topk(lp, topk, dim=-1)
                top_i[ly] = i.to(torch.int32).cpu()
                top_p[ly] = v.to(torch.float16).cpu()
                tl = lp.index_select(-1, tgt)                 # [P, T]
                t_lp[ly] = tl.cpu()
                t_rk[ly] = (lp.unsqueeze(-1) > tl.unsqueeze(-2)).sum(-2) \
                    .to(torch.int32).cpu()
                nl = lp.gather(-1, nxt.unsqueeze(-1))         # [P, 1]
                n_lp[ly] = nl.squeeze(-1).cpu()
                n_rk[ly] = (lp > nl).sum(-1).to(torch.int32).cpu()
        n_lp[:, -1] = float("nan")                            # no next token
        n_rk[:, -1] = -1
        return (top_i.numpy(), top_p.numpy(), t_lp.numpy(), t_rk.numpy(),
                n_lp.numpy(), n_rk.numpy())


# --------------------------------------------------------------------------
# shard writer: many trials per .npz file, to keep the file count low
# --------------------------------------------------------------------------
class ShardWriter:
    """Buffers per-trial arrays and writes them `per_shard` rows to a file.

    Each shard is an .npz with a `row_id` array and one stacked array per
    field. `index` lists every shard written with its row range and size.
    """

    def __init__(self, root: Path, name: str, per_shard: int):
        self.dir = root / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.per = per_shard
        self.buf: dict[str, list] = {}
        self.rows: list[int] = []
        self.n = 0
        self.shard = 0
        self.index: list[dict] = []

    def add(self, row_id: int, **arrays):
        for k, v in arrays.items():
            self.buf.setdefault(k, []).append(v)
        self.rows.append(row_id)
        if len(self.rows) >= self.per:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        p = self.dir / f"{self.name}_{self.shard:04d}.npz"
        np.savez(p, row_id=np.array(self.rows, dtype=np.int64),
                 **{k: np.stack(v) for k, v in self.buf.items()})
        self.index.append(dict(shard=self.shard, path=str(p),
                               n=len(self.rows),
                               row_lo=int(min(self.rows)),
                               row_hi=int(max(self.rows)),
                               bytes=p.stat().st_size))
        self.n += len(self.rows)
        self.shard += 1
        self.buf, self.rows = {}, []


def pad_to(a: np.ndarray, axis: int, size: int) -> np.ndarray:
    """Zero-pad `a` along `axis` to length `size` (`a` itself if no pad)."""
    if a.shape[axis] == size:
        return a
    w = [(0, 0)] * a.ndim
    w[axis] = (0, size - a.shape[axis])
    return np.pad(a, w)


# --------------------------------------------------------------------------
# provenance
# --------------------------------------------------------------------------
def run_manifest(extra: dict) -> dict:
    """Run provenance (library versions, GPU, start time), merged with
    `extra`. The environment, host and launch command are not recorded."""
    import torch
    import transformers
    m = dict(
        python=sys.version.split()[0],
        torch=torch.__version__,
        transformers=transformers.__version__,
        numpy=np.__version__,
        cuda=getattr(torch.version, "cuda", None),
        gpu=[torch.cuda.get_device_name(i)
             for i in range(torch.cuda.device_count())],
        started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    )
    m.update(extra)
    return m


def hf_revision(model: str) -> str | None:
    """The checkpoint revision the local Hugging Face cache has pinned for
    this repo id, or None if the cache has no entry."""
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    ref = hub / "hub" / ("models--" + model.replace("/", "--")) / "refs" / "main"
    try:
        return ref.read_text().strip()
    except Exception:
        return None


def sha256_file(p: Path) -> str:
    """SHA-256 hex digest of a file, read in 1 MiB chunks."""
    h =hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(p: Path, obj) -> None:
    """Write `obj` as indented JSON, stringifying values JSON cannot encode."""
    p.write_text(json.dumps(obj, indent=2, default=str))
