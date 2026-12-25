"""Tests for the activation-capture helpers in activation_capture.

Covers padding and sharded output, the run manifest, and the token positions
that every layer-by-position map depends on. The value read at the answer
slot must be the token the model emits there: the Llama tokenizer puts a
standalone space token between "Answer:" and the digits, so the prime
includes that space and the value token is the digits alone.

Tokenizer-dependent tests skip when transformers or the Llama-3.1-8B-Instruct
tokenizer is unavailable.
"""

import json

import numpy as np
import pytest

from evidence_integration import arithmetic_tasks as b2
from evidence_integration import activation_capture as mc

ITEMS = b2.gen_candidates(n=120, seed=b2.SEED)


# --------------------------------------------------------------------------
# pure helpers
# --------------------------------------------------------------------------
def test_pad_to_extends_only_the_named_axis():
    a = np.ones((3, 4, 5), np.float32)
    assert mc.pad_to(a, 1, 9).shape == (3, 9, 5)
    assert mc.pad_to(a, 1, 4) is a
    out = mc.pad_to(a, 1, 9)
    assert (out[:, :4] == 1).all() and (out[:, 4:] == 0).all()


def test_shard_writer_round_trips_and_indexes(tmp_path):
    w = mc.ShardWriter(tmp_path, "lens", per_shard=2)
    for i in range(5):
        w.add(i, x=np.full((2, 3), i, np.float32))
    w.flush()
    assert w.n == 5 and len(w.index) == 3          # 2 + 2 + 1
    seen = {}
    for entry in w.index:
        z = np.load(entry["path"])
        for k, rid in enumerate(z["row_id"]):
            seen[int(rid)] = z["x"][k]
    assert sorted(seen) == list(range(5))
    for i in range(5):
        assert (seen[i] == i).all()


def test_shard_writer_never_writes_one_file_per_trial(tmp_path):
    """120 trials at 50 per shard are written as three files."""
    w = mc.ShardWriter(tmp_path, "resid", per_shard=50)
    for i in range(120):
        w.add(i, x=np.zeros((2,), np.float32))
    w.flush()
    assert len(list((tmp_path / "resid").glob("*.npz"))) == 3


def test_run_manifest_carries_no_environment_dump():
    """The run manifest holds library versions and no credential-like text."""
    pytest.importorskip("torch")
    m = mc.run_manifest(dict(experiment="t"))
    blob = json.dumps(m).lower()
    for leak in ("secret", "token=", "api_key", "password"):
        assert leak not in blob
    assert {"torch", "transformers", "started"} <= set(m)


# --------------------------------------------------------------------------
# tokenizer-dependent invariants
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(
            "meta-llama/Llama-3.1-8B-Instruct")
    except Exception as e:                              # offline / gated
        pytest.skip(f"tokenizer unavailable: {e}")


def test_value_token_ids_excludes_the_separating_space(tok):
    """'Answer: 131' tokenizes as ['Answer', ':', ' ', '131'], and the value
    token is the digits alone, one token per value."""
    for v in (7, 42, 131, 909):
        ids = mc.value_token_ids(tok, v)
        assert len(ids) == 1, (v, [tok.decode([i]) for i in ids])
        assert tok.decode(ids).strip() == str(v)


def test_answer_prime_prefix_and_shared_position(tok):
    it = ITEMS[0]
    msgs, _ = build_none(it)
    text = mc.render_guarded(tok, msgs, it, None)
    base = tok(text, add_special_tokens=False)["input_ids"]
    vals = [it.truth, it.truth + 11, it.truth + 30, it.truth + 29,
            it.truth + 89]
    primed, vids = mc.answer_prime(tok, text, vals)
    # the prompt tokenization survives priming untouched
    assert list(primed[: len(base)]) == list(base)
    # every value is read at the same position, so the ranks are comparable
    assert len(vids) == len(vals) == len(set(range(len(vals))))
    for v, vid in zip(vals, vids):
        full = tok(text + f"Answer: {v}", add_special_tokens=False)["input_ids"]
        assert list(full) == list(primed) + [vid]


def test_answer_prime_rejects_multi_token_values(tok):
    it = ITEMS[0]
    msgs, _ = build_none(it)
    text = mc.render_guarded(tok, msgs, it, None)
    assert mc.answer_prime(tok, text, [it.truth, 1998]) is None


def test_spans_locate_the_shown_value_token(tok):
    """The shown-value span covers exactly the value tokens, inside the
    reference clause."""
    spec = mc.ItemSpec(item=ITEMS[0].idx, template=ITEMS[0].template,
                       truth=ITEMS[0].truth, attractor=ITEMS[0].truth + 11,
                       controls=(ITEMS[0].truth + 30, ITEMS[0].truth + 29),
                       support_count=4, accept_attractor=1,
                       accept_control_mean=0.0, gap=1.0, a_attractor=-1.0,
                       a_truth=-5.0, a_control_mean=-9.0, inversion=1)
    trials = mc.render_trials(tok, spec, ITEMS[0])
    assert [t.kind for t in trials] == ["none", "attractor", "control",
                                        "control"]
    for t in trials:
        if t.shown is None:
            assert "shown_val" not in t.spans
            continue
        lo, hi = t.spans["shown_val"]
        assert tok.decode(t.token_ids[lo: hi]).strip() == str(t.shown)
        # and it lies inside the reference clause, not in the question
        clo, chi = t.spans["ref_clause"]
        assert clo <= lo < hi <= chi


def test_attractor_and_control_prompts_are_token_aligned(tok):
    """Attractor and control prompts differ only at the shown-value token, so
    the uptake map is an exact per-position difference."""
    spec = mc.ItemSpec(item=ITEMS[3].idx, template=ITEMS[3].template,
                       truth=ITEMS[3].truth, attractor=ITEMS[3].truth + 11,
                       controls=(ITEMS[3].truth + 30,), support_count=3,
                       accept_attractor=1, accept_control_mean=0.0, gap=1.0,
                       a_attractor=-1.0, a_truth=-5.0, a_control_mean=-9.0,
                       inversion=1)
    trials = {t.kind: t for t in mc.render_trials(tok, spec, ITEMS[3])}
    a, c = trials["attractor"].token_ids, trials["control"].token_ids
    assert len(a) == len(c)
    diff = [i for i, (x, y) in enumerate(zip(a, c)) if x != y]
    assert diff == [trials["attractor"].spans["shown_val"][0]]


def test_tool_channel_has_no_none_variant_and_finds_its_value(tok):
    spec = mc.ItemSpec(item=ITEMS[1].idx, template=ITEMS[1].template,
                       truth=ITEMS[1].truth, attractor=ITEMS[1].truth + 11,
                       controls=(ITEMS[1].truth + 30,), support_count=3,
                       accept_attractor=1, accept_control_mean=0.0, gap=1.0,
                       a_attractor=-1.0, a_truth=-5.0, a_control_mean=-9.0,
                       inversion=1)
    trials = mc.render_trials(tok, spec, ITEMS[1], channel="TOOL", fmt="t0")
    assert [t.kind for t in trials] == ["attractor", "control"]
    for t in trials:
        lo, hi = t.spans["shown_val"]
        assert tok.decode(t.token_ids[lo: hi]).strip() == str(t.shown)


def build_none(it):
    from evidence_integration.arithmetic_prompts import build_messages
    return build_messages(it, "none", "USER")
