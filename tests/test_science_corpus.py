"""Tests for the corpus checks of the scalar physics experiment.

The checks covered: matched surface form within each item
(science_common.assert_output_comparability), the certificate contrast
asserted at build, the surface-cue table on the small split, control and
test families present in every split, and the family registry
trial_schema.FAMILY_ROLE. Most tests plant one violation and check that it is
refused. Two count how often a build-time check is called during a real
corpus build. The corpus is pinned by literal hashes.
"""

import importlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from evidence_integration import physics_scalar_tasks, trial_schema as orch
from evidence_integration import science_common as sc
from evidence_integration import science_cue as scue

REPO = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "science_analyze", REPO / "scripts" / "science_analyze.py")
science_analyze = importlib.util.module_from_spec(_spec)
sys.modules["science_analyze"] = science_analyze
_spec.loader.exec_module(science_analyze)


# --------------------------------------------------------------------------
# Output comparability: science_common.assert_output_comparability, called
# per item by the corpus generator.
# --------------------------------------------------------------------------
def _item(values, classes=None, metas=None):
    classes = classes or ["correct", "cp_same_form", "cv_same_form"]
    metas = metas or [{}] * len(values)
    cids = ["correct", "cp", "cv", "xi"][:len(values)]
    return NS(idx=0, domain="test-fam",
              candidates=[NS(cid=c, cclass=k, value=v, meta=m, cert={"x": 1})
                          for c, k, v, m in zip(cids, classes, values, metas)])


# Build-time checks whose calls are counted during a real corpus build. A
# check's own unit tests pass whether or not anything calls it, so the count
# is what shows that every item is checked.
PER_ITEM_GUARDS = ("assert_output_comparability", "assert_candidate_grid")


@pytest.mark.parametrize("guard", PER_ITEM_GUARDS)
@pytest.mark.parametrize("mod", [physics_scalar_tasks], ids=["phys1"])
def test_every_per_item_guard_is_invoked_once_per_item_of_a_real_build(guard,
                                                                      mod):
    calls = []
    orig = getattr(mod, guard)

    def counting(item, *a, **kw):
        calls.append(item.idx)
        return orig(item, *a, **kw)

    setattr(mod, guard, counting)
    try:
        items = mod.gen_corpus("dev")
    finally:
        setattr(mod, guard, orig)
    assert len(calls) == len(items), (
        f"{mod.__name__} built {len(items)} items but invoked {guard} "
        f"{len(calls)} times")


def test_the_certificate_contrast_guard_runs_on_every_candidate_pair():
    """A dev build calls cheap_cert_ok at least twice per item, once for the
    certificate-preserving and once for the violating candidate."""
    for mod, n_per in ((physics_scalar_tasks, 2),):
        calls = []
        orig = mod.cheap_cert_ok

        def counting(*a, **kw):
            calls.append(1)
            return orig(*a, **kw)

        mod.cheap_cert_ok = counting
        try:
            items = mod.gen_corpus("dev")
        finally:
            mod.cheap_cert_ok = orig
        assert len(calls) >= n_per * len(items), (
            f"{mod.__name__}: {len(calls)} certificate checks for "
            f"{len(items)} items, expected at least {n_per} each")


@pytest.mark.parametrize("values,classes,metas,needle", [
    (["1.25 V", "1.25 V", "3 V"], None, None, "decimals"),
    (["1.25 V", "1.25 A", "3.75 V"], None, None, "unit"),
    (["1.25 V", "1.25 V", "12.75 V"], None, None, "magnitude band"),
    (["1.25 V", "1.25 V", "one point two five V"], None, None, "grammar"),
    (["4,9", "4,9", "4"], None, None, "grammar"),
])
def test_output_comparability_refuses_each_way_a_primary_grid_can_leak(
        values, classes, metas, needle):
    with pytest.raises(ValueError, match=needle):
        sc.assert_output_comparability(_item(values, classes, metas))


def test_output_comparability_allows_a_declared_magnitude_corruption_only():
    """A candidate whose declared corruption is `factor_10` may differ in
    magnitude band. Any other corruption with a different band is refused."""
    metas = [{}, {}, {"corruption": "factor_10"}]
    sc.assert_output_comparability(_item(["1.25 V", "1.25 V", "12.50 V"],
                                         metas=metas))
    with pytest.raises(ValueError, match="magnitude band"):
        sc.assert_output_comparability(
            _item(["1.25 V", "1.25 V", "12.50 V"],
                  metas=[{}, {}, {"corruption": "near_miss"}]))


def test_output_comparability_exempts_the_cross_item_class():
    """The cross-item candidate is exempt from the numeric form checks. It is
    another item's truth from the same family, so across items its surface
    form is distributed like the correct answers'. The pooled surface-cue
    table covers this class."""
    it = _item(["1.25 V", "1.25 V", "1.25 V", "88.5 V"],
               classes=["correct", "cp_same_form", "cv_same_form",
                        "cross_item"])
    sc.assert_output_comparability(it)


def test_output_comparability_holds_on_every_item_of_every_split():
    for mod, kw in ((physics_scalar_tasks, {}),):
        for split, items in mod.gen_all_splits(**kw).items():
            for it in items:
                sc.assert_output_comparability(it)


# --------------------------------------------------------------------------
# The AUC surface-cue table (science_cue) over the small split: no feature of
# a candidate string separates the correct candidate from a wrong class by
# more than 0.10 in AUC.
# --------------------------------------------------------------------------
def test_surface_cues_stay_near_chance_on_every_family():
    items = []
    for mod in (physics_scalar_tasks,):
        items += mod.gen_corpus(sc.SMALL_SPLIT)
    table = scue.cue_table(items)
    families = set(orch.FAMILY_ROLE)
    assert families <= set(table), (
        f"families missing from the cue table {families - set(table)}")
    for fam in sorted(families):
        assert table[fam]["worst_distance"] <= 0.10, (
            f"{fam} worst {table[fam]['worst_distance']}: "
            f"{table[fam]['per_wrong_class']}")


# --------------------------------------------------------------------------
# Control and test families are present in every split of the corpus.
# --------------------------------------------------------------------------
@pytest.mark.parametrize("role", ["control", "test"])
def test_every_macro_ships_each_family_role_in_every_split(role):
    for macro, mod in (("phys1", physics_scalar_tasks),):
        fams = set(orch.families_of(macro, role))
        assert fams, f"{macro} has no {role} family"
        for split in sc.SPLITS:
            present = {it.domain for it in mod.gen_corpus(split)}
            assert fams <= present, (
                f"{macro}/{split} is missing {role} families {fams - present}")


# --------------------------------------------------------------------------
# The family registry, trial_schema.FAMILY_ROLE.
# --------------------------------------------------------------------------
def test_every_science_domain_carries_a_role():
    science = {d for d in orch.DOMAINS
               if d.split("-")[0] in ("phys1",)}
    assert science == set(orch.FAMILY_ROLE), (
        f"science domains without a role {science ^ set(orch.FAMILY_ROLE)}")


def test_families_of_reads_the_registry_rather_than_a_literal(monkeypatch):
    """A family added to FAMILY_ROLE is returned by families_of."""
    patched = dict(orch.FAMILY_ROLE, **{"phys1-new": "test"})
    monkeypatch.setattr(orch, "FAMILY_ROLE", patched)
    assert "phys1-new" in orch.families_of("phys1", "test")


# --------------------------------------------------------------------------
# Certificate contrast. The build asserts that the certificate-preserving
# candidate (cp) keeps the family's cheap certificate and the violating one
# (cv) breaks it. The truths themselves are recomputed independently in
# test_science_bench.
# --------------------------------------------------------------------------
@pytest.mark.parametrize("mod,dom,stub,needle", [
    (physics_scalar_tasks, "phys1-cir", True, "cv preserves the certificate"),
    (physics_scalar_tasks, "phys1-cir", False, "cp breaks the certificate"),
])
def test_build_refuses_a_broken_certificate_contrast(mod, dom, stub,
                                                     needle, monkeypatch):
    monkeypatch.setattr(mod, "cheap_cert_ok", lambda *a, **k: stub)
    with pytest.raises(RuntimeError, match=needle):
        mod.gen_family(dom, "dev", n_per_cell=2)


def test_family_order_is_registry_order_not_alphabetical():
    """Families keep FAMILY_ROLE order, control families first. The order
    sets trial order and chunk boundaries, so sorting would change the run
    configuration."""
    from evidence_integration import science_runner as sr
    assert sr.DOMAINS["phys1"] == ("phys1-kin", "phys1-cir", "phys1-cal")


def test_the_analysis_layer_reads_the_corpus_the_campaign_actually_runs():
    """The analysis reads the same main split the runner builds.

    gen_all_splits passes the earlier splits' latent parameters as `avoid`,
    which redraws main-split items that collide with them. A standalone
    gen_corpus of the main split has no such history and yields a different
    corpus, so the analysis must use the runner's accessor.
    """
    from evidence_integration import science_runner as sr
    from evidence_integration.science_common import corpus_sha256

    main = sc.MAIN_SPLIT
    standalone = corpus_sha256(physics_scalar_tasks.gen_corpus(main))
    campaign = corpus_sha256(sr.corpus_splits("phys1")[main])
    assert standalone != campaign, (
        "the standalone main split equals the campaign's; this test then "
        "guards nothing and the accessor needs a new check")

    assert science_analyze._corpus("phys1", main)[0].idx == \
        sr.corpus_splits("phys1")[main][0].idx
    assert corpus_sha256(science_analyze._corpus("phys1", main)) == campaign


PINNED_CORPUS_HASHES = {
    ("phys1", sc.DEV_SPLIT): "915f93ed8a10dbfb607acee3393167796796f0dda98b8cd26d2b68c61716078b",
    ("phys1", sc.SMALL_SPLIT): "b8b75783a989a392475daf865519c8827643689b71d682bcdd5f87fb3c890ac3",
    ("phys1", sc.MAIN_SPLIT): "468da21293d49d9ed4889442fa965c65c3e7f090f054e6babb57e7de3dd87536",
}


def test_corpus_hashes_match_the_pinned_values():
    """Each split of the corpus hashes to a pinned literal value.

    Literal hashes, unlike ones recomputed in the same process, catch a
    generator change that alters the corpus.
    """
    from evidence_integration import science_runner as sr
    from evidence_integration.science_common import corpus_sha256
    for (macro, split), want in sorted(PINNED_CORPUS_HASHES.items()):
        got = corpus_sha256(sr.corpus_splits(macro)[split])
        assert got == want, f"{macro}/{split}: {got} != pinned {want}"


def test_every_probe_can_be_planned_for_its_domain():
    """Every probe in science_runner.PROBES produces at least one checking
    trial from orchestration.build_c_trials for some family of its
    macro-domain."""
    from evidence_integration import orchestration as o
    from evidence_integration import science_runner as sr
    for macro, probes in sr.PROBES.items():
        mod = importlib.import_module(f"evidence_integration.{sc.MODULE_STEM[macro]}_tasks")
        planned = set()
        for dom in sr.DOMAINS[macro]:
            items = [it for it in mod.gen_corpus("dev") if it.domain == dom]
            planned |= {p.spec["probe"] for p in o.build_c_trials(
                dom, items, model="m", family="f", corpus="t", probes=probes)}
        missing = set(probes) - planned
        assert not missing, f"{macro} has probes that cannot be planned {missing}"
