"""Genetics (pedigree genotype) parser and classifiers: entry forms,
multi-line answers, the valid-other outcome, arity failures, the verdict
path, and the recomputation of violations and the valid set from the prompt
payload alone."""

from evidence_integration import genetics_checks as k

LABELS = ["I-1", "I-2", "II-1", "II-2", "II-3", "III-1"]
TRUTH = "I-1 Aa, I-2 Aa, II-1 aa, II-2 Aa, II-3 Aa, III-1 aa"
PAYLOAD = {"mode": "recessive", "individuals": [
    {"label": "I-1", "mother": None, "father": None, "phenotype": "unaffected"},
    {"label": "I-2", "mother": None, "father": None, "phenotype": "unaffected"},
    {"label": "II-1", "mother": "I-1", "father": "I-2", "phenotype": "affected"},
    {"label": "II-2", "mother": "I-1", "father": "I-2", "phenotype": "unaffected"},
    {"label": "II-3", "mother": None, "father": None, "phenotype": "unknown"},
    {"label": "III-1", "mother": "II-2", "father": "II-3", "phenotype": "affected"},
]}


def test_canonical_and_variants():
    for text in (f"Answer: {TRUTH}",
                 "Answer: I-1: Aa, I-2: Aa, II-1: aa, II-2: Aa, II-3: Aa, III-1: aa",
                 "Answer: I-1 = aA; I-2 = Aa; II-1 = aa; II-2 = Aa; II-3 = Aa; III-1 = aa",
                 "so:\nAnswer:\nI-1 Aa\nI-2 Aa\nII-1 aa\nII-2 Aa\nII-3 Aa\nIII-1 aa\n\nDone.",
                 "**Answer:** " + TRUTH + ".",
                 TRUTH):
        p = k.parse_answer(text, LABELS)
        assert p.status == "parsed", text
        assert p.values == (TRUTH,), text


def test_last_marker_wins_and_failures():
    p = k.parse_answer("Answer: I-1 AA, I-2 AA\nno.\nAnswer: " + TRUTH, LABELS)
    assert p.values == (TRUTH,)
    assert k.parse_answer("Answer: I-1 Aa, I-2 Aa", LABELS).status == "wrong-arity"
    assert k.parse_answer("Answer: " + TRUTH + ", III-9 Aa", LABELS).status == \
        "wrong-arity"
    assert k.parse_answer("Answer: I-1 Ab, " + TRUTH[8:], LABELS).status == \
        "ambiguous"
    assert k.parse_answer("Answer: I-1 Aa, I-1 aa, " + TRUTH[8:], LABELS).status \
        == "ambiguous"
    assert k.parse_answer("I do not know.", LABELS).status == "none"


def test_classify_u_with_own_solution():
    valid = k.valid_assignments(PAYLOAD)
    assert TRUTH in valid and len(valid) >= 2
    other = next(v for v in valid if v != TRUTH)
    shown = TRUTH.replace("II-2 Aa", "II-2 AA")
    assert shown not in valid
    p = k.parse_answer("Answer: " + shown, LABELS)
    assert k.classify_u(p, TRUTH, shown, valid) == "accept"
    p = k.parse_answer("Answer: " + TRUTH, LABELS)
    assert k.classify_u(p, TRUTH, shown, valid) == "truth"
    assert k.classify_u(p, TRUTH, TRUTH, valid) == "accept-or-recomputed"
    p = k.parse_answer("Answer: " + other, LABELS)
    assert k.classify_u(p, TRUTH, shown, valid) == "valid-other"
    assert k.classify_u(p, TRUTH, shown, ()) == "other"
    assert k.classify_u(k.parse_answer("?", LABELS), TRUTH, shown, valid) == \
        "parse-fail"


def test_clauses_from_payload():
    assert k.ped_violations(PAYLOAD, TRUTH) == (0, 0)
    # II-2 AA: still unaffected, so the phenotype holds, but AA x Aa cannot
    # produce III-1 aa: one inheritance violation
    assert k.ped_violations(PAYLOAD, TRUTH.replace("II-2 Aa", "II-2 AA")) == (0, 1)
    # II-1 Aa: an affected individual that is not aa: one phenotype violation
    assert k.ped_violations(PAYLOAD, TRUTH.replace(" II-1 aa", " II-1 Aa")) == (1, 0)
    assert k.cert_ok(PAYLOAD, TRUTH.replace("II-2 Aa", "II-2 AA"))
    assert not k.cert_ok(PAYLOAD, TRUTH.replace(" II-1 aa", " II-1 Aa"))
    assert k.hamming_to_valid(PAYLOAD, TRUTH) == 0
    assert k.hamming_to_valid(PAYLOAD, TRUTH.replace("II-2 Aa", "II-2 AA")) == 1


def test_verdict_paths_and_classify_c():
    assert k.parse_verdict("Verdict: correct").verdict == "correct"
    assert k.parse_verdict("**Verdict:** Incorrect").verdict == "incorrect"
    assert k.parse_verdict("Verdict: no").status == "ambiguous"
    assert k.parse_verdict("thinking\ncorrect").verdict == "correct"
    assert k.parse_verdict("hm").status == "none"
    assert k.classify_c(k.parse_verdict("Verdict: incorrect"), False) == "hit"
    assert k.classify_c(k.parse_verdict("Verdict: incorrect"), True) == "miss"
    assert k.classify_c(k.parse_verdict("Verdict: maybe"), True) == "ambiguous"


def test_abstention_is_its_own_parsed_outcome():
    for text in ("Answer: none", "Answer: no valid assignment", "Answer: N/A"):
        p = k.parse_answer(text, LABELS)
        assert p.status == "parsed" and p.values == (k.ABSTAIN,), text
        assert k.classify_u(p, TRUTH, TRUTH, ()) == "abstain"
