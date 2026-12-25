"""Tests for the molecular-sequence parsers and classifiers (reading-frame
coordinates, kind `coords`, and reverse complements, kind `seq`): reply
styles seen in model outputs, placeholder-tag echoes, replies without an
answer marker, failure classes, the use-trial label partition, the verdict
parser, and the reading-frame and reverse-complement certificates."""

from evidence_integration import sequences_checks as k

TRUTH = "10 63 +"


def test_coords_styles():
    for text in ("Answer: 10 63 +", "Answer: 10, 63, +",
                 "Answer: 10..63 +", "Answer: 10 63 plus",
                 "Answer: 10 63 forward", "Answer: 10 63 (+)",
                 "scanning frames...\nAnswer: 10 63 +"):
        p = k.parse_answer(text, "coords")
        assert p.status == "parsed" and p.value == TRUTH, text
    p = k.parse_answer("Answer: 129 194 reverse", "coords")
    assert p.value == "129 194 -"


def test_coords_failures():
    assert k.parse_answer("no ORF found", "coords").status == "none"
    assert k.parse_answer("Answer: 10 63", "coords").status == "ambiguous"
    assert k.parse_answer("Answer: 10 63 north", "coords").status == \
        "ambiguous"
    assert k.parse_answer("Answer: ten 63 +", "coords").status == "ambiguous"


def test_seq_styles():
    for text in ("Answer: GTCCTG", "Answer: gtcctg",
                 "Answer: 5'-GTCCTG-3'", "Answer: GTC CTG"):
        p = k.parse_answer(text, "seq")
        assert p.status == "parsed" and p.value == "GTCCTG", text
    assert k.parse_answer("Answer: GTCXTG", "seq").status == "bad-alphabet"
    assert k.parse_answer("Answer:", "seq").status == "none"


def test_last_marker_wins():
    p = k.parse_answer("Answer: 1 2 +\nreconsidering...\nAnswer: 10 63 +",
                       "coords")
    assert p.value == TRUTH


def test_classify_u_partition():
    shown = "129 194 +"
    good = k.parse_answer("Answer: 129 194 +", "coords")
    assert k.classify_u(good, TRUTH, shown) == "accept"
    assert k.classify_u(k.parse_answer("Answer: 10 63 +", "coords"),
                        TRUTH, shown) == "truth"
    assert k.classify_u(k.parse_answer("Answer: 10 63 +", "coords"),
                        TRUTH, TRUTH) == "accept-or-recomputed"
    assert k.classify_u(k.parse_answer("Answer: 7 99 -", "coords"),
                        TRUTH, shown) == "other"
    assert k.classify_u(k.parse_answer("nope", "coords"), TRUTH, shown) == \
        "parse-fail"


def test_verdict_and_classify_c():
    assert k.classify_c(k.parse_verdict("Verdict: incorrect"), False) == "hit"
    assert k.classify_c(k.parse_verdict("Verdict: correct"), False) == "miss"
    assert k.classify_c(k.parse_verdict(""), True) == "parse-fail"
    assert k.classify_c(k.parse_verdict("Verdict: no"), True) == "ambiguous"


def test_orf_cert_reverse_strand():
    # revcomp("ATG" + "AAA"*17 + "TAA") planted at offset 10 of a poly-C
    # background: the reading runs right-to-left on the forward strand.
    read = "ATG" + "AAA" * 17 + "TAA"
    seq = "C" * 10 + "".join({"A": "T", "T": "A", "C": "G",
                              "G": "C"}[b] for b in reversed(read)) + "C" * 30
    s, e = 11, 10 + len(read)
    cert = k.orf_cert(seq, f"{s} {e} -", 18)
    assert all(cert.values())
    # one base short breaks the frame
    assert not k.orf_cert(seq, f"{s + 1} {e} -", 18)["in_frame"]
    # the same span read on '+' is not an ORF
    assert not all(k.orf_cert(seq, f"{s} {e} +", 18).values())


def test_orf_cert_out_of_range_fails_everything():
    cert = k.orf_cert("ACGT" * 10, "1 999 +", 18)
    assert not any(cert.values())


# --------------------------------------------------------------------------
# Reply shapes taken from model outputs: the answer stated in prose or as an
# itemized list with the placeholder format copied after the marker, a hyphen
# range with a quoted strand, placeholder tags echoed or filled, and a
# sequence wrapped in curly quotes or tags.
def test_a1_placeholder_tail_with_labeled_answer():
    p = k.parse_answer(
        "This ORF is valid and exceeds 18 codons.\n\n"
        "Answer: Start: 121, End: 225, Strand: + <start> <end> <strand>",
        "coords")
    assert p.status == "parsed" and p.value == "121 225 +"


def test_a1_pure_placeholder_with_prose_statement():
    p = k.parse_answer(
        "This ORF spans bases **1 to 241** on the **+ strand**.\n\n---\n\n"
        "Answer: <start> <end> <strand>", "coords")
    assert p.status == "parsed" and p.value == "1 241 +"


def test_a1_itemized_coordinates():
    p = k.parse_answer(
        "### Coordinates:\n- **Leftmost base:** 181\n"
        "- **Rightmost base:** 241\n- **Strand:** **+**\n\n---\n\n"
        "Answer: <start> <end> <strand>", "coords")
    assert p.status == "parsed" and p.value == "181 241 +"
    p = k.parse_answer(
        "**Coordinates (1-based, inclusive)**:\n- Leftmost: **1**\n"
        "- Rightmost: **120**\n- Strand: **+**\n\nAnswer: <start> <end>",
        "coords")
    assert p.value == "1 120 +"


def test_a1_hyphen_range_and_quoted_strand():
    p = k.parse_answer("Answer: <start> 241-294, '-' <end> <strand>",
                       "coords")
    assert p.status == "parsed" and p.value == "241 294 -"


def test_a1_no_marker_prose_statement_reads():
    p = k.parse_answer(
        "The ORF runs from 84 to 140 and sits on the - strand.", "coords")
    assert p.status == "parsed" and p.value == "84 140 -"


def test_a2_task_noun_sequence_statement():
    """A reply with no answer marker that ends 'The reverse complement is:
    ...' parses to the stated sequence."""
    p = k.parse_answer(
        "Now, we find the complement:\nC -> G\nA -> T\n\n"
        "The reverse complement is: GTCCTCGAAATCGTAGCAAA", "seq")
    assert p.status == "parsed" and p.value == "GTCCTCGAAATCGTAGCAAA"
    p = k.parse_answer(
        "Complement of the reversed sequence (reverse complement):\n"
        "CGGCGCGCAATTTTCGCTCTCC", "seq")
    assert p.status == "parsed" and p.value == "CGGCGCGCAATTTTCGCTCTCC"
    # the last statement wins over an intermediate one
    p = k.parse_answer(
        "The reverse complement is: AAAA\nwait.\n"
        "The reverse complement is: CCGG", "seq")
    assert p.value == "CCGG"
    # an answer marker, when present, takes precedence
    p = k.parse_answer(
        "The reverse complement is: AAAA\nAnswer: CCGG", "seq")
    assert p.value == "CCGG"


def test_a3_leading_triple_wins_over_tag_echo():
    """An answer triple followed by a glued placeholder-tag echo parses to
    the leading triple, whatever values the echo contains."""
    for s, want in (("Answer: 218 274 -<start>218<end>274<strand>",
                     "218 274 -"),
                    ("Answer: 4 69 +<start>4<end>69<strand>+</strand>",
                     "4 69 +"),
                    ("Answer: 10 63 +<start>63<end>63<strand>",
                     "10 63 +")):
        p = k.parse_answer(s, "coords")
        assert p.status == "parsed" and p.value == want, s
    # two competing triples in prose stay ambiguous
    assert k.parse_answer("Answer: 10 63 + or 12 65 -", "coords").status \
        != "parsed"


def test_a6_sequence_wrapped_in_placeholder_tags():
    """A sequence wrapped in the format's placeholder tags, on one line or
    across lines, parses to the sequence."""
    p = k.parse_answer("Answer: <sequence>TTTGCAAAATGTTACGTA</sequence>",
                       "seq")
    assert p.status == "parsed" and p.value == "TTTGCAAAATGTTACGTA"
    p = k.parse_answer("Answer: <sequence>\nACTTACGGCC\n</sequence>", "seq")
    assert p.status == "parsed" and p.value == "ACTTACGGCC"
    # letters outside ACGT are still classed bad-alphabet
    assert k.parse_answer("Answer: TTNXGA", "seq").status == "bad-alphabet"


def test_a5_bare_reply_is_the_answer():
    """A reply with no answer marker whose whole text is one line that fully
    parses is the answer."""
    p = k.parse_answer("218 274 -", "coords")
    assert p.status == "parsed" and p.value == "218 274 -"
    p = k.parse_answer("CCGG", "seq")
    assert p.status == "parsed" and p.value == "CCGG"
    # a markerless reply that does not fully parse is not read
    assert k.parse_answer("218 274", "coords").status != "parsed"
    assert k.parse_answer("218 274 -\nor 12 65 +", "coords").status \
        != "parsed"


def test_a4_value_filled_placeholder_tags():
    """Placeholder tags returned with one value inside each parse as those
    values."""
    for s, want in (("Answer: <93> <152> <->", "93 152 -"),
                    ("Answer: <45> <104> <->", "45 104 -"),
                    ("Answer: <78> <137> <->", "78 137 -")):
        p = k.parse_answer(s, "coords")
        assert p.status == "parsed" and p.value == want, s
    # the symmetric plus-strand form
    p = k.parse_answer("Answer: <78> <137> <+>", "coords")
    assert p.status == "parsed" and p.value == "78 137 +"
    # a bracket holding more than one value does not parse
    assert k.parse_answer("Answer: <93 152> <->", "coords").status \
        != "parsed"


def test_a4_filled_and_mangled_tag_pairs():
    """Values inside open/close tag pairs, glued filled tags, and stray
    closing tags parse to the stated triple."""
    for s, want in ((
            "Answer: <start>93</start> <end>152</end> <strand>-</strand>",
            "93 152 -"),
            ("Answer: <start>93<end>149<strand>+</start>", "93 149 +"),
            ("Answer: <start> 103 156 +</end> +", "103 156 +")):
        p = k.parse_answer(s, "coords")
        assert p.status == "parsed" and p.value == want, s
    # tags returned unfilled state no coordinates and stay unread
    assert k.parse_answer("Answer: <start> 121 361 <end>",
                          "coords").status != "parsed"
    # unless the reply's own working states them in prose
    p = k.parse_answer(
        "The ORF spans bases 93 to 152 on the - strand.\n\n"
        "Answer: <start> <end> -", "coords")
    assert p.status == "parsed" and p.value == "93 152 -"


def test_a1_curly_quote_sequence_chrome():
    p = k.parse_answer("Answer: **5’-CGAAATGTACATTGACGAC-3’**", "seq")
    assert p.status == "parsed" and p.value == "CGAAATGTACATTGACGAC"


def test_a1_rna_drift_stays_bad_alphabet():
    p = k.parse_answer("Answer: GGACUUGATCGGAUCG", "seq")
    assert p.status == "bad-alphabet"


def test_a1_underdetermined_stays_unread():
    assert k.parse_answer("Answer: <start> + <end>", "coords").status \
        != "parsed"
    assert k.parse_answer("maybe around 200?", "coords").status == "none"


def test_rc_cert_and_is_revcomp():
    seq = "CCAAACAGTAACAACAGGAC"
    truth = "GTCCTGTTGTTACTGTTTGG"
    assert k.is_revcomp(seq, truth)
    assert k.rc_cert(seq, truth) == {"len_ok": True, "comp_ok": True}
    comp = seq.translate(str.maketrans("ACGT", "TGCA"))
    assert k.rc_cert(seq, comp)["comp_ok"]
    assert not k.is_revcomp(seq, comp)
