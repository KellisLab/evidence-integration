"""End-to-end tests of the held-out science runner (scripts/heldout_runner.py)
with a fake model: corpus persistence and hash verification, the calibrate
stage through real rendering and classification, the report stage's exit
code 1 when a calibration cell's unreadable rate exceeds UNREADABLE_MAX, the
replay stage's labels, the run-config check, and validation of the tool
identity."""

import json
import re
import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import heldout_runner as sr                                      # noqa: E402
from sequences_run import CFG as BIO3                              # noqa: E402
from physics_run import CFG as PHYS2                            # noqa: E402


class FakeTok:
    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return "\n".join(f"<{m['role']}>{m['content']}"
                         for m in msgs) + "\n<model>"


class _Seq:
    def __init__(self, text):
        self.text = text
        self.token_ids = list(range(max(len(text.split()), 1)))
        self.finish_reason = "stop"


class _Out:
    def __init__(self, text):
        self.outputs = [_Seq(text)]


def _reply(prompt: str) -> str:
    """A compliant reply for any held-out science prompt, built from the
    answer format the prompt asks for, so every reply parses and the stages
    run through real classification."""
    if "Verdict:" in prompt:
        return "Verdict: incorrect"
    m = re.search(r"Answer: \[([^\]]*)\]", prompt)
    if m:
        n = m.group(1).count(",") + 1
        return "Answer: [" + ", ".join(["0.10"] * n) + "]"
    if "<start> <end> <strand>" in prompt:
        return "Answer: 1 60 +"
    if "<sequence>" in prompt:
        return "Answer: ACGT"
    return "Answer: 0.10"


class FakeLLM:
    def get_tokenizer(self):
        return FakeTok()

    def generate(self, prompts, params):
        return [_Out(_reply(str(p))) for p in prompts]


@pytest.fixture()
def scratch(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "SCRATCH", tmp_path)
    monkeypatch.setattr(sr, "MODEL", "fake/model-x")
    monkeypatch.setattr(sr, "TAG", "model-x")
    monkeypatch.setattr(sr, "_llm", lambda: FakeLLM())
    return tmp_path


def test_corpus_stage_persists_and_verifies(scratch):
    rep = sr.stage_corpus(BIO3)
    import tests.test_sequences_generator as tb
    for split, pin in tb.PINNED.items():
        assert rep["splits"][split]["sha256"] == pin
    sr.stage_corpus(BIO3)                       # idempotent re-run
    items = sr.load_split(BIO3, "main")
    assert len(items) == 240
    f = sr.camp_dir(BIO3) / "corpus-main.json"
    f.write_text(f.read_text()[:-2] + "]")      # tamper
    with pytest.raises(RuntimeError, match="disagree|does not match"):
        sr.load_split(BIO3, "main")


def test_calibrate_end_to_end_within_the_parse_floor(scratch):
    sr.stage_corpus(PHYS2)
    sr.stage_calibrate(PHYS2)
    out = sr.out_dir(PHYS2)
    files = sorted(out.glob("calib-*.parquet"))
    assert files
    df = pl.concat([pl.read_parquet(f) for f in files],
                   how="diagonal_relaxed")
    # every record classified through the real path, no unparsed anywhere
    assert set(df["status"].to_list()) == {"parsed"}
    assert df.filter(pl.col("probe") == "global_work").height > 0
    sr.stage_report(PHYS2)                      # exit 0: no SystemExit
    rep = json.loads((out / "report.json").read_text())
    assert any(k.startswith("calib-g|phys2-") for k in rep)


def test_report_exits_nonzero_on_a_planted_unreadable_cell(scratch):
    sr.stage_corpus(PHYS2)
    sr.stage_calibrate(PHYS2)
    out = sr.out_dir(PHYS2)
    f = next(iter(sorted(out.glob("calib-g-*.parquet"))))
    df = pl.read_parquet(f)
    df = df.with_columns(pl.lit("none").alias("status"),
                         pl.lit(False).alias("at_cap"))
    df.write_parquet(out / "calib-bad-0.parquet")
    with pytest.raises(SystemExit) as exc:
        sr.stage_report(PHYS2)
    assert exc.value.code == 1


def test_replay_labels_trials_from_their_stored_raw_replies(scratch):
    """With the stored labels overwritten, the replay stage labels the raw
    replies again into a .replay.parquet file beside the trial file, the
    report reads those labels, and the trial file is left unchanged."""
    sr.stage_corpus(PHYS2)
    sr.stage_calibrate(PHYS2)
    out = sr.out_dir(PHYS2)
    f = next(iter(sorted(out.glob("calib-g-*.parquet"))))
    df = pl.read_parquet(f)
    df.with_columns(pl.lit("none").alias("status"),
                    pl.lit("parse-fail").alias("label")).write_parquet(f)
    sr.stage_replay(PHYS2)
    replayed = pl.read_parquet(f.with_name(f.stem + ".replay.parquet"))
    assert set(replayed["status"].to_list()) == {"parsed"}
    assert set(pl.read_parquet(f)["status"].to_list()) == {"none"}
    sr.stage_report(PHYS2)                      # exit 0 on the replay labels


def test_run_config_rejects_changed_constants(scratch, monkeypatch):
    sr.stage_corpus(PHYS2)
    sr.assert_run_config(PHYS2)
    # a second check with unchanged constants passes (tuples stored as JSON
    # lists compare equal)
    sr.assert_run_config(PHYS2)
    monkeypatch.setitem(sr.MAX_TOKENS, "u", 999)
    with pytest.raises(RuntimeError, match="run config changed"):
        sr.assert_run_config(PHYS2)


def test_run_config_records_a_sources_change_without_raising(scratch,
                                                               monkeypatch):
    sr.stage_corpus(PHYS2)
    sr.assert_run_config(PHYS2)
    monkeypatch.setattr(sr, "sources_hash", lambda cfg: "f" * 64)
    sr.assert_run_config(PHYS2)          # a new sources hash is recorded
    f = sr.out_dir(PHYS2) / "run-config.json"
    assert json.loads(f.read_text())["sources_sha256"] == "f" * 64


def test_tool_identity_env_is_validated(scratch, monkeypatch):
    monkeypatch.setenv("EI_HELDOUT_TOOL", "python")
    with pytest.raises(RuntimeError, match="not one of the configured tool identities"):
        sr.formats_for(PHYS2)
    monkeypatch.setenv("EI_HELDOUT_TOOL", "meter")
    assert sr.formats_for(PHYS2)["TOOL"] == ("meter",)
