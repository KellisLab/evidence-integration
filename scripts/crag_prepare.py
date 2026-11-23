"""CRAG retrieval preprocessing: CRAG task 1+2 file -> compact parquet tables.

Reads the CRAG task 1+2 file (bz2 JSON lines, five search-result pages per
question with their raw HTML), keeps the base question set, extracts each
page's main text with trafilatura, and chunks the pages into passages with
`crag_tasks.build_passages`. The input is downloaded data and is treated as
untrusted: run with `python -I`, from outside the data directory, with paths
as arguments. Needs trafilatura (with lxml) and polars, installed with
`uv sync --extra crag`.

  python -I scripts/crag_prepare.py crag_task_1_and_2_dev_v5.jsonl.bz2 OUTDIR \\
      --workers 8

Base filter: static questions of type simple or simple_w_condition whose
answer is not 'invalid question' (a false premise) and has at most 6 words.
The finer question-level drops are in `crag_tasks.question_drop`.

Writes into OUTDIR:
  crag-questions.parquet   one row per kept question (no HTML)
  crag-pages.parquet       one row per search result: metadata, the raw
                           snippet, the HTML's sha256 and length, and the main
                           text trafilatura extracts (tables kept, comments off)
  crag-passages.parquet    crag_tasks.build_passages over the two files above
  crag-prep-manifest.json  input and output hashes, versions, settings, counts
"""

from __future__ import annotations

import argparse
import bz2
import hashlib
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evidence_integration import crag_tasks as b  # noqa: E402

TYPES = ("simple", "simple_w_condition")
MAX_ANSWER_WORDS = 6
EXTRACT_KW = dict(include_tables=True, include_comments=False,
                  deduplicate=False, output_format="txt")


def keep(r: dict) -> bool:
    """Return True if a CRAG row passes the base filter."""
    ans = str(r.get("answer", "")).strip()
    return (r.get("static_or_dynamic") == "static"
            and r.get("question_type") in TYPES
            and ans.lower() != "invalid question"
            and len(ans.split()) <= MAX_ANSWER_WORDS)


def extract(job: tuple[str, int, str]) -> tuple[str, int, str, str]:
    """Extract one page's main text; return (id, page_idx, text, status).

    trafilatura's deduplication stays off: its cache is global across calls,
    so it would make one page's text depend on which pages were extracted
    before it.
    """
    import trafilatura
    iid, j, page = job
    if not page.strip():
        return iid, j, "", "empty_html"
    try:
        text = trafilatura.extract(page, **EXTRACT_KW) or ""
    except Exception as exc:                 # noqa: BLE001 (status counted)
        return iid, j, "", f"error:{type(exc).__name__}"
    return iid, j, text.strip(), "ok" if text.strip() else "no_text"


def sha256_stream(path: Path) -> str:
    """Return the sha256 hex digest of a file, read in 1 MiB blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    """Filter, extract and chunk the CRAG file; write the tables and manifest."""
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("outdir")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    import polars as pl
    import trafilatura
    src, out = Path(a.src), Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    questions, pages, jobs, c = [], [], [], Counter()
    for line in bz2.open(src, "rt"):
        r = json.loads(line)
        c["scanned"] += 1
        if not keep(r):
            continue
        iid = r["interaction_id"]
        questions.append(dict(
            interaction_id=iid, query=r["query"], answer=str(r["answer"]),
            alt_ans=[str(x) for x in (r.get("alt_ans") or [])],
            domain=r.get("domain") or "", question_type=r["question_type"],
            static_or_dynamic=r["static_or_dynamic"],
            popularity=r.get("popularity") or "", split=int(r.get("split") or 0),
            query_time=r.get("query_time") or ""))
        for j, p in enumerate(r.get("search_results") or []):
            page = p.get("page_result") or ""
            pages.append(dict(
                interaction_id=iid, page_idx=j, page_name=p.get("page_name") or "",
                page_url=p.get("page_url") or "",
                page_last_modified=p.get("page_last_modified") or "",
                snippet=p.get("page_snippet") or "", html_chars=len(page),
                html_sha256=hashlib.sha256(page.encode()).hexdigest()))
            jobs.append((iid, j, page))
    t_scan = time.time() - t0
    with Pool(a.workers) as pool:
        got = {(i, j): (t, s) for i, j, t, s in
               pool.imap_unordered(extract, jobs, chunksize=4)}
    del jobs
    for p in pages:
        p["text"], p["extract_status"] = got[(p["interaction_id"], p["page_idx"])]
    passages = b.build_passages(questions, pages)
    pl.DataFrame(questions, infer_schema_length=None).write_parquet(
        out / "crag-questions.parquet")
    pl.DataFrame(pages, infer_schema_length=None).write_parquet(
        out / "crag-pages.parquet")
    pl.DataFrame(passages, infer_schema_length=None).write_parquet(
        out / "crag-passages.parquet")
    status = Counter(p["extract_status"] for p in pages)
    words = sorted(len(p["text"].split()) for p in pages)
    man = dict(
        source=Path(src).name, source_sha256=sha256_stream(src),
        python=sys.version.split()[0], trafilatura=trafilatura.__version__,
        lxml=__import__("lxml").__version__, polars=pl.__version__,
        extract_kwargs=EXTRACT_KW, filter=dict(
            static_or_dynamic="static", question_type=TYPES,
            answer_not="invalid question", max_answer_words=MAX_ANSWER_WORDS),
        chunking=dict(max_words=b.CHUNK_MAX_WORDS, max_chars=b.CHUNK_MAX_CHARS,
                      min_keep=b.CHUNK_MIN_KEEP,
                      max_chunks_per_page=b.MAX_CHUNKS_PER_PAGE),
        scanned=c["scanned"], questions=len(questions), pages=len(pages),
        extract_status=dict(status),
        page_words=dict(median=words[len(words) // 2],
                        p90=words[int(0.9 * len(words))], max=words[-1]),
        passages=dict(Counter(p["kind"] for p in passages)),
        passages_sha256=hashlib.sha256(
            b.passages_payload(passages).encode()).hexdigest(),
        outputs={f.name: b.sha256_file(f) for f in sorted(out.glob("crag-*.parquet"))},
        seconds=dict(scan=round(t_scan), total=round(time.time() - t0)))
    (out / "crag-prep-manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: man[k] for k in ("questions", "pages", "extract_status",
                                          "page_words", "passages", "seconds")},
                     indent=1), flush=True)


if __name__ == "__main__":
    main()
