"""Step 2b: follow-up probe for documents NOT found by their title in coverage_test.py.

A title query can fail even if a paper is indexed (e.g., the title page was parsed badly).
So for each missing paper we take 3 distinctive sentences from the PDF itself
(beginning / middle / end) and query /v1/context with them. If none of the three
brings back a chunk from that paper, it is very likely NOT indexed.

Also reports how much text pypdf can extract (0 chars -> scanned / image-only PDF).

Output:
  raw/probe/NNN_k.json       - raw responses (cached)
  results/missing_probe.csv  - one row per probe sentence
Run:  python missing_docs_probe.py [--rows 12 72 82 106 114 122] [--papers papers]
Cost: 3 endpoint requests per document (18 for the default list).
"""
import argparse
import csv
import json
import re
import time
from pathlib import Path

from pypdf import PdfReader

# re-use the retry helper from coverage_test.py
import importlib.util
_spec = importlib.util.spec_from_file_location("cov", Path(__file__).with_name("coverage_test.py"))
cov = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cov)


def extract_sentences(pdf_path, n=3):
    reader = PdfReader(str(pdf_path))
    pages = []
    for p in reader.pages:
        try:
            pages.append(p.extract_text() or "")
        except Exception:
            pages.append("")
    total_chars = sum(len(t) for t in pages)
    # candidate sentences: plain prose, 120-260 chars, no URLs, mostly letters
    cands = []
    for pi, text in enumerate(pages):
        text = re.sub(r"\s+", " ", text)
        for s in re.split(r"(?<=[.!?])\s+", text):
            letters = sum(ch.isalpha() for ch in s)
            if 120 <= len(s) <= 260 and "http" not in s and letters / max(len(s), 1) > 0.75:
                cands.append((pi + 1, s.strip()))
    if not cands:
        return len(reader.pages), total_chars, []
    idx = sorted({0, len(cands) // 2, len(cands) - 1})[:n]  # beginning / middle / end
    return len(reader.pages), total_chars, [cands[i] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[12, 72, 82, 106, 114, 122])
    ap.add_argument("--papers", default="papers")
    args = ap.parse_args()

    raw_dir = Path("raw/probe")
    raw_dir.mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    out = []

    for row in args.rows:
        prefix = f"{row:03d} - "
        pdf = next(Path(args.papers).glob(f"{row:03d} - *.pdf"), None)
        if pdf is None:
            print(f"{row:03d}: no PDF in zip, skipping")
            continue
        n_pages, n_chars, sents = extract_sentences(pdf)
        print(f"\n{pdf.name[:70]}  pages={n_pages}  extracted_chars={n_chars}")
        if not sents:
            print("  no usable text extracted (scanned/image PDF?)")
            out.append({"row": row, "file": pdf.name, "pages": n_pages, "extracted_chars": n_chars,
                        "probe": "", "pdf_page": "", "query": "", "found_in_top5": "", "rank": "",
                        "top1_source": "", "top1_score": ""})
            continue
        for k, (page, sent) in enumerate(sents, 1):
            cache = raw_dir / f"{row:03d}_{k}.json"
            if cache.exists():
                rec = json.loads(cache.read_text(encoding="utf-8"))
            else:
                body = {"query": sent}
                status, latency, data, tries = cov.post_with_retry("/v1/context", body)
                rec = {"route": "/v1/context", "request": body, "status": status,
                       "latency_s": latency, "tries": tries, "response": data}
                cache.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
                time.sleep(0.5)
            ctxs = rec["response"].get("contexts", []) if isinstance(rec["response"], dict) else []
            sources = [c.get("source", "") for c in ctxs]
            hits = [i + 1 for i, s in enumerate(sources) if s.startswith(prefix)]
            print(f"  probe {k} (pdf p.{page}): {'FOUND rank ' + str(hits[0]) if hits else 'not found'}"
                  f"  | top1 = {sources[0][:50] if sources else '-'}")
            out.append({"row": row, "file": pdf.name, "pages": n_pages, "extracted_chars": n_chars,
                        "probe": k, "pdf_page": page, "query": sent, "found_in_top5": bool(hits),
                        "rank": hits[0] if hits else "", "top1_source": sources[0] if sources else "",
                        "top1_score": round(ctxs[0]["score"], 4) if ctxs else ""})

    with open("results/missing_probe.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print("\nDetails: results/missing_probe.csv")


if __name__ == "__main__":
    main()