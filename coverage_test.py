"""Step 2: document coverage test (system test, black-box).

For every document in the official list (documents.csv), send the paper TITLE as a
query to the retrieval-only route (/v1/context) and check whether a chunk from that
paper appears in the top-5 results.

Why: tells XYZ Inc. whether every document in their list is actually indexed and
findable. Also gives ~180 latency measurements for free.

Output:
  raw/coverage/NNN.json   - raw response per document (cached; re-runs do not re-request)
  results/coverage.csv    - one row per document: found?, rank, top source, score, latency

Run:  python 01_coverage_test.py [--docs documents.csv] [--papers papers] [--limit N]
Cost: ~183 endpoint requests (sequential, one at a time).
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()
ENDPOINT_URL = os.environ["ENDPOINT_URL"].rstrip("/")
HEADERS = {"Authorization": f"Bearer {os.environ['ENDPOINT_KEY']}",
           "Content-Type": "application/json"}


def post_with_retry(route, body, max_tries=4):
    """POST once; on 429/502/timeouts wait (5s, 10s, 20s) and retry. Never loops fast."""
    for attempt in range(max_tries):
        t0 = time.perf_counter()
        try:
            r = requests.post(f"{ENDPOINT_URL}{route}", headers=HEADERS, json=body, timeout=120)
            latency = time.perf_counter() - t0
            if r.status_code in (429, 502, 503, 504) and attempt < max_tries - 1:
                wait = 5 * 2 ** attempt
                print(f"  HTTP {r.status_code}, waiting {wait}s before retry")
                time.sleep(wait)
                continue
            try:
                data = r.json()
            except ValueError:
                data = r.text
            return r.status_code, latency, data, attempt + 1
        except requests.RequestException as e:
            if attempt == max_tries - 1:
                return None, time.perf_counter() - t0, str(e), attempt + 1
            time.sleep(5 * 2 ** attempt)


def load_documents(path):
    """documents.csv has a title line before the header; row index = file number."""
    with open(path, encoding="utf-8-sig") as f:
        lines = list(csv.reader(f))
    header_idx = next(i for i, r in enumerate(lines) if r and r[0].strip() == "Num")
    docs = []
    for r in lines[header_idx + 1:]:
        if r and r[0].strip():
            docs.append({"row": len(docs) + 1, "num": r[0].strip(), "title": r[1].strip(),
                         "url": r[2].strip(), "category": r[3].strip()})
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="documents.csv")
    ap.add_argument("--papers", default="papers")
    ap.add_argument("--limit", type=int, default=None, help="only first N docs (for testing)")
    args = ap.parse_args()

    docs = load_documents(args.docs)[: args.limit]
    pdfs = {int(p.name[:3]): p.name for p in Path(args.papers).glob("*.pdf") if p.name[:3].isdigit()}
    raw_dir = Path("raw/coverage")
    raw_dir.mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    rows, new_requests = [], 0
    for d in docs:
        prefix = f"{d['row']:03d} - "
        cache = raw_dir / f"{d['row']:03d}.json"
        if cache.exists():
            rec = json.loads(cache.read_text(encoding="utf-8"))
        else:
            body = {"query": d["title"]}
            status, latency, data, tries = post_with_retry("/v1/context", body)
            rec = {"route": "/v1/context", "request": body, "status": status,
                   "latency_s": latency, "tries": tries, "response": data}
            cache.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
            new_requests += 1
            time.sleep(0.5)  # be gentle with the endpoint

        ctxs = rec["response"].get("contexts", []) if isinstance(rec["response"], dict) else []
        sources = [c.get("source", "") for c in ctxs]
        hits = [i + 1 for i, s in enumerate(sources) if s.startswith(prefix)]
        rows.append({
            "row": d["row"], "num": d["num"], "title": d["title"], "category": d["category"],
            "url_domain": d["url"].split("/")[2] if "//" in d["url"] else d["url"],
            "pdf_in_zip": d["row"] in pdfs,
            "status": rec["status"],
            "found_in_top5": bool(hits),
            "rank": hits[0] if hits else "",
            "hits_in_top5": len(hits),
            "distinct_sources_top5": len(set(sources)),
            "top1_source": sources[0] if sources else "",
            "top1_score": round(ctxs[0]["score"], 4) if ctxs else "",
            "latency_s": round(rec["latency_s"], 3),
        })
        mark = "OK " if hits else "-- "
        print(f"{mark}{d['row']:03d} rank={rows[-1]['rank'] or '-'}  {d['title'][:70]}")

    with open("results/coverage.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    found = sum(r["found_in_top5"] for r in rows)
    lat = sorted(r["latency_s"] for r in rows if r["status"] == 200)
    print(f"\nNew endpoint requests this run: {new_requests}")
    print(f"Found in top-5: {found}/{len(rows)}")
    print(f"Not in zip: {[r['row'] for r in rows if not r['pdf_in_zip']]}")
    print(f"Not found: {[r['row'] for r in rows if not r['found_in_top5']]}")
    if lat:
        print(f"Latency (s): median={lat[len(lat)//2]:.2f}  p90={lat[int(len(lat)*0.9)]:.2f}  max={lat[-1]:.2f}")
    print("Details: results/coverage.csv")


if __name__ == "__main__":
    main()