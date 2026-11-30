"""Step 4: ask the endpoint every test-set question ONCE and store the raw responses.

Uses /v1/chat/completions only: its response already contains the answer AND the
retrieved chunks ("contexts"), which are identical to /v1/context (checked in the
connection test). This halves the number of endpoint requests.

Output:
  raw/answers/<id>.json   - raw request + response + latency (cached; never re-requested)
  results/answers.csv     - one row per question: answer, retrieved sources, whether the
                            expected source paper was retrieved, latency, token usage
Run:  python collect_answers.py [--testset testset.csv]
Cost: one endpoint request per question (58).
"""
import argparse
import csv
import importlib.util
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

# re-use the retry helper (waits on 429/502, never loops fast)
_spec = importlib.util.spec_from_file_location("cov", Path(__file__).with_name("coverage_test.py"))
cov = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cov)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default="testset.csv")
    args = ap.parse_args()

    with open(args.testset, encoding="utf-8") as f:
        tests = list(csv.DictReader(f))
    raw_dir = Path("raw/answers")
    raw_dir.mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    rows, new = [], 0
    for t in tests:
        cache = raw_dir / f"{t['id']}.json"
        if cache.exists():
            rec = json.loads(cache.read_text(encoding="utf-8"))
        else:
            body = {"messages": [{"role": "user", "content": t["question"]}]}
            status, latency, data, tries = cov.post_with_retry("/v1/chat/completions", body)
            rec = {"id": t["id"], "route": "/v1/chat/completions", "request": body,
                   "status": status, "latency_s": latency, "tries": tries, "response": data}
            cache.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
            new += 1
            time.sleep(0.5)

        resp = rec["response"] if isinstance(rec["response"], dict) else {}
        choice = (resp.get("choices") or [{}])[0]
        answer = (choice.get("message") or {}).get("content", "")
        ctxs = resp.get("contexts", [])
        sources = [c.get("source", "") for c in ctxs]
        expected = [s[:6] for s in t["source_files"].split(";") if s.strip()]  # "123 - "
        found = [e for e in expected if any(src.startswith(e) for src in sources)]
        usage = resp.get("usage", {})
        rows.append({
            "id": t["id"], "type": t["type"], "question": t["question"], "answer": answer,
            "status": rec["status"], "finish_reason": choice.get("finish_reason", ""),
            "n_contexts": len(ctxs), "distinct_sources": len(set(sources)),
            "retrieved_sources": ";".join(sources),
            "expected_sources": len(expected), "expected_sources_retrieved": len(found),
            "latency_s": round(rec["latency_s"], 3),
            "prompt_tokens": usage.get("prompt_tokens", ""),
            "completion_tokens": usage.get("completion_tokens", ""),
        })
        print(f"{t['id']:8s} {rec['status']}  {rec['latency_s']:.2f}s  "
              f"src {len(found)}/{len(expected)}  {answer[:70]!r}")

    with open("results/answers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nNew endpoint requests this run: {new}")
    lat = [r["latency_s"] for r in rows if r["status"] == 200]
    if lat:
        lat.sort()
        print(f"Latency chat (s): median={statistics.median(lat):.2f}  "
              f"p90={lat[int(0.9 * len(lat))]:.2f}  max={lat[-1]:.2f}")
    by_type = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["expected_sources"]:
            by_type[r["type"]][0] += r["expected_sources_retrieved"]
            by_type[r["type"]][1] += r["expected_sources"]
    print("Expected source paper retrieved in top-5, per type:")
    for k, (a, b) in by_type.items():
        print(f"  {k:12s} {a}/{b}")
    print("Details: results/answers.csv")


if __name__ == "__main__":
    main()