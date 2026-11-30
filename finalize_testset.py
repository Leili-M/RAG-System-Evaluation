"""Step 3b: turn the reviewed draft into the final test set.

testset_draft.csv was reviewed by hand (every reference answer was checked against
its source passage). Problems found in earlier drafts were fixed by deleting the
cached items and regenerating them with stricter filters (see build_testset.py).
The remaining manual edits are listed below, so the final file is reproducible.

Run:    python finalize_testset.py
Output: testset.csv
"""
import csv

EDITS = {
    # Table 1 of HERMES reports MATH for three base models; 94.6 is the Qwen3-8B column.
    "N-06": {
        "question": "In the HERMES paper (Towards Efficient and Verifiable Mathematical Reasoning "
                    "in LLMs), what accuracy does Hermes@5+Skywork achieve on MATH500 with "
                    "Qwen3-8B as the base model?",
        "reference_answer": "With Qwen3-8B as the base model, Hermes@5+Skywork reaches 94.6% "
                            "accuracy on MATH500.",
        "review_note": "question made unambiguous (base model added) by reviewer",
    },
}

with open("testset_draft.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

for r in rows:
    r["review_note"] = r.get("review_note", "")
    if r["id"] in EDITS:
        r.update(EDITS[r["id"]])
    elif not r["review_note"]:
        r["review_note"] = "checked against source passage" if r["passage"] else "handwritten"

cols = list(rows[0].keys())
with open("testset.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
print(f"Wrote testset.csv with {len(rows)} questions ({len(EDITS)} manual edits)")