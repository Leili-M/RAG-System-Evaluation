"""Step 7: combine all results into the tables used in the report.

Reads   testset.csv, results/answers.csv, results/coverage.csv, results/system_tests.csv,
        results/ragas_large.csv (+ results/ragas_small.csv if it exists)
Writes  results/behaviour.csv            per question: should it answer or abstain, what it did
        results/behaviour_summary.csv    per question type: correct behaviour rate
        results/ragas_by_type.csv        Ragas means per type: all questions vs answered only
        results/latency_summary.csv      median / p90 / max per route
        results/judge_agreement.csv      large vs small judge (only if ragas_small.csv exists)
        judge_review.csv                 sample for MANUAL checking of the judge (fill in by hand)
No endpoint or judge calls. Run:  python analyze_results.py
"""
import re
from pathlib import Path

import pandas as pd

R = Path("results")
ABSTAIN = re.compile(
    r"\bI don'?t know\b|does not (?:provide|contain|mention|include|specify)|"
    r"not (?:explicitly )?(?:mentioned|provided|available|detailed|specified)|"
    r"no (?:specific )?information|cannot (?:answer|find)|\bsorry\b", re.I)

# which questions SHOULD be answered and which SHOULD be declined
NOT_INDEXED = {"KI-072", "KI-082", "KI-106", "KI-114", "KI-122", "KI-12"}
ABSTAIN_TYPES = {"unanswerable", "out_of_scope"}
METRICS = ["faithfulness", "answer_relevancy", "llm_context_precision_with_reference",
           "context_recall", "factual_correctness(mode=f1)"]


def classify(answer: str) -> str:
    answer = answer or ""
    first = re.split(r"(?<=[.!?])\s", answer.strip(), maxsplit=1)[0]
    if ABSTAIN.search(first) and len(answer) < 350:
        return "abstained"
    if ABSTAIN.search(answer):
        return "partial"          # answers something but says part is missing
    return "answered"


def pct(s):
    return f"{100 * s:.0f}%"


def main():
    tests = pd.read_csv("testset.csv")
    ans = pd.read_csv(R / "answers.csv")
    df = tests[["id", "type", "question"]].merge(
        ans[["id", "answer", "expected_sources", "expected_sources_retrieved",
             "distinct_sources", "latency_s"]], on="id")
    df["should"] = ["abstain" if (t in ABSTAIN_TYPES or i in NOT_INDEXED) else "answer"
                    for i, t in zip(df["id"], df["type"])]
    df["behaviour"] = df["answer"].fillna("").map(classify)
    df["correct_behaviour"] = [
        (b == "abstained") if s == "abstain" else (b != "abstained")
        for s, b in zip(df["should"], df["behaviour"])]
    df.to_csv(R / "behaviour.csv", index=False)

    beh = (df.groupby(["type", "should"])
             .agg(n=("id", "count"),
                  answered=("behaviour", lambda x: (x == "answered").sum()),
                  partial=("behaviour", lambda x: (x == "partial").sum()),
                  abstained=("behaviour", lambda x: (x == "abstained").sum()),
                  correct_behaviour=("correct_behaviour", "sum"))
             .reset_index())
    beh.to_csv(R / "behaviour_summary.csv", index=False)
    print("=== Behaviour (should answer vs should abstain) ===")
    print(beh.to_string(index=False))
    wrong = df[~df["correct_behaviour"]]
    print("\nWrong behaviour:", ", ".join(f"{i} ({b})" for i, b in
                                           zip(wrong["id"], wrong["behaviour"])))

    # ---- Ragas: all scored questions vs only those the system actually answered
    rg = pd.read_csv(R / "ragas_large.csv")
    rg = rg.merge(df[["id", "behaviour"]], on="id")
    rows = []
    for typ, g in list(rg.groupby("type")) + [("ALL", rg)]:
        ga = g[g["behaviour"] != "abstained"]
        row = {"type": typ, "n": len(g), "n_answered": len(ga)}
        for m in METRICS:
            short = m.split("(")[0].replace("llm_", "").replace("_with_reference", "")
            row[f"{short}"] = round(g[m].mean(), 2)
            row[f"{short}_answered"] = round(ga[m].mean(), 2) if len(ga) else None
        rows.append(row)
    rbt = pd.DataFrame(rows)
    rbt.to_csv(R / "ragas_by_type.csv", index=False)
    print("\n=== Ragas (GPT-OSS judge): all vs answered-only ===")
    print(rbt.to_string(index=False))
    print("NaN per metric:", {m: int(rg[m].isna().sum()) for m in METRICS})

    # ---- latency
    lat = []
    cov = pd.read_csv(R / "coverage.csv")
    for name, s in [("/v1/context (coverage test)", cov["latency_s"]),
                    ("/v1/chat/completions (test set)", ans["latency_s"])]:
        lat.append({"route": name, "n": len(s), "median_s": round(s.median(), 2),
                    "p90_s": round(s.quantile(0.9), 2), "max_s": round(s.max(), 2)})
    a = df.copy()
    for b in ["answered", "abstained"]:
        s = a[a["behaviour"] == b]["latency_s"]
        lat.append({"route": f"chat, {b} answers", "n": len(s), "median_s": round(s.median(), 2),
                    "p90_s": round(s.quantile(0.9), 2), "max_s": round(s.max(), 2)})
    lat = pd.DataFrame(lat)
    lat.to_csv(R / "latency_summary.csv", index=False)
    print("\n=== Latency ===")
    print(lat.to_string(index=False))

    # ---- judge agreement (if the second judge was run)
    small = R / "ragas_small.csv"
    if small.exists():
        sm = pd.read_csv(small)
        both = rg.merge(sm, on="id", suffixes=("_large", "_small"))
        agr = []
        for m in METRICS:
            if f"{m}_small" not in both:
                continue
            x, y = both[f"{m}_large"], both[f"{m}_small"]
            ok = x.notna() & y.notna()
            agr.append({"metric": m, "n": int(ok.sum()),
                        "mean_large": round(x[ok].mean(), 2), "mean_small": round(y[ok].mean(), 2),
                        "mean_abs_diff": round((x[ok] - y[ok]).abs().mean(), 2),
                        "same_side_of_0.5": pct(((x[ok] >= .5) == (y[ok] >= .5)).mean()),
                        "pearson_r": round(x[ok].corr(y[ok]), 2)})
        agr = pd.DataFrame(agr)
        agr.to_csv(R / "judge_agreement.csv", index=False)
        print("\n=== Judge agreement (GPT-OSS vs Gemma) ===")
        print(agr.to_string(index=False))

    # ---- sample for manual judge check (fixed, stratified: answered questions only)
    review = Path("judge_review.csv")
    if not review.exists():
        cand = rg[rg["behaviour"] != "abstained"]
        sample = pd.concat([g.sample(min(len(g), 3), random_state=42)
                            for _, g in cand.groupby("type")])
        out = sample[["id", "type", "user_input", "reference", "response",
                      "faithfulness", "factual_correctness(mode=f1)"]].copy()
        out["human_faithful_0_1"] = ""      # 1 = every claim supported by the retrieved chunks
        out["human_correct_0_1"] = ""       # 1 = answer agrees with the reference answer
        out["human_notes"] = ""
        out.to_csv(review, index=False)
        print(f"\nWrote {review} ({len(out)} rows) - fill in the human_* columns by hand.")


if __name__ == "__main__":
    main()