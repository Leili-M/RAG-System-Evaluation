"""Step 5: evaluate the endpoint's answers with Ragas (LLM-as-a-judge).

Input : testset.csv (questions, references) + raw/answers/<id>.json (answers + retrieved chunks)
Judge : Lehmus models via the OpenAI-compatible API (needs the university VPN)
          --judge large  -> GPT-OSS 120B  (main judge)
          --judge small  -> Gemma4 26B    (second judge, to check judge agreement)
Embeddings: Lehmus embedding model (only ResponseRelevancy needs it)

Metrics (and why) - see README for the full reasoning:
  faithfulness                 generation: is every claim in the answer supported by the chunks?
  answer_relevancy             generation: does the answer address the question?
  context_precision            retrieval : are the relevant chunks ranked high?   (needs reference)
  context_recall               retrieval : do the chunks contain what the reference needs? (needs reference)
  factual_correctness          end-to-end: does the answer agree with the reference answer?

Only questions WITH a reference answer from the papers are scored here
(factual, numeric, multi_hop, known_issue, false_premise). Unanswerable / out-of-scope
questions are checked for correct abstention in behaviour_check.py instead, because
reference-based Ragas metrics are not meaningful for them.

Output (skipped if it already exists; use --force to recompute):
  results/ragas_<judge>.csv          one row per question, one column per metric
  results/ragas_summary_<judge>.csv  mean / n per question type
Judge LLM calls are also cached on disk in cache/ragas_<judge>/ (if the Ragas version supports it).

Run:  python ragas_eval.py --judge large
      python ragas_eval.py --judge small --metrics faithfulness factual_correctness
"""
import argparse
import csv
import json
import os
import warnings
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

warnings.filterwarnings("ignore", category=DeprecationWarning)
load_dotenv()



def _patch_langchain_community():
    """Compatibility shim. Ragas 0.4.3 imports VertexAI classes from langchain_community,
    which newer langchain-community releases no longer ship. Ragas only uses them for
    isinstance() checks, so harmless placeholder classes are enough. We never use Vertex AI."""
    import sys
    import types
    try:
        from langchain_community.chat_models.vertexai import ChatVertexAI  # noqa: F401
    except ImportError:
        mod = types.ModuleType("langchain_community.chat_models.vertexai")
        mod.ChatVertexAI = type("ChatVertexAI", (), {})
        sys.modules["langchain_community.chat_models.vertexai"] = mod
    try:
        from langchain_community.llms import VertexAI  # noqa: F401
    except ImportError:
        import langchain_community.llms as llms_mod
        llms_mod.VertexAI = type("VertexAI", (), {})


_patch_langchain_community()

from langchain_openai import ChatOpenAI, OpenAIEmbeddings  # noqa: E402
from ragas import EvaluationDataset, RunConfig, evaluate  # noqa: E402
from ragas.embeddings import LangchainEmbeddingsWrapper  # noqa: E402
from ragas.llms import LangchainLLMWrapper  # noqa: E402
from ragas.metrics import (  # noqa: E402
    FactualCorrectness,
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)

SCORED_TYPES = {"factual", "numeric", "multi_hop", "known_issue", "false_premise"}


def build_judge(which):
    model = os.environ["JUDGE_LARGE"] if which == "large" else os.environ["JUDGE_SMALL"]
    chat = ChatOpenAI(model=model, base_url=os.environ["LEHMUS_URL"],
                      api_key=os.environ["LEHMUS_KEY"], temperature=0, max_tokens=4096,
                      timeout=300)
    cache = None
    try:  # disk cache for judge calls (available in recent Ragas versions)
        from ragas.cache import DiskCacheBackend
        cache = DiskCacheBackend(cache_dir=f"cache/ragas_{which}")
    except Exception:
        pass
    llm = LangchainLLMWrapper(chat, cache=cache) if cache else LangchainLLMWrapper(chat)
    emb = LangchainEmbeddingsWrapper(OpenAIEmbeddings(
        model=os.environ["EMBED_MODEL"], base_url=os.environ["LEHMUS_URL"],
        api_key=os.environ["LEHMUS_KEY"],
        check_embedding_ctx_length=False))  # send plain strings, not tiktoken ids
    return model, llm, emb


def load_samples(testset_path):
    with open(testset_path, encoding="utf-8") as f:
        tests = [t for t in csv.DictReader(f)
                 if t["type"] in SCORED_TYPES and t["reference_answer"].strip()]
    samples, meta = [], []
    for t in tests:
        rec = json.loads(Path(f"raw/answers/{t['id']}.json").read_text(encoding="utf-8"))
        resp = rec["response"]
        answer = resp["choices"][0]["message"]["content"]
        contexts = [c["text"] for c in resp.get("contexts", [])] or [""]
        samples.append({"user_input": t["question"], "response": answer,
                        "retrieved_contexts": contexts, "reference": t["reference_answer"]})
        meta.append({"id": t["id"], "type": t["type"]})
    return samples, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=["large", "small"], default="large")
    ap.add_argument("--metrics", nargs="+", default=["faithfulness", "answer_relevancy",
                    "context_precision", "context_recall", "factual_correctness"])
    ap.add_argument("--testset", default="testset.csv")
    ap.add_argument("--limit", type=int, default=None, help="only first N questions (try-out)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    suffix = args.judge + (f"_first{args.limit}" if args.limit else "")
    out = Path(f"results/ragas_{suffix}.csv")
    if out.exists() and not args.force:
        print(f"{out} exists - not re-running (use --force). Summary:")
        print(pd.read_csv(f"results/ragas_summary_{suffix}.csv").to_string(index=False))
        return

    model, llm, emb = build_judge(args.judge)
    all_metrics = {
        "faithfulness": Faithfulness(),
        # strictness=1: the Lehmus API returns only 1 completion per call (n>1 is ignored),
        # so we make that explicit instead of silently falling back from the default 3
        "answer_relevancy": ResponseRelevancy(strictness=1),
        "context_precision": LLMContextPrecisionWithReference(),
        "context_recall": LLMContextRecall(),
        "factual_correctness": FactualCorrectness(),
    }
    metrics = [all_metrics[m] for m in args.metrics]

    samples, meta = load_samples(args.testset)
    if args.limit:
        samples, meta = samples[: args.limit], meta[: args.limit]
    print(f"Judge: {model} | {len(samples)} questions | metrics: {args.metrics}")

    result = evaluate(dataset=EvaluationDataset.from_list(samples), metrics=metrics,
                      llm=llm, embeddings=emb,
                      run_config=RunConfig(max_workers=args.workers, timeout=600, max_retries=3))

    df = result.to_pandas()
    df.insert(0, "id", [m["id"] for m in meta])
    df.insert(1, "type", [m["type"] for m in meta])
    df["judge_model"] = model
    Path("results").mkdir(exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")

    score_cols = [c for c in df.columns if c not in
                  {"id", "type", "user_input", "response", "retrieved_contexts", "reference",
                   "judge_model"}]
    rows = []
    for typ, g in list(df.groupby("type")) + [("ALL", df)]:
        row = {"type": typ, "n": len(g)}
        for c in score_cols:
            row[c] = round(g[c].mean(), 3)               # NaN (judge failure) ignored
            row[c + "_nan"] = int(g[c].isna().sum())
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(f"results/ragas_summary_{suffix}.csv", index=False)
    print(summary.to_string(index=False))
    print(f"\nPer-question scores: {out}")


if __name__ == "__main__":
    main()