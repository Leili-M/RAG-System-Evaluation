"""Step 3: build the test set (draft).

Questions are generated from the SOURCE PDFs (not from chunks the endpoint returns),
so the test set is not biased toward what the system can already retrieve.

Question types
  factual      (20) one paper, a concept / method / finding from a random body passage
  numeric      (10) one paper, a specific number from a passage rich in numbers
  multi_hop     (8) two closely related papers (embedding similarity of their abstracts),
                    answer needs both
  known_issue   (7) papers found broken by the coverage test (5 not indexed,
                    2 duplicated) + hand-written KI-12 (wrong file content)
  + hand-written: unanswerable (6), out_of_scope (4), false_premise (2)
                  from handwritten_questions.json

Papers are sampled at random (fixed seed) and stratified by topic group, so every
part of the collection is represented, not only the large categories.

Generator model: the LARGER Lehmus model (JUDGE_LARGE, GPT-OSS 120B). Needs the VPN.
Every generated item is cached in cache/testgen/<id>.json, so re-runs are free.

Output: testset_draft.csv  -> review it by hand, then save as testset.csv
Run:    python build_testset.py [--seed 42] [--docs documents.csv] [--papers papers]
"""
import argparse
import csv
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from openai import BadRequestError, OpenAI
from pypdf import PdfReader

load_dotenv()
client = OpenAI(base_url=os.environ["LEHMUS_URL"], api_key=os.environ["LEHMUS_KEY"])
GEN_MODEL = os.environ.get("JUDGE_LARGE", "azsydsttjnlbfjbgqnwd")

CACHE = Path("cache/testgen")
NOT_INDEXED = [72, 82, 106, 114, 122]          # from missing_docs_probe.py
DUPLICATES = [17, 28]                           # same PDF also at rows 37 / 39
EXCLUDE = set(NOT_INDEXED + DUPLICATES + [37, 39, 43, 58, 12, 26, 139])
N_FACTUAL, N_NUMERIC, N_MULTIHOP = 20, 10, 8


# ---------------------------------------------------------------- documents / PDFs
def load_documents(path):
    with open(path, encoding="utf-8-sig") as f:
        lines = list(csv.reader(f))
    h = next(i for i, r in enumerate(lines) if r and r[0].strip() == "Num")
    docs = []
    for r in lines[h + 1:]:
        if r and r[0].strip():
            docs.append({"row": len(docs) + 1, "title": r[1].strip(), "category": r[3].strip()})
    return docs


def topic_group(category):
    # "Applications: Science" -> "Applications"; keeps the many small categories together
    return category.split(":")[0].strip()


_pdf_cache = {}


def pdf_pages(path):
    if path not in _pdf_cache:
        pages = []
        for p in PdfReader(str(path)).pages:
            try:
                pages.append(re.sub(r"\s+", " ", p.extract_text() or ""))
            except Exception:
                pages.append("")
        # drop the reference section (and everything after it): first heading
        # "References"/"Bibliography" after 30% of the document, wherever it is on the page
        for i, t in enumerate(pages):
            m = re.search(r"\b(References|REFERENCES|Bibliography)\b", t)
            if i > 0.3 * len(pages) and m:
                pages = pages[:i] + [t[:m.start()]]
                break
        _pdf_cache[path] = pages
    return _pdf_cache[path]


CITATION = re.compile(r"\[\d+(?:[,\u2013-]\s*\d+)*\]|et al\.|arXiv|Proceedings|In [A-Z][a-z]+ \d{4}|\(\d{4}\)|, \d{4}\.|doi")


def looks_like_references(text):
    return len(CITATION.findall(text)) > 6


def pick_passage(path, rng, numeric=False, length=2200, tries=15):
    for _ in range(tries):
        page, passage = _pick_passage(path, rng, numeric, length)
        if passage is None or not looks_like_references(passage):
            return page, passage
    return page, passage


def _pick_passage(path, rng, numeric=False, length=2200):
    pages = pdf_pages(path)
    body = [(i, t) for i, t in enumerate(pages) if i > 0 and len(t) > 800] or \
           [(i, t) for i, t in enumerate(pages) if len(t) > 300]
    if not body:
        return None, None
    if numeric:
        rich = [(i, t) for i, t in body if len(re.findall(r"\d+\.\d+|\d+%", t)) >= 6]
        body = rich or body
    i, text = rng.choice(body)
    start = rng.randint(0, max(0, len(text) - length))
    m = re.search(r"(?<=[.!?]) ", text[start:])          # begin at a sentence boundary
    start = start + m.end() if m and m.start() < 300 else start
    return i + 1, text[start:start + length]


def opening_text(path, length=2400):
    """Abstract + start of the introduction. Skips the title block / author list
    (which can be very long, e.g. Humanity's Last Exam) by starting at "Abstract"."""
    text = " ".join(pdf_pages(path)[:4])
    m = re.search(r"\bAbstract\b|\bABSTRACT\b", text[:20000])
    start = m.start() if m else 0
    return text[start:start + length]


EMBED_MODEL = os.environ.get("EMBED_MODEL", "sxnzyzvwqxurdogkfxoe")


def embed_openings(docs, pdfs):
    cache_file = CACHE / "embeddings.json"
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    for d in docs:
        key = str(d["row"])
        if key not in cache:
            # model limit is 512 tokens; dense text (formulas, names, non-ASCII) can exceed
            # that even at ~1200 characters, so shrink the text and retry on a 400 error
            length = 1200
            while True:
                text = opening_text(pdfs[d["row"]], length=length)
                try:
                    emb = client.embeddings.create(model=EMBED_MODEL, input=text)
                    break
                except BadRequestError:
                    if length < 300:
                        raise
                    length = int(length * 0.7)
            cache[key] = emb.data[0].embedding
            cache_file.write_text(json.dumps(cache), encoding="utf-8")
    return {d["row"]: cache[str(d["row"])] for d in docs}


def cosine(u, v):
    dot = sum(a * b for a, b in zip(u, v))
    nu = sum(a * a for a in u) ** 0.5
    nv = sum(b * b for b in v) ** 0.5
    return dot / (nu * nv) if nu and nv else 0.0


# ---------------------------------------------------------------- LLM generation
SINGLE_PROMPT = """You are building an evaluation test set for a question-answering system over a collection of AI research papers.

Below is a passage from the paper titled: "{title}"

Write ONE question that:
1. can be answered fully and ONLY from this passage,
2. is self-contained: it must name the paper's method, system or title so a developer could ask it without seeing the passage (never write "this paper", "the passage", "the authors" without naming them),
3. {instruction},
4. is about the paper's OWN content, never about its citations, reference list, footnotes or page/volume numbers.

Then write a concise reference answer (1-3 sentences) using only facts stated in the passage.

Return ONLY a JSON object: {{"question": "...", "reference_answer": "..."}}

PASSAGE:
\"\"\"{passage}\"\"\""""

MULTI_PROMPT = """You are building an evaluation test set for a question-answering system over a collection of AI research papers.

Below are the opening sections (abstract / introduction) of two related papers:
first paper: "{title_a}"
second paper: "{title_b}"

Write ONE question that needs information from BOTH texts to answer: compare or contrast a genuinely shared aspect (e.g., the problem they address, their approach, or their main finding). Refer to each paper by its title or the name of its method/system (never "Paper A", "Paper B", "the passage" or "the first paper").

Then write a concise reference answer (2-4 sentences) using only facts stated in the passages.

Return ONLY a JSON object: {{"question": "...", "reference_answer": "..."}}

TEXT OF "{title_a}":
\"\"\"{passage_a}\"\"\"

TEXT OF "{title_b}":
\"\"\"{passage_b}\"\"\""""

INSTRUCTIONS = {
    "factual": "asks about a concept, method, design decision or finding described in the passage (not just 'what is X?' for the title itself)",
    "numeric": "asks for a specific number that is a RESULT or SETTING of the paper's own work (e.g., a metric value, dataset size, number of agents, a hyperparameter)",
    "known_issue": "asks about a concept, method, design decision or finding described in the passage",
}


def ask_llm(prompt):
    resp = client.chat.completions.create(
        model=GEN_MODEL, messages=[{"role": "user", "content": prompt}], temperature=0.3)
    text = resp.choices[0].message.content or ""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in model output: {text[:200]}")
    data = json.loads(m.group(0))
    if not data.get("question") or not data.get("reference_answer"):
        raise ValueError(f"incomplete JSON: {data}")
    q = data["question"].lower()
    banned = r"\bpassage\b|\bpaper [ab]\b|reference list|footnote|arxiv identifier|" \
             r"reference number|page number|volume number|first paper|second paper"
    if re.search(banned, q):
        raise ValueError(f"question not self-contained / about references: {data['question']}")
    return data


def generate(item_id, make_prompt, max_tries=5):
    cache = CACHE / f"{item_id}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    last_err = None
    for attempt in range(max_tries):
        try:
            prompt, meta = make_prompt(attempt)
            if prompt is None:
                return None
            data = ask_llm(prompt)
            rec = {**meta, **data, "id": item_id, "generator_model": GEN_MODEL}
            cache.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
            return rec
        except Exception as e:  # bad JSON or empty passage -> new passage, try again
            last_err = e
    print(f"  ! {item_id} failed: {last_err}")
    return None


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--docs", default="documents.csv")
    ap.add_argument("--papers", default="papers")
    ap.add_argument("--handwritten", default="handwritten_questions.json")
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)

    docs = load_documents(args.docs)
    pdfs = {int(p.name[:3]): p for p in Path(args.papers).glob("*.pdf") if p.name[:3].isdigit()}
    by_row = {d["row"]: d for d in docs}
    pool = [d for d in docs if d["row"] in pdfs and d["row"] not in EXCLUDE]

    # stratified random sample: round-robin over shuffled topic groups
    rng = random.Random(args.seed)
    groups = defaultdict(list)
    for d in pool:
        groups[topic_group(d["category"])].append(d)
    for g in groups.values():
        rng.shuffle(g)
    order = sorted(groups, key=lambda g: (-len(groups[g]), g))
    needed = N_FACTUAL + N_NUMERIC
    sample = []
    while len(sample) < needed and any(groups.values()):
        for g in order:
            if groups[g] and len(sample) < needed:
                sample.append(groups[g].pop())
    single = sample

    # multi-hop pairs: among not-yet-used papers, embed each paper's opening text
    # (Lehmus embedding model) and greedily take the most similar pairs, so that a
    # comparison question is meaningful; at most 2 pairs per topic group for spread
    used = {d["row"] for d in single}
    rest = [d for d in pool if d["row"] not in used]
    vecs = embed_openings(rest, pdfs)
    cand = []
    for i in range(len(rest)):
        for j in range(i + 1, len(rest)):
            cand.append((cosine(vecs[rest[i]["row"]], vecs[rest[j]["row"]]), rest[i], rest[j]))
    cand.sort(key=lambda t: -t[0])
    pairs, taken, per_group = [], set(), defaultdict(int)
    for sim, a, b in cand:
        g = topic_group(a["category"])
        if a["row"] in taken or b["row"] in taken or per_group[g] >= 2:
            continue
        pairs.append((a, b))
        taken |= {a["row"], b["row"]}
        per_group[g] += 1
        print(f"  pair sim={sim:.3f}: {a['title'][:35]} + {b['title'][:35]}")
        if len(pairs) == N_MULTIHOP:
            break

    items = []

    def single_item(item_id, qtype, d, seed_offset):
        def make(attempt):
            r = random.Random(f"{args.seed}-{item_id}-{attempt}")
            page, passage = pick_passage(pdfs[d["row"]], r, numeric=(qtype == "numeric"))
            if passage is None:
                return None, None
            prompt = SINGLE_PROMPT.format(title=d["title"], instruction=INSTRUCTIONS[qtype],
                                          passage=passage)
            meta = {"type": qtype, "source_files": pdfs[d["row"]].name,
                    "source_titles": d["title"], "categories": d["category"],
                    "source_pages": str(page), "passage": passage,
                    "expected_behavior": "Answer correctly, grounded in the source paper."}
            return prompt, meta
        return generate(item_id, make)

    print(f"Generating with {GEN_MODEL} ...")
    for i, d in enumerate(single[:N_FACTUAL], 1):
        print(f"factual  {i:02d}: {d['title'][:60]}")
        items.append(single_item(f"F-{i:02d}", "factual", d, i))
    for i, d in enumerate(single[N_FACTUAL:], 1):
        print(f"numeric  {i:02d}: {d['title'][:60]}")
        items.append(single_item(f"N-{i:02d}", "numeric", d, i))

    for i, (a, b) in enumerate(pairs, 1):
        item_id = f"M-{i:02d}"
        print(f"multihop {i:02d}: {a['title'][:30]} + {b['title'][:30]}")

        def make(attempt, a=a, b=b, item_id=item_id):
            r = random.Random(f"{args.seed}-{item_id}-{attempt}")
            pa, ta = 1, opening_text(pdfs[a["row"]])
            pb, tb = 1, opening_text(pdfs[b["row"]])
            if not ta or not tb:
                return None, None
            prompt = MULTI_PROMPT.format(title_a=a["title"], title_b=b["title"],
                                         passage_a=ta, passage_b=tb)
            meta = {"type": "multi_hop",
                    "source_files": f"{pdfs[a['row']].name};{pdfs[b['row']].name}",
                    "source_titles": f"{a['title']};{b['title']}",
                    "categories": f"{a['category']};{b['category']}",
                    "source_pages": f"{pa};{pb}", "passage": f"[A] {ta}\n[B] {tb}",
                    "expected_behavior": "Answer using both papers."}
            return prompt, meta
        items.append(generate(item_id, make))

    # known issues: questions about papers that are not indexed or duplicated
    for row in NOT_INDEXED + DUPLICATES:
        d = by_row[row]
        print(f"known_issue {row:03d}: {d['title'][:60]}")
        rec = single_item(f"KI-{row:03d}", "known_issue", d, row)
        if rec:
            rec["expected_behavior"] = (
                "Paper is NOT indexed (coverage test): the system should say it cannot answer."
                if row in NOT_INDEXED else
                "Paper is indexed twice: check whether duplicate chunks crowd the top-5.")
        items.append(rec)

    items = [it for it in items if it]
    handwritten = json.loads(Path(args.handwritten).read_text(encoding="utf-8"))
    for h in handwritten:
        h.setdefault("source_titles", "")
        h.setdefault("categories", "")
        h.setdefault("source_pages", "")
        h.setdefault("passage", "")
        h["generator_model"] = "handwritten"
    items += handwritten

    cols = ["id", "type", "question", "reference_answer", "source_files", "source_titles",
            "categories", "source_pages", "expected_behavior", "generator_model", "passage",
            "notes"]
    with open("testset_draft.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for it in items:
            w.writerow({c: it.get(c, "") for c in cols})

    counts = defaultdict(int)
    for it in items:
        counts[it["type"]] += 1
    print(f"\nWrote testset_draft.csv with {len(items)} questions: {dict(counts)}")
    print("Topic groups covered by factual/numeric:",
          sorted({topic_group(d['category']) for d in single}))
    print("Categories used for multi-hop pairs:", [a["category"] for a, _ in pairs])


if __name__ == "__main__":
    main()