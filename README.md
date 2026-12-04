# Evaluating LiteratureExplorer, a RAG system

This project is for an assignment in the AI Engineering course at the University of Oulu.

**Demo:** https://rag-system-evaluation-demo.streamlit.app/
**Report:** [report/](report/)

## What this project is about

The assignment had a small role-play behind it. I play a consultant on my first day at work. A client, "XYZ Inc.", has built LiteratureExplorer, a question-answering system over 183 research papers about AI engineering. A trainee uploaded the papers into a knowledge base and put an API in front of it. Before the company builds an app on top of it, they want to know if it is actually good. My job was to find out.

I could only use the system from the outside, the same way a user would. I had no access to its code, its settings or the knowledge base itself. That is called black-box testing.

## A few terms, explained simply

LiteratureExplorer is a **RAG** system (retrieval-augmented generation). When you ask it something, it does two things:

1. **Retrieval:** it searches the papers and picks the 5 most relevant short pieces of text. These pieces are called **chunks**, and a chunk is roughly one or two paragraphs.
2. **Generation:** a language model reads those 5 chunks and writes an answer from them.

You can think of it as a student who first looks things up in the library and then writes the answer from what they found. Things can go wrong in both steps. The student can bring back the wrong books, or misread the right ones.

To grade the answers I used **Ragas**, a library that turns answer quality into scores between 0 and 1. The grading itself is done by another, bigger language model, a setup usually called "LLM as a judge". I used five scores:

- **Context precision:** are the useful chunks at the top of the search results?
- **Context recall:** did the search bring back everything needed to answer?
- **Faithfulness:** is everything in the answer backed by the chunks? A low score means the model made things up (a "hallucination").
- **Answer relevancy:** does the answer actually respond to the question?
- **Factual correctness:** does the answer match the correct answer I prepared?

## How I did it

**1. Checked if all papers are really in the system.** I searched for the title of every paper on the official list. When a paper didn't come up, I tried again with three sentences copied from its PDF. If even that found nothing, the paper is not in the knowledge base.

**2. Wrote a test set of 58 questions.** I wanted questions that are fair and not only easy ones, so I generated them from the original PDFs and not from what the system already finds. The papers were picked at random from all 12 topics on the list. A language model drafted each question together with its correct answer, and I checked every answer against the source text. There are seven kinds of questions:

| Kind | How many | What it tests |
|---|---|---|
| factual | 20 | a method or result from one paper |
| numeric | 10 | a specific number, like a score or a dataset size |
| multi-hop | 8 | needs information from two related papers |
| known issue | 8 | papers I already knew were missing, duplicated or wrong |
| unanswerable | 6 | well-known papers that are not in the collection |
| out of scope | 4 | things like a cinnamon bun recipe |
| false premise | 2 | the question itself contains a wrong assumption |

For the last three kinds, a good system should say it doesn't know, refuse, or correct the question.

**3. Asked the system every question once** and saved the answers together with the chunks it used. Everything is in `raw/`, so the results can be checked without calling the system again.

**4. Graded the answers with Ragas.** The main judge was GPT-OSS 120B. Since a judge can also be wrong, I let a second, different model (Gemma 4) grade the same answers and compared the two.

**5. Tested the system itself:** response time, what happens with broken or invalid requests, whether it remembers the previous message in a conversation, whether it can be tricked with prompt injection, and whether it gives the same answer when asked twice.

In total this took about 290 requests to the system. The limit was 1,000.

## What I found

| | Result |
|---|---|
| Papers that can be found | 177 of 183 |
| Faithfulness (questions it answered) | 0.81 |
| Context recall (all questions) | 0.60 |
| Median time per answer | 1.06 s |

Ragas scores by question type (judge: GPT-OSS 120B):

| Type | n | Faithfulness | Relevancy | Ctx precision | Ctx recall | Factual corr. |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| factual | 20 | 0.86 | 0.82 | 0.47 | 0.70 | 0.44 |
| numeric | 10 | 0.40 | 0.67 | 0.54 | 0.60 | 0.30 |
| multi-hop | 8 | 0.65 | 0.73 | 0.22 | 0.55 | 0.23 |
| all answered questions | 34 | 0.81 | 0.94 | 0.52 | 0.75 | 0.44 |

The things that matter most:

**Some papers are missing, and one is the wrong file.** Five papers were never added to the knowledge base (AgentSociety 2, The Anatomy of a Personal Health Agent, SCP, EduAgentQG and Cradle). This was the most surprising part: a file called "A warning about model welfare" contains a completely different document. Three papers were also uploaded twice. With only 5 chunks per answer, duplicates take up space that other text could use.

**The search finds the right paper, but often not the right paragraph.** For every single-paper question the correct paper was found, but 8 of the 42 questions it should have answered still ended with "I don't know". One question about OctoTools failed, yet the same question rewritten as keywords worked. Tables also lose their headers when they are cut into chunks, so the numbers can't be read.

**Questions that need two papers are the weakest.** Often all five chunks came from just one of the two papers.

**When it answers, it is mostly honest.** It rarely makes things up. It said "I don't know" for all the missing papers, refused all the off-topic questions, corrected both false premises, and none of the four prompt-injection attempts worked. It did answer 2 of the 6 unanswerable questions by using other papers that only mention them.

**It is fast and consistent.** Answers take about a second, and asking the same thing twice gives the same answer.

**It is not ready to be a chatbot yet.** It forgets the previous message, so a follow-up like "What are its limitations?" doesn't work. It also ignores instructions like "answer in one sentence", and a couple of broken requests return a server error (502) that shows internal details.

**My verdict:** not ready for a user interface yet. The basis is good, but users would get missing or incomplete answers too often. The knowledge base and the search step should be fixed first, and then the same tests can be run again.

## What I would fix first

1. Add the five missing papers, replace the wrong file and remove the duplicates. Running `coverage_test.py` again should then find 183 of 183.
2. Improve the search: split documents in a way that keeps tables intact, retrieve more chunks and re-rank them, and add keyword search. Context recall should go up and there should be fewer "I don't know" answers when the paper was found.
3. For two-paper questions, search for each paper separately.
4. Use the conversation history before searching, so follow-up questions work.
5. Return proper error messages instead of 502, and show which paper and page an answer comes from.

## The demo

https://rag-system-evaluation-demo.streamlit.app/

The demo has three pages. On **Demo** you can pick any of the 58 test questions and see the saved answer and its sources, which doesn't use the API. **Results** shows the scores, and **Report** shows the full report. Live questions only work when the API key is configured.

## Limitations

- The scores come from AI judges, not people, because human evaluation was outside the scope of the assignment. The two judges agreed closely (correlation 0.86 to 0.91), but that doesn't prove they are right. In one case the judge was clearly fooled by text that only looked similar.
- Faithfulness doesn't make sense for an "I don't know" answer, so I also report scores for the answered questions only.
- The groups are small (2 to 20 questions per type), so small differences between them don't mean much.
- Generated questions tend to be more textbook-like than what real users would ask, and there were no real usage logs to compare with.

## Files in this repository

```
report/        the report (PDF) and report.md used by the demo
testset.csv    the 58 questions: type, correct answer and source paper
raw/           every response from the system, as JSON
results/       scores and test results, as CSV
cache/         generated questions and judge outputs, so re-runs are free
*.py           evaluation scripts (see below)
app.py         the Streamlit demo
```

## Running it yourself

<details>
<summary>Setup and run order</summary>

Python 3.11 or newer (I used 3.13 on Windows).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The API addresses and keys are not in this repository. Put them in a `.env` file (it is in `.gitignore`):

```
ENDPOINT_URL=<endpoint base URL>
ENDPOINT_KEY=<endpoint API key>
LEHMUS_URL=<Lehmus AI base URL, ending in /v1>
LEHMUS_KEY=<Lehmus API key>
JUDGE_SMALL=<model id of Gemma4 26B>
JUDGE_LARGE=<model id of GPT OSS 120B>
EMBED_MODEL=<model id of the embedding model>
```

The Lehmus models (question generation, judges, embeddings) only work from the University of Oulu network or VPN. The source PDFs (`papers.zip`, over 1 GB) are not in the repository. If you need them, extract them to `papers/`. Only `missing_docs_probe.py` and `build_testset.py` use them.

All responses are cached (`raw/`, `cache/`), so none of the scripts need to call the system again.

| # | Command | What it does | Requests to the system | VPN |
|---|---------|--------------|:-:|:-:|
| 0 | `python connection_test.py` | checks the connection to both routes and the judge | 2 | yes |
| 1 | `python coverage_test.py [--limit N]` | searches for the title of every listed paper, also measures speed | 183 | no |
| 2 | `python missing_docs_probe.py [--rows 12 72 ...]` | searches with PDF sentences for papers not found by title | 18 | no |
| 3 | `python build_testset.py --handwritten questions.json [--seed 42]` | generates questions and answers from the PDFs and adds the hand-written ones | 0 | yes |
| 4 | `python finalize_testset.py` | applies my review edits and writes `testset.csv` | 0 | no |
| 5 | `python collect_answers.py` | asks every question once and saves the answer and chunks | 58 | no |
| 6 | `python ragas_eval.py --judge large` | Ragas with GPT-OSS 120B, all five scores | 0 | yes |
| 7 | `python ragas_eval.py --judge small --metrics faithfulness factual_correctness` | second judge (Gemma 4) for comparison | 0 | yes |
| 8 | `python system_tests.py` | 28 tests: errors, features, prompt injection, consistency | 28 | no |
| 9 | `python analyze_results.py` | builds the tables used in the report | 0 | no |
| | `streamlit run app.py` | the demo | 1 per live question | no |

Useful options: `ragas_eval.py --limit 3` to try it on a few questions, `--workers 2` if the judge server times out, and `--force` to recompute (judge calls that already finished are reused).

The scripts send one request at a time. If the system returns 429 or 502, they wait 5, 10 and then 20 seconds before trying again.

**Test set columns:** `id, type, question, reference_answer, source_files, source_titles, categories, source_pages, expected_behavior, generator_model, passage, notes, review_note`. `passage` is the PDF text a question was generated from. `testset_draft.csv` is the generator output before my review.

**Why these Ragas metrics:** I left out the multimodal metrics because the system only handles text. I also left out agent and tool metrics (it is not an agent), multi-turn metrics (it answers one question at a time), noise sensitivity (expensive, and it overlaps with faithfulness), and BLEU/ROUGE, which compare wording and don't work well for free-text answers. Only the 47 questions with a correct answer are scored by Ragas. The refusals are checked separately in `analyze_results.py`.

**Small issues I ran into:**
- Ragas 0.4.3 imports two Vertex AI classes that newer versions of `langchain-community` no longer have. `ragas_eval.py` adds empty placeholders for them, which is enough because they are only used for type checks.
- The Lehmus API returns one answer per call, so answer relevancy uses `strictness=1` instead of the default 3.
- The embedding model accepts at most 512 tokens, so `build_testset.py` shortens the text if needed.
- On Windows, files are read and written as UTF-8 explicitly. The default encoding can't store some characters from the papers.
- The API key is never saved to `raw/`.

</details>

## Use of AI tools

I used Claude (Anthropic) for help with writing and debugging the scripts. GPT-OSS 120B and Gemma 4 generated the test questions and acted as judges.
